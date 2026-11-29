// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_watch.c
 * @brief   Alternate-screen live file/SHM watch loop and starter `.bench` template writer
 */

#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "common/cacaosim_cli_util.h"
#include "view/view_internal.h"

/** Saved original STDIN termios attributes restored upon exiting raw watch/TUI mode or signal. */
static struct termios        g_orig_termios;

/** Async-signal-safe flag: 1 while alternate screen (and optional raw termios) is active. */
static volatile sig_atomic_t g_raw_active = 0;

/** Async-signal-safe flag: set to 1 by SIGINT/SIGTERM handler to break out of the watch loop. */
static volatile sig_atomic_t g_stop_req   = 0;

/** DECSET 1049 (enter alternate screen buffer) + DECTCEM reset (hide text cursor). */
static const char g_tui_enter_seq[] = "\033[?1049h\033[?25l";

/** DECTCEM set (show cursor) + SGR 0 reset + DECRST 1049 (restore primary screen buffer). */
static const char g_tui_exit_seq[]  = "\033[?25h\033[0m\033[?1049l";

/**
 * handle_sig() - Async-signal-safe SIGINT/SIGTERM handler restoring terminal state
 * @sig: Delivered POSIX signal number (unused)
 *
 * Role: Flags clean termination of run_watch_or_tui() (@g_stop_req = 1) and immediately restores
 * the primary screen buffer, cursor visibility, and original STDIN termios flags if active.
 *
 * Rationale: Uses only async-signal-safe POSIX primitives (write(2) and tcsetattr(3), avoiding
 * stdio printf/fflush locks) so Ctrl-C or kill(1) during --watch never corrupts the calling shell.
 */
static void handle_sig(int sig)
{
    (void) sig;
    g_stop_req = 1;
    if (g_raw_active)
    {
        if (write(STDOUT_FILENO, g_tui_exit_seq, sizeof(g_tui_exit_seq) - 1) < 0)
        {
        }
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
        g_raw_active = 0;
    }
}

/**
 * tui_enter() - Switch STDOUT to the alternate screen buffer and optionally put STDIN in raw mode
 * @raw_keys: Non-zero to disable canonical line buffering, echo, XON/XOFF, and CR->NL translation
 *            for single-keypress interactive dispatch; 0 in passive --watch mode so Ctrl-C still
 *            generates kernel SIGINT normally
 *
 * Role: Enters flicker-free full-frame redraw mode prior to run_watch_or_tui() or re-enters it
 * after returning from an external $VISUAL / $EDITOR subshell.
 *
 * Rationale: Guarding with @g_raw_active makes repeated calls idempotent, while keeping ISIG
 * enabled (and skipping termios mutation entirely when @raw_keys == 0) lets passive --watch mode
 * respond instantaneously to standard terminal signals.
 */
static void tui_enter(int raw_keys)
{
    if (g_raw_active)
    {
        return;
    }
    if (raw_keys && isatty(STDIN_FILENO))
    {
        if (tcgetattr(STDIN_FILENO, &g_orig_termios) == 0)
        {
            struct termios raw = g_orig_termios;
            raw.c_iflag &= ~(unsigned int) (IXON | ICRNL);
            raw.c_lflag &= ~(unsigned int) (ECHO | ICANON);
            raw.c_cc[VMIN]  = 0;
            raw.c_cc[VTIME] = 0;
            tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
        }
    }
    if (write(STDOUT_FILENO, g_tui_enter_seq, sizeof(g_tui_enter_seq) - 1) < 0)
    {
    }
    g_raw_active = 1;
}

/**
 * tui_exit() - Restore primary screen buffer, cursor visibility, and original STDIN termios state
 * @raw_keys: Non-zero if STDIN termios was modified on entry and must be restored via TCSAFLUSH
 *
 * Role: Cleanly tears down alternate-screen state when exiting run_watch_or_tui() or suspending
 * the overlay to launch an external text editor ($VISUAL / $EDITOR).
 *
 * Rationale: Emitting g_tui_exit_seq before restoring termios ensures the external editor or
 * parent shell inherits a visible cursor, reset SGR colors, and an unpolluted scrollback buffer.
 */
static void tui_exit(int raw_keys)
{
    if (!g_raw_active)
    {
        return;
    }
    if (write(STDOUT_FILENO, g_tui_exit_seq, sizeof(g_tui_exit_seq) - 1) < 0)
    {
    }
    if (raw_keys && isatty(STDIN_FILENO))
    {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    }
    g_raw_active = 0;
}


/**
 * write_starter_template() - Write a self-documenting two-stage AO .bench template to @dest_path
 * @dest_path: Target filesystem path to create (refuses to overwrite existing files; non-NULL)
 *
 * Role: Implements "--init <file.bench>", writing a complete, physically realistic cascaded
 * two-stage AO configuration (8.2 m telescope, 2 kHz master clock, 12x12 woofer DM, J-band
 * band-reflect dichroic + 1 kHz PyWFS, 24x24 tweeter DM, 1.0 um long-pass dichroic + 2 kHz visible
 * PyWFS, and 100 Hz H-band focal-plane science camera).
 *
 * Rationale: Giving users a working multi-rate, multi-dichroic template with CACAO-compatible SHM
 * stream names (dm01disp, aol1_wfsim, dm02disp, aol2_wfsim) is faster and less error-prone than
 * writing section headers from scratch, while failing safely via access(dest_path, F_OK) prevents
 * accidental clobbering of existing bench designs.
 *
 * Return: 0 on success, -1 if @dest_path already exists or cannot be opened for writing.
 */
int view_write_starter_template(const char *dest_path)
{
    if (access(dest_path, F_OK) == 0)
    {
        fprintf(stderr, "[cacaosim-bench-view] File '%s' already exists.\n", dest_path);
        return -1;
    }
    FILE *fp = fopen(dest_path, "w");
    if (fp == NULL)
    {
        fprintf(stderr, "[cacaosim-bench-view] Cannot write '%s': %s\n", dest_path,
                strerror(errno));
        return -1;
    }
    fprintf(fp,
            "# Declarative cacaosim Optical Bench Configuration (.bench)\n"
            "# Edit parameters below, visualize with: cacaosim-bench-view %s\n"
            "# Deploy and run with:                   cacaosim-bench start --config %s\n\n"
            "[bench]\n"
            "name       = \"custom_two_stage_ao\"\n"
            "nwf        = 128\n"
            "pup_diam   = 0.9375\n"
            "cobs       = 0.30\n"
            "nspider    = 4\n"
            "spider_w   = 0.012\n"
            "spider_deg = 45.0\n"
            "tel_diam_m = 8.2\n"
            "star_mag   = 8.0\n"
            "star_teff  = 5778.0\n"
            "tput_tel   = 0.75\n"
            "master_hz  = 2000.0\n"
            "in_wf      = \"outarraypha\"\n"
            "in_pup     = \"csim_pup\"\n"
            "out_beam   = \"b_pup\"\n\n"
            "[dm.woofer]\n"
            "in           = \"b_pup\"\n"
            "out          = \"b_post_dm1\"\n"
            "in_cmd       = \"dm01disp\"\n"
            "nact_x       = 12\n"
            "nact_y       = 12\n"
            "max_stroke   = 8.0\n"
            "tau_us       = 250.0\n"
            "delay_frames = 1.0\n\n"
            "[splitter.dichroic_stg1]\n"
            "in         = \"b_post_dm1\"\n"
            "out_refl   = \"b_nir_wfs\"\n"
            "out_trans  = \"b_stg2_in\"\n"
            "mode       = \"dichroic_bp\"\n"
            "lambda_cut = 1.22\n"
            "band_width = 0.30\n\n"
            "[pyrwfs.wfs_nir]\n"
            "in        = \"b_nir_wfs\"\n"
            "out_cam   = \"aol1_wfsim\"\n"
            "ncam      = 64\n"
            "lambda_um = 1.22\n"
            "navg      = 2\n"
            "mod_rad   = 3.0\n\n"
            "[dm.tweeter]\n"
            "in           = \"b_stg2_in\"\n"
            "out          = \"b_post_dm2\"\n"
            "in_cmd       = \"dm02disp\"\n"
            "nact_x       = 24\n"
            "nact_y       = 24\n"
            "max_stroke   = 3.0\n"
            "tau_us       = 80.0\n"
            "delay_frames = 1.0\n\n"
            "[splitter.dichroic_stg2]\n"
            "in         = \"b_post_dm2\"\n"
            "out_refl   = \"b_vis_wfs\"\n"
            "out_trans  = \"b_sci\"\n"
            "mode       = \"dichroic_lp\"\n"
            "lambda_cut = 1.00\n\n"
            "[pyrwfs.wfs_vis]\n"
            "in        = \"b_vis_wfs\"\n"
            "out_cam   = \"aol2_wfsim\"\n"
            "ncam      = 64\n"
            "lambda_um = 0.75\n"
            "navg      = 1\n"
            "mod_rad   = 2.0\n\n"
            "[fpcam.sci_h]\n"
            "in        = \"b_sci\"\n"
            "out_cam   = \"csim_fpcam\"\n"
            "out_long  = \"csim_fplong\"\n"
            "ncam      = 128\n"
            "lambda_um = 1.65\n"
            "navg      = 20\n",
            dest_path, dest_path);
    fclose(fp);
    return 0;
}

static int run_bench_action(
    const char *exe_dir,
    const char *subcmd,
    const char *bench_path,
    const char *mode,
    int         with_atmturb,
    float       seeing,
    char       *status_out,
    size_t      status_cap)
{
    return cacaosim_cli_run_bench_action(exe_dir, subcmd, bench_path, mode, with_atmturb, seeing,
                                         status_out, status_cap);
}

static void launch_editor(const char *bench_path)
{
    cacaosim_cli_launch_editor(bench_path);
}

/**
 * file_mtime_token() - Return a 64-bit nanosecond modification timestamp token for @path
 * @path: Filesystem path to stat (non-NULL)
 *
 * Role: Detects on-disk saves of <config.bench> inside the 150 ms --watch polling loop.
 *
 * Rationale: Combining tv_sec * 1e9 + tv_nsec catches rapid sub-second saves from modern editors
 * and automated formatters that coarse 1-second time_t comparisons would miss.
 *
 * Return: Monotonic-per-save nanosecond mtime token, or 0 if stat() fails.
 */
static uint64_t file_mtime_token(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0)
    {
        return 0;
    }
    return ((uint64_t) st.st_mtim.tv_sec * 1000000000ULL) + (uint64_t) st.st_mtim.tv_nsec;
}

/**
 * count_shm_files() - Return a lightweight change-detection stamp for MILK_SHM_DIR
 *
 * Role: Detects creation or removal of .im.shm files in MILK_SHM_DIR during --watch monitoring
 * so LIVE / STANDBY stream badges update automatically when loops start or stop externally.
 *
 * Rationale: Stat'ing the MILK_SHM_DIR directory inode mtime (rather than readdir()-scanning
 * hundreds of SHM entries every 150 ms) costs a single VFS lookup on tmpfs/devshm and changes
 * whenever any .im.shm entry is linked or unlinked in that directory.
 *
 * Return: Non-negative directory modification stamp, or 0 if MILK_SHM_DIR does not exist.
 */
static int count_shm_files(void)
{
    const char *sd = getenv("MILK_SHM_DIR");
    char        p[512];
    snprintf(p, sizeof(p), "%s", (sd && sd[0]) ? sd : "/milk/shm");
    struct stat st;
    if (stat(p, &st) != 0)
    {
        return 0;
    }
    return (int) (st.st_mtim.tv_sec & 0x7FFFFFFF);
}

/**
 * run_watch_or_tui() - Run continuous file/SHM watch mode or lightweight single-key TUI loop
 * @bench_path:   Resolved filesystem path to the target .bench configuration file (non-NULL).
 * @exe_dir:      Directory containing the running executable for locating cacaosim-bench.
 * @opts:         In/out rendering options updated on theme/table toggles (non-NULL).
 * @interactive:  0 for passive --watch polling mode; non-zero for raw-terminal hotkey mode.
 * @with_atmturb: Initial state of the --atmturb turbulence generator flag (0 or 1).
 * @seeing:       Atmospheric seeing FWHM at 500 nm [arcsec] forwarded to start actions.
 *
 * Role: Drives the alternate-screen event loop used by -w / --watch continuous monitoring mode
 * (and serves as a self-contained single-key interactive loop if invoked with @interactive != 0).
 * Every 150 ms it checks both the .bench file modification token (file_mtime_token()) and the
 * MILK_SHM_DIR directory modification stamp (count_shm_files()), re-rendering the schematic only
 * when an edit, SHM stream creation/removal, or user hotkey requests a redraw.
 *
 * Rationale: When tuning optical bench parameters in an external editor (vim, VS Code, emacs) in
 * one terminal pane while running simulations in another, operators want an auto-updating side
 * pane that instantly validates edits and reflects live SHM stream state without stealing focus or
 * polluting scrollback. Combining O(1) stat() change tokens with a 150 ms poll/nanosleep cadence
 * keeps idle CPU usage near zero while delivering sub-200 ms visual feedback on file save or
 * bench start/stop events. Suppressing opts->show_footer avoids redundant CLI hint lines beneath
 * the live status bar, and pre-validating the .bench file before invoking cacaosim-bench start
 * prevents tearing down a working simulation due to a transient syntax error.
 */
void view_run_watch_or_tui(
    const char           *bench_path,
    const char           *exe_dir,
    cacaosim_view_opts_t *opts,
    int                   interactive,
    int                   with_atmturb,
    float                 seeing)
{
    /* Install async-signal-safe SIGINT/SIGTERM handler so tui_exit() always runs cleanly */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    /* Replace the static CLI footer with the live watch/hotkey status line */
    opts->show_footer = 0;
    if (opts->color_level < 0 && isatty(STDOUT_FILENO))
    {
        const char *ct = getenv("COLORTERM");
        opts->color_level = (ct && (strstr(ct, "truecolor") || strstr(ct, "24bit"))) ? 3 : 2;
    }

    char     status_msg[320] = { 0 };
    uint64_t last_mtime      = 0;
    int      last_shm_stamp  = -1;
    int      need_redraw     = 1;

    snprintf(status_msg, sizeof(status_msg),
             interactive ? "Ready — press 'e' to edit %.180s, 'f' to deploy & run, 'q' to quit"
                         : "Watching %.180s for edits (save file to update live, Ctrl-C to quit)",
             bench_path);

    tui_enter(interactive);

    while (!g_stop_req)
    {
        /* Poll O(1) stat() tokens on both the .bench file and MILK_SHM_DIR */
        uint64_t mt        = file_mtime_token(bench_path);
        int      shm_stamp = count_shm_files();
        if (mt != last_mtime || shm_stamp != last_shm_stamp)
        {
            if (last_mtime != 0 && mt != last_mtime)
            {
                time_t     now = time(NULL);
                struct tm *tmv = localtime(&now);
                if (tmv != NULL)
                {
                    snprintf(status_msg, sizeof(status_msg),
                             "Reloaded '%.200s' at %02d:%02d:%02d", bench_path, tmv->tm_hour,
                             tmv->tm_min, tmv->tm_sec);
                }
            }
            last_mtime     = mt;
            last_shm_stamp = shm_stamp;
            need_redraw    = 1;
        }

        if (need_redraw)
        {
            /* Home cursor and clear alternate screen before emitting fresh schematic frame */
            fputs("\033[H\033[2J", stdout);
            cacaosim_bench_render_file(bench_path, opts, stdout);

            if (opts->color_level > 0)
            {
                if (interactive)
                {
                    printf("  \033[1;38;2;130;170;255m[e]\033[0m Edit  "
                           "\033[1;38;2;80;220;80m[f]\033[0m Deploy Fused  "
                           "\033[1;38;2;80;200;220m[m]\033[0m Deploy Modular  "
                           "\033[1;38;2;255;215;80m[a]\033[0m AtmTurb:%s  "
                           "\033[1;38;2;240;60;60m[s]\033[0m Stop  "
                           "\033[1;38;2;180;140;255m[t]\033[0m Theme:%s  "
                           "\033[1;38;2;130;170;255m[b]\033[0m Tables  "
                           "\033[1;38;2;200;205;215m[q]\033[0m Quit\n",
                           with_atmturb ? "\033[1;32mON\033[0m" : "OFF",
                           cacaosim_view_theme_name(opts->theme));
                }
                printf("  \033[38;2;135;142;160mStatus:\033[0m %s\n", status_msg);
            }
            else
            {
                if (interactive)
                {
                    printf("  [e] Edit  [f] Deploy Fused  [m] Deploy Modular  [a] AtmTurb:%s  "
                           "[s] Stop  [t] Theme:%s  [b] Tables  [q] Quit\n",
                           with_atmturb ? "ON" : "OFF",
                           cacaosim_view_theme_name(opts->theme));
                }
                printf("  Status: %s\n", status_msg);
            }
            fflush(stdout);
            need_redraw = 0;
        }

        /* Wait up to 150 ms for keystrokes (or sleep 150 ms in passive --watch mode) */
        struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
        int           pr  = poll(&pfd, interactive ? 1 : 0, 150);
        if (pr <= 0 && !interactive)
        {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 150000000L };
            nanosleep(&ts, NULL);
            continue;
        }
        if (interactive && pr > 0 && (pfd.revents & POLLIN))
        {
            unsigned char ch = 0;
            if (read(STDIN_FILENO, &ch, 1) == 1)
            {
                /* 'q', 'Q', or Ctrl-C (ETX = 3) exits cleanly */
                if (ch == 'q' || ch == 'Q' || ch == 3)
                {
                    break;
                }
                if (ch == 27)
                {
                    /* Drain any multi-byte CSI escape sequence; bare ESC quits */
                    unsigned char seq[4];
                    if (read(STDIN_FILENO, seq, sizeof(seq)) <= 0)
                    {
                        break;
                    }
                    continue;
                }
                if (ch == 't' || ch == 'T')
                {
                    opts->theme = (opts->theme + 1) % CACAOSIM_THEME_COUNT;
                    snprintf(status_msg, sizeof(status_msg), "Switched theme to '%s'",
                             cacaosim_view_theme_name(opts->theme));
                    need_redraw = 1;
                }
                else if (ch == 'b' || ch == 'B')
                {
                    opts->show_tables = !opts->show_tables;
                    need_redraw       = 1;
                }
                else if (ch == 'a' || ch == 'A')
                {
                    with_atmturb = !with_atmturb;
                    snprintf(status_msg, sizeof(status_msg),
                             "Atmospheric turbulence (--atmturb) %s for next deploy",
                             with_atmturb ? "ENABLED" : "DISABLED");
                    need_redraw = 1;
                }
                else if (ch == 'r' || ch == 'R')
                {
                    snprintf(status_msg, sizeof(status_msg), "Refreshed view and SHM status");
                    need_redraw = 1;
                }
                else if (ch == 'e' || ch == 'E')
                {
                    /* Temporarily restore cooked TTY so $EDITOR owns the terminal cleanly */
                    tui_exit(1);
                    launch_editor(bench_path);
                    tui_enter(1);
                    last_mtime  = file_mtime_token(bench_path);
                    need_redraw = 1;
                    snprintf(status_msg, sizeof(status_msg),
                             "Returned from editor — updated '%.200s'", bench_path);
                }
                else if (ch == 'f' || ch == 'F' || ch == 'm' || ch == 'M')
                {
                    /* Validate syntax & optical graph before invoking cacaosim-bench start */
                    const char          *dmode = (ch == 'm' || ch == 'M') ? "modular" : "fused";
                    cacaosim_bench_cfg_t tcfg;
                    cacaosim_bench_ctx_t tctx;
                    char                 ebuf[256] = { 0 };
                    if (cacaosim_bench_load_file(bench_path, &tcfg, ebuf, sizeof(ebuf)) != 0 ||
                        cacaosim_bench_analyze(&tctx, &tcfg, ebuf, sizeof(ebuf)) != 0)
                    {
                        snprintf(status_msg, sizeof(status_msg),
                                 "Cannot deploy invalid config: %.220s", ebuf);
                    }
                    else
                    {
                        snprintf(status_msg, sizeof(status_msg), "Deploying '%.180s' (%s)...",
                                 bench_path, dmode);
                        fputs("\033[H\033[2J", stdout);
                        cacaosim_bench_render(&tctx, bench_path, opts, stdout);
                        printf("\n  Deploying %s mode...\n", dmode);
                        fflush(stdout);
                        run_bench_action(exe_dir, "start", bench_path, dmode, with_atmturb, seeing,
                                         status_msg, sizeof(status_msg));
                    }
                    last_shm_stamp = count_shm_files();
                    need_redraw    = 1;
                }
                else if (ch == 's' || ch == 'S')
                {
                    run_bench_action(exe_dir, "stop", bench_path, "fused", 0, seeing, status_msg,
                                     sizeof(status_msg));
                    last_shm_stamp = count_shm_files();
                    need_redraw    = 1;
                }
            }
        }
    }

    tui_exit(interactive);
}

