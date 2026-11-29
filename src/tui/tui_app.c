// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_tui.c
 * @brief   Central MVC controller, undo/redo ring, input dispatcher & event loop for cacaosim-CTRL
 *
 * Architectural Role in `cacaosim-CTRL`:
 *   Acts as the central Model-View-Controller (MVC) coordinator connecting the declarative `.bench`
 *   data model (`cacaosim_bench_cfg_t`), the zero-FFT optical/spectral analyzer
 *   (`cacaosim_bench_ctx_t`), the live `MILK_SHM_DIR` monitor (`cs_shm_mon_t`), and the cell-diffed
 *   terminal renderer (`cacaosim_tui_render.c` / `cacaosim_tui_views.c`). Specifically owns:
 *     1. Undo/Redo Snapshot Ring (`push_undo()`, `do_undo()`, `do_redo()`): 24-deep value-snapshot
 *        history of complete bench configurations and cursor selections.
 *     2. External File Persistence, Hot-Reload & `$EDITOR` Round-Trip (`save_current_file()`,
 *        `trigger_save()`, `trigger_external_editor()`, `cs_tui_stat_mtime_ns()`): Saves/loads
 *        `.bench` files, watches nanosecond `st_mtim` on unmodified files for live reload, and
 *        cleanly suspends/restores raw alternate-screen TTY mode around `$VISUAL` / `$EDITOR`
 *        subprocesses.
 *     3. Topological Arranger & Parameter Mutation Actions (`action_*()`, `start_param_edit()`):
 *        Executes smart optical splicing, cloning, deletion with beam bridging, upstream/downstream
 *        reordering, arm swapping, trial-validated beam rewiring, and inline parameter editing.
 *     4. Immediate-Mode Hit-Box Registry & Event Dispatcher (`cs_tui_add_hit()`,
 *        `handle_modal_event()`, `handle_mouse_event()`): Dispatches keyboard shortcuts, bracketed
 *        paste, SGR mouse clicks, pane-divider drags, scroll wheel ticks, and subprocess launchers
 *        (`cacaosim-bench` / `htsim` / `mkpupil` via `cs_tui_exec_*()`).
 *     5. Main Event Loop & Headless Verification API (`cacaosim_tui_run()`,
 *        `cacaosim_tui_render_headless()`): Runs the `poll`-driven frame loop (`120 ms` idle tick,
 *        instant input wakeup) and provides a TTY-free plain-text snapshot renderer for `ctest`.
 *
 * Design Rationale & Motivation:
 *   - Full-Struct Value Snapshots for Undo/Redo: Topological splicing operations (inserting a
 *     dichroic, removing a mirror and bridging its beams, or swapping splitter arms) simultaneously
 *     rewrite `in_beam` / `out_beam` across multiple nodes. Because `cacaosim_bench_cfg_t` is a
 *     self-contained flat POD struct with zero heap pointers, copying it by value into a 24-slot
 *     ring makes undo, redo, and failed-edit rollback O(1) and completely free of inverse-diff
 *     bugs.
 *   - Immediate-Mode Hit-Testing (`cs_tui_add_hit()`): Terminal layouts reflow continuously across
 *     `SIGWINCH` resizes, draggable pane dividers, scroll offsets, and floating modals. Rebuilding
 *     `app->hits[]` during each render pass and scanning back-to-front (`n_hits - 1` down to `0`)
 *     guarantees modals naturally occlude background panes and mouse coordinates never drift from
 *     visual glyph positions.
 *   - Gated Hot-Reload (`!app->dirty`): Watching nanosecond disk `mtime` only when the in-memory
 *     buffer has no unsaved edits lets `cacaosim-CTRL` double as a live-updating schematic viewer
 *     alongside external editors or scripts without risking data loss on active TUI edits.
 */

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"
#include "pupil/cacaosim_pupil.h"

/**
 * cacaosim_tui_opts_defaults() - Initialize `cacaosim_tui_opts_t` with safe interactive defaults
 * @opts: Launch options struct to populate (no-op if NULL)
 *
 * Role:
 *   Resets all TUI startup options to deterministic defaults (`color_level = -1` auto-detect,
 *   `CACAOSIM_THEME_DARK` palette, UTF-8 box-drawing enabled, initial tab `F2:BUILDER`, fused
 *   `htsim` deploy mode, atmospheric turbulence off with `0.7"` nominal seeing).
 *
 * Rationale:
 *   Centralizing default initialization ensures CLI callers (`cacaosim-CTRL`), embedded callers
 *   (`cacaosim-bench gui`), and headless unit tests (`cacaosim_tui_render_headless()`) start from
 *   identical baseline settings even as new fields are added to `cacaosim_tui_opts_t`.
 */
void cacaosim_tui_opts_defaults(cacaosim_tui_opts_t *opts)
{
    if (opts == NULL)
    {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->color_level   = -1;
    opts->theme         = CACAOSIM_THEME_DARK;
    opts->ascii_only    = 0;
    opts->initial_view  = CACAOSIM_TUI_VIEW_BUILDER;
    opts->deploy_mode   = 0;
    opts->with_atmturb  = 0;
    opts->seeing_arcsec = 0.8f;
}

/**
 * cs_tui_stat_mtime_ns() - Query a file's last-modification timestamp in integer nanoseconds
 * @path: Filesystem path to inspect (nullable / empty returns `0`)
 *
 * Role:
 *   Provides a single scalar `uint64_t` modification token (`tv_sec * 1e9 + tv_nsec`) used by the
 *   main loop's external `.bench` hot-reload watcher and updated after every local save.
 *
 * Rationale:
 *   Sub-second `st_mtim` resolution is essential on modern Linux filesystems because automated
 *   scripts or fast `$EDITOR` saves can modify a `.bench` file multiple times within the same
 *   wall-clock second; packing seconds and nanoseconds into `uint64_t` avoids missed reloads.
 *
 * Return: Modification timestamp in nanoseconds since the Unix epoch, or `0` if `stat()` fails.
 */
uint64_t cs_tui_stat_mtime_ns(const char *path)
{
    if (path == NULL || path[0] == '\0')
    {
        return 0u;
    }
    struct stat st;
    if (stat(path, &st) != 0)
    {
        return 0u;
    }
    return ((uint64_t) st.st_mtim.tv_sec * 1000000000ULL) + (uint64_t) st.st_mtim.tv_nsec;
}

/**
 * cs_tui_add_hit() - Register an interactive screen rectangle for mouse clicks and hover tooltips
 * @app:  Master TUI application state (no-op if NULL or `CS_MAX_HITS` reached)
 * @kind: Semantic hit-target category (`cs_hit_kind_t`)
 * @arg:  Context-dependent index payload (e.g., tab ID, element row `0..N`, parameter index)
 * @x:    Leftmost 0-based screen column of the clickable region
 * @y:    Topmost 0-based screen row of the clickable region
 * @w:    Width in terminal columns (`<= 0` ignored)
 * @h:    Height in terminal rows (`<= 0` ignored)
 * @tip:  Optional hover tooltip text copied into the hit record (nullable)
 *
 * Role:
 *   Appends a screen-space hit box to `app->hits[]` during immediate-mode frame rendering so
 *   `handle_mouse_event()` and `render_hover_tooltip()` can map `(mouse_x, mouse_y)` coordinates
 *   back to logical UI actions.
 *
 * Rationale:
 *   Because widgets are drawn back-to-front (panes first, then header/footer bars, then floating
 *   modals on top), appending to a flat array and iterating in reverse (`n_hits - 1` down to `0`)
 *   naturally gives z-order priority to foreground modals and buttons without maintaining a
 *   retained-mode widget hierarchy.
 */
void cs_tui_add_hit(
    cs_tui_app_t *app,
    cs_hit_kind_t kind,
    int           arg,
    int           x,
    int           y,
    int           w,
    int           h,
    const char   *tip)
{
    if (app == NULL || app->n_hits >= CS_MAX_HITS || w <= 0 || h <= 0)
    {
        return;
    }
    cs_hit_t *ht = &app->hits[app->n_hits++];
    ht->kind     = kind;
    ht->arg      = arg;
    ht->x        = x;
    ht->y        = y;
    ht->w        = w;
    ht->h        = h;
    snprintf(ht->tip, sizeof(ht->tip), "%s", (tip != NULL) ? tip : "");
}

/**
 * cs_tui_log() - Post a printf-formatted status toast and append a timestamped activity log entry
 * @app:   Master TUI application state (no-op if NULL)
 * @level: Severity level (`0` = info, `1` = ok/green, `2` = warning/amber, `3` = error/red)
 * @fmt:   `printf`-style format string (no-op if NULL)
 *
 * Role:
 *   Simultaneously updates the transient 4-second bottom toast banner (`app->toast`) for immediate
 *   visual feedback on any tab and appends a `[HH:MM:SS]`-prefixed record to the 32-line scrolling
 *   activity history (`app->logs[]`) displayed in `F5:STATUS`.
 *
 * Rationale:
 *   Operators working in `F2:BUILDER` need instant confirmation or error diagnostics at the bottom
 *   of the screen without modal popups interrupting keyboard flow, while retaining a persistent
 *   chronological audit trail in `F5:STATUS` when troubleshooting deployment or parse errors.
 */
void cs_tui_log(cs_tui_app_t *app, int level, const char *fmt, ...)
{
    if (app == NULL || fmt == NULL)
    {
        return;
    }
    char    msg[220];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    /* Arm transient 4-second toast notification on row (rows - 2) */
    snprintf(app->toast, sizeof(app->toast), "%s", msg);
    app->toast_level   = level;
    app->toast_until_s = cs_tui_now_sec() + 4.0;

    time_t     now = time(NULL);
    struct tm *tmv = localtime(&now);
    char       stamped[160];
    if (tmv != NULL)
    {
        snprintf(stamped, sizeof(stamped), "[%02d:%02d:%02d] %.140s", tmv->tm_hour, tmv->tm_min,
                 tmv->tm_sec, msg);
    }
    else
    {
        snprintf(stamped, sizeof(stamped), "%.155s", msg);
    }

    /* Append to bounded FIFO log buffer, shifting older lines up when full */
    if (app->n_logs < CS_LOG_LINES)
    {
        snprintf(app->logs[app->n_logs++], sizeof(app->logs[0]), "%s", stamped);
    }
    else
    {
        memmove(app->logs[0], app->logs[1], (size_t) (CS_LOG_LINES - 1) * sizeof(app->logs[0]));
        snprintf(app->logs[CS_LOG_LINES - 1], sizeof(app->logs[0]), "%s", stamped);
    }
}

/**
 * cs_tui_refresh_analysis() - Lazily recompute the 16x16 pupil preview and zero-FFT DAG photometry
 * @app: Master TUI application state (no-op if NULL or `!app->ana_dirty`)
 *
 * Role:
 *   When `app->ana_dirty` is set after a configuration edit, preset load, undo/redo, or file
 *   reload, regenerates the anti-aliased `16x16` entrance pupil thumbnail (`app->pup16`) via
 *   `cacaosim_make_pupil()` and runs topological sorting + 32-bin (`0.40 .. 2.40 um`) spectral
 *   throughput propagation via `cacaosim_bench_analyze()`.
 *
 * Rationale:
 *   Gating pupil rasterization and spectral graph propagation behind the `ana_dirty` dirty flag
 *   keeps idle `120 ms` telemetry refreshes completely free of redundant math, while ensuring that
 *   every parameter step (e.g., changing `cobs`, `star_mag`, or a dichroic `lambda_cut`) updates
 *   the pupil glyph, DAG validity banner, and per-sensor photon flux (`ph/fr`) with sub-ms
 *   latency before the next frame renders.
 */
void cs_tui_refresh_analysis(cs_tui_app_t *app)
{
    if (app == NULL || !app->ana_dirty)
    {
        return;
    }
    cacaosim_pupil_cfg_t pcfg = {
        .nwf           = 16u,
        .pup_diam      = app->cfg.pup_diam,
        .cobs          = app->cfg.cobs,
        .nspider       = app->cfg.nspider,
        .spider_w      = (app->cfg.spider_w > 0.0f && app->cfg.spider_w < 0.05f)
                             ? 0.05f
                             : app->cfg.spider_w,
        .spider_deg    = app->cfg.spider_deg,
        .spider_offset = app->cfg.spider_offset,
    };
    app->pup16_sum = cacaosim_make_pupil(&pcfg, app->pup16);

    app->dag_err[0] = '\0';
    if (cacaosim_bench_analyze(&app->ctx, &app->cfg, app->dag_err, sizeof(app->dag_err)) == 0)
    {
        app->dag_valid = 1;
    }
    else
    {
        app->dag_valid = 0;
    }
    app->ana_dirty = 0;
}


/* ── Main Interactive TUI Entrypoint & Headless Snapshot ──────────────────── */

/**
 * cacaosim_tui_run() - Run the interactive `milk-CTRL`-style AO hardware builder and status TUI
 * @bench_path: Optional `.bench` file path to load or create (NULL / `""` starts from the two-stage
 *              built-in template; non-existent path starts from single-PyWFS marked modified)
 * @opts:       Optional TUI launch settings (NULL uses `cacaosim_tui_opts_defaults()`)
 *
 * Role:
 *   Allocates `cs_tui_app_t`, loads or seeds the initial `.bench` configuration, enters raw
 *   alternate-screen TTY mode with SGR mouse and bracketed paste enabled, runs the `poll`-paced
 *   event loop (`120 ms` idle refresh for SHM telemetry, external `.bench` `mtime` hot-reload, and
 *   heartbeat animation; zero-latency wakeup on keystrokes/mouse), and guarantees clean terminal
 *   teardown on exit.
 *
 * Rationale:
 *   - Heap-allocating `cs_tui_app_t` avoids placing the 24-snapshot `cs_undo_ring_t` + stream
 *     tables on thread stacks.
 *   - A `120 ms` (`~8.3 Hz`) `poll` timeout strikes an ergonomic balance: `MILK_SHM_DIR` frame
 *     counters, `Hz` rates, Strehl ratios, and external file reloads update smoothly while idle
 *     SSH bandwidth drops near zero thanks to cell-diff flushing in `cs_scr_flush()`.
 *   - Intercepting `CS_HIT_ACT_EDITOR` clicks directly in the top-level loop (where `tty_fd` lives)
 *     lets `cs_tui_trigger_external_editor()` cleanly close and reopen the controlling terminal fd.
 *
 * Return: 0 on normal user exit, -1 on allocation or terminal screen-buffer initialization error.
 */
int cacaosim_tui_run(const char *bench_path, const cacaosim_tui_opts_t *opts)
{
    cs_tui_app_t *app = (cs_tui_app_t *) calloc(1u, sizeof(cs_tui_app_t));
    if (app == NULL)
    {
        return -1;
    }

    if (opts != NULL)
    {
        app->opts = *opts;
    }
    else
    {
        cacaosim_tui_opts_defaults(&app->opts);
    }

    app->view          = app->opts.initial_view;
    app->focus         = CS_FOCUS_ELEMS;
    app->left_w        = 38;
    app->schem_h_pct   = 56;
    app->show_tooltips = 1;
    app->mouse_x       = -1;
    app->mouse_y       = -1;
    app->running       = 1;
    app->ana_dirty     = 1;

    /* Load existing .bench file, prepare a new target path, or seed default two-stage preset */
    if (bench_path != NULL && bench_path[0] != '\0')
    {
        snprintf(app->file_path, sizeof(app->file_path), "%s", bench_path);
        char ebuf[160] = { 0 };
        if (access(bench_path, R_OK) == 0)
        {
            if (cacaosim_bench_load_file(bench_path, &app->cfg, ebuf, sizeof(ebuf)) == 0)
            {
                app->disk_mtime_ns = cs_tui_stat_mtime_ns(bench_path);
                cs_tui_log(app, 1, "Loaded '%s' (%u optical elements)", bench_path,
                           app->cfg.n_nodes);
            }
            else
            {
                cacaosim_bench_preset(&app->cfg, CACAOSIM_PRESET_SINGLE_PYRWFS);
                cs_tui_log(app, 3, "Parse error in '%s': %s (loaded default template)", bench_path,
                           ebuf);
            }
        }
        else
        {
            cacaosim_bench_preset(&app->cfg, CACAOSIM_PRESET_SINGLE_PYRWFS);
            app->dirty = 1;
            cs_tui_log(app, 0, "New file '%s' -- press 'P' for presets or 's' to save", bench_path);
        }
    }
    else
    {
        cacaosim_bench_preset(&app->cfg, CACAOSIM_PRESET_TWO_STAGE);
        cs_tui_log(app, 0, "cacaosim-CTRL ready -- press 'a' to add optics, 'P' for presets");
    }

    int cols = 120, rows = 38;
    int color_lvl = cs_tui_detect_color_level(app->opts.color_level);
    int ascii_m   = cs_tui_detect_ascii(app->opts.ascii_only);
    int tty_fd    = cs_tui_term_enter(&cols, &rows);
    if (cs_scr_init(&app->scr, cols, rows, color_lvl, ascii_m) != 0)
    {
        cs_tui_term_exit();
        free(app);
        return -1;
    }

    cs_shm_scan(&app->shm, &app->cfg, 1);

    while (app->running)
    {
        /* Auto-reload clean file if modified externally (never overwrites unsaved TUI edits) */
        if (!app->dirty && app->file_path[0] != '\0')
        {
            uint64_t mt = cs_tui_stat_mtime_ns(app->file_path);
            if (mt != 0u && app->disk_mtime_ns != 0u && mt != app->disk_mtime_ns)
            {
                cacaosim_bench_cfg_t reloaded;
                char                 ebuf[160] = { 0 };
                if (cacaosim_bench_load_file(app->file_path, &reloaded, ebuf, sizeof(ebuf)) == 0)
                {
                    app->cfg       = reloaded;
                    app->ana_dirty = 1;
                    cs_tui_log(app, 1, "Auto-reloaded '%s' from disk", app->file_path);
                }
                app->disk_mtime_ns = mt;
            }
        }

        /* Drain redirected library stdout/stderr into activity log so raw TTY stays uncorrupted */
        cs_tui_drain_captured_stdio(app);
        cs_shm_scan(&app->shm, &app->cfg, 0);
        cs_tui_render_frame(app);
        cs_scr_flush(&app->scr, tty_fd);

        cs_input_ev_t ev;
        if (!cs_tui_poll_input(&ev, 120))
        {
            app->frame_tick++;
            continue;
        }

        if (ev.key == CS_KEY_RESIZE)
        {
            cs_tui_term_query_size(&cols, &rows);
            cs_scr_resize(&app->scr, cols, rows);
            continue;
        }
        if (ev.key == 3) /* Ctrl+C */
        {
            break;
        }
        if (ev.key == CS_KEY_MOUSE)
        {
            /* Intercept [e:Open in $EDITOR] button clicks here where tty_fd can be updated */
            if (ev.mbtn == CS_MOUSE_LEFT)
            {
                for (int hi = app->n_hits - 1; hi >= 0; hi--)
                {
                    const cs_hit_t *h = &app->hits[hi];
                    if (h->kind == CS_HIT_ACT_EDITOR && ev.mx >= h->x && ev.mx < h->x + h->w &&
                        ev.my >= h->y && ev.my < h->y + h->h)
                    {
                        cs_tui_trigger_external_editor(app, &tty_fd);
                        ev.key = CS_KEY_NONE;
                        break;
                    }
                }
            }
            if (ev.key == CS_KEY_MOUSE)
            {
                cs_tui_handle_mouse_event(app, &ev);
            }
            continue;
        }

        if (app->modal != CS_MODAL_NONE)
        {
            cs_tui_handle_modal_event(app, &ev);
            continue;
        }

        /* Inline Parameter Editor Mode */
        if (app->editing)
        {
            if (ev.key == CS_KEY_ESC)
            {
                app->editing = 0;
            }
            else if (ev.key == CS_KEY_ENTER)
            {
                const cs_param_desc_t *pd = &app->params[app->param_sel];
                char                   ebuf[160] = { 0 };
                cs_tui_push_undo(app);
                if (cs_param_set_str(&app->cfg, app->sel_item, pd, app->edit_buf, ebuf,
                                     sizeof(ebuf)) == 0)
                {
                    app->dirty     = 1;
                    app->ana_dirty = 1;
                    cs_tui_log(app, 1, "Set %s = %s", pd->key, app->edit_buf);
                }
                else
                {
                    /* Roll back speculative undo snapshot if string validation/range check fails */
                    app->undo.pos--;
                    app->undo.count--;
                    cs_tui_log(app, 3, "%s", ebuf);
                }
                app->editing = 0;
            }
            else if (ev.key == CS_KEY_BACKSPACE)
            {
                size_t l = strlen(app->edit_buf);
                if (l > 0u)
                {
                    app->edit_buf[l - 1u] = '\0';
                }
            }
            else if (ev.key == CS_KEY_PASTE)
            {
                size_t l = strlen(app->edit_buf);
                snprintf(app->edit_buf + l, sizeof(app->edit_buf) - l, "%s", ev.paste);
            }
            else if (ev.key >= 32 && ev.key < 127)
            {
                size_t l = strlen(app->edit_buf);
                if (l + 1u < sizeof(app->edit_buf))
                {
                    app->edit_buf[l]      = (char) ev.key;
                    app->edit_buf[l + 1u] = '\0';
                }
            }
            continue;
        }

        /* Global Workspace Keys (active across all tabs when not in modal/inline-edit mode) */
        if (ev.key == 'q' || ev.key == 'Q')
        {
            if (app->dirty)
            {
                app->confirm_action = 1;
                app->modal          = CS_MODAL_CONFIRM;
            }
            else
            {
                app->running = 0;
            }
            continue;
        }
        if (ev.key == CS_KEY_F1 || ev.key == 'h')
        {
            app->modal = CS_MODAL_HELP;
            continue;
        }
        if (ev.key == '?')
        {
            app->opt_search[0] = '\0';
            app->opt_scroll    = 0;
            app->opt_sel       = 0;
            app->modal         = CS_MODAL_OPTIONS;
            continue;
        }
        if (ev.key == 'v')
        {
            app->show_advanced = !app->show_advanced;
            app->param_sel     = 0;
            app->param_scroll  = 0;
            cs_tui_log(app, 0, "Inspector Advanced options %s",
                       app->show_advanced ? "SHOWN" : "HIDDEN");
            continue;
        }
        if (ev.key >= CS_KEY_F2 && ev.key <= CS_KEY_F6)
        {
            app->view = ev.key - CS_KEY_F2;
            continue;
        }
        if (ev.key == CS_KEY_TAB)
        {
            app->focus = (cs_focus_pane_t) (((int) app->focus + 1) % 3);
            continue;
        }
        if (ev.key == CS_KEY_BTAB)
        {
            app->focus = (cs_focus_pane_t) (((int) app->focus + 2) % 3);
            continue;
        }
        if (ev.key == '1' || ev.key == '2' || ev.key == '3')
        {
            app->subtab    = ev.key - '1';
            app->param_sel = 0;
            app->focus     = CS_FOCUS_PARAMS;
            continue;
        }
        if (ev.key == 'a' || ev.key == '+')
        {
            cs_tui_action_open_add_modal(app);
            continue;
        }
        if (ev.key == 'c')
        {
            cs_tui_action_clone_selected(app);
            continue;
        }
        if (ev.key == 'd' || ev.key == CS_KEY_DEL)
        {
            cs_tui_action_delete_selected(app);
            continue;
        }
        if (ev.key == 'K' || ev.key == CS_KEY_SHIFT_UP)
        {
            cs_tui_action_move_selected(app, -1);
            continue;
        }
        if (ev.key == 'J' || ev.key == CS_KEY_SHIFT_DOWN)
        {
            cs_tui_action_move_selected(app, 1);
            continue;
        }
        if (ev.key == 'x')
        {
            cs_tui_action_swap_arms(app);
            continue;
        }
        if (ev.key == 'w')
        {
            cs_tui_action_open_wire_modal(app);
            continue;
        }
        if (ev.key == 'u')
        {
            cs_tui_do_undo(app);
            continue;
        }
        if (ev.key == 18 || ev.key == 'U') /* Ctrl+R or U */
        {
            cs_tui_do_redo(app);
            continue;
        }
        if (ev.key == 'P')
        {
            app->modal     = CS_MODAL_PRESET;
            app->modal_sel = 0;
            continue;
        }
        if (ev.key == 's' || ev.key == 19) /* s or Ctrl+S */
        {
            cs_tui_trigger_save(app, 0);
            continue;
        }
        if (ev.key == 'A')
        {
            cs_tui_trigger_save(app, 1);
            continue;
        }
        if (ev.key == 'o')
        {
            app->modal = CS_MODAL_OPEN;
            snprintf(app->modal_input, sizeof(app->modal_input), "%s", app->file_path);
            continue;
        }
        if (ev.key == 'e')
        {
            cs_tui_trigger_external_editor(app, &tty_fd);
            continue;
        }
        if (ev.key == 'f')
        {
            cs_tui_exec_deploy(app, "fused");
            continue;
        }
        if (ev.key == 'M')
        {
            cs_tui_exec_deploy(app, "modular");
            continue;
        }
        if (ev.key == 'S')
        {
            cs_tui_exec_stop(app);
            continue;
        }
        if (ev.key == 'g')
        {
            cs_tui_exec_mkpupil(app);
            continue;
        }
        if (ev.key == 't')
        {
            app->opts.with_atmturb = !app->opts.with_atmturb;
            cs_tui_log(app, 0, "AtmTurb %s for next deployment",
                       app->opts.with_atmturb ? "ENABLED" : "DISABLED");
            continue;
        }
        if (ev.key == 'T')
        {
            app->modal     = CS_MODAL_THEME;
            app->modal_sel = app->opts.theme;
            continue;
        }
        if (ev.key == 'm')
        {
            app->show_tooltips = !app->show_tooltips;
            continue;
        }
        if (ev.key == 12) /* Ctrl+L */
        {
            app->scr.force_full = 1;
            continue;
        }

        /* Pane-Sensitive Navigation & Stepping */
        if (app->view == CACAOSIM_TUI_VIEW_SOURCE)
        {
            if (ev.key == CS_KEY_UP || ev.key == 'k')
            {
                app->source_scroll--;
            }
            else if (ev.key == CS_KEY_DOWN || ev.key == 'j')
            {
                app->source_scroll++;
            }
            else if (ev.key == CS_KEY_PGUP)
            {
                app->source_scroll -= 15;
            }
            else if (ev.key == CS_KEY_PGDN)
            {
                app->source_scroll += 15;
            }
            continue;
        }

        if (app->view != CACAOSIM_TUI_VIEW_BUILDER)
        {
            if (ev.key == CS_KEY_UP || ev.key == 'k')
            {
                if (app->sel_item > 0)
                {
                    app->sel_item--;
                }
            }
            else if (ev.key == CS_KEY_DOWN || ev.key == 'j')
            {
                if (app->sel_item < (int) app->cfg.n_nodes)
                {
                    app->sel_item++;
                }
            }
            else if (ev.key == CS_KEY_LEFT && app->view == CACAOSIM_TUI_VIEW_SCHEMATIC)
            {
                if (app->schem_scroll_x >= 4)
                {
                    app->schem_scroll_x -= 4;
                }
            }
            else if (ev.key == CS_KEY_RIGHT && app->view == CACAOSIM_TUI_VIEW_SCHEMATIC)
            {
                app->schem_scroll_x += 4;
            }
            else if (ev.key == CS_KEY_ENTER)
            {
                app->view  = CACAOSIM_TUI_VIEW_BUILDER;
                app->focus = CS_FOCUS_PARAMS;
            }
            continue;
        }

        if (app->focus == CS_FOCUS_ELEMS)
        {
            if ((ev.key == CS_KEY_UP || ev.key == 'k') && app->sel_item > 0)
            {
                app->sel_item--;
                app->param_sel = 0;
            }
            else if ((ev.key == CS_KEY_DOWN || ev.key == 'j') &&
                     app->sel_item < (int) app->cfg.n_nodes)
            {
                app->sel_item++;
                app->param_sel = 0;
            }
            else if (ev.key == CS_KEY_ENTER || ev.key == CS_KEY_RIGHT)
            {
                app->focus = CS_FOCUS_PARAMS;
            }
        }
        else if (app->focus == CS_FOCUS_SCHEM)
        {
            if (ev.key == CS_KEY_UP && app->schem_scroll_y > 0)
            {
                app->schem_scroll_y--;
            }
            else if (ev.key == CS_KEY_DOWN)
            {
                app->schem_scroll_y++;
            }
            else if (ev.key == CS_KEY_LEFT && app->schem_scroll_x >= 3)
            {
                app->schem_scroll_x -= 3;
            }
            else if (ev.key == CS_KEY_RIGHT)
            {
                app->schem_scroll_x += 3;
            }
            else if (ev.key == CS_KEY_ENTER)
            {
                app->focus = CS_FOCUS_PARAMS;
            }
        }
        else if (app->focus == CS_FOCUS_PARAMS)
        {
            if ((ev.key == CS_KEY_UP || ev.key == 'k') && app->param_sel > 0)
            {
                app->param_sel--;
            }
            else if ((ev.key == CS_KEY_DOWN || ev.key == 'j') &&
                     app->param_sel + 1 < app->n_params)
            {
                app->param_sel++;
            }
            else if (ev.key == CS_KEY_ENTER || ev.key == ' ')
            {
                cs_tui_start_param_edit(app);
            }
            else if (ev.key == CS_KEY_LEFT || ev.key == CS_KEY_RIGHT || ev.key == '-' ||
                     ev.key == '=' || ev.key == '[' || ev.key == ']')
            {
                /* Fine step (Left/Right/-/=) vs. 5x coarse step ([/]) with rollback on error */
                if (app->param_sel >= 0 && app->param_sel < app->n_params)
                {
                    int dir = (ev.key == CS_KEY_LEFT || ev.key == '-' || ev.key == '[') ? -1 : 1;
                    int crs = (ev.key == '[' || ev.key == ']') ? 1 : 0;
                    char ebuf[128] = { 0 };
                    cs_tui_push_undo(app);
                    if (cs_param_step(&app->cfg, app->sel_item, &app->params[app->param_sel], dir,
                                      crs, ebuf, sizeof(ebuf)) == 0)
                    {
                        app->dirty     = 1;
                        app->ana_dirty = 1;
                    }
                    else
                    {
                        app->undo.pos--;
                        app->undo.count--;
                    }
                }
            }
        }
    }

    cs_tui_term_exit();
    cs_scr_free(&app->scr);
    free(app);
    return 0;
}

/**
 * cacaosim_tui_render_headless() - Render a single TUI workspace view to a plain-text buffer
 * @cfg:        Input bench configuration to visualize (non-NULL)
 * @view_id:    Target workspace tab (`cacaosim_tui_view_t`, clamped to `F2:BUILDER` if out of
 *              range)
 * @cols:       Virtual terminal width in columns
 * @rows:       Virtual terminal height in rows
 * @ascii_only: Non-zero to restrict borders/arrows/spectra to 7-bit ASCII; 0 for UTF-8 glyphs
 * @out_buf:    Destination NUL-terminated plain-text snapshot buffer (`'\n'`-joined rows,
 *              non-NULL)
 * @out_cap:    Capacity of @out_buf in bytes (`> 0`)
 *
 * Role:
 *   Executes the exact same `cs_tui_render_frame()` layout, zero-FFT photometry, optical scale,
 *   and schematic compositor pipeline used by the live interactive GUI, but dumps the virtual
 *   backbuffer cells to plain text (`cs_scr_dump_plain()`) without touching `/dev/tty`, `termios`,
 *   or ANSI escape streams.
 *
 * Rationale:
 *   Terminal UIs are notoriously fragile to test in headless CI runners that lack a controlling
 *   TTY. Exposing a deterministic, pure-memory snapshot path allows `ctest` suites to assert on
 *   rendered node chips, beam routing arrows, parameter rows, and optical scale strings across all
 *   five views (`F2`..`F6`) and arbitrary terminal dimensions.
 *
 * Return: Number of characters written to @out_buf (excluding NUL), or -1 on invalid arguments or
 *         allocation failure.
 */
int cacaosim_tui_render_headless(
    const cacaosim_bench_cfg_t *cfg,
    int                         view_id,
    int                         cols,
    int                         rows,
    int                         ascii_only,
    char                       *out_buf,
    size_t                      out_cap)
{
    if (cfg == NULL || out_buf == NULL || out_cap == 0u)
    {
        return -1;
    }
    cs_tui_app_t *app = (cs_tui_app_t *) calloc(1u, sizeof(cs_tui_app_t));
    if (app == NULL)
    {
        return -1;
    }
    cacaosim_tui_opts_defaults(&app->opts);
    app->opts.ascii_only = ascii_only;
    app->cfg             = *cfg;
    app->view            = (view_id >= 0 && view_id < CACAOSIM_TUI_VIEW_COUNT)
                               ? view_id
                               : CACAOSIM_TUI_VIEW_BUILDER;
    app->left_w          = 38;
    app->schem_h_pct     = 56;
    app->ana_dirty       = 1;
    snprintf(app->file_path, sizeof(app->file_path), "headless.bench");

    if (cs_scr_init(&app->scr, cols, rows, 0, ascii_only) != 0)
    {
        free(app);
        return -1;
    }
    cs_tui_render_frame(app);
    int n = cs_scr_dump_plain(&app->scr, out_buf, out_cap);
    cs_scr_free(&app->scr);
    free(app);
    return n;
}
