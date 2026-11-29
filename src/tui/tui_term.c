// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_tui_ansi.c
 * @brief   milk-CTRL-grade raw terminal, SGR mouse/key parser, and delta-flushed cell buffer
 *
 * Architectural Role in cacaosim-CTRL:
 *   Implements the complete zero-`ncurses` terminal I/O and 2D cell-canvas foundation for
 *   `cacaosim-CTRL`:
 *   1. Semantic theme palettes (`g_tui_palettes`) and physical-wavelength colormaps
 *      (`cs_tui_wavelength_rgb()`) across `0.40..2.40 um`.
 *   2. Raw POSIX `termios` alternate-screen entry/exit, non-blocking `stdout`/`stderr` capture
 *      pipe redirection, and async-signal-safe crash/interrupt terminal restoration.
 *   3. Non-blocking VT100/xterm CSI, SS3, bracketed-paste (`DECSET 2004`), and SGR 1006 extended
 *      mouse (`DECSET 1006`) escape-sequence decoding (`cs_tui_poll_input()`).
 *   4. Double-buffered 2D UTF-8 / half-block / sparkline cell canvas (`cs_screen_t`), perceptual
 *      color quantization (24-bit -> 256-color -> 16-color -> monochrome), and synchronized-output
 *      (`DECSET 2026`) cell-diffing presentation (`cs_scr_flush()`).
 *
 * Design Rationale & Motivation:
 *   Building a self-contained double-buffered ANSI cell presenter instead of linking `ncurses`:
 *   - Unlocks full 24-bit TrueColor SGR (`\033[38;2;R;G;Bm` / `48;2;R;G;Bm`) for continuous optical
 *     passband visualization and scotopic Observatory Red themes without `terminfo` pair limits.
 *   - Stores arbitrary single-width UTF-8 codepoints (`char ch[5]`) directly per cell — supporting
 *     rounded/double Unicode borders, `▀`/`▄` 2x1 vertical subpixel pupil previews, `▁`..`█`
 *     spectral sparklines, and Unicode Braille (`U+2800..U+28FF`) bitmaps without `ncursesw` locale
 *     fragility.
 *   - Eliminates external UI library dependencies (`libncurses`, `libtinfo`) and enables pure
 *     in-memory plain-text snapshot rendering (`cs_scr_dump_plain()`) for deterministic CI tests.
 *   - Prevents tearing, cursor flicker, and stray library `printf` corruption during continuous
 *     10-30 Hz live `ImageStreamIO` SHM telemetry refreshes via `DECSET 2026` atomic frames and
 *     dedicated TTY fd duplication.
 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "tui/tui_internal.h"

/* ── Shared Theme, Capability & Monotonic Clock Wrappers ──────────────────── */

double cs_tui_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1.0e-9 * (double) ts.tv_nsec;
}

const cs_tui_pal_t *cs_tui_get_palette(int theme)
{
    return cacaosim_term_palette(theme);
}

int cs_tui_detect_color_level(int requested)
{
    return cacaosim_term_detect_color(requested, 1);
}

int cs_tui_detect_ascii(int requested)
{
    return cacaosim_term_detect_ascii(requested);
}

cs_tui_rgb_t cs_tui_wavelength_rgb(float lam_um, int theme)
{
    return cacaosim_term_lambda_rgb(lam_um, theme);
}

/* ── Raw Terminal, Stdio Capture Pipe & Async-Signal-Safe Cleanup ─────────── */

/** Saved canonical `termios` snapshot restored on exit or fatal signal. */
static struct termios        g_saved_tio;
/** Non-zero once `g_saved_tio` holds a valid `tcgetattr(STDIN_FILENO)` snapshot. */
static int                   g_has_saved_tio = 0;
/** Duplicated controlling TTY output descriptor bypassing redirected `STDOUT_FILENO`. */
static int                   g_tty_out_fd    = -1;
/** Duplicated original `STDOUT_FILENO` saved while stdio capture pipe is active. */
static int                   g_orig_stdout   = -1;
/** Duplicated original `STDERR_FILENO` saved while stdio capture pipe is active. */
static int                   g_orig_stderr   = -1;
/** Non-blocking `[read_fd, write_fd]` pipe capturing stray library `stdout`/`stderr` writes. */
static int                   g_cap_pipe[2]   = { -1, -1 };
/** Async-signal-safe flag (`1` while raw alternate-screen terminal mode is active). */
static volatile sig_atomic_t g_term_active   = 0;
/** Async-signal-safe termination request flag set on `SIGINT`, `SIGTERM`, or `SIGHUP`. */
static volatile sig_atomic_t g_sig_quit      = 0;
/** Async-signal-safe window-resize flag set on `SIGWINCH`. */
static volatile sig_atomic_t g_sig_winch     = 0;

/**
 * DEC private mode activation sequence:
 *   `?1049h` = save cursor + switch to alternate screen buffer
 *   `?25l`   = hide hardware text cursor
 *   `?1000h` = enable mouse button press/release reporting
 *   `?1002h` = enable button-event drag motion reporting
 *   `?1003h` = enable any-event passive hover motion reporting (for hover tooltips)
 *   `?1006h` = enable SGR extended decimal mouse coordinates (`> 223` columns safe)
 *   `?2004h` = enable bracketed paste mode (`\033[200~` ... `\033[201~`)
 */
static const char g_seq_enter[] =
    "\033[?1049h\033[?25l\033[?1000h\033[?1002h\033[?1003h\033[?1006h\033[?2004h";

/** Reverse DEC mode teardown sequence restoring normal cursor, SGR `0m`, and main screen. */
static const char g_seq_exit[] =
    "\033[?2004l\033[?1006l\033[?1003l\033[?1002l\033[?1000l\033[?25h\033[0m\033[?1049l";

/**
 * cs_tui_write_all_fd() - Async-signal-safe loop writing @len bytes to @fd across `EINTR`/short
 *   writes
 * @fd:  Open output file descriptor
 * @buf: Source byte buffer
 * @len: Number of bytes to transmit
 *
 * Role:
 *   Delivers complete escape sequences and synchronized frame buffers to the TTY descriptor.
 *
 * Rationale:
 *   Uses only raw POSIX `write()` (async-signal-safe) and retries on `EINTR` (`SIGWINCH` arriving
 *   mid-flush) so neither signal cleanup nor large frame flushes emit truncated CSI sequences.
 */
void cs_tui_write_all_fd(int fd, const char *buf, size_t len)
{
    size_t off = 0u;
    while (off < len)
    {
        ssize_t nw = write(fd, buf + off, len - off);
        if (nw > 0)
        {
            off += (size_t) nw;
        }
        else if (nw < 0 && errno == EINTR)
        {
            continue;
        }
        else
        {
            break;
        }
    }
}

/**
 * tui_sig_handler() - Async-signal-safe handler for resize, termination, and crash signals
 * @sig: Delivered POSIX signal number
 *
 * Role:
 *   Records `SIGWINCH` for deferred main-loop resize, sets `g_sig_quit` on `SIGINT`/`SIGTERM`/
 *   `SIGHUP`, and immediately restores the user's terminal (`g_seq_exit` + `tcsetattr`) before
 *   re-raising fatal `SIGSEGV`/`SIGABRT` crashes.
 *
 * Rationale:
 *   Invokes exclusively async-signal-safe POSIX primitives (`write`, `tcsetattr`, `signal`,
 *   `raise`) so even an unexpected segfault or `abort()` cleanly exits alternate-screen and mouse
 *   tracking before the kernel generates a core dump.
 */
static void tui_sig_handler(int sig)
{
    if (sig == SIGWINCH)
    {
        g_sig_winch = 1;
        return;
    }
    g_sig_quit = 1;
    if (g_term_active)
    {
        int out_fd = (g_tty_out_fd >= 0) ? g_tty_out_fd : STDOUT_FILENO;
        cs_tui_write_all_fd(out_fd, g_seq_exit, sizeof(g_seq_exit) - 1u);
        if (g_has_saved_tio)
        {
            tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_saved_tio);
        }
        g_term_active = 0;
    }
    if (sig == SIGSEGV || sig == SIGABRT)
    {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}

/**
 * cs_tui_term_query_size() - Query active terminal dimensions with env and minimum fallbacks
 * @out_cols: Destination column count (`>= 40`, default `120`)
 * @out_rows: Destination row count (`>= 12`, default `38`)
 *
 * Role:
 *   Probes the real TTY (`g_tty_out_fd`) via `TIOCGWINSZ` on startup and after `SIGWINCH`.
 *
 * Rationale:
 *   Queries `g_tty_out_fd` rather than `STDOUT_FILENO` because `STDOUT_FILENO` is redirected to an
 *   anonymous pipe while the TUI is active, where `TIOCGWINSZ` would otherwise fail with `ENOTTY`.
 */
void cs_tui_term_query_size(int *out_cols, int *out_rows)
{
    int            fd = (g_tty_out_fd >= 0) ? g_tty_out_fd : STDOUT_FILENO;
    struct winsize ws;
    if (ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40 && ws.ws_row >= 12)
    {
        *out_cols = (int) ws.ws_col;
        *out_rows = (int) ws.ws_row;
        return;
    }
    const char *ec = getenv("COLUMNS");
    const char *er = getenv("LINES");
    *out_cols      = (ec != NULL && atoi(ec) >= 40) ? atoi(ec) : 120;
    *out_rows      = (er != NULL && atoi(er) >= 12) ? atoi(er) : 38;
}

/**
 * cs_tui_term_enter() - Initialize raw `termios`, stdio capture pipe, signals, and DEC TUI modes
 * @out_cols: Output initial terminal width in columns
 * @out_rows: Output initial terminal height in rows
 *
 * Role:
 *   Transitions the process from line-buffered CLI mode into full-screen interactive TUI mode and
 *   returns the dedicated TTY output file descriptor used by `cs_scr_flush()`.
 *
 * Rationale:
 *   Disables `ICANON`, `ECHO`, `ISIG`, `IXON`, `ICRNL`, and `OPOST` (`VMIN=0, VTIME=0`) so Ctrl
 *   shortcuts (`Ctrl+S` save, `Ctrl+Z` undo, `Ctrl+Q`/`Ctrl+C`) and raw CSI escape bytes arrive
 *   untranslated, while `dup2()` onto a non-blocking pipe shields the TUI canvas from stray writes
 *   to `stdout` or `stderr`.
 *
 * Return: Dedicated TTY file descriptor (`g_tty_out_fd >= 0`).
 */
int cs_tui_term_enter(int *out_cols, int *out_rows)
{
    if (g_term_active)
    {
        cs_tui_term_query_size(out_cols, out_rows);
        return g_tty_out_fd;
    }

    g_sig_quit  = 0;
    g_sig_winch = 0;

    if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &g_saved_tio) == 0)
    {
        g_has_saved_tio    = 1;
        struct termios raw = g_saved_tio;
        /* Disable break/CR-to-NL/parity/strip/XON-XOFF flow control so Ctrl+S/Ctrl+Q reach TUI */
        raw.c_iflag &= ~(unsigned int) (BRKINT | ICRNL | INPCK | ISTRIP | IXON);
        /* Disable output post-processing; cursor positioning is managed explicitly via CSI */
        raw.c_oflag &= ~(unsigned int) (OPOST);
        raw.c_cflag |= (unsigned int) (CS8);
        /* Disable echo, canonical buffering, IEXTEN, and terminal Ctrl+C/Z signals */
        raw.c_lflag &= ~(unsigned int) (ECHO | ICANON | IEXTEN | ISIG);
        raw.c_cc[VMIN]  = 0;
        raw.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw);
    }

    g_tty_out_fd = dup(STDOUT_FILENO);
    if (g_tty_out_fd < 0)
    {
        g_tty_out_fd = STDOUT_FILENO;
    }

    /* Redirect stdout/stderr into non-blocking capture pipe so library prints never tear TUI */
    if (pipe(g_cap_pipe) == 0)
    {
        int fl0 = fcntl(g_cap_pipe[0], F_GETFL, 0);
        int fl1 = fcntl(g_cap_pipe[1], F_GETFL, 0);
        if (fl0 >= 0)
        {
            fcntl(g_cap_pipe[0], F_SETFL, fl0 | O_NONBLOCK);
        }
        if (fl1 >= 0)
        {
            fcntl(g_cap_pipe[1], F_SETFL, fl1 | O_NONBLOCK);
        }
        fflush(stdout);
        fflush(stderr);
        g_orig_stdout = dup(STDOUT_FILENO);
        g_orig_stderr = dup(STDERR_FILENO);
        dup2(g_cap_pipe[1], STDOUT_FILENO);
        dup2(g_cap_pipe[1], STDERR_FILENO);
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = tui_sig_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
    sigaction(SIGWINCH, &sa, NULL);

    cs_tui_write_all_fd(g_tty_out_fd, g_seq_enter, sizeof(g_seq_enter) - 1u);
    g_term_active = 1;
    cs_tui_term_query_size(out_cols, out_rows);
    return g_tty_out_fd;
}

/**
 * cs_tui_term_exit() - Leave raw alternate-screen mode and restore original stdio and `termios`
 *
 * Role:
 *   Cleanly tears down all DEC private terminal modes, restores `STDOUT_FILENO`/`STDERR_FILENO`
 *   and `STDIN_FILENO` `termios`, and closes internal pipe/TTY file descriptors.
 *
 * Rationale:
 *   Guarded by `g_term_active` so repeated calls (e.g., temporary suspend around `$EDITOR` launch
 *   followed by final shutdown) remain safe and leak-free.
 */
void cs_tui_term_exit(void)
{
    if (!g_term_active)
    {
        return;
    }
    int out_fd = (g_tty_out_fd >= 0) ? g_tty_out_fd : STDOUT_FILENO;
    cs_tui_write_all_fd(out_fd, g_seq_exit, sizeof(g_seq_exit) - 1u);

    if (g_orig_stdout >= 0)
    {
        dup2(g_orig_stdout, STDOUT_FILENO);
        close(g_orig_stdout);
        g_orig_stdout = -1;
    }
    if (g_orig_stderr >= 0)
    {
        dup2(g_orig_stderr, STDERR_FILENO);
        close(g_orig_stderr);
        g_orig_stderr = -1;
    }
    if (g_cap_pipe[0] >= 0)
    {
        close(g_cap_pipe[0]);
        g_cap_pipe[0] = -1;
    }
    if (g_cap_pipe[1] >= 0)
    {
        close(g_cap_pipe[1]);
        g_cap_pipe[1] = -1;
    }
    if (g_tty_out_fd >= 0 && g_tty_out_fd != STDOUT_FILENO)
    {
        close(g_tty_out_fd);
        g_tty_out_fd = -1;
    }
    if (g_has_saved_tio)
    {
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_saved_tio);
        g_has_saved_tio = 0;
    }
    g_term_active = 0;
}

/**
 * cs_tui_drain_captured_stdio() - Read pending bytes from the stdio capture pipe into `app->logs`
 * @app: Active TUI state to receive stripped log lines (may be NULL to discard output)
 *
 * Role:
 *   Drains buffered `stdout`/`stderr` text generated by `ImageStreamIO` or helper libraries during
 *   each main-loop iteration and routes non-blank lines into `cs_tui_log()`.
 *
 * Rationale:
 *   Keeps the `O_NONBLOCK` capture pipe empty while preserving valuable runtime warnings inside the
 *   `F5:STATUS` activity log instead of silently dropping `/dev/null` output.
 *
 * Return: 1 if data was read from the capture pipe, 0 otherwise.
 */
int cs_tui_drain_captured_stdio(cs_tui_app_t *app)
{
    if (g_cap_pipe[0] < 0)
    {
        return 0;
    }
    fflush(stdout);
    fflush(stderr);
    char    buf[512];
    ssize_t nr = read(g_cap_pipe[0], buf, sizeof(buf) - 1u);
    if (nr <= 0)
    {
        return 0;
    }
    buf[nr]   = '\0';
    char *cur = buf;
    while (*cur != '\0')
    {
        char *nl = strchr(cur, '\n');
        if (nl != NULL)
        {
            *nl = '\0';
        }
        size_t l = strlen(cur);
        while (l > 0u && (cur[l - 1u] == '\r' || cur[l - 1u] == ' '))
        {
            cur[--l] = '\0';
        }
        if (l > 0u && app != NULL)
        {
            cs_tui_log(app, 0, "%s", cur);
        }
        if (nl == NULL)
        {
            break;
        }
        cur = nl + 1;
    }
    return 1;
}

/* ── Non-Blocking Keyboard, SGR 1006 Mouse & Bracketed Paste Parser ───────── */

/** Lookahead byte accumulator for assembling multi-byte VT/CSI/SGR sequences across `read()`s. */
static unsigned char g_in_buf[512];
/** Number of unconsumed raw input bytes currently residing at the front of `g_in_buf`. */
static size_t        g_in_len = 0u;

/**
 * consume_in() - Discard @n decoded leading bytes from the `g_in_buf` lookahead queue
 * @n: Number of bytes to pop from the head of `g_in_buf`
 *
 * Role:
 *   Advances the input parser past a single decoded key, CSI escape sequence, mouse packet, or
 *   bracketed-paste block while preserving trailing coalesced events for the next call.
 *
 * Rationale:
 *   Rapid mouse drags or scroll-wheel bursts often deliver multiple `\033[<...M` packets in a
 *   single `read()` syscall; shifting remaining bytes in-place ensures zero dropped mouse ticks.
 */
static void consume_in(size_t n)
{
    if (n >= g_in_len)
    {
        g_in_len = 0u;
        return;
    }
    memmove(g_in_buf, g_in_buf + n, g_in_len - n);
    g_in_len -= n;
}

/**
 * fill_in_buf() - Wait up to @wait_ms for `STDIN_FILENO` readability and append to `g_in_buf`
 * @wait_ms: Maximum `poll()` timeout in milliseconds (`0` = non-blocking check)
 *
 * Role:
 *   Replenishes the raw input lookahead buffer without blocking indefinitely so live SHM telemetry
 *   refresh timers continue ticking when the user is idle.
 *
 * Rationale:
 *   Using `poll()` before `read()` provides millisecond-resolution timeouts both for main-loop
 *   frame pacing and for short (`10..16 ms`) escape-sequence completion windows over SSH links.
 */
static void fill_in_buf(int wait_ms)
{
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    int           rc  = poll(&pfd, 1, wait_ms);
    if (rc > 0 && (pfd.revents & POLLIN) && g_in_len < sizeof(g_in_buf))
    {
        ssize_t nr = read(STDIN_FILENO, g_in_buf + g_in_len, sizeof(g_in_buf) - g_in_len);
        if (nr > 0)
        {
            g_in_len += (size_t) nr;
        }
    }
}

/**
 * cs_tui_poll_input() - Poll and decode the next normalized keyboard, mouse, paste, or resize event
 * @ev:         Output event structure zeroed and filled on return (must not be NULL)
 * @timeout_ms: Maximum wait in milliseconds when `g_in_buf` is empty
 *
 * Role:
 *   Translates raw terminal byte streams and async signal flags (`g_sig_quit`, `g_sig_winch`) into
 *   structured `cs_input_ev_t` records consumed by the TUI controller.
 *
 * Rationale:
 *   Implementing a dedicated state-free lookahead parser avoids `ncurses` `ESCDELAY` 1-second
 *   stalls while supporting xterm SGR 1006 decimal mouse coordinates (`> 223` columns, explicit
 *   `'M'` press vs `'m'` release), `DECSET 2004` bracketed paste, SS3 (`\033O`), and modified CSI
 *   sequences (`\033[1;2A` Shift+Up).
 *
 * Return: 1 when an event has been written to @ev, 0 when @timeout_ms elapsed with no input.
 */
int cs_tui_poll_input(cs_input_ev_t *ev, int timeout_ms)
{
    memset(ev, 0, sizeof(*ev));
    if (g_sig_quit)
    {
        ev->key = 3; /* Synthesize Ctrl+C so main loop runs clean unsaved-check / teardown */
        return 1;
    }
    if (g_sig_winch)
    {
        g_sig_winch = 0;
        ev->key     = CS_KEY_RESIZE;
        return 1;
    }

    if (g_in_len == 0u)
    {
        fill_in_buf(timeout_ms);
    }
    if (g_sig_quit)
    {
        ev->key = 3;
        return 1;
    }
    if (g_sig_winch)
    {
        g_sig_winch = 0;
        ev->key     = CS_KEY_RESIZE;
        return 1;
    }
    if (g_in_len == 0u)
    {
        return 0;
    }

    /* Fast path for ordinary ASCII printable bytes and C0 control characters */
    unsigned char c0 = g_in_buf[0];
    if (c0 != 27u)
    {
        consume_in(1u);
        if (c0 == '\r' || c0 == '\n')
        {
            ev->key = CS_KEY_ENTER;
        }
        else if (c0 == 8u || c0 == 127u)
        {
            ev->key = CS_KEY_BACKSPACE;
        }
        else if (c0 == '\t')
        {
            ev->key = CS_KEY_TAB;
        }
        else
        {
            ev->key = (int) c0;
        }
        return 1;
    }

    /* ESC sequence: wait briefly if only '\033' arrived so split packets complete */
    if (g_in_len == 1u)
    {
        fill_in_buf(16);
        if (g_in_len == 1u)
        {
            consume_in(1u);
            ev->key = CS_KEY_ESC;
            return 1;
        }
    }

    /* VT100 / xterm SS3 application-keypad & F1..F4 sequences: \033O{P,Q,R,S,A,B,C,D,H,F} */
    if (g_in_buf[1] == 'O' && g_in_len >= 3u)
    {
        unsigned char f = g_in_buf[2];
        consume_in(3u);
        if (f == 'P')
        {
            ev->key = CS_KEY_F1;
        }
        else if (f == 'Q')
        {
            ev->key = CS_KEY_F2;
        }
        else if (f == 'R')
        {
            ev->key = CS_KEY_F3;
        }
        else if (f == 'S')
        {
            ev->key = CS_KEY_F4;
        }
        else if (f == 'A')
        {
            ev->key = CS_KEY_UP;
        }
        else if (f == 'B')
        {
            ev->key = CS_KEY_DOWN;
        }
        else if (f == 'C')
        {
            ev->key = CS_KEY_RIGHT;
        }
        else if (f == 'D')
        {
            ev->key = CS_KEY_LEFT;
        }
        else if (f == 'H')
        {
            ev->key = CS_KEY_HOME;
        }
        else if (f == 'F')
        {
            ev->key = CS_KEY_END;
        }
        return 1;
    }

    if (g_in_buf[1] == '[')
    {
        if (g_in_len < 3u)
        {
            fill_in_buf(12);
        }
        /*
         * SGR 1006 extended mouse report: \033[<btn;col;rowM (press/drag/wheel) or ...m (release).
         * Wire coordinates (col, row) are 1-based; convert to 0-based (mx, my). `btn` encodes:
         *   bits 0..1: 0=left, 1=middle, 2=right, 3=no-button hover
         *   bit 5 (+32): motion/drag event (e.g., 32=left-drag, 35=hover move)
         *   bit 6 (+64): scroll wheel (64=wheel up, 65=wheel down)
         */
        if (g_in_len >= 3u && g_in_buf[2] == '<')
        {
            size_t end = 3u;
            while (end < g_in_len && g_in_buf[end] != 'M' && g_in_buf[end] != 'm')
            {
                end++;
            }
            if (end >= g_in_len)
            {
                fill_in_buf(12);
                while (end < g_in_len && g_in_buf[end] != 'M' && g_in_buf[end] != 'm')
                {
                    end++;
                }
            }
            if (end < g_in_len)
            {
                char tmp[64];
                size_t slen = end - 3u;
                if (slen >= sizeof(tmp))
                {
                    slen = sizeof(tmp) - 1u;
                }
                memcpy(tmp, g_in_buf + 3u, slen);
                tmp[slen] = '\0';
                int btn = 0, mx = 1, my = 1;
                if (sscanf(tmp, "%d;%d;%d", &btn, &mx, &my) == 3)
                {
                    ev->key      = CS_KEY_MOUSE;
                    ev->mbtn     = btn;
                    ev->mx       = mx - 1;
                    ev->my       = my - 1;
                    ev->mrelease = (g_in_buf[end] == 'm') ? 1 : 0;
                }
                consume_in(end + 1u);
                return 1;
            }
        }

        /* Bracketed paste (\033[200~ ... \033[201~): collect printable ASCII into ev->paste */
        if (g_in_len >= 6u && memcmp(g_in_buf, "\033[200~", 6u) == 0)
        {
            consume_in(6u);
            size_t plen = 0u;
            for (int tries = 0; tries < 20; tries++)
            {
                for (size_t i = 0u; i < g_in_len; i++)
                {
                    if (i + 6u <= g_in_len && memcmp(g_in_buf + i, "\033[201~", 6u) == 0)
                    {
                        consume_in(i + 6u);
                        ev->paste[plen] = '\0';
                        ev->key         = CS_KEY_PASTE;
                        return 1;
                    }
                    if (plen + 1u < sizeof(ev->paste) && g_in_buf[i] >= 32u && g_in_buf[i] < 127u)
                    {
                        ev->paste[plen++] = (char) g_in_buf[i];
                    }
                }
                g_in_len = 0u;
                fill_in_buf(10);
                if (g_in_len == 0u)
                {
                    break;
                }
            }
            ev->paste[plen] = '\0';
            ev->key         = CS_KEY_PASTE;
            return 1;
        }

        /* Standard ECMA-48 CSI sequences: \033[ param_bytes final_byte [0x40..0x7E] */
        size_t end = 2u;
        while (end < g_in_len && (g_in_buf[end] < 0x40u || g_in_buf[end] > 0x7Eu))
        {
            end++;
        }
        if (end < g_in_len)
        {
            unsigned char fin = g_in_buf[end];
            char          mid[32];
            size_t        mlen = end - 2u;
            if (mlen >= sizeof(mid))
            {
                mlen = sizeof(mid) - 1u;
            }
            memcpy(mid, g_in_buf + 2u, mlen);
            mid[mlen] = '\0';
            consume_in(end + 1u);

            /* Modifier parameter p2 == 2 denotes Shift in xterm CSI 1;2A / 1;2B sequences */
            int p1 = 0, p2 = 0;
            int np = sscanf(mid, "%d;%d", &p1, &p2);
            if (fin == 'A')
            {
                ev->key = (np == 2 && p2 == 2) ? CS_KEY_SHIFT_UP : CS_KEY_UP;
            }
            else if (fin == 'B')
            {
                ev->key = (np == 2 && p2 == 2) ? CS_KEY_SHIFT_DOWN : CS_KEY_DOWN;
            }
            else if (fin == 'C')
            {
                ev->key = CS_KEY_RIGHT;
            }
            else if (fin == 'D')
            {
                ev->key = CS_KEY_LEFT;
            }
            else if (fin == 'H')
            {
                ev->key = CS_KEY_HOME;
            }
            else if (fin == 'F')
            {
                ev->key = CS_KEY_END;
            }
            else if (fin == 'Z')
            {
                ev->key = CS_KEY_BTAB;
            }
            else if (fin == '~')
            {
                /* VT220/xterm tilde keycodes (note historic gap at 16 between F5=15 and F6=17) */
                switch (p1)
                {
                case 1:
                case 7:
                    ev->key = CS_KEY_HOME;
                    break;
                case 3:
                    ev->key = CS_KEY_DEL;
                    break;
                case 4:
                case 8:
                    ev->key = CS_KEY_END;
                    break;
                case 5:
                    ev->key = CS_KEY_PGUP;
                    break;
                case 6:
                    ev->key = CS_KEY_PGDN;
                    break;
                case 11:
                    ev->key = CS_KEY_F1;
                    break;
                case 12:
                    ev->key = CS_KEY_F2;
                    break;
                case 13:
                    ev->key = CS_KEY_F3;
                    break;
                case 14:
                    ev->key = CS_KEY_F4;
                    break;
                case 15:
                    ev->key = CS_KEY_F5;
                    break;
                case 17:
                    ev->key = CS_KEY_F6;
                    break;
                case 18:
                    ev->key = CS_KEY_F7;
                    break;
                case 19:
                    ev->key = CS_KEY_F8;
                    break;
                case 20:
                    ev->key = CS_KEY_F9;
                    break;
                case 21:
                    ev->key = CS_KEY_F10;
                    break;
                default:
                    break;
                }
            }
            return 1;
        }
    }

    consume_in(1u);
    ev->key = CS_KEY_ESC;
    return 1;
}

