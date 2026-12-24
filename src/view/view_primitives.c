// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_primitives.c
 * @brief   ANSI/UTF-8 formatting primitives, panels, badges, spectra, and pupil thumbnails
 */

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "common/cacaosim_mask.h"
#include "view/view_internal.h"

void cacaosim_view_opts_defaults(cacaosim_view_opts_t *opts)
{
    if (opts == NULL)
    {
        return;
    }
    opts->color_level = -1;
    opts->theme       = CACAOSIM_THEME_DARK;
    opts->ascii_only  = 0;
    opts->check_shm   = 1;
    opts->show_tables = 1;
    opts->show_footer = 1;
    opts->width       = 0;
}

const char *cacaosim_view_theme_name(int theme)
{
    return cacaosim_term_theme_name(theme);
}

int cacaosim_view_theme_from_name(const char *name)
{
    return cacaosim_term_theme_from_name(name);
}

int resolve_color_level(const cacaosim_view_opts_t *opts, FILE *fp)
{
    int req    = (opts != NULL) ? opts->color_level : -1;
    int fd     = (fp != NULL) ? fileno(fp) : -1;
    int is_tty = (fd >= 0 && isatty(fd)) ? 1 : 0;
    return cacaosim_term_detect_color(req, is_tty);
}

int resolve_ascii_mode(const cacaosim_view_opts_t *opts)
{
    return cacaosim_term_detect_ascii((opts != NULL) ? opts->ascii_only : 0);
}

/**
 * resolve_panel_width() - Compute bounded outer panel width in terminal columns
 * @opts: Caller rendering options (explicit opts->width >= 76 overrides auto-sizing)
 * @fp:   Destination FILE stream queried via TIOCGWINSZ when backed by a TTY
 *
 * Role: Determines the exact outer frame width (including left/right border glyphs) used by
 * panel_top(), panel_sep(), panel_bot(), and panel_row().
 *
 * Rationale: Unbounded wide terminals (e.g. 240+ col ultrawide monitors) stretch schematic tables
 * into hard-to-scan whitespace, while narrow windows (< 98 cols) clip sensor columns prematurely.
 * Auto-detection subtracts a 2-column right margin from TIOCGWINSZ and clamps within [98..114]
 * columns (defaulting to 104 columns on non-TTYs), while honoring explicit -W overrides in
 * [76..128] columns.
 *
 * Return: Target outer panel width in display columns.
 */
int resolve_panel_width(const cacaosim_view_opts_t *opts, FILE *fp)
{
    if (opts != NULL && opts->width >= 76)
    {
        return (opts->width > 128) ? 128 : opts->width;
    }
    int cols = 104;
    int fd   = (fp != NULL) ? fileno(fp) : -1;
    if (fd >= 0 && isatty(fd))
    {
        struct winsize ws;
        if (ioctl(fd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 80)
        {
            cols = (int) ws.ws_col - 2;
        }
    }
    if (cols < 98)
    {
        cols = 98;
    }
    if (cols > 114)
    {
        cols = 114;
    }
    return cols;
}

static int rgb_to_256(cs_rgb_t c)
{
    return cacaosim_term_rgb_to_256(c);
}

static int rgb_to_16(cs_rgb_t c)
{
    return cacaosim_term_rgb_to_16(c);
}

static cs_rgb_t rgb_on(cs_rgb_t bg)
{
    return cacaosim_term_rgb_on(bg);
}

static cs_rgb_t rgb_lerp(cs_rgb_t a, cs_rgb_t b, float t)
{
    return cacaosim_term_rgb_lerp(a, b, t);
}

/**
 * sb_init() - Reset an sbuf_t line accumulator to the empty NUL-terminated state
 * @sb: Target stack string buffer (non-NULL)
 *
 * Role: Prepares @sb at the start of composing each schematic or table row.
 *
 * Rationale: O(1) initialization writing only the leading NUL byte rather than zeroing all 4096
 * bytes on every row.
 */
void sb_init(sbuf_t *sb)
{
    sb->data[0] = '\0';
    sb->len     = 0;
}

/**
 * sb_puts() - Append a literal NUL-terminated string to @sb with bounds clamping
 * @sb: Target stack string buffer (non-NULL)
 * @s:  Source C string to append (safe no-op if NULL)
 *
 * Role: Fast literal string and UTF-8 glyph appender for sbuf_t.
 *
 * Rationale: Avoids printf format-string parsing overhead for fixed box-drawing glyphs, spaces,
 * and stream identifiers while strictly preserving NUL termination if capacity is reached.
 */
void sb_puts(sbuf_t *sb, const char *s)
{
    if (s == NULL)
    {
        return;
    }
    size_t n = strlen(s);
    if (sb->len + n >= sizeof(sb->data))
    {
        n = sizeof(sb->data) - 1 - sb->len;
    }
    if (n > 0)
    {
        memcpy(sb->data + sb->len, s, n);
        sb->len += n;
        sb->data[sb->len] = '\0';
    }
}

/**
 * sb_printf() - Append printf-formatted text to @sb with overflow clamping
 * @sb:  Target stack string buffer (non-NULL)
 * @fmt: Standard printf format string followed by variadic arguments
 *
 * Role: Appends formatted numbers, optical scales, and ANSI CSI sequences into @sb.
 *
 * Rationale: vsnprintf() returns the would-be length on truncation rather than the bytes written;
 * clamping @sb->len against remaining capacity prevents buffer over-advance on long rows.
 */
void sb_printf(sbuf_t *sb, const char *fmt, ...)
{
    if (sb->len + 1 >= sizeof(sb->data))
    {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(sb->data + sb->len, sizeof(sb->data) - sb->len, fmt, ap);
    va_end(ap);
    if (w > 0)
    {
        size_t rem = sizeof(sb->data) - 1 - sb->len;
        sb->len += ((size_t) w > rem) ? rem : (size_t) w;
    }
}

/**
 * sb_fg() - Append an SGR foreground color sequence to @sb matching terminal color tier @lvl
 * @sb:  Target stack string buffer (non-NULL)
 * @lvl: Effective color capability level (0=mono no-op, 1=16c, 2=256c, >=3=24-bit TrueColor)
 * @c:   Desired 24-bit sRGB foreground color
 *
 * Role: Emits the appropriate ANSI foreground escape sequence (or nothing in monochrome mode).
 *
 * Rationale: Funneling all foreground color changes through one tier-aware helper keeps high-level
 * schematic layout code completely agnostic to whether output targets TrueColor, xterm-256,
 * ANSI-16, or plain monochrome text.
 */
void sb_fg(sbuf_t *sb, int lvl, cs_rgb_t c)
{
    if (lvl <= 0)
    {
        return;
    }
    if (lvl >= 3)
    {
        sb_printf(sb, "\033[38;2;%u;%u;%um", c.r, c.g, c.b);
    }
    else if (lvl == 2)
    {
        sb_printf(sb, "\033[38;5;%dm", rgb_to_256(c));
    }
    else
    {
        int c16 = rgb_to_16(c);
        sb_printf(sb, "\033[%dm", (c16 < 8) ? (30 + c16) : (90 + c16 - 8));
    }
}

/**
 * sb_bg() - Append an SGR background color sequence to @sb matching terminal color tier @lvl
 * @sb:  Target stack string buffer (non-NULL)
 * @lvl: Effective color capability level (0=mono no-op, 1=16c, 2=256c, >=3=24-bit TrueColor)
 * @c:   Desired 24-bit sRGB background color
 *
 * Role: Emits background fill escapes for solid/soft pills and lower-half-pixel blending in the
 * 16x16 anti-aliased pupil thumbnail.
 *
 * Rationale: On 16-color terminals (lvl == 1), masks out the bright bit (& 7 -> SGR 40..47) to
 * avoid non-portable blink/bright-background SGR 100..107 behavior on older emulators.
 */
void sb_bg(sbuf_t *sb, int lvl, cs_rgb_t c)
{
    if (lvl <= 0)
    {
        return;
    }
    if (lvl >= 3)
    {
        sb_printf(sb, "\033[48;2;%u;%u;%um", c.r, c.g, c.b);
    }
    else if (lvl == 2)
    {
        sb_printf(sb, "\033[48;5;%dm", rgb_to_256(c));
    }
    else
    {
        int c16 = rgb_to_16(c) & 7;
        sb_printf(sb, "\033[%dm", 40 + c16);
    }
}

/**
 * sb_bold() - Append SGR bold attribute ("\033[1m") when ANSI styling is active
 * @sb:  Target stack string buffer (non-NULL)
 * @lvl: Effective color capability level (> 0 emits bold, <= 0 is a no-op)
 *
 * Role: Emphasizes node identifiers, SHM stream names, pills, and key optical plate scales.
 *
 * Rationale: Suppressing SGR bold when @lvl <= 0 ensures --text and NO_COLOR outputs remain
 * 100% free of any control characters.
 */
void sb_bold(sbuf_t *sb, int lvl)
{
    if (lvl > 0)
    {
        sb_puts(sb, "\033[1m");
    }
}

/**
 * sb_rst() - Append SGR full attribute reset ("\033[0m") when ANSI styling is active
 * @sb:  Target stack string buffer (non-NULL)
 * @lvl: Effective color capability level (> 0 emits reset, <= 0 is a no-op)
 *
 * Role: Terminates active foreground, background, and bold attributes in @sb.
 *
 * Rationale: Explicit per-token resets prevent background pill fills or pupil half-block colors
 * from bleeding into trailing row padding.
 */
void sb_rst(sbuf_t *sb, int lvl)
{
    if (lvl > 0)
    {
        sb_puts(sb, "\033[0m");
    }
}

/**
 * sb_pill() - Append a high-contrast solid-background badge (" LABEL " or "[LABEL]")
 * @sb:    Target stack string buffer (non-NULL)
 * @lvl:   Effective color capability level
 * @bg:    Solid pill fill color (foreground contrast ink is chosen automatically via rgb_on())
 * @label: Badge text (non-NULL)
 *
 * Role: Renders top-level panel title badges and primary status pills ("VALID DAG", "SHM LIVE",
 * "INVALID CONFIG").
 *
 * Rationale: In monochrome mode (@lvl <= 0), background color disappears; substituting bracket
 * delimiters "[LABEL]" preserves visual badge boundaries without relying on color.
 */
void sb_pill(sbuf_t *sb, int lvl, cs_rgb_t bg, const char *label)
{
    if (lvl <= 0)
    {
        sb_printf(sb, "[%s]", label);
        return;
    }
    sb_bold(sb, lvl);
    sb_bg(sb, lvl, bg);
    sb_fg(sb, lvl, rgb_on(bg));
    sb_printf(sb, " %s ", label);
    sb_rst(sb, lvl);
}

/**
 * sb_soft_pill() - Append a subtle tinted-background optical element badge
 * @sb:       Target stack string buffer (non-NULL)
 * @lvl:      Effective color capability level
 * @bg_panel: Theme panel background color blended at 76% weight
 * @fg:       Semantic element accent color used for text and 24% background tint
 * @label:    Element kind tag (e.g. "DM", "TTM", "SPLITTER", "CORO", "PYRWFS", "FPCAM")
 *
 * Role: Renders inline hardware node pills throughout the 2D optical path schematic without
 * overwhelming primary alert/status pills.
 *
 * Rationale: Solid inverted pills on every optical node create excessive visual glare in dense
 * multi-stage benches; tinting @bg_panel toward @fg by 24% produces a modern, milk-CTRL-aligned
 * translucent chip effect on TrueColor/256c terminals while falling back to "[LABEL]" in mono.
 */
void sb_soft_pill(sbuf_t *sb, int lvl, cs_rgb_t bg_panel, cs_rgb_t fg, const char *label)
{
    if (lvl <= 0)
    {
        sb_printf(sb, "[%s]", label);
        return;
    }
    cs_rgb_t tinted = rgb_lerp(bg_panel, fg, 0.24f);
    sb_bold(sb, lvl);
    sb_bg(sb, lvl, tinted);
    sb_fg(sb, lvl, fg);
    sb_printf(sb, " %s ", label);
    sb_rst(sb, lvl);
}

/**
 * vis_cols() - Count visible terminal columns in a mixed ANSI CSI + UTF-8 string
 * @s: NUL-terminated UTF-8 string potentially containing SGR escape sequences (non-NULL)
 *
 * Role: Computes the exact display-column width occupied on screen by @s so table columns and
 * right-hand panel borders align vertically regardless of embedded escape sequences or multi-byte
 * box-drawing glyphs.
 *
 * Rationale: strlen() overcounts both zero-width CSI sequences ("\033[...m") and 2/3-byte UTF-8
 * box/block/math glyphs (e.g. U+2502, U+2588, U+03BB). All non-ASCII glyphs emitted by this module
 * are narrow single-cell Unicode symbols (East Asian Width N/Na/A = 1 column), so skipping ECMA-48
 * CSI sequences (ESC '[' ... 0x40..0x7E) and counting UTF-8 codepoints yields exact column widths
 * without pulling in locale-dependent wcwidth().
 *
 * Return: Number of visible terminal columns >= 0.
 */
int vis_cols(const char *s)
{
    return cacaosim_term_utf8_cols(s);
}

/**
 * emit_fg_fp() - Write an SGR foreground color escape sequence directly to @fp
 * @fp:  Destination output stream (non-NULL)
 * @lvl: Effective color capability level [0..3]
 * @c:   Target 24-bit sRGB border or frame color
 *
 * Role: Stream-level wrapper around sb_fg() used when drawing outer panel borders in panel_top(),
 * panel_sep(), panel_bot(), and panel_row().
 *
 * Rationale: Reuses sb_fg()'s exact tier quantization logic via a tiny stack buffer rather than
 * duplicating TrueColor / 256c / 16c SGR formatting for direct FILE* writes.
 */
static void emit_fg_fp(FILE *fp, int lvl, cs_rgb_t c)
{
    sbuf_t tmp;
    sb_init(&tmp);
    sb_fg(&tmp, lvl, c);
    fputs(tmp.data, fp);
}

/**
 * emit_rst_fp() - Write an SGR attribute reset ("\033[0m") directly to @fp when color is active
 * @fp:  Destination output stream (non-NULL)
 * @lvl: Effective color capability level (> 0 emits reset, <= 0 is a no-op)
 *
 * Role: Resets terminal attributes around panel border glyphs and after truncated row bodies.
 *
 * Rationale: Prevents unclosed foreground/background SGR states inside a clipped row from
 * discoloring the right-hand vertical border or subsequent terminal prompt.
 */
static void emit_rst_fp(FILE *fp, int lvl)
{
    if (lvl > 0)
    {
        fputs("\033[0m", fp);
    }
}

/**
 * sb_pad_col() - Append string @s followed by trailing spaces to reach at least @col_w columns
 * @sb:    Target stack string buffer (non-NULL)
 * @s:     Cell text (may contain UTF-8 or CSI sequences; non-NULL)
 * @col_w: Target column stride including at least 1 trailing space separator
 *
 * Role: Left-aligns fixed-width columns inside Panel 3 hardware summary tables.
 *
 * Rationale: printf("%-Ns", s) pads by byte count rather than visible glyph count, misaligning
 * columns whenever @s contains multi-byte UTF-8 symbols or ANSI color codes. Measuring @s with
 * vis_cols() guarantees exact visual column alignment and always leaves >= 1 space between
 * adjacent columns even when an identifier overflows @col_w.
 */
void sb_pad_col(sbuf_t *sb, const char *s, int col_w)
{
    sb_puts(sb, s);
    int vc  = vis_cols(s);
    int pad = (col_w > vc) ? (col_w - vc) : 1;
    for (int i = 0; i < pad; i++)
    {
        sb_puts(sb, " ");
    }
}

/**
 * emit_truncated() - Write at most @max_cols visible columns of @s to @fp with ellipsis clipping
 * @fp:       Destination output stream (non-NULL)
 * @s:        Styled UTF-8 + ANSI CSI line body (non-NULL)
 * @max_cols: Maximum visible interior columns available inside the panel frame
 * @ascii:    1 to use "~" as the truncation marker, 0 to use UTF-8 horizontal ellipsis "…"
 *
 * Role: Safely clips overlong schematic rows (e.g. deeply nested splitter trees or long file
 * paths on narrow 76-col terminals) at clean UTF-8 codepoint boundaries while passing through
 * preceding CSI color escapes intact.
 *
 * Rationale: Byte-slicing a styled UTF-8 string can split a 3-byte UTF-8 character in half
 * (producing invalid UTF-8 replacement diamonds) or slice mid-CSI escape (printing raw ";255m"
 * fragments and breaking the right-hand border). Stepping codepoint-by-codepoint and reserving 1
 * column for "…"/"~" when total > max_cols guarantees intact escapes, valid UTF-8, and exact
 * column accounting.
 *
 * Return: Exact number of visible columns written to @fp (<= @max_cols).
 */
static int emit_truncated(FILE *fp, const char *s, int max_cols, int ascii)
{
    int                  total = vis_cols(s);
    int                  limit = (total > max_cols) ? (max_cols - 1) : max_cols;
    int                  shown = 0;
    const unsigned char *p     = (const unsigned char *) s;

    while (*p != '\0' && shown < limit)
    {
        /* Pass zero-width CSI color sequences straight through without incrementing @shown */
        if (*p == 0x1B && p[1] == '[')
        {
            const unsigned char *start = p;
            p += 2;
            while (*p != '\0' && (*p < 0x40 || *p > 0x7E))
            {
                p++;
            }
            if (*p != '\0')
            {
                p++;
            }
            fwrite(start, 1, (size_t) (p - start), fp);
            continue;
        }
        /* Emit one complete UTF-8 codepoint as a single visible column */
        size_t clen = 1;
        if ((*p & 0x80u) == 0)
        {
            clen = 1;
        }
        else if ((*p & 0xE0u) == 0xC0u && p[1] != '\0')
        {
            clen = 2;
        }
        else if ((*p & 0xF0u) == 0xE0u && p[1] != '\0' && p[2] != '\0')
        {
            clen = 3;
        }
        else if ((*p & 0xF8u) == 0xF0u && p[1] != '\0' && p[2] != '\0' && p[3] != '\0')
        {
            clen = 4;
        }
        fwrite(p, 1, clen, fp);
        p += clen;
        shown++;
    }
    if (total > max_cols && max_cols >= 1)
    {
        fputs(ascii ? "~" : "…", fp);
        shown++;
    }
    return shown;
}

/**
 * panel_top() - Emit the top rounded/ASCII border of a framed schematic panel with optional badge
 * @ev:       Active rendering environment (non-NULL)
 * @title:    Optional panel header title rendered inside an inverted pill (NULL or "" omits badge)
 * @border_c: RGB color for the horizontal rule and corner box-drawing glyphs
 * @badge_c:  Solid fill RGB color for the @title pill
 *
 * Role: Opens a visual section card (rounded UTF-8 corners or "+- [TITLE] ----+" in ASCII)
 * spanning exactly @ev->width display columns.
 *
 * Rationale: Measuring the formatted pill with vis_cols() ensures the trailing horizontal border
 * fills the exact remaining width in both colored (" TITLE ") and monochrome ("[TITLE]") modes.
 */
void panel_top(const view_env_t *ev, const char *title, cs_rgb_t border_c, cs_rgb_t badge_c)
{
    const char *tl = ev->ascii ? "+" : "╭";
    const char *tr = ev->ascii ? "+" : "╮";
    const char *hz = ev->ascii ? "-" : "─";

    emit_fg_fp(ev->fp, ev->lvl, border_c);
    fputs(tl, ev->fp);
    fputs(hz, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);

    int used = 2;
    if (title != NULL && title[0] != '\0')
    {
        sbuf_t tb;
        sb_init(&tb);
        sb_pill(&tb, ev->lvl, badge_c, title);
        int tcols = vis_cols(tb.data);
        fputs(tb.data, ev->fp);
        used += tcols;
    }

    emit_fg_fp(ev->fp, ev->lvl, border_c);
    int rem = ev->width - used - 1;
    for (int i = 0; i < rem; i++)
    {
        fputs(hz, ev->fp);
    }
    fputs(tr, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);
    fputc('\n', ev->fp);
}

/**
 * panel_sep() - Emit an interior horizontal divider rule spanning @ev->width columns
 * @ev:       Active rendering environment (non-NULL)
 * @border_c: RGB color for T-junctions ("├"/"┤" or "+") and horizontal rule
 *
 * Role: Separates column headers from data rows in Panel 3 hardware tables and divides summary
 * banners from diagnostic details in error panels.
 *
 * Rationale: Dedicated T-junction glyphs visually bind multi-column hardware tables into the outer
 * card frame without breaking vertical border continuity.
 */
void panel_sep(const view_env_t *ev, cs_rgb_t border_c)
{
    const char *lt = ev->ascii ? "+" : "├";
    const char *rt = ev->ascii ? "+" : "┤";
    const char *hz = ev->ascii ? "-" : "─";

    emit_fg_fp(ev->fp, ev->lvl, border_c);
    fputs(lt, ev->fp);
    for (int i = 0; i < ev->width - 2; i++)
    {
        fputs(hz, ev->fp);
    }
    fputs(rt, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);
    fputc('\n', ev->fp);
}

/**
 * panel_bot() - Emit the bottom rounded/ASCII border closing a framed schematic panel
 * @ev:       Active rendering environment (non-NULL)
 * @border_c: RGB color for bottom corners ("╰"/"╯" or "+") and horizontal rule
 *
 * Role: Closes a framed visual card spanning @ev->width columns.
 *
 * Rationale: Pairing rounded UTF-8 corners (U+256D..U+2570) with milk's slate palette matches
 * milk-CTRL card aesthetics while degrading cleanly to "+---+" in 7-bit ASCII mode.
 */
void panel_bot(const view_env_t *ev, cs_rgb_t border_c)
{
    const char *bl = ev->ascii ? "+" : "╰";
    const char *br = ev->ascii ? "+" : "╯";
    const char *hz = ev->ascii ? "-" : "─";

    emit_fg_fp(ev->fp, ev->lvl, border_c);
    fputs(bl, ev->fp);
    for (int i = 0; i < ev->width - 2; i++)
    {
        fputs(hz, ev->fp);
    }
    fputs(br, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);
    fputc('\n', ev->fp);
}

/**
 * panel_row() - Emit one left/right-bordered content row clipped and padded to @ev->width columns
 * @ev:       Active rendering environment (non-NULL)
 * @border_c: RGB color for the left and right vertical border glyphs ("│" or "|")
 * @line:     Styled row content string (NULL is treated as an empty row)
 *
 * Role: Wraps any composed sbuf_t line inside "| <inner_w cols> |", truncating with an ellipsis
 * if wider than (ev->width - 4) or right-padding with spaces so the right border always lands on
 * column ev->width.
 *
 * Rationale: Centralizing left/right framing, SGR state reset, UTF-8-safe clipping, and trailing
 * whitespace padding inside a single bottleneck makes vertical border misalignment impossible
 * regardless of what upstream node/table formatters place in @line.
 */
void panel_row(const view_env_t *ev, cs_rgb_t border_c, const char *line)
{
    const char *vt      = ev->ascii ? "|" : "│";
    int         inner_w = ev->width - 4;

    emit_fg_fp(ev->fp, ev->lvl, border_c);
    fputs(vt, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);
    fputc(' ', ev->fp);

    int shown = emit_truncated(ev->fp, (line != NULL) ? line : "", inner_w, ev->ascii);
    emit_rst_fp(ev->fp, ev->lvl);
    for (int i = shown; i < inner_w; i++)
    {
        fputc(' ', ev->fp);
    }

    fputc(' ', ev->fp);
    emit_fg_fp(ev->fp, ev->lvl, border_c);
    fputs(vt, ev->fp);
    emit_rst_fp(ev->fp, ev->lvl);
    fputc('\n', ev->fp);
}

/**
 * shm_stream_exists() - Non-intrusively probe whether an ImageStreamIO SHM file exists on disk
 * @ev:          Active rendering environment supplying @check_shm and @shm_dir (non-NULL)
 * @stream_name: Logical milk stream name without directory or ".im.shm" suffix (NULL-safe)
 *
 * Role: Checks whether "<ev->shm_dir>/<stream_name>.im.shm" is currently materialized in shared
 * memory so schematic nodes and tables can light up live deployment badges.
 *
 * Rationale: Calling ImageStreamIO_read_sharedmem_image_toIMAGE() during a passive CLI preview
 * would map POSIX SHM pages, allocate file descriptors, and risk permission failures on another
 * user's loop. A pure access(..., F_OK) metadata probe completes in microseconds with zero side
 * effects on running real-time CACAO processes.
 *
 * Return: 1 if @ev->check_shm is enabled and the .im.shm file exists, 0 otherwise.
 */
int shm_stream_exists(const view_env_t *ev, const char *stream_name)
{
    if (!ev->check_shm || stream_name == NULL || stream_name[0] == '\0')
    {
        return 0;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s.im.shm", ev->shm_dir, stream_name);
    return (access(path, F_OK) == 0) ? 1 : 0;
}

/**
 * sb_stream_tag() - Append a formatted SHM stream identifier with optional live/standby glyph
 * @sb:   Target stack string buffer (non-NULL)
 * @ev:   Active rendering environment (non-NULL)
 * @name: Stream name string (NULL or "" emits a dimmed "-" placeholder)
 *
 * Role: Renders every SHM endpoint (entrance wf/pup/ncpa, DM in_cmd, WFE map, coronagraph SHM
 * masks, and WFS/camera out_cam) consistently across Overview, Schematic, and Hardware Tables.
 *
 * Rationale: Pairing a green filled dot ("●" / "*") for active streams vs a dimmed hollow ring
 * ("○" / "o") for uncreated streams lets operators verify at a glance which hardware endpoints
 * are already live in MILK_SHM_DIR and which remain offline.
 */
void sb_stream_tag(sbuf_t *sb, const view_env_t *ev, const char *name)
{
    if (name == NULL || name[0] == '\0')
    {
        sb_fg(sb, ev->lvl, ev->pal->fg_dim);
        sb_puts(sb, "-");
        sb_rst(sb, ev->lvl);
        return;
    }
    int live = shm_stream_exists(ev, name);
    if (ev->check_shm)
    {
        sb_fg(sb, ev->lvl, live ? ev->pal->fg_active : ev->pal->fg_dim);
        sb_puts(sb, ev->ascii ? (live ? "*" : "o") : (live ? "●" : "○"));
        sb_puts(sb, " ");
    }
    sb_bold(sb, ev->lvl);
    sb_fg(sb, ev->lvl, ev->pal->fg_stream);
    sb_puts(sb, name);
    sb_rst(sb, ev->lvl);
}

/**
 * lambda_color() - Map an optical/NIR wavelength [0.40..2.40 um] to a theme-aware RGB color
 * @ev:     Active rendering environment (controls Night and Accessible overrides; non-NULL)
 * @lam_um: Wavelength in micrometers [um]
 *
 * Role: Assigns physically intuitive false-color hues to spectral sparkline bins, sensor central
 * wavelengths, and passband columns across the visible-to-K-band AO operating range.
 *
 * Rationale: Standard themes interpolate smoothly across 7 chromaticity knots spanning visible
 * blue/cyan/green/orange-red (0.40..0.70 um) into distinct far-red/rose/violet-magenta NIR bands
 * (Y, J/H, K up to 2.40 um) so dichroic splits are immediately legible. Under Night theme, blue
 * and green wavelengths are suppressed in favor of a bright-to-deep red ramp to protect dark
 * adaptation; under Accessible theme, 5 discrete Okabe-Ito bands guarantee colorblind separation.
 *
 * Return: Theme-appropriate 24-bit cs_rgb_t color for @lam_um.
 */
cs_rgb_t lambda_color(const view_env_t *ev, float lam_um)
{
    return cacaosim_term_lambda_rgb(lam_um, ev->theme_idx);
}

/**
 * sb_spectrum_bar() - Append a wavelength-colored spectral photon-rate sparkline across 0.40..2.40u
 * @sb:       Target stack string buffer (non-NULL)
 * @ev:       Active rendering environment (non-NULL)
 * @spec:     32-bin photon spectral density [ph/s/bin] for the optical beam (non-NULL)
 * @ref_peak: Reference peak bin flux [ph/s/bin] (typically entrance beams[0] peak) used for
 *            consistent vertical normalization across downstream split arms
 * @nbins:    Number of display columns to resample into (e.g. 32 in Overview, 24 on splitter arms)
 *
 * Role: Visualizes spectral energy distribution and dichroic cutoffs inline on every optical arm
 * using 8-step Unicode vertical blocks ("▁".."█") or 7-bit ASCII density chars ('.'..'@').
 *
 * Rationale: Normalizing every downstream arm against the entrance @ref_peak (rather than each
 * arm's local peak) makes gray attenuation, coronagraphic Lyot losses, and complementary LP/SP/BP
 * dichroic notches directly comparable down the entire DAG. Applying a square-root gamma curve
 * (g = sqrtf(rel)) compresses dynamic range so Rayleigh-Jeans K-band tails and ~5% out-of-band
 * dichroic leakage remain visible alongside peak stellar emission, while bins < 0.2% drop to a
 * baseline dot ("·" / ' ') to clearly show rejected stopbands.
 */
void sb_spectrum_bar(
    sbuf_t                *sb,
    const view_env_t      *ev,
    const cacaosim_spec_t *spec,
    float                  ref_peak,
    int                    nbins)
{
    static const char *const u8_bars[8] = { "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█" };
    static const char        as_bars[8] = { '.', '_', '-', '=', '+', '*', '#', '@' };

    if (ref_peak <= 0.0f)
    {
        ref_peak = 1.0f;
    }

    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_puts(sb, ev->ascii ? "[" : "▐");

    for (int i = 0; i < nbins; i++)
    {
        /* Box-average the underlying 32-bin spectrum onto @nbins display columns */
        int   b0  = (i * CACAOSIM_NSPEC) / nbins;
        int   b1  = ((i + 1) * CACAOSIM_NSPEC) / nbins;
        float acc = 0.0f;
        int   cnt = 0;
        for (int b = b0; b < b1; b++)
        {
            acc += spec->ph_s[b];
            cnt++;
        }
        float val = (cnt > 0) ? (acc / (float) cnt) : spec->ph_s[b0];
        float rel = val / ref_peak;
        float lam = CACAOSIM_SPEC_L0_UM + ((float) i + 0.5f) * (2.00f / (float) nbins);

        /* Render rejected dichroic stopbands (< 0.2% of entrance peak) as a dim baseline marker */
        if (rel < 0.002f)
        {
            sb_fg(sb, ev->lvl, ev->pal->fg_dim);
            sb_puts(sb, ev->ascii ? " " : "·");
        }
        else
        {
            /* Apply sqrt gamma compression to map [0.002..1.0] onto 8 vertical bar heights */
            float g   = sqrtf(rel > 1.0f ? 1.0f : rel);
            int   idx = (int) (g * 7.99f);
            if (idx < 0)
            {
                idx = 0;
            }
            if (idx > 7)
            {
                idx = 7;
            }
            sb_fg(sb, ev->lvl, lambda_color(ev, lam));
            if (ev->ascii)
            {
                char ch[2] = { as_bars[idx], '\0' };
                sb_puts(sb, ch);
            }
            else
            {
                sb_puts(sb, u8_bars[idx]);
            }
        }
    }

    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_puts(sb, ev->ascii ? "]" : "▌");
    sb_rst(sb, ev->lvl);
}

/**
 * sb_pupil_mini_row() - Render one terminal row of a 16x16 anti-aliased telescope pupil thumbnail
 * @sb:    Target stack string buffer receiving 16 display columns (non-NULL)
 * @ev:    Active rendering environment (non-NULL)
 * @pup16: Row-major 16x16 float pupil amplitude array in [0.0..1.0] from cacaosim_make_pupil()
 * @r:     Terminal row index in [0..7] (0 = top edge of pupil, 7 = bottom edge)
 *
 * Role: Packs two vertical rows of the 16x16 telescope pupil (outer diameter, central obscuration,
 * and secondary support spiders) into a single 16-column terminal row so the 8x16 thumbnail
 * displays with a ~1:1 circular aspect ratio on standard ~1:2 aspect terminal fonts.
 *
 * Rationale: Terminal character cells are roughly twice as tall as they are wide. By pairing
 * y_top = 15 - 2*r (foreground of Unicode upper-half block U+2580) with y_bot = 14 - 2*r
 * (background of U+2580) in +Y-up astronomical coordinates and blending both colors between
 * bg_panel and fg_stream on 256c/TrueColor terminals, central obstructions and angled spiders
 * appear crisp and anti-aliased. On 16c/mono/ASCII terminals, dual-threshold glyph quantization
 * preserves sub-row geometric fidelity without requiring RGB backgrounds.
 */
void sb_pupil_mini_row(
    sbuf_t           *sb,
    const view_env_t *ev,
    const float      *pup16,
    int               r)
{
    /* Map terminal row r [0..7] top-down onto +Y-up astronomical pupil rows [15..0] */
    int y_top = 15 - 2 * r;
    int y_bot = 14 - 2 * r;

    for (int x = 0; x < 16; x++)
    {
        float at = pup16[y_top * 16 + x];
        float ab = pup16[y_bot * 16 + x];

        if (ev->ascii)
        {
            /* 7-bit ASCII sub-row fallback distinguishing upper/lower/full/edge illumination */
            char ch = ' ';
            if (at >= 0.45f && ab >= 0.45f)
            {
                ch = '#';
            }
            else if (at >= 0.45f)
            {
                ch = '^';
            }
            else if (ab >= 0.45f)
            {
                ch = '_';
            }
            else if (at >= 0.12f || ab >= 0.12f)
            {
                ch = '.';
            }
            sb_fg(sb, ev->lvl, (ch == '#') ? ev->pal->fg_stream : ev->pal->fg_dim);
            char s[2] = { ch, '\0' };
            sb_puts(sb, s);
        }
        else if (ev->lvl >= 2)
        {
            /* TrueColor / 256c: continuous alpha blend on upper (FG) & lower (BG) half-pixels */
            cs_rgb_t ct = rgb_lerp(ev->pal->bg_panel, ev->pal->fg_stream, at);
            cs_rgb_t cb = rgb_lerp(ev->pal->bg_panel, ev->pal->fg_stream, ab);
            sb_fg(sb, ev->lvl, ct);
            sb_bg(sb, ev->lvl, cb);
            sb_puts(sb, "▀");
        }
        else
        {
            /* Monochrome / 16c UTF-8 fallback using thresholded block-element glyphs */
            const char *gl = " ";
            if (at >= 0.45f && ab >= 0.45f)
            {
                gl = "█";
            }
            else if (at >= 0.45f)
            {
                gl = "▀";
            }
            else if (ab >= 0.45f)
            {
                gl = "▄";
            }
            else if (at >= 0.12f || ab >= 0.12f)
            {
                gl = "·";
            }
            sb_fg(sb, ev->lvl, ev->pal->fg_stream);
            sb_puts(sb, gl);
        }
    }
    sb_rst(sb, ev->lvl);
}

/**
 * spectral_type_hint() - Return approximate Morgan-Keenan stellar spectral class for @teff_k
 * @teff_k: Stellar effective blackbody temperature in Kelvin [K]
 *
 * Role: Annotates the Panel 1 stellar parameter line (e.g. "Teff=5778 K (G-type)") so operators
 * immediately associate numeric blackbody temperature with familiar AO guide-star color classes.
 *
 * Rationale: Extreme-AO and multi-stage Visible/NIR WFS photon splits depend strongly on whether
 * the target is a red M-dwarf (< 3700 K, NIR-rich / Vis-starved) vs a solar G-star or hot A-star.
 *
 * Return: Static short spectral class string ("A/B", "F", "G", "K", or "M").
 */
const char *spectral_type_hint(float teff_k)
{
    if (teff_k >= 9500.0f)
    {
        return "A/B";
    }
    if (teff_k >= 6000.0f)
    {
        return "F";
    }
    if (teff_k >= 5200.0f)
    {
        return "G";
    }
    if (teff_k >= 3700.0f)
    {
        return "K";
    }
    return "M";
}

/**
 * sb_reg_badge() - Append a warning-colored 2D pupil misregistration badge when non-identity
 * @sb:  Target stack string buffer (non-NULL)
 * @ev:  Active rendering environment (non-NULL)
 * @reg: 2D affine pupil registration parameters (shift_x, shift_y [pix], rot_deg, scale)
 *
 * Role: Highlights intentional or calibrated DM, WFE, splitter-arm, and WFS pupil shifts,
 * rotations, and magnifications directly on the 2D schematic row.
 *
 * Rationale: Suppresses clutter when registration is exact identity (the common nominal case),
 * while surfacing non-zero shifts/rotations/magnifications in warning amber because uncalibrated
 * pupil misregistration is a primary driver of AO loop instability.
 */
void sb_reg_badge(sbuf_t *sb, const view_env_t *ev, const cacaosim_reg_t *reg)
{
    if (cacaosim_reg_is_identity(reg))
    {
        return;
    }
    sb_puts(sb, " ");
    sb_fg(sb, ev->lvl, ev->pal->fg_warn);
    float sc = (reg->scale > 0.0f) ? reg->scale : 1.0f;
    if (fabsf(sc - 1.0f) > 1e-4f)
    {
        sb_printf(sb, "[reg dx=%+.2f dy=%+.2f rot=%+.1f%s mag=%.3f]", reg->shift_x, reg->shift_y,
                  reg->rot_deg, ev->ascii ? "deg" : "°", sc);
    }
    else
    {
        sb_printf(sb, "[reg dx=%+.2f dy=%+.2f rot=%+.1f%s]", reg->shift_x, reg->shift_y,
                  reg->rot_deg, ev->ascii ? "deg" : "°");
    }
    sb_rst(sb, ev->lvl);
}

/**
 * format_splitter_desc() - Format a concise optical specification string for a beamsplitter node
 * @sp:    Beamsplitter configuration (gray, dichroic_lp, dichroic_sp, or dichroic_bp; non-NULL)
 * @ascii: 1 to emit "+/-" for bandpass tolerances, 0 to emit UTF-8 "±"
 * @out:   Destination character buffer (non-NULL)
 * @cap:   Capacity of @out in bytes
 *
 * Role: Summarizes reflectance/transmittance or cutoff wavelength semantics on SPLITTER headers
 * in Panel 2.
 *
 * Rationale: Explicitly spelling out which wavelengths reflect vs transmit (e.g. "refl < 1.00,
 * trans > 1.00" for a long-pass dichroic) prevents sign-convention confusion between long-pass,
 * short-pass, and notch band-reflect splitters.
 */
void format_splitter_desc(const cacaosim_split_cfg_t *sp, int ascii, char *out, size_t cap)
{
    const char *pm = ascii ? "+/-" : "±";
    if (sp->mode == CACAOSIM_SPLIT_GRAY)
    {
        snprintf(out, cap, "GRAY  R=%.0f%%  T=%.0f%%", 100.0f * sp->r_gray, 100.0f * sp->t_gray);
    }
    else if (sp->mode == CACAOSIM_SPLIT_DICHROIC_LP)
    {
        snprintf(out, cap, "LONG-PASS  cut=%.2f um  (refl < %.2f, trans > %.2f)", sp->lambda_cut,
                 sp->lambda_cut, sp->lambda_cut);
    }
    else if (sp->mode == CACAOSIM_SPLIT_DICHROIC_SP)
    {
        snprintf(out, cap, "SHORT-PASS  cut=%.2f um  (refl > %.2f, trans < %.2f)", sp->lambda_cut,
                 sp->lambda_cut, sp->lambda_cut);
    }
    else
    {
        snprintf(out, cap, "BAND-REFLECT  %.2f %s %.2f um  (R=%.0f%% T=%.0f%%)", sp->lambda_cut,
                 pm, 0.5f * sp->band_width, 100.0f * sp->eff_refl, 100.0f * sp->eff_trans);
    }
}

/**
 * sb_mask_spec_tag() - Append a coronagraph custom mask key=value tag for FITS or SHM specifiers
 * @sb:      Target stack string buffer (non-NULL)
 * @ev:      Active rendering environment (non-NULL)
 * @key:     Plane/component label (e.g. "pup_amp", "fpm_pha", "lyot_amp")
 * @spec:    Configured FITS path or SHM stream name (empty/NULL returns 0 without emitting text)
 * @need_sp: Non-zero to prepend a two-space separator when prior mask tags were already emitted
 *
 * Role: Renders custom coronagraphic pupil, focal-plane, and Lyot amplitude/phase mask bindings
 * beneath CORO headers in Panel 2.
 *
 * Rationale: Coronagraph masks in cacaosim can be either static disk FITS cubes (.fits / .fit /
 * path containing '/') or live ImageStreamIO SHM streams. Stripping directory prefixes on FITS
 * files keeps the schematic row compact, whereas delegating SHM specifiers to sb_stream_tag()
 * provides live MILK_SHM_DIR existence badges on dynamic masks.
 *
 * Return: 1 if @spec was non-empty and a tag was appended, 0 otherwise.
 */
int sb_mask_spec_tag(
    sbuf_t           *sb,
    const view_env_t *ev,
    const char       *key,
    const char       *spec,
    int               need_sp)
{
    if (spec == NULL || spec[0] == '\0')
    {
        return 0;
    }
    if (need_sp)
    {
        sb_puts(sb, "  ");
    }
    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_printf(sb, "%s=", key);
    if (cacaosim_mask_is_fits_path(spec))
    {
        const char *bn = strrchr(spec, '/');
        sb_bold(sb, ev->lvl);
        sb_fg(sb, ev->lvl, ev->pal->fg_bright);
        sb_puts(sb, (bn != NULL) ? (bn + 1) : spec);
        sb_rst(sb, ev->lvl);
    }
    else
    {
        sb_stream_tag(sb, ev, spec);
    }
    return 1;
}

/**
 * coro_mode_label() - Return uppercase display label for coronagraph optical architecture @mode
 * @mode: Coronagraph architecture enum value (cacaosim_coro_mode_t: 0..5)
 *
 * Role: Converts numeric coronagraph mode codes into concise schematic and table labels.
 *
 * Rationale: Distinguishes analytic focal masks (classical Lyot spot, phase dimple, optical
 * vortex, 4QPM) from user-supplied focal masks propagated via Matrix-DFT ("CUSTOM MFT") or padded
 * FFT ("CUSTOM FFT").
 *
 * Return: Static uppercase C string describing the coronagraph mode.
 */
const char *coro_mode_label(int mode)
{
    switch (mode)
    {
    case 0:
        return "LYOT SPOT";
    case 1:
        return "PHASE DIMPLE";
    case 2:
        return "VORTEX";
    case 3:
        return "4QPM";
    case 4:
        return "CUSTOM MFT";
    case 5:
        return "CUSTOM FFT";
    case 6:
        return "CONE PEDESTAL";
    default:
        return "CORO";
    }
}

