// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_ansi_internal.h
 * @brief   Internal cell buffer, input decoder, hit-test, and drawing API for `src/tui/`
 */

#ifndef CACAOSIM_TUI_ANSI_INTERNAL_H
#define CACAOSIM_TUI_ANSI_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "common/cacaosim_term_theme.h"
#include "tui/cacaosim_tui.h"

/* ── Cell Attributes & RGB Palettes ───────────────────────────────────────── */

/** @name Cell SGR Text Attribute Bitflags (`cs_cell_t.attrs`)
 *  Bitmask flags mapped to ECMA-48 Select Graphic Rendition codes (`1`, `2`, `4`, `7`).
 *  @{ */
#define CS_ATTR_BOLD      0x01u /**< Bold / increased intensity (`\033[1m`) */
#define CS_ATTR_DIM       0x02u /**< Faint / decreased intensity (`\033[2m`) */
#define CS_ATTR_UNDERLINE 0x04u /**< Single underline (`\033[4m`) */
#define CS_ATTR_REV       0x08u /**< Reverse video / swap fg & bg (`\033[7m`) */
/** @} */

/** 24-bit sRGB color triplet shared with `cacaosim_term_theme.h`. */
typedef cs_term_rgb_t cs_tui_rgb_t;

/** Semantic color palette shared with `cacaosim_term_theme.h`. */
typedef cs_term_palette_t cs_tui_pal_t;

/**
 * @brief Single character cell in the `cs_screen_t` front and back 2D grids.
 *
 * Holds one single-column ASCII character or single-width UTF-8 codepoint (up to 4 UTF-8 bytes
 * plus NUL terminator) together with 24-bit foreground/background colors and SGR attribute bits.
 */
typedef struct
{
    char         ch[5];  /**< Single ASCII byte or up-to-4-byte UTF-8 glyph + NUL terminator */
    cs_tui_rgb_t fg;     /**< Foreground glyph color (24-bit sRGB) */
    cs_tui_rgb_t bg;     /**< Background cell fill color (24-bit sRGB, active when `has_bg != 0`) */
    uint8_t      attrs;  /**< Bitwise OR of `CS_ATTR_*` SGR style flags */
    uint8_t      has_bg; /**< 1 to emit explicit background fill (`color_level >= 2`), 0 default */
} cs_cell_t;

/**
 * @brief Double-buffered 2D virtual terminal canvas and delta-flush presenter state.
 *
 * Rendering routines mutate only `back[]`. `cs_scr_flush()` diffs `back[]` against `front[]`,
 * serializes minimal cursor jumps + SGR transitions + UTF-8 bytes into `out_buf` inside a single
 * DECSET 2026 synchronized update packet, updates `front[]`, and tracks outbound bandwidth
 * (`tx_kbps`) for status-bar diagnostics.
 */
typedef struct
{
    int        cols;         /**< Canvas width in character columns (`>= 40`) */
    int        rows;         /**< Canvas height in character rows (`>= 12`) */
    int        color_level;  /**< Active SGR mode: 0=mono, 1=16c, 2=256c, 3=24-bit TrueColor */
    int        ascii_only;   /**< 1 for pure 7-bit ASCII borders/blocks, 0 for UTF-8 glyphs */
    int        force_full;   /**< 1 to bypass `front[]` diff and repaint every cell on next flush */
    cs_cell_t *back;         /**< Writable next-frame cell grid `[rows * cols]` */
    cs_cell_t *front;        /**< Last-flushed terminal cell grid `[rows * cols]` */
    char      *out_buf;      /**< Preallocated ANSI escape serialization buffer */
    size_t     out_cap;      /**< Capacity of `out_buf` in bytes */
    uint64_t   bytes_window; /**< Cumulative ANSI bytes written within current 1 s meter window */
    double     win_t0_sec;   /**< Monotonic start timestamp [s] of current bandwidth window */
    double     tx_kbps;      /**< Measured terminal output throughput [KiB/s] */
} cs_screen_t;

/* ── Keyboard & Mouse Input Codes ─────────────────────────────────────────── */

/**
 * @brief Normalized virtual key and terminal event codes stored in `cs_input_ev_t.key`.
 *
 * Printable ASCII characters (`32..126`) and Ctrl chords (`1..26`) pass through as their raw byte
 * values, while multi-byte CSI/SS3 escape sequences, mouse reports, bracketed pastes, and terminal
 * resizes map onto synthetic constants `>= 1000` so switch dispatch cannot collide with byte input.
 */
enum
{
    CS_KEY_NONE       = 0,    /**< No event available within poll timeout */
    CS_KEY_ESC        = 27,   /**< Standalone Escape key (`\033`) */
    CS_KEY_ENTER      = 13,   /**< Carriage return / Enter (`\r` or `\n`) */
    CS_KEY_TAB        = 9,    /**< Forward Tab (`\t`) */
    CS_KEY_BACKSPACE  = 127,  /**< Backspace (`0x7F` or `0x08`) */
    CS_KEY_UP         = 1000, /**< Up arrow (`CSI A` / `SS3 A`) */
    CS_KEY_DOWN       = 1001, /**< Down arrow (`CSI B` / `SS3 B`) */
    CS_KEY_LEFT       = 1002, /**< Left arrow (`CSI D` / `SS3 D`) */
    CS_KEY_RIGHT      = 1003, /**< Right arrow (`CSI C` / `SS3 C`) */
    CS_KEY_HOME       = 1004, /**< Home key (`CSI H` / `SS3 H` / `CSI 1~` / `CSI 7~`) */
    CS_KEY_END        = 1005, /**< End key (`CSI F` / `SS3 F` / `CSI 4~` / `CSI 8~`) */
    CS_KEY_PGUP       = 1006, /**< Page Up (`CSI 5~`) */
    CS_KEY_PGDN       = 1007, /**< Page Down (`CSI 6~`) */
    CS_KEY_DEL        = 1008, /**< Forward Delete (`CSI 3~`) */
    CS_KEY_BTAB       = 1009, /**< Shift+Tab / Back-Tab (`CSI Z`) */
    CS_KEY_SHIFT_UP   = 1010, /**< Shift+Up arrow (`CSI 1;2A`) for node reordering */
    CS_KEY_SHIFT_DOWN = 1011, /**< Shift+Down arrow (`CSI 1;2B`) for node reordering */
    CS_KEY_F1         = 1021, /**< F1 (`SS3 P` / `CSI 11~`): Help modal */
    CS_KEY_F2         = 1022, /**< F2 (`SS3 Q` / `CSI 12~`): Builder workspace */
    CS_KEY_F3         = 1023, /**< F3 (`SS3 R` / `CSI 13~`): Full Schematic workspace */
    CS_KEY_F4         = 1024, /**< F4 (`SS3 S` / `CSI 14~`): Hardware & Photometry Tables */
    CS_KEY_F5         = 1025, /**< F5 (`CSI 15~`): Live SHM & FPS Status workspace */
    CS_KEY_F6         = 1026, /**< F6 (`CSI 17~`): `.bench` Source preview workspace */
    CS_KEY_F7         = 1027, /**< F7 (`CSI 18~`) */
    CS_KEY_F8         = 1028, /**< F8 (`CSI 19~`) */
    CS_KEY_F9         = 1029, /**< F9 (`CSI 20~`) */
    CS_KEY_F10        = 1030, /**< F10 (`CSI 21~`): Quit shortcut */
    CS_KEY_MOUSE      = 1100, /**< SGR 1006 mouse press, release, motion, or wheel event */
    CS_KEY_PASTE      = 1101, /**< Bracketed paste payload (`\033[200~...\033[201~`) */
    CS_KEY_RESIZE     = 1102  /**< Asynchronous `SIGWINCH` terminal resize notification */
};

/**
 * @brief SGR 1006 mouse button, motion, and wheel codes stored in `cs_input_ev_t.mbtn`.
 *
 * Follows xterm SGR 1006 bit encoding (`\033[<btn;col;rowM/m`): low 2 bits encode button index
 * (`0`=left, `1`=middle, `2`=right, `3`=no-button/release), bit 5 (`+32`) flags pointer motion,
 * and bit 6 (`+64`) flags vertical scroll-wheel ticks.
 */
enum
{
    CS_MOUSE_LEFT        = 0,  /**< Left button press/release */
    CS_MOUSE_MIDDLE      = 1,  /**< Middle button press/release */
    CS_MOUSE_RIGHT       = 2,  /**< Right button press/release */
    CS_MOUSE_RELEASE     = 3,  /**< Legacy button-up code (SGR 1006 uses `mrelease == 1` instead) */
    CS_MOUSE_DRAG_LEFT   = 32, /**< Pointer motion while holding left button (`0 + 32`) */
    CS_MOUSE_MOVE        = 35, /**< Passive hover motion with no buttons pressed (`3 + 32`) */
    CS_MOUSE_WHEEL_UP    = 64, /**< Scroll wheel up tick (`0 + 64`) */
    CS_MOUSE_WHEEL_DOWN  = 65  /**< Scroll wheel down tick (`1 + 64`) */
};

/**
 * @brief Decoded terminal input event returned by `cs_tui_poll_input()`.
 */
typedef struct
{
    int  key;        /**< ASCII byte `[1..126]` or `CS_KEY_*` synthetic code */
    int  mx;         /**< 0-based terminal column of mouse event (`CS_KEY_MOUSE`) */
    int  my;         /**< 0-based terminal row of mouse event (`CS_KEY_MOUSE`) */
    int  mbtn;       /**< Raw SGR 1006 button/motion/wheel code (`CS_MOUSE_*` + modifier bits) */
    int  mrelease;   /**< 1 on SGR button release (`'m'` suffix), 0 on press/motion/wheel (`'M'`) */
    char paste[256]; /**< Sanitized printable text captured from bracketed paste (`CS_KEY_PASTE`) */
} cs_input_ev_t;

/* ── Hit-Testing & Interactive Regions ────────────────────────────────────── */

/** Maximum number of interactive mouse hit-test rectangles registered in a single frame. */
#define CS_MAX_HITS 256

/**
 * @brief Semantic target classification for immediate-mode mouse hit-testing (`cs_hit_t.kind`).
 *
 * During each `cs_tui_render_frame()`, widgets register their screen bounding boxes with one of
 * these tags plus an integer `arg` payload so mouse clicks, splitter drags, and hover tooltips map
 * directly back to domain actions without parallel widget trees.
 */
typedef enum
{
    CS_HIT_NONE         = 0,  /**< Empty / unused hit slot */
    CS_HIT_VIEW_TAB     = 1,  /**< Top workspace tab button; `arg` = view index `[0..4]` */
    CS_HIT_HELP_BTN     = 2,  /**< Top-bar `[F1:?]` help modal button */
    CS_HIT_ELEM_ROW     = 3,  /**< Left Elements list row; `arg` = `0` (`[bench]`) or `1..N` */
    CS_HIT_SCHEM_NODE   = 4,  /**< 2D Schematic node box; `arg` = `0` (`[bench]`) or `1..N` */
    CS_HIT_PARAM_ROW    = 5,  /**< Inspector parameter row; `arg` = row index in `app->params[]` */
    CS_HIT_SUBTAB       = 6,  /**< Inspector category subtab; `arg` = subtab index `[0..2]` */
    CS_HIT_ACT_ADD      = 7,  /**< Toolbar `[+Add]` optical element button */
    CS_HIT_ACT_CLONE    = 8,  /**< Toolbar `[Clone]` selected node button */
    CS_HIT_ACT_UP       = 9,  /**< Toolbar `[Up]` move node upstream button */
    CS_HIT_ACT_DOWN     = 10, /**< Toolbar `[Dn]` move node downstream button */
    CS_HIT_ACT_SWAP     = 11, /**< Toolbar `[Swap]` splitter/coro output branches button */
    CS_HIT_ACT_WIRE     = 12, /**< Toolbar `[Wire]` upstream input beam picker button */
    CS_HIT_ACT_DEL      = 13, /**< Toolbar `[Del]` remove node & bridge beam button */
    CS_HIT_ACT_UNDO     = 14, /**< Toolbar `[Undo]` configuration snapshot button */
    CS_HIT_ACT_PRESET   = 15, /**< Toolbar `[Preset]` hardware template loader button */
    CS_HIT_ACT_SAVE     = 16, /**< Toolbar `[Save]` write `.bench` file button */
    CS_HIT_ACT_EDITOR   = 17, /**< Launch external `$EDITOR` on `.bench` file button */
    CS_HIT_ACT_DEPLOY_F = 18, /**< Deploy bench in fused single-process `htsim` mode */
    CS_HIT_ACT_DEPLOY_M = 19, /**< Deploy bench as modular multi-process `milk` FPS units */
    CS_HIT_ACT_STOP     = 20, /**< Stop running `cacaosim` / `atmturb` FPS processes */
    CS_HIT_ACT_MKPUP    = 21, /**< Synthesize SHM pupil & static `[wfe]` maps (`mkpupil` + `wfe`) */
    CS_HIT_ACT_ATMTURB  = 22, /**< Toggle `with_atmturb` co-launch flag for deployment */
    CS_HIT_THEME_BTN    = 23, /**< Cycle or open color-palette theme selector */
    CS_HIT_TOOLTIP_BTN  = 24, /**< Toggle floating hover tooltips on/off */
    CS_HIT_EXIT_BTN     = 25, /**< Top/bottom bar `[F10:Quit]` exit button */
    CS_HIT_SPLIT_LEFT   = 26, /**< Vertical splitter bar dragging `left_w` Elements pane width */
    CS_HIT_SPLIT_SCHEM  = 27, /**< Horizontal splitter bar dragging `schem_h_pct` split ratio */
    CS_HIT_MODAL_ROW    = 28, /**< Selectable list item inside active modal; `arg` = row index */
    CS_HIT_MODAL_OK     = 29, /**< Modal primary confirm / `[OK]` button */
    CS_HIT_MODAL_CANCEL = 30, /**< Modal dismiss / `[Cancel]` button */
    CS_HIT_MODAL_EXTRA  = 31, /**< Modal auxiliary control (e.g., target-beam cycle in Add modal) */
    CS_HIT_ACT_ADVANCED = 32, /**< Inspector `[v:Adv]` toggle for advanced `.bench` options */
    CS_HIT_ACT_OPTREF   = 33  /**< Top/Inspector `[?:Opts]` searchable option reference button */
} cs_hit_kind_t;

/**
 * @brief Rectangular screen hit-box registered during frame rendering for mouse interaction.
 */
typedef struct
{
    cs_hit_kind_t kind;    /**< Semantic action/widget kind */
    int           arg;     /**< Kind-specific index payload (tab, node, parameter, or modal row) */
    int           x;       /**< Leftmost 0-based terminal column (inclusive) */
    int           y;       /**< Topmost 0-based terminal row (inclusive) */
    int           w;       /**< Width in character columns (`>= 1`) */
    int           h;       /**< Height in character rows (`>= 1`) */
    char          tip[96]; /**< Optional hover tooltip string displayed near cursor */
} cs_hit_t;


#endif /* CACAOSIM_TUI_ANSI_INTERNAL_H */
