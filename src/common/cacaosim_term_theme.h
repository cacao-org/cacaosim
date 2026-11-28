// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_term_theme.h
 * @brief   Shared terminal theme palettes, color quantization, wavelength RGB, and UTF-8 helpers
 *
 * Single source of truth consumed by both `cacaosim-bench-view` (stream schematic renderer) and
 * `cacaosim-CTRL` (interactive TUI). Keeps RGB palettes, ANSI capability detection, 256/16-color
 * quantization, optical wavelength colors, and UTF-8 display-column measurement synchronized.
 */

#ifndef CACAOSIM_TERM_THEME_H
#define CACAOSIM_TERM_THEME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Canonical theme indices shared with `cacaosim_view_theme_t`. */
#define CS_TERM_THEME_DARK       0
#define CS_TERM_THEME_NIGHT      1
#define CS_TERM_THEME_ACCESSIBLE 2
#define CS_TERM_THEME_LIGHT      3
#define CS_TERM_THEME_NORDIC     4
#define CS_TERM_THEME_COUNT      5

/**
 * @brief 24-bit sRGB color triplet `[0..255]` per channel.
 */
typedef struct
{
    uint8_t r; /**< Red channel `[0..255]` */
    uint8_t g; /**< Green channel `[0..255]` */
    uint8_t b; /**< Blue channel `[0..255]` */
} cs_term_rgb_t;

/**
 * @brief Unified `milk-CTRL`-compatible semantic color palette.
 */
typedef struct
{
    const char   *name;            /**< Canonical lowercase CLI theme key ("dark", "night", ...) */
    const char   *label;           /**< Human-readable title shown in Theme Picker modal */
    cs_term_rgb_t bg_bar;          /**< Top tab bar and bottom status bar background */
    cs_term_rgb_t bg_header;       /**< Elevated banner/header background (stream schematic) */
    cs_term_rgb_t bg_panel;        /**< Primary panel interior background */
    cs_term_rgb_t bg_panel_alt;    /**< Alternating row / secondary card background */
    cs_term_rgb_t bg_selected;     /**< Active selection row background */
    cs_term_rgb_t bg_hover;        /**< Mouse-hover highlight background */
    cs_term_rgb_t bg_popup;        /**< Modal popup / tooltip background */
    cs_term_rgb_t bg_input;        /**< Inline text-edit input background */
    cs_term_rgb_t fg_border;       /**< Unfocused border and separator foreground */
    cs_term_rgb_t fg_border_focus; /**< Focused pane double-border highlight */
    cs_term_rgb_t fg_title;        /**< Panel title and header accent foreground */
    cs_term_rgb_t fg_text;         /**< Standard body text foreground */
    cs_term_rgb_t fg_bright;       /**< High-emphasis values and active tabs */
    cs_term_rgb_t fg_dim;          /**< De-emphasized hints and grid dots */
    cs_term_rgb_t fg_muted;        /**< Secondary metadata, units, and inactive tabs */
    cs_term_rgb_t fg_stream;       /**< ImageStreamIO stream names and active pupil glyphs */
    cs_term_rgb_t fg_fps;          /**< MILK FPS units and deformable mirror accents */
    cs_term_rgb_t fg_proc;         /**< Tip-tilt mirrors, coronagraphs, and ZWFS accents */
    cs_term_rgb_t fg_active;       /**< Healthy / live / shot-limited status accent */
    cs_term_rgb_t fg_warn;         /**< Advisory / dirty / beamsplitter / RON warning accent */
    cs_term_rgb_t fg_error;        /**< Invalid DAG / missing stream / error accent */
    cs_term_rgb_t fg_accent;       /**< Optical beams, hotkeys, and science camera accent */
    cs_term_rgb_t fg_conn;         /**< Optical routing wires and connector arrows */
} cs_term_palette_t;

/** Return immutable semantic palette for @theme (clamped to DARK if out-of-range). */
const cs_term_palette_t *cacaosim_term_palette(int theme);

/** Return canonical lowercase CLI name for @theme ("dark" if out-of-range). */
const char *cacaosim_term_theme_name(int theme);

/** Parse case-insensitive theme name or alias ("red", "nord"); returns index or -1. */
int cacaosim_term_theme_from_name(const char *name);

/** Detect effective ANSI SGR color tier [0..3] given @requested override (<0=auto) and @is_tty. */
int cacaosim_term_detect_color(int requested, int is_tty);

/** Detect whether pure 7-bit ASCII mode is required from @requested override and POSIX locale. */
int cacaosim_term_detect_ascii(int requested);

/** Quantize 24-bit RGB @c to nearest xterm 256-color index [16..255]. */
int cacaosim_term_rgb_to_256(cs_term_rgb_t c);

/** Quantize 24-bit RGB @c to nearest ANSI 16-color index [0..15]. */
int cacaosim_term_rgb_to_16(cs_term_rgb_t c);

/** Pick high-contrast dark or light ink foreground for solid badge background @bg. */
cs_term_rgb_t cacaosim_term_rgb_on(cs_term_rgb_t bg);

/** Linearly interpolate two 24-bit sRGB colors with @t clamped to [0..1]. */
cs_term_rgb_t cacaosim_term_rgb_lerp(cs_term_rgb_t a, cs_term_rgb_t b, float t);

/** Map optical wavelength @lam_um in [0.40..2.40] um to a display RGB color for @theme. */
cs_term_rgb_t cacaosim_term_lambda_rgb(float lam_um, int theme);

/** Count visible terminal columns in a UTF-8 string (skipping CSI escape sequences). */
int cacaosim_term_utf8_cols(const char *s);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_TERM_THEME_H */
