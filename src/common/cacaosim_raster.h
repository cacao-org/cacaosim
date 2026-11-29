// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_raster.h
 * @brief   Fast native C 2D RGB24 rasterizer, colormaps, TrueType text, PNG, and MP4 streaming
 *
 * Architectural Role:
 *   Provides a lightweight, zero-Python graphics substrate embedded in `libmilkcacaosim.so` for
 *   publication-quality terminal screenshots (`cacaosim-gui-screenshot`), 20 kHz DM ripple
 *   contact sheets & videos (`cacaosim-dm-ripple-video`), multi-panel AO telemetry videos
 *   (`cacaosim-telemetry-video`), and AO report scientific plots (`cacaosim-ao-report`).
 *
 * Design Rationale:
 *   - Operates on packed RGB24 pixel buffers (`cs_raster_t`) so PNG encoding (`zlib`) and
 *     planar `yuv420p` video streaming (`ffmpeg` pipe) run at memory-bandwidth speeds with zero
 *     intermediate image files on disk.
 *   - Uses FreeType (`HAVE_FREETYPE`) with a thread-safe `rwlock` glyph cache for crisp
 *     DejaVu Sans / Mono rendering, with an embedded 8x16 bitmap fallback when FreeType or
 *     system TTF files are absent.
 */

#ifndef CACAOSIM_RASTER_H
#define CACAOSIM_RASTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** 32-bit RGBA color tuple (alpha 255 = opaque, 0 = fully transparent). */
typedef struct
{
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
} cs_rgba_t;

static inline cs_rgba_t cs_rgb(uint8_t r, uint8_t g, uint8_t b)
{
    cs_rgba_t c = { r, g, b, 255u };
    return c;
}

static inline cs_rgba_t cs_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    cs_rgba_t c = { r, g, b, a };
    return c;
}

/** Packed row-major RGB24 pixel buffer (`3 * w * h` bytes). */
typedef struct
{
    int      w;
    int      h;
    uint8_t *rgb;
} cs_raster_t;

/** Perceptually uniform and diverging scientific colormaps matching matplotlib defaults. */
typedef enum
{
    CS_CMAP_GRAY    = 0,
    CS_CMAP_INFERNO = 1,
    CS_CMAP_VIRIDIS = 2,
    CS_CMAP_MAGMA   = 3,
    CS_CMAP_RDBU_R  = 4,
    CS_CMAP_TURBO   = 5,
    CS_CMAP_PLASMA  = 6,
    CS_CMAP_COUNT   = 7
} cs_cmap_t;

/** Intensity transfer function for `cs_ras_blit_f32()`. */
typedef enum
{
    CS_SCALE_LINEAR = 0,
    CS_SCALE_LOG10  = 1,
    CS_SCALE_SYMLOG = 2
} cs_scale_t;

/** Logical font families resolved to DejaVu Sans/Mono TTF or built-in bitmap fallback. */
typedef enum
{
    CS_FONT_SANS      = 0,
    CS_FONT_SANS_BOLD = 1,
    CS_FONT_MONO      = 2,
    CS_FONT_MONO_BOLD = 3
} cs_font_style_t;

/** Horizontal text anchor alignment for `cs_ras_draw_text()`. */
typedef enum
{
    CS_ALIGN_LEFT   = 0,
    CS_ALIGN_CENTER = 1,
    CS_ALIGN_RIGHT  = 2
} cs_align_t;

/** Opaque streaming H.264/MP4 encoder handle piping planar `yuv420p` into `ffmpeg`. */
typedef struct cs_video_writer cs_video_writer_t;

/* ── Canvas Lifecycle & Compositing ───────────────────────────────────────── */

int  cs_ras_init(cs_raster_t *r, int w, int h, cs_rgba_t bg);
void cs_ras_free(cs_raster_t *r);
void cs_ras_clear(cs_raster_t *r, cs_rgba_t bg);
int  cs_ras_copy(cs_raster_t *dst, const cs_raster_t *src);
void cs_ras_blit_rgb(cs_raster_t *dst, int dx, int dy, const cs_raster_t *src);

/* ── 2D Anti-Aliased Geometry Primitives ──────────────────────────────────── */

void cs_ras_blend_px(cs_raster_t *r, int x, int y, cs_rgba_t c, uint8_t cov);
void cs_ras_fill_rect(cs_raster_t *r, int x, int y, int w, int h, cs_rgba_t c);
void cs_ras_stroke_rect(cs_raster_t *r, int x, int y, int w, int h, int lw, cs_rgba_t c);
void cs_ras_fill_round_rect(
    cs_raster_t *r,
    int          x,
    int          y,
    int          w,
    int          h,
    int          rad,
    cs_rgba_t    fill,
    cs_rgba_t    border,
    int          border_w);
void cs_ras_line_aa(
    cs_raster_t *r,
    float        x0,
    float        y0,
    float        x1,
    float        y1,
    float        width,
    cs_rgba_t    c);
void cs_ras_line_dashed(
    cs_raster_t *r,
    float        x0,
    float        y0,
    float        x1,
    float        y1,
    float        width,
    float        dash_px,
    float        gap_px,
    cs_rgba_t    c);
void cs_ras_circle_aa(
    cs_raster_t *r,
    float        cx,
    float        cy,
    float        rad,
    float        width,
    cs_rgba_t    c);
void cs_ras_circle_dashed(
    cs_raster_t *r,
    float        cx,
    float        cy,
    float        rad,
    float        width,
    float        dash_px,
    cs_rgba_t    c);
void cs_ras_fill_circle(cs_raster_t *r, float cx, float cy, float rad, cs_rgba_t c);
void cs_ras_fill_poly(
    cs_raster_t *r,
    const float *xs,
    const float *ys,
    int          n,
    cs_rgba_t    c);

/* ── Scientific Colormaps & Float32 Image Blitting ────────────────────────── */

cs_rgba_t cs_cmap_sample(cs_cmap_t cmap, float t);
void      cs_ras_blit_f32(
         cs_raster_t *r,
         int          dx,
         int          dy,
         int          dw,
         int          dh,
         const float *img,
         int          iw,
         int          ih,
         float        vmin,
         float        vmax,
         cs_cmap_t    cmap,
         cs_scale_t   scale,
         int          flip_y,
         cs_rgba_t    bad_col);

/* ── UTF-8 & Thread-Safe Text Rasterization ───────────────────────────────── */

uint32_t cs_utf8_decode(const char **p);
int      cs_font_measure_text(
         cs_font_style_t style,
         int             px,
         const char     *utf8,
         int            *out_w,
         int            *out_ascent,
         int            *out_descent);
void cs_ras_draw_text(
    cs_raster_t    *r,
    int             x,
    int             y_top,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    cs_align_t      align,
    const char     *utf8);
void cs_ras_draw_text_rot90(
    cs_raster_t    *r,
    int             cx,
    int             cy,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    const char     *utf8);
void cs_ras_draw_glyph_cell(
    cs_raster_t    *r,
    int             cell_x,
    int             cell_y,
    int             cell_w,
    int             cell_h,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    uint32_t        cp);

/* ── Fast PNG Encoding & Filesystem Helpers ───────────────────────────────── */

int cs_mkdir_p(const char *dir_path);
int cs_ras_write_png(const cs_raster_t *r, const char *path);

/* ── Streaming H.264 / MP4 Video Writer (yuv420p -> ffmpeg) ───────────────── */

int                cs_video_find_ffmpeg(char *out_path, size_t cap);
void               cs_ras_to_yuv420p(const cs_raster_t *r, uint8_t *yuv_out);
cs_video_writer_t *cs_video_open(
    const char *out_mp4,
    int         w,
    int         h,
    double      fps,
    int         crf,
    const char *preset,
    int         threads);
int cs_video_write_frame(cs_video_writer_t *vw, const cs_raster_t *frame);
int cs_video_write_yuv420p(cs_video_writer_t *vw, const uint8_t *yuv, size_t nbytes);
int cs_video_close(cs_video_writer_t *vw);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_RASTER_H */
