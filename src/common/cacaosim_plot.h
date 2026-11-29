// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_plot.h
 * @brief   Native C scientific 2D plotting library built on `cacaosim_raster.h`
 *
 * Architectural Role:
 *   Provides publication-quality linear/log10 2D axes, auto-nice ticks, multi-line titles,
 *   rotated Y-axis labels, line/scatter/band/bar plots, 2D image heatmaps with colorbars,
 *   legends, and monospace HUD badges for `cacaosim-telemetry-video` and `cacaosim-ao-report`.
 */

#ifndef CACAOSIM_PLOT_H
#define CACAOSIM_PLOT_H

#include "common/cacaosim_raster.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum custom ticks per axis. */
#define CS_AX_MAX_TICKS 16

/** Legend placement anchor inside axes box. */
typedef enum
{
    CS_LEG_UPPER_RIGHT = 0,
    CS_LEG_UPPER_LEFT  = 1,
    CS_LEG_LOWER_RIGHT = 2,
    CS_LEG_LOWER_LEFT  = 3
} cs_leg_loc_t;

/** Single legend entry descriptor. */
typedef struct
{
    const char *label;
    cs_rgba_t   color;
    int         dashed;
    int         marker; /**< 0 = line swatch, 1 = circle marker, 2 = filled box */
} cs_leg_item_t;

/** 2D Cartesian axes box and tick/scale configuration. */
typedef struct
{
    int       x;
    int       y;
    int       w;
    int       h;
    double    xmin;
    double    xmax;
    double    ymin;
    double    ymax;
    int       log_x;
    int       log_y;
    int       show_grid;
    int       show_xticks;
    int       show_yticks;
    int       max_xticks;
    int       max_yticks;
    int       tick_px;
    int       label_px;
    int       title_px;
    cs_rgba_t bg_col;
    cs_rgba_t grid_col;
    cs_rgba_t spine_col;
    cs_rgba_t text_col;
    /* Optional explicit tick overrides (`n_* > 0` disables auto ticks) */
    int       n_xticks;
    double    xticks[CS_AX_MAX_TICKS];
    int       n_yticks;
    double    yticks[CS_AX_MAX_TICKS];
} cs_axes_t;

void  cs_ax_init(
     cs_axes_t *ax,
     int        x,
     int        y,
     int        w,
     int        h,
     double     xmin,
     double     xmax,
     double     ymin,
     double     ymax);
float cs_ax_x2px(const cs_axes_t *ax, double x);
float cs_ax_y2px(const cs_axes_t *ax, double y);

/** Generate clean human-readable tick positions in `[vmin, vmax]`. */
int cs_ax_nice_ticks(double vmin, double vmax, int max_n, int is_log, double *out, int cap);

/** Draw background, gridlines, ticks, spines, multi-line title, and X/Y axis labels. */
void cs_ax_draw_frame(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const char      *title,
    const char      *xlabel,
    const char      *ylabel);

/** Draw only the 1 px outer axes border box (useful after dynamic image blit). */
void cs_ax_draw_spines(cs_raster_t *r, const cs_axes_t *ax);

/* ── Data Plotting Primitives (Clipped to Axes Box) ───────────────────────── */

void cs_ax_plot_line(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    float            lw,
    cs_rgba_t        col,
    int              dashed);

void cs_ax_plot_scatter(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    float            rad,
    cs_rgba_t        fill,
    cs_rgba_t        edge);

void cs_ax_plot_band(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *y_lo,
    const double    *y_hi,
    int              n,
    cs_rgba_t        fill);

void cs_ax_plot_bars(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    double           bar_w_data,
    cs_rgba_t        fill,
    cs_rgba_t        edge);

void cs_ax_hline(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           y,
    float            lw,
    cs_rgba_t        col,
    int              dashed);

void cs_ax_vline(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           x,
    float            lw,
    cs_rgba_t        col,
    int              dashed);

void cs_ax_circle_dashed(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           cx,
    double           cy,
    double           rad,
    float            lw,
    float            dash_px,
    cs_rgba_t        col);

void cs_ax_imshow(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const float     *img,
    int              iw,
    int              ih,
    float            vmin,
    float            vmax,
    cs_cmap_t        cmap,
    cs_scale_t       scale,
    int              flip_y,
    cs_rgba_t        bad_col);

/* ── Colorbars, Legends & Rounded HUD Badges ──────────────────────────────── */

void cs_ax_draw_colorbar(
    cs_raster_t       *r,
    const cs_axes_t   *ax,
    int                pad_px,
    int                bar_w,
    float              vmin,
    float              vmax,
    cs_cmap_t          cmap,
    const char        *label,
    const double      *ticks,
    const char *const *tick_lbls,
    int                n_ticks);

void cs_ax_draw_colorbar_h(
    cs_raster_t       *r,
    int                bx,
    int                by,
    int                bw,
    int                bh,
    float              vmin,
    float              vmax,
    cs_cmap_t          cmap,
    const char        *label,
    const double      *ticks,
    const char *const *tick_lbls,
    int                n_ticks);

void cs_ax_draw_legend(
    cs_raster_t         *r,
    const cs_axes_t     *ax,
    const cs_leg_item_t *items,
    int                  n_items,
    cs_leg_loc_t         loc,
    int                  ncol,
    int                  dark_bg);

void cs_ax_draw_badge(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    int              bottom_left,
    const char      *text,
    int              px,
    cs_rgba_t        fg,
    cs_rgba_t        bg);

/** Format a tick number cleanly (uses compact fixed or scientific notation). */
void cs_ax_fmt_tick(double v, int is_log, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_PLOT_H */
