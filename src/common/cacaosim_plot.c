// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_plot.c
 * @brief   Scientific 2D plotting primitives, auto-ticks, colorbars, legends, and badges
 */

#include "common/cacaosim_plot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void cs_ax_init(
    cs_axes_t *ax,
    int        x,
    int        y,
    int        w,
    int        h,
    double     xmin,
    double     xmax,
    double     ymin,
    double     ymax)
{
    if (ax == NULL)
    {
        return;
    }
    memset(ax, 0, sizeof(*ax));
    ax->x           = x;
    ax->y           = y;
    ax->w           = (w > 4) ? w : 4;
    ax->h           = (h > 4) ? h : 4;
    ax->xmin        = xmin;
    ax->xmax        = (fabs(xmax - xmin) > 1e-15) ? xmax : (xmin + 1.0);
    ax->ymin        = ymin;
    ax->ymax        = (fabs(ymax - ymin) > 1e-15) ? ymax : (ymin + 1.0);
    ax->show_grid   = 1;
    ax->show_xticks = 1;
    ax->show_yticks = 1;
    ax->max_xticks  = 5;
    ax->max_yticks  = 5;
    ax->tick_px     = 11;
    ax->label_px    = 12;
    ax->title_px    = 13;
    ax->bg_col      = cs_rgb(255u, 255u, 255u);
    ax->grid_col    = cs_rgba(148u, 163u, 184u, 90u);
    ax->spine_col   = cs_rgb(51u, 65u, 85u);
    ax->text_col    = cs_rgb(15u, 23u, 42u);
}

float cs_ax_x2px(const cs_axes_t *ax, double x)
{
    if (ax->log_x)
    {
        double lx  = log10(x > 1e-30 ? x : 1e-30);
        double l0  = log10(ax->xmin > 1e-30 ? ax->xmin : 1e-30);
        double l1  = log10(ax->xmax > 1e-30 ? ax->xmax : 1e-30);
        double den = (fabs(l1 - l0) > 1e-12) ? (l1 - l0) : 1.0;
        return (float) ax->x + (float) (((lx - l0) / den) * (double) ax->w);
    }
    double den = (fabs(ax->xmax - ax->xmin) > 1e-15) ? (ax->xmax - ax->xmin) : 1.0;
    return (float) ax->x + (float) (((x - ax->xmin) / den) * (double) ax->w);
}

float cs_ax_y2px(const cs_axes_t *ax, double y)
{
    if (ax->log_y)
    {
        double ly  = log10(y > 1e-30 ? y : 1e-30);
        double l0  = log10(ax->ymin > 1e-30 ? ax->ymin : 1e-30);
        double l1  = log10(ax->ymax > 1e-30 ? ax->ymax : 1e-30);
        double den = (fabs(l1 - l0) > 1e-12) ? (l1 - l0) : 1.0;
        return (float) (ax->y + ax->h) - (float) (((ly - l0) / den) * (double) ax->h);
    }
    double den = (fabs(ax->ymax - ax->ymin) > 1e-15) ? (ax->ymax - ax->ymin) : 1.0;
    return (float) (ax->y + ax->h) - (float) (((y - ax->ymin) / den) * (double) ax->h);
}

int cs_ax_nice_ticks(double vmin, double vmax, int max_n, int is_log, double *out, int cap)
{
    if (out == NULL || cap <= 0 || max_n <= 0)
    {
        return 0;
    }
    if (vmax < vmin)
    {
        double tmp = vmin;
        vmin       = vmax;
        vmax       = tmp;
    }
    if (is_log)
    {
        int e0   = (int) ceil(log10(vmin > 1e-30 ? vmin : 1e-30) - 1e-9);
        int e1   = (int) floor(log10(vmax > 1e-30 ? vmax : 1e-30) + 1e-9);
        int span = e1 - e0;
        int step = 1;
        while (span / step + 1 > max_n)
        {
            step++;
        }
        int n = 0;
        for (int e = e0; e <= e1 && n < cap; e += step)
        {
            out[n++] = pow(10.0, (double) e);
        }
        return n;
    }

    double range = vmax - vmin;
    if (range <= 1e-15)
    {
        out[0] = vmin;
        return 1;
    }
    double raw_step = range / (double) (max_n > 1 ? max_n : 2);
    double mag      = pow(10.0, floor(log10(raw_step)));
    double norm     = raw_step / mag;
    double step     = mag;
    if (norm <= 1.2)
    {
        step = 1.0 * mag;
    }
    else if (norm <= 2.2)
    {
        step = 2.0 * mag;
    }
    else if (norm <= 3.0)
    {
        step = 2.5 * mag;
    }
    else if (norm <= 6.0)
    {
        step = 5.0 * mag;
    }
    else
    {
        step = 10.0 * mag;
    }

    double first = ceil((vmin - 1e-9 * step) / step) * step;
    int    n     = 0;
    for (double v = first; v <= vmax + 1e-9 * step && n < cap; v += step)
    {
        if (fabs(v) < 1e-12 * step)
        {
            v = 0.0;
        }
        out[n++] = v;
    }
    return n;
}

void cs_ax_fmt_tick(double v, int is_log, char *out, size_t cap)
{
    if (is_log && v > 0.0)
    {
        double lg = log10(v);
        int    e  = (int) llround(lg);
        if (fabs(lg - (double) e) < 1e-3)
        {
            if (e == 0)
            {
                snprintf(out, cap, "1");
            }
            else if (e == 1)
            {
                snprintf(out, cap, "10");
            }
            else if (e == 2)
            {
                snprintf(out, cap, "100");
            }
            else if (e == 3)
            {
                snprintf(out, cap, "1000");
            }
            else
            {
                snprintf(out, cap, "1e%d", e);
            }
            return;
        }
    }
    double av = fabs(v);
    if (av == 0.0)
    {
        snprintf(out, cap, "0");
    }
    else if (av >= 1e5 || av < 1e-3)
    {
        snprintf(out, cap, "%.1e", v);
    }
    else if (fabs(v - round(v)) < 1e-6)
    {
        snprintf(out, cap, "%.0f", v);
    }
    else if (fabs(v * 10.0 - round(v * 10.0)) < 1e-5)
    {
        snprintf(out, cap, "%.1f", v);
    }
    else
    {
        snprintf(out, cap, "%.2f", v);
    }
}

static void cs_draw_multiline_centered(
    cs_raster_t    *r,
    int             cx,
    int             y_bottom,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    const char     *text)
{
    if (text == NULL || text[0] == '\0')
    {
        return;
    }
    const char *lines[4];
    int         lens[4];
    int         n_lines = 0;
    const char *p       = text;
    while (*p != '\0' && n_lines < 4)
    {
        const char *nl = strchr(p, '\n');
        lines[n_lines] = p;
        lens[n_lines]  = (nl != NULL) ? (int) (nl - p) : (int) strlen(p);
        n_lines++;
        if (nl == NULL)
        {
            break;
        }
        p = nl + 1;
    }
    int lh = px + 4;
    int y0 = y_bottom - n_lines * lh;
    for (int i = 0; i < n_lines; i++)
    {
        char buf[256];
        int  clen = (lens[i] < 255) ? lens[i] : 255;
        memcpy(buf, lines[i], (size_t) clen);
        buf[clen] = '\0';
        cs_ras_draw_text(r, cx, y0 + i * lh, style, px, col, CS_ALIGN_CENTER, buf);
    }
}

void cs_ax_draw_spines(cs_raster_t *r, const cs_axes_t *ax)
{
    if (r == NULL || ax == NULL)
    {
        return;
    }
    cs_ras_stroke_rect(r, ax->x, ax->y, ax->w, ax->h, 1, ax->spine_col);
}

void cs_ax_draw_frame(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const char      *title,
    const char      *xlabel,
    const char      *ylabel)
{
    if (r == NULL || ax == NULL)
    {
        return;
    }
    cs_ras_fill_rect(r, ax->x, ax->y, ax->w, ax->h, ax->bg_col);

    double xticks[CS_AX_MAX_TICKS];
    double yticks[CS_AX_MAX_TICKS];
    int    nx = 0, ny = 0;
    if (ax->n_xticks > 0)
    {
        nx = (ax->n_xticks < CS_AX_MAX_TICKS) ? ax->n_xticks : CS_AX_MAX_TICKS;
        memcpy(xticks, ax->xticks, (size_t) nx * sizeof(double));
    }
    else
    {
        nx = cs_ax_nice_ticks(ax->xmin, ax->xmax, ax->max_xticks, ax->log_x, xticks,
                              CS_AX_MAX_TICKS);
    }
    if (ax->n_yticks > 0)
    {
        ny = (ax->n_yticks < CS_AX_MAX_TICKS) ? ax->n_yticks : CS_AX_MAX_TICKS;
        memcpy(yticks, ax->yticks, (size_t) ny * sizeof(double));
    }
    else
    {
        ny = cs_ax_nice_ticks(ax->ymin, ax->ymax, ax->max_yticks, ax->log_y, yticks,
                              CS_AX_MAX_TICKS);
    }

    /* Gridlines + ticks */
    for (int i = 0; i < nx; i++)
    {
        int px = (int) lroundf(cs_ax_x2px(ax, xticks[i]));
        if (px < ax->x - 1 || px > ax->x + ax->w + 1)
        {
            continue;
        }
        if (ax->show_grid && px > ax->x && px < ax->x + ax->w - 1)
        {
            cs_ras_fill_rect(r, px, ax->y + 1, 1, ax->h - 2, ax->grid_col);
        }
        if (ax->show_xticks)
        {
            cs_ras_fill_rect(r, px, ax->y + ax->h, 1, 4, ax->spine_col);
            char lbl[32];
            cs_ax_fmt_tick(xticks[i], ax->log_x, lbl, sizeof(lbl));
            cs_ras_draw_text(r, px, ax->y + ax->h + 6, CS_FONT_SANS, ax->tick_px, ax->text_col,
                             CS_ALIGN_CENTER, lbl);
        }
    }

    int max_ytw = 0;
    for (int i = 0; i < ny; i++)
    {
        int py = (int) lroundf(cs_ax_y2px(ax, yticks[i]));
        if (py < ax->y - 1 || py > ax->y + ax->h + 1)
        {
            continue;
        }
        if (ax->show_grid && py > ax->y && py < ax->y + ax->h - 1)
        {
            cs_ras_fill_rect(r, ax->x + 1, py, ax->w - 2, 1, ax->grid_col);
        }
        if (ax->show_yticks)
        {
            cs_ras_fill_rect(r, ax->x - 4, py, 4, 1, ax->spine_col);
            char lbl[32];
            cs_ax_fmt_tick(yticks[i], ax->log_y, lbl, sizeof(lbl));
            int tw = 0, asc = 0, desc = 0;
            cs_font_measure_text(CS_FONT_SANS, ax->tick_px, lbl, &tw, &asc, &desc);
            if (tw > max_ytw)
            {
                max_ytw = tw;
            }
            cs_ras_draw_text(r, ax->x - 6, py - (asc + desc) / 2, CS_FONT_SANS, ax->tick_px,
                             ax->text_col, CS_ALIGN_RIGHT, lbl);
        }
    }

    cs_ax_draw_spines(r, ax);

    if (title != NULL && title[0] != '\0')
    {
        cs_draw_multiline_centered(r, ax->x + ax->w / 2, ax->y - 4, CS_FONT_SANS_BOLD, ax->title_px,
                                   ax->text_col, title);
    }
    if (xlabel != NULL && xlabel[0] != '\0')
    {
        int y_xl = ax->y + ax->h + (ax->show_xticks ? (ax->tick_px + 10) : 6);
        cs_ras_draw_text(r, ax->x + ax->w / 2, y_xl, CS_FONT_SANS, ax->label_px, ax->text_col,
                         CS_ALIGN_CENTER, xlabel);
    }
    if (ylabel != NULL && ylabel[0] != '\0')
    {
        int x_yl = ax->x - (ax->show_yticks ? (max_ytw + 18) : 14);
        cs_ras_draw_text_rot90(r, x_yl, ax->y + ax->h / 2, CS_FONT_SANS, ax->label_px, ax->text_col,
                               ylabel);
    }
}

/* ── Liang-Barsky Line Clipping to Axes Rect ──────────────────────────────── */

static int cs_clip_seg(
    const cs_axes_t *ax,
    float           *x0,
    float           *y0,
    float           *x1,
    float           *y1)
{
    float xmin = (float) ax->x;
    float xmax = (float) (ax->x + ax->w - 1);
    float ymin = (float) ax->y;
    float ymax = (float) (ax->y + ax->h - 1);
    float dx   = *x1 - *x0;
    float dy   = *y1 - *y0;
    float t0   = 0.0f;
    float t1   = 1.0f;
    float p[4] = { -dx, dx, -dy, dy };
    float q[4] = { *x0 - xmin, xmax - *x0, *y0 - ymin, ymax - *y0 };

    for (int i = 0; i < 4; i++)
    {
        if (fabsf(p[i]) < 1e-8f)
        {
            if (q[i] < 0.0f)
            {
                return 0;
            }
        }
        else
        {
            float r = q[i] / p[i];
            if (p[i] < 0.0f)
            {
                if (r > t1)
                {
                    return 0;
                }
                if (r > t0)
                {
                    t0 = r;
                }
            }
            else
            {
                if (r < t0)
                {
                    return 0;
                }
                if (r < t1)
                {
                    t1 = r;
                }
            }
        }
    }
    float nx0 = *x0 + t0 * dx;
    float ny0 = *y0 + t0 * dy;
    float nx1 = *x0 + t1 * dx;
    float ny1 = *y0 + t1 * dy;
    *x0       = nx0;
    *y0       = ny0;
    *x1       = nx1;
    *y1       = ny1;
    return 1;
}

void cs_ax_plot_line(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    float            lw,
    cs_rgba_t        col,
    int              dashed)
{
    if (r == NULL || ax == NULL || xs == NULL || ys == NULL || n < 2)
    {
        return;
    }
    for (int i = 0; i + 1 < n; i++)
    {
        if (!isfinite(xs[i]) || !isfinite(ys[i]) || !isfinite(xs[i + 1]) || !isfinite(ys[i + 1]))
        {
            continue;
        }
        if ((ax->log_x && (xs[i] <= 0.0 || xs[i + 1] <= 0.0)) ||
            (ax->log_y && (ys[i] <= 0.0 || ys[i + 1] <= 0.0)))
        {
            continue;
        }
        float x0 = cs_ax_x2px(ax, xs[i]);
        float y0 = cs_ax_y2px(ax, ys[i]);
        float x1 = cs_ax_x2px(ax, xs[i + 1]);
        float y1 = cs_ax_y2px(ax, ys[i + 1]);
        if (!cs_clip_seg(ax, &x0, &y0, &x1, &y1))
        {
            continue;
        }
        if (dashed)
        {
            cs_ras_line_dashed(r, x0, y0, x1, y1, lw, 6.0f, 4.0f, col);
        }
        else
        {
            cs_ras_line_aa(r, x0, y0, x1, y1, lw, col);
        }
    }
}

void cs_ax_plot_scatter(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    float            rad,
    cs_rgba_t        fill,
    cs_rgba_t        edge)
{
    if (r == NULL || ax == NULL || xs == NULL || ys == NULL || n <= 0)
    {
        return;
    }
    for (int i = 0; i < n; i++)
    {
        if (!isfinite(xs[i]) || !isfinite(ys[i]))
        {
            continue;
        }
        float px = cs_ax_x2px(ax, xs[i]);
        float py = cs_ax_y2px(ax, ys[i]);
        if (px < (float) ax->x - rad || px > (float) (ax->x + ax->w) + rad ||
            py < (float) ax->y - rad || py > (float) (ax->y + ax->h) + rad)
        {
            continue;
        }
        cs_ras_fill_circle(r, px, py, rad, fill);
        if (edge.a > 0u)
        {
            cs_ras_circle_aa(r, px, py, rad, 1.1f, edge);
        }
    }
}

void cs_ax_plot_band(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *y_lo,
    const double    *y_hi,
    int              n,
    cs_rgba_t        fill)
{
    if (r == NULL || ax == NULL || xs == NULL || y_lo == NULL || y_hi == NULL || n < 2)
    {
        return;
    }
    for (int i = 0; i + 1 < n; i++)
    {
        if (!isfinite(xs[i]) || !isfinite(xs[i + 1]) || !isfinite(y_lo[i]) || !isfinite(y_hi[i]) ||
            !isfinite(y_lo[i + 1]) || !isfinite(y_hi[i + 1]))
        {
            continue;
        }
        float x0 = cs_ax_x2px(ax, xs[i]);
        float x1 = cs_ax_x2px(ax, xs[i + 1]);
        float yl0 = cs_ax_y2px(ax, y_lo[i]);
        float yh0 = cs_ax_y2px(ax, y_hi[i]);
        float yl1 = cs_ax_y2px(ax, y_lo[i + 1]);
        float yh1 = cs_ax_y2px(ax, y_hi[i + 1]);
        int   ix0 = (int) floorf(x0 < x1 ? x0 : x1);
        int   ix1 = (int) ceilf(x0 > x1 ? x0 : x1);
        if (ix0 < ax->x)
        {
            ix0 = ax->x;
        }
        if (ix1 > ax->x + ax->w - 1)
        {
            ix1 = ax->x + ax->w - 1;
        }
        float dx = x1 - x0;
        for (int px = ix0; px <= ix1; px++)
        {
            float t  = (fabsf(dx) > 1e-5f) ? (((float) px - x0) / dx) : 0.0f;
            float yt = yh0 + t * (yh1 - yh0);
            float yb = yl0 + t * (yl1 - yl0);
            if (yt > yb)
            {
                float tmp = yt;
                yt        = yb;
                yb        = tmp;
            }
            int iy0 = (int) floorf(yt);
            int iy1 = (int) ceilf(yb);
            if (iy0 < ax->y)
            {
                iy0 = ax->y;
            }
            if (iy1 > ax->y + ax->h - 1)
            {
                iy1 = ax->y + ax->h - 1;
            }
            if (iy1 > iy0)
            {
                cs_ras_fill_rect(r, px, iy0, 1, iy1 - iy0, fill);
            }
        }
    }
}

void cs_ax_plot_bars(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    const double    *xs,
    const double    *ys,
    int              n,
    double           bar_w_data,
    cs_rgba_t        fill,
    cs_rgba_t        edge)
{
    if (r == NULL || ax == NULL || xs == NULL || ys == NULL || n <= 0)
    {
        return;
    }
    float y_base = cs_ax_y2px(ax, ax->log_y ? ax->ymin : 0.0);
    if (y_base > (float) (ax->y + ax->h))
    {
        y_base = (float) (ax->y + ax->h);
    }
    for (int i = 0; i < n; i++)
    {
        if (!isfinite(xs[i]) || !isfinite(ys[i]))
        {
            continue;
        }
        float xl = cs_ax_x2px(ax, xs[i] - 0.5 * bar_w_data);
        float xr = cs_ax_x2px(ax, xs[i] + 0.5 * bar_w_data);
        float yt = cs_ax_y2px(ax, ys[i]);
        int   x0 = (int) lroundf(xl);
        int   x1 = (int) lroundf(xr);
        int   y0 = (int) lroundf(yt < y_base ? yt : y_base);
        int   y1 = (int) lroundf(yt > y_base ? yt : y_base);
        if (x0 < ax->x)
        {
            x0 = ax->x;
        }
        if (x1 > ax->x + ax->w)
        {
            x1 = ax->x + ax->w;
        }
        if (y0 < ax->y)
        {
            y0 = ax->y;
        }
        if (y1 > ax->y + ax->h)
        {
            y1 = ax->y + ax->h;
        }
        if (x1 > x0 && y1 > y0)
        {
            cs_ras_fill_rect(r, x0, y0, x1 - x0, y1 - y0, fill);
            if (edge.a > 0u)
            {
                cs_ras_stroke_rect(r, x0, y0, x1 - x0, y1 - y0, 1, edge);
            }
        }
    }
}

void cs_ax_hline(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           y,
    float            lw,
    cs_rgba_t        col,
    int              dashed)
{
    if (r == NULL || ax == NULL)
    {
        return;
    }
    float py = cs_ax_y2px(ax, y);
    if (py < (float) ax->y || py > (float) (ax->y + ax->h))
    {
        return;
    }
    if (dashed)
    {
        cs_ras_line_dashed(r, (float) ax->x, py, (float) (ax->x + ax->w - 1), py, lw, 6.0f, 4.0f,
                           col);
    }
    else
    {
        cs_ras_line_aa(r, (float) ax->x, py, (float) (ax->x + ax->w - 1), py, lw, col);
    }
}

void cs_ax_vline(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           x,
    float            lw,
    cs_rgba_t        col,
    int              dashed)
{
    if (r == NULL || ax == NULL)
    {
        return;
    }
    float px = cs_ax_x2px(ax, x);
    if (px < (float) ax->x || px > (float) (ax->x + ax->w))
    {
        return;
    }
    if (dashed)
    {
        cs_ras_line_dashed(r, px, (float) ax->y, px, (float) (ax->y + ax->h - 1), lw, 6.0f, 4.0f,
                           col);
    }
    else
    {
        cs_ras_line_aa(r, px, (float) ax->y, px, (float) (ax->y + ax->h - 1), lw, col);
    }
}

void cs_ax_circle_dashed(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    double           cx,
    double           cy,
    double           rad,
    float            lw,
    float            dash_px,
    cs_rgba_t        col)
{
    if (r == NULL || ax == NULL || rad <= 0.0 || dash_px <= 0.0f)
    {
        return;
    }
    float pcx  = cs_ax_x2px(ax, cx);
    float pcy  = cs_ax_y2px(ax, cy);
    float rx   = fabsf(cs_ax_x2px(ax, cx + rad) - pcx);
    float ry   = fabsf(cs_ax_y2px(ax, cy + rad) - pcy);
    float circ = 6.2831853f * 0.5f * (rx + ry);
    int   nseg = (int) (circ / (2.0f * dash_px));
    if (nseg < 12)
    {
        nseg = 12;
    }
    float dth = 6.2831853f / (float) nseg;
    for (int i = 0; i < nseg; i++)
    {
        float a0 = (float) i * dth;
        float a1 = a0 + 0.55f * dth;
        float x0 = pcx + rx * cosf(a0);
        float y0 = pcy + ry * sinf(a0);
        float x1 = pcx + rx * cosf(a1);
        float y1 = pcy + ry * sinf(a1);
        if (cs_clip_seg(ax, &x0, &y0, &x1, &y1))
        {
            cs_ras_line_aa(r, x0, y0, x1, y1, lw, col);
        }
    }
}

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
    cs_rgba_t        bad_col)
{
    if (r == NULL || ax == NULL || img == NULL)
    {
        return;
    }
    cs_ras_blit_f32(r, ax->x + 1, ax->y + 1, ax->w - 2, ax->h - 2, img, iw, ih, vmin, vmax, cmap,
                    scale, flip_y, bad_col);
}

/* ── Colorbars, Legends & Rounded Badges ──────────────────────────────────── */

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
    int                n_ticks)
{
    if (r == NULL || ax == NULL || bar_w < 4)
    {
        return;
    }
    int bx = ax->x + ax->w + pad_px;
    int by = ax->y;
    int bh = ax->h;

    for (int row = 0; row < bh; row++)
    {
        float     t = 1.0f - ((float) row / (float) (bh > 1 ? bh - 1 : 1));
        cs_rgba_t c = cs_cmap_sample(cmap, t);
        cs_ras_fill_rect(r, bx, by + row, bar_w, 1, c);
    }
    cs_ras_stroke_rect(r, bx, by, bar_w, bh, 1, ax->spine_col);

    double auto_t[8];
    int    nt = n_ticks;
    if (ticks == NULL || nt <= 0)
    {
        nt    = cs_ax_nice_ticks((double) vmin, (double) vmax, 4, 0, auto_t, 8);
        ticks = auto_t;
    }
    double dv   = (double) vmax - (double) vmin;
    double span = (fabs(dv) > 1e-12) ? dv : 1.0;
    int    tpx     = (ax->tick_px > 10) ? (ax->tick_px - 1) : 10;
    int    max_tw  = 0;
    for (int i = 0; i < nt; i++)
    {
        double f  = (ticks[i] - (double) vmin) / span;
        int    py = by + bh - 1 - (int) lround(f * (double) (bh - 1));
        if (py < by - 1 || py > by + bh + 1)
        {
            continue;
        }
        cs_ras_fill_rect(r, bx + bar_w, py, 3, 1, ax->spine_col);
        char buf[32];
        const char *lbl = (tick_lbls != NULL && tick_lbls[i] != NULL) ? tick_lbls[i] : buf;
        if (tick_lbls == NULL || tick_lbls[i] == NULL)
        {
            cs_ax_fmt_tick(ticks[i], 0, buf, sizeof(buf));
        }
        int tw = 0, asc = 0, desc = 0;
        cs_font_measure_text(CS_FONT_SANS, tpx, lbl, &tw, &asc, &desc);
        if (tw > max_tw)
        {
            max_tw = tw;
        }
        cs_ras_draw_text(r, bx + bar_w + 5, py - (asc + desc) / 2, CS_FONT_SANS, tpx, ax->text_col,
                         CS_ALIGN_LEFT, lbl);
    }
    if (label != NULL && label[0] != '\0')
    {
        cs_ras_draw_text_rot90(r, bx + bar_w + max_tw + 16, by + bh / 2, CS_FONT_SANS, tpx,
                               ax->text_col, label);
    }
}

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
    int                n_ticks)
{
    if (r == NULL || bw < 8 || bh < 4)
    {
        return;
    }
    cs_rgba_t spine = cs_rgb(51u, 65u, 85u);
    cs_rgba_t ink   = cs_rgb(15u, 23u, 42u);
    for (int col = 0; col < bw; col++)
    {
        float     t = (float) col / (float) (bw > 1 ? bw - 1 : 1);
        cs_rgba_t c = cs_cmap_sample(cmap, t);
        cs_ras_fill_rect(r, bx + col, by, 1, bh, c);
    }
    cs_ras_stroke_rect(r, bx, by, bw, bh, 1, spine);

    double auto_t[8];
    int    nt = n_ticks;
    if (ticks == NULL || nt <= 0)
    {
        nt    = cs_ax_nice_ticks((double) vmin, (double) vmax, 5, 0, auto_t, 8);
        ticks = auto_t;
    }
    double dv   = (double) vmax - (double) vmin;
    double span = (fabs(dv) > 1e-12) ? dv : 1.0;
    for (int i = 0; i < nt; i++)
    {
        double f  = (ticks[i] - (double) vmin) / span;
        int    px = bx + (int) lround(f * (double) (bw - 1));
        if (px < bx - 1 || px > bx + bw + 1)
        {
            continue;
        }
        cs_ras_fill_rect(r, px, by + bh, 1, 3, spine);
        char        buf[32];
        const char *lbl = (tick_lbls != NULL && tick_lbls[i] != NULL) ? tick_lbls[i] : buf;
        if (tick_lbls == NULL || tick_lbls[i] == NULL)
        {
            cs_ax_fmt_tick(ticks[i], 0, buf, sizeof(buf));
        }
        cs_ras_draw_text(r, px, by + bh + 5, CS_FONT_SANS, 10, ink, CS_ALIGN_CENTER, lbl);
    }
    if (label != NULL && label[0] != '\0')
    {
        cs_ras_draw_text(r, bx + bw / 2, by + bh + 18, CS_FONT_SANS, 11, ink, CS_ALIGN_CENTER,
                         label);
    }
}

void cs_ax_draw_legend(
    cs_raster_t         *r,
    const cs_axes_t     *ax,
    const cs_leg_item_t *items,
    int                  n_items,
    cs_leg_loc_t         loc,
    int                  ncol,
    int                  dark_bg)
{
    if (r == NULL || ax == NULL || items == NULL || n_items <= 0)
    {
        return;
    }
    if (ncol < 1)
    {
        ncol = 1;
    }
    if (ncol > n_items)
    {
        ncol = n_items;
    }
    int n_rows  = (n_items + ncol - 1) / ncol;
    int px      = 10;
    int row_h   = px + 5;
    int swatch  = 16;
    int pad     = 6;
    int col_gap = 10;

    int col_w[8] = { 0 };
    for (int i = 0; i < n_items; i++)
    {
        int c  = i % ncol;
        int tw = cs_font_measure_text(CS_FONT_SANS, px, items[i].label, NULL, NULL, NULL);
        int w  = swatch + 5 + tw;
        if (c < 8 && w > col_w[c])
        {
            col_w[c] = w;
        }
    }
    int box_w = 2 * pad + (ncol - 1) * col_gap;
    for (int c = 0; c < ncol && c < 8; c++)
    {
        box_w += col_w[c];
    }
    int box_h = 2 * pad + n_rows * row_h;

    int bx = ax->x + ax->w - box_w - 6;
    int by = ax->y + 6;
    if (loc == CS_LEG_UPPER_LEFT || loc == CS_LEG_LOWER_LEFT)
    {
        bx = ax->x + 6;
    }
    if (loc == CS_LEG_LOWER_LEFT || loc == CS_LEG_LOWER_RIGHT)
    {
        by = ax->y + ax->h - box_h - 6;
    }

    cs_rgba_t fill   = dark_bg ? cs_rgba(16u, 20u, 28u, 215u) : cs_rgba(255u, 255u, 255u, 232u);
    cs_rgba_t border = dark_bg ? cs_rgb(85u, 96u, 112u) : cs_rgb(203u, 213u, 225u);
    cs_rgba_t fg     = dark_bg ? cs_rgb(255u, 255u, 255u) : cs_rgb(15u, 23u, 42u);
    cs_ras_fill_round_rect(r, bx, by, box_w, box_h, 4, fill, border, 1);

    for (int i = 0; i < n_items; i++)
    {
        int row = i / ncol;
        int col = i % ncol;
        int ix  = bx + pad;
        for (int c = 0; c < col && c < 8; c++)
        {
            ix += col_w[c] + col_gap;
        }
        int iy = by + pad + row * row_h;
        int my = iy + row_h / 2;
        if (items[i].marker == 1)
        {
            cs_ras_fill_circle(r, (float) (ix + swatch / 2), (float) my, 3.5f, items[i].color);
        }
        else if (items[i].marker == 2)
        {
            cs_ras_fill_rect(r, ix + 2, my - 4, swatch - 4, 8, items[i].color);
        }
        else if (items[i].dashed)
        {
            cs_ras_line_dashed(r, (float) ix, (float) my, (float) (ix + swatch), (float) my, 1.8f,
                               4.0f, 3.0f, items[i].color);
        }
        else
        {
            cs_ras_line_aa(r, (float) ix, (float) my, (float) (ix + swatch), (float) my, 1.8f,
                           items[i].color);
        }
        cs_ras_draw_text(r, ix + swatch + 5, iy + 1, CS_FONT_SANS, px, fg, CS_ALIGN_LEFT,
                         items[i].label);
    }
}

void cs_ax_draw_badge(
    cs_raster_t     *r,
    const cs_axes_t *ax,
    int              bottom_left,
    const char      *text,
    int              px,
    cs_rgba_t        fg,
    cs_rgba_t        bg)
{
    if (r == NULL || ax == NULL || text == NULL || text[0] == '\0')
    {
        return;
    }
    const char *lines[4];
    int         lens[4];
    int         n_lines = 0;
    const char *p       = text;
    int         max_w   = 0;
    while (*p != '\0' && n_lines < 4)
    {
        const char *nl = strchr(p, '\n');
        lines[n_lines] = p;
        lens[n_lines]  = (nl != NULL) ? (int) (nl - p) : (int) strlen(p);
        char tmp[256];
        int  cl = (lens[n_lines] < 255) ? lens[n_lines] : 255;
        memcpy(tmp, p, (size_t) cl);
        tmp[cl] = '\0';
        int tw  = cs_font_measure_text(CS_FONT_MONO, px, tmp, NULL, NULL, NULL);
        if (tw > max_w)
        {
            max_w = tw;
        }
        n_lines++;
        if (nl == NULL)
        {
            break;
        }
        p = nl + 1;
    }
    int pad_x = 6;
    int pad_y = 4;
    int lh    = px + 3;
    int bw    = max_w + 2 * pad_x;
    int bh    = n_lines * lh + 2 * pad_y - 2;
    int bx    = ax->x + 6;
    int by    = bottom_left ? (ax->y + ax->h - bh - 6) : (ax->y + 6);

    cs_ras_fill_round_rect(r, bx, by, bw, bh, 4, bg, cs_rgba(0u, 0u, 0u, 0u), 0);
    for (int i = 0; i < n_lines; i++)
    {
        char tmp[256];
        int  cl = (lens[i] < 255) ? lens[i] : 255;
        memcpy(tmp, lines[i], (size_t) cl);
        tmp[cl] = '\0';
        cs_ras_draw_text(r, bx + pad_x, by + pad_y + i * lh, CS_FONT_MONO, px, fg, CS_ALIGN_LEFT,
                         tmp);
    }
}
