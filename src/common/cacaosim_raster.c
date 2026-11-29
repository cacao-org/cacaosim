// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_raster.c
 * @brief   Core 2D RGB24 primitives, scientific colormaps, float32 blitting, and zlib PNG writer
 */

#include "common/cacaosim_raster.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <zlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline int cs_clamp_i(int v, int lo, int hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float cs_clamp_f(float v, float lo, float hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* ── Canvas Lifecycle & Compositing ───────────────────────────────────────── */

int cs_ras_init(cs_raster_t *r, int w, int h, cs_rgba_t bg)
{
    if (r == NULL || w <= 0 || h <= 0)
    {
        return -1;
    }
    size_t n = (size_t) w * (size_t) h * 3u;
    r->rgb   = (uint8_t *) malloc(n);
    if (r->rgb == NULL)
    {
        r->w = 0;
        r->h = 0;
        return -1;
    }
    r->w = w;
    r->h = h;
    cs_ras_clear(r, bg);
    return 0;
}

void cs_ras_free(cs_raster_t *r)
{
    if (r == NULL)
    {
        return;
    }
    free(r->rgb);
    r->rgb = NULL;
    r->w   = 0;
    r->h   = 0;
}

void cs_ras_clear(cs_raster_t *r, cs_rgba_t bg)
{
    if (r == NULL || r->rgb == NULL || r->w <= 0 || r->h <= 0)
    {
        return;
    }
    if (bg.r == bg.g && bg.g == bg.b)
    {
        memset(r->rgb, bg.r, (size_t) r->w * (size_t) r->h * 3u);
        return;
    }
    size_t   npix = (size_t) r->w * (size_t) r->h;
    uint8_t *p    = r->rgb;
    for (size_t i = 0; i < npix; i++)
    {
        p[0] = bg.r;
        p[1] = bg.g;
        p[2] = bg.b;
        p += 3;
    }
}

int cs_ras_copy(cs_raster_t *dst, const cs_raster_t *src)
{
    if (dst == NULL || src == NULL || src->rgb == NULL || src->w <= 0 || src->h <= 0)
    {
        return -1;
    }
    size_t n = (size_t) src->w * (size_t) src->h * 3u;
    if (dst->w != src->w || dst->h != src->h || dst->rgb == NULL)
    {
        uint8_t *nb = (uint8_t *) realloc(dst->rgb, n);
        if (nb == NULL)
        {
            return -1;
        }
        dst->rgb = nb;
        dst->w   = src->w;
        dst->h   = src->h;
    }
    memcpy(dst->rgb, src->rgb, n);
    return 0;
}

void cs_ras_blit_rgb(cs_raster_t *dst, int dx, int dy, const cs_raster_t *src)
{
    if (dst == NULL || src == NULL || dst->rgb == NULL || src->rgb == NULL)
    {
        return;
    }
    int x0 = (dx < 0) ? -dx : 0;
    int y0 = (dy < 0) ? -dy : 0;
    int x1 = (dx + src->w > dst->w) ? (dst->w - dx) : src->w;
    int y1 = (dy + src->h > dst->h) ? (dst->h - dy) : src->h;
    if (x0 >= x1 || y0 >= y1)
    {
        return;
    }
    size_t row_bytes = (size_t) (x1 - x0) * 3u;
    for (int y = y0; y < y1; y++)
    {
        size_t         doff = ((size_t) (dy + y) * (size_t) dst->w + (size_t) (dx + x0)) * 3u;
        uint8_t       *drow = dst->rgb + doff;
        const uint8_t *srow = src->rgb + ((size_t) y * (size_t) src->w + (size_t) x0) * 3u;
        memcpy(drow, srow, row_bytes);
    }
}

/* ── 2D Anti-Aliased Geometry Primitives ──────────────────────────────────── */

void cs_ras_blend_px(cs_raster_t *r, int x, int y, cs_rgba_t c, uint8_t cov)
{
    if (r == NULL || r->rgb == NULL || x < 0 || y < 0 || x >= r->w || y >= r->h)
    {
        return;
    }
    unsigned a = ((unsigned) c.a * (unsigned) cov + 127u) / 255u;
    if (a == 0u)
    {
        return;
    }
    uint8_t *p = r->rgb + ((size_t) y * (size_t) r->w + (size_t) x) * 3u;
    if (a >= 255u)
    {
        p[0] = c.r;
        p[1] = c.g;
        p[2] = c.b;
        return;
    }
    unsigned inv = 255u - a;
    p[0]         = (uint8_t) ((c.r * a + p[0] * inv + 127u) / 255u);
    p[1]         = (uint8_t) ((c.g * a + p[1] * inv + 127u) / 255u);
    p[2]         = (uint8_t) ((c.b * a + p[2] * inv + 127u) / 255u);
}

void cs_ras_fill_rect(cs_raster_t *r, int x, int y, int w, int h, cs_rgba_t c)
{
    if (r == NULL || r->rgb == NULL || w <= 0 || h <= 0 || c.a == 0u)
    {
        return;
    }
    int x0 = cs_clamp_i(x, 0, r->w);
    int y0 = cs_clamp_i(y, 0, r->h);
    int x1 = cs_clamp_i(x + w, 0, r->w);
    int y1 = cs_clamp_i(y + h, 0, r->h);
    if (x0 >= x1 || y0 >= y1)
    {
        return;
    }
    if (c.a == 255u)
    {
        for (int yy = y0; yy < y1; yy++)
        {
            uint8_t *p = r->rgb + ((size_t) yy * (size_t) r->w + (size_t) x0) * 3u;
            for (int xx = x0; xx < x1; xx++)
            {
                p[0] = c.r;
                p[1] = c.g;
                p[2] = c.b;
                p += 3;
            }
        }
    }
    else
    {
        unsigned a   = c.a;
        unsigned inv = 255u - a;
        for (int yy = y0; yy < y1; yy++)
        {
            uint8_t *p = r->rgb + ((size_t) yy * (size_t) r->w + (size_t) x0) * 3u;
            for (int xx = x0; xx < x1; xx++)
            {
                p[0] = (uint8_t) ((c.r * a + p[0] * inv + 127u) / 255u);
                p[1] = (uint8_t) ((c.g * a + p[1] * inv + 127u) / 255u);
                p[2] = (uint8_t) ((c.b * a + p[2] * inv + 127u) / 255u);
                p += 3;
            }
        }
    }
}

void cs_ras_stroke_rect(cs_raster_t *r, int x, int y, int w, int h, int lw, cs_rgba_t c)
{
    if (lw <= 0 || w <= 0 || h <= 0)
    {
        return;
    }
    cs_ras_fill_rect(r, x, y, w, lw, c);
    cs_ras_fill_rect(r, x, y + h - lw, w, lw, c);
    if (h > 2 * lw)
    {
        cs_ras_fill_rect(r, x, y + lw, lw, h - 2 * lw, c);
        cs_ras_fill_rect(r, x + w - lw, y + lw, lw, h - 2 * lw, c);
    }
}

static float cs_sdf_round_box(float px, float py, float bx, float by, float rad)
{
    float qx = fabsf(px) - bx + rad;
    float qy = fabsf(py) - by + rad;
    float ox = (qx > 0.0f) ? qx : 0.0f;
    float oy = (qy > 0.0f) ? qy : 0.0f;
    float m  = (qx > qy) ? qx : qy;
    return hypotf(ox, oy) + ((m < 0.0f) ? m : 0.0f) - rad;
}

void cs_ras_fill_round_rect(
    cs_raster_t *r,
    int          x,
    int          y,
    int          w,
    int          h,
    int          rad,
    cs_rgba_t    fill,
    cs_rgba_t    border,
    int          border_w)
{
    if (r == NULL || r->rgb == NULL || w <= 0 || h <= 0)
    {
        return;
    }
    int max_r = (w < h ? w : h) / 2;
    if (rad > max_r)
    {
        rad = max_r;
    }
    if (rad < 0)
    {
        rad = 0;
    }
    int x0 = cs_clamp_i(x - 1, 0, r->w);
    int y0 = cs_clamp_i(y - 1, 0, r->h);
    int x1 = cs_clamp_i(x + w + 1, 0, r->w);
    int y1 = cs_clamp_i(y + h + 1, 0, r->h);

    float cx = (float) x + 0.5f * (float) w;
    float cy = (float) y + 0.5f * (float) h;
    float bx = 0.5f * (float) w;
    float by = 0.5f * (float) h;
    float rf = (float) rad;
    float bw = (border_w > 0) ? (float) border_w : 0.0f;

    /* Fast path for interior horizontal core outside rounded corners */
    for (int yy = y0; yy < y1; yy++)
    {
        float py      = (float) yy + 0.5f - cy;
        int   in_core = (yy >= y + rad + border_w && yy < y + h - rad - border_w);
        for (int xx = x0; xx < x1; xx++)
        {
            if (in_core && xx >= x + border_w && xx < x + w - border_w)
            {
                if (fill.a > 0u)
                {
                    cs_ras_blend_px(r, xx, yy, fill, 255u);
                }
                continue;
            }
            float px = (float) xx + 0.5f - cx;
            float d  = cs_sdf_round_box(px, py, bx, by, rf);
            if (d > 0.75f)
            {
                continue;
            }
            float cov_out = cs_clamp_f(0.5f - d, 0.0f, 1.0f);
            if (bw > 0.0f && border.a > 0u)
            {
                float d_in   = d + bw;
                float cov_in = cs_clamp_f(0.5f - d_in, 0.0f, 1.0f);
                if (cov_in > 0.0f && fill.a > 0u)
                {
                    cs_ras_blend_px(r, xx, yy, fill, (uint8_t) (cov_in * 255.0f + 0.5f));
                }
                float b_cov = cov_out - cov_in;
                if (b_cov > 0.0f)
                {
                    cs_ras_blend_px(r, xx, yy, border, (uint8_t) (b_cov * 255.0f + 0.5f));
                }
            }
            else if (fill.a > 0u)
            {
                cs_ras_blend_px(r, xx, yy, fill, (uint8_t) (cov_out * 255.0f + 0.5f));
            }
        }
    }
}

void cs_ras_line_aa(
    cs_raster_t *r,
    float        x0,
    float        y0,
    float        x1,
    float        y1,
    float        width,
    cs_rgba_t    c)
{
    if (r == NULL || r->rgb == NULL || c.a == 0u || width <= 0.0f)
    {
        return;
    }
    float dx   = x1 - x0;
    float dy   = y1 - y0;
    float len2 = dx * dx + dy * dy;
    float hw   = 0.5f * width;

    /* Fast path for strictly horizontal/vertical integer-aligned strokes */
    if (fabsf(dy) < 1e-4f && width >= 1.0f)
    {
        int xl = (int) floorf(x0 < x1 ? x0 : x1);
        int xr = (int) ceilf(x0 > x1 ? x0 : x1);
        int yt = (int) floorf(y0 - hw + 0.5f);
        int lh = (int) floorf(width + 0.5f);
        if (lh < 1)
        {
            lh = 1;
        }
        cs_ras_fill_rect(r, xl, yt, xr - xl + 1, lh, c);
        return;
    }
    if (fabsf(dx) < 1e-4f && width >= 1.0f)
    {
        int yt = (int) floorf(y0 < y1 ? y0 : y1);
        int yb = (int) ceilf(y0 > y1 ? y0 : y1);
        int xl = (int) floorf(x0 - hw + 0.5f);
        int lw = (int) floorf(width + 0.5f);
        if (lw < 1)
        {
            lw = 1;
        }
        cs_ras_fill_rect(r, xl, yt, lw, yb - yt + 1, c);
        return;
    }

    float pad = hw + 1.5f;
    int   bx0 = cs_clamp_i((int) floorf((x0 < x1 ? x0 : x1) - pad), 0, r->w - 1);
    int   bx1 = cs_clamp_i((int) ceilf((x0 > x1 ? x0 : x1) + pad), 0, r->w - 1);
    int   by0 = cs_clamp_i((int) floorf((y0 < y1 ? y0 : y1) - pad), 0, r->h - 1);
    int   by1 = cs_clamp_i((int) ceilf((y0 > y1 ? y0 : y1) + pad), 0, r->h - 1);

    for (int yy = by0; yy <= by1; yy++)
    {
        float py = (float) yy + 0.5f;
        for (int xx = bx0; xx <= bx1; xx++)
        {
            float px = (float) xx + 0.5f;
            float t  = (len2 > 1e-8f) ? (((px - x0) * dx + (py - y0) * dy) / len2) : 0.0f;
            t        = cs_clamp_f(t, 0.0f, 1.0f);
            float dist = hypotf(px - (x0 + t * dx), py - (y0 + t * dy));
            float cov  = cs_clamp_f(hw + 0.5f - dist, 0.0f, 1.0f);
            if (cov > 0.0f)
            {
                cs_ras_blend_px(r, xx, yy, c, (uint8_t) (cov * 255.0f + 0.5f));
            }
        }
    }
}

void cs_ras_line_dashed(
    cs_raster_t *r,
    float        x0,
    float        y0,
    float        x1,
    float        y1,
    float        width,
    float        dash_px,
    float        gap_px,
    cs_rgba_t    c)
{
    float len = hypotf(x1 - x0, y1 - y0);
    if (len < 1e-4f || dash_px <= 0.0f)
    {
        return;
    }
    float ux     = (x1 - x0) / len;
    float uy     = (y1 - y0) / len;
    float period = dash_px + (gap_px > 0.0f ? gap_px : dash_px);
    for (float s = 0.0f; s < len; s += period)
    {
        float e = s + dash_px;
        if (e > len)
        {
            e = len;
        }
        cs_ras_line_aa(r, x0 + ux * s, y0 + uy * s, x0 + ux * e, y0 + uy * e, width, c);
    }
}

void cs_ras_circle_aa(
    cs_raster_t *r,
    float        cx,
    float        cy,
    float        rad,
    float        width,
    cs_rgba_t    c)
{
    if (r == NULL || r->rgb == NULL || rad <= 0.0f || width <= 0.0f || c.a == 0u)
    {
        return;
    }
    float hw  = 0.5f * width;
    float pad = rad + hw + 1.5f;
    int   bx0 = cs_clamp_i((int) floorf(cx - pad), 0, r->w - 1);
    int   bx1 = cs_clamp_i((int) ceilf(cx + pad), 0, r->w - 1);
    int   by0 = cs_clamp_i((int) floorf(cy - pad), 0, r->h - 1);
    int   by1 = cs_clamp_i((int) ceilf(cy + pad), 0, r->h - 1);

    for (int yy = by0; yy <= by1; yy++)
    {
        float dy = (float) yy + 0.5f - cy;
        for (int xx = bx0; xx <= bx1; xx++)
        {
            float dx   = (float) xx + 0.5f - cx;
            float dist = fabsf(hypotf(dx, dy) - rad);
            float cov  = cs_clamp_f(hw + 0.5f - dist, 0.0f, 1.0f);
            if (cov > 0.0f)
            {
                cs_ras_blend_px(r, xx, yy, c, (uint8_t) (cov * 255.0f + 0.5f));
            }
        }
    }
}

void cs_ras_circle_dashed(
    cs_raster_t *r,
    float        cx,
    float        cy,
    float        rad,
    float        width,
    float        dash_px,
    cs_rgba_t    c)
{
    if (rad <= 0.0f || dash_px <= 0.0f)
    {
        return;
    }
    float circ = (float) (2.0 * M_PI) * rad;
    int   nseg = (int) (circ / (2.0f * dash_px));
    if (nseg < 8)
    {
        nseg = 8;
    }
    float dth = (float) (2.0 * M_PI) / (float) nseg;
    for (int i = 0; i < nseg; i++)
    {
        float a0 = (float) i * dth;
        float a1 = a0 + 0.55f * dth;
        cs_ras_line_aa(r, cx + rad * cosf(a0), cy + rad * sinf(a0), cx + rad * cosf(a1),
                       cy + rad * sinf(a1), width, c);
    }
}

void cs_ras_fill_circle(cs_raster_t *r, float cx, float cy, float rad, cs_rgba_t c)
{
    if (r == NULL || r->rgb == NULL || rad <= 0.0f || c.a == 0u)
    {
        return;
    }
    int bx0 = cs_clamp_i((int) floorf(cx - rad - 1.5f), 0, r->w - 1);
    int bx1 = cs_clamp_i((int) ceilf(cx + rad + 1.5f), 0, r->w - 1);
    int by0 = cs_clamp_i((int) floorf(cy - rad - 1.5f), 0, r->h - 1);
    int by1 = cs_clamp_i((int) ceilf(cy + rad + 1.5f), 0, r->h - 1);

    for (int yy = by0; yy <= by1; yy++)
    {
        float dy = (float) yy + 0.5f - cy;
        for (int xx = bx0; xx <= bx1; xx++)
        {
            float dx   = (float) xx + 0.5f - cx;
            float dist = hypotf(dx, dy);
            float cov  = cs_clamp_f(rad + 0.5f - dist, 0.0f, 1.0f);
            if (cov > 0.0f)
            {
                cs_ras_blend_px(r, xx, yy, c, (uint8_t) (cov * 255.0f + 0.5f));
            }
        }
    }
}

void cs_ras_fill_poly(
    cs_raster_t *r,
    const float *xs,
    const float *ys,
    int          n,
    cs_rgba_t    c)
{
    if (r == NULL || r->rgb == NULL || xs == NULL || ys == NULL || n < 3 || c.a == 0u)
    {
        return;
    }
    float miny = ys[0], maxy = ys[0];
    for (int i = 1; i < n; i++)
    {
        if (ys[i] < miny)
        {
            miny = ys[i];
        }
        if (ys[i] > maxy)
        {
            maxy = ys[i];
        }
    }
    int y0 = cs_clamp_i((int) floorf(miny), 0, r->h - 1);
    int y1 = cs_clamp_i((int) ceilf(maxy), 0, r->h - 1);

    float nodes[64];
    for (int yy = y0; yy <= y1; yy++)
    {
        float fy = (float) yy + 0.5f;
        int   nn = 0;
        for (int i = 0, j = n - 1; i < n && nn < 64; j = i++)
        {
            if ((ys[i] < fy && ys[j] >= fy) || (ys[j] < fy && ys[i] >= fy))
            {
                nodes[nn++] = xs[i] + (fy - ys[i]) / (ys[j] - ys[i]) * (xs[j] - xs[i]);
            }
        }
        for (int i = 1; i < nn; i++)
        {
            float key = nodes[i];
            int   k   = i - 1;
            while (k >= 0 && nodes[k] > key)
            {
                nodes[k + 1] = nodes[k];
                k--;
            }
            nodes[k + 1] = key;
        }
        for (int i = 0; i + 1 < nn; i += 2)
        {
            int x0 = cs_clamp_i((int) ceilf(nodes[i] - 0.5f), 0, r->w);
            int x1 = cs_clamp_i((int) floorf(nodes[i + 1] + 0.5f), 0, r->w);
            for (int xx = x0; xx < x1; xx++)
            {
                cs_ras_blend_px(r, xx, yy, c, 255u);
            }
        }
    }
}

/* ── Scientific Colormaps & Float32 Image Blitting ────────────────────────── */

#define CS_CMAP_STOPS 9

static const uint8_t s_cmap_lut[CS_CMAP_COUNT][CS_CMAP_STOPS][3] = {
    /* CS_CMAP_GRAY */
    {
        { 0, 0, 0 }, { 32, 32, 32 }, { 64, 64, 64 }, { 96, 96, 96 }, { 128, 128, 128 },
        { 160, 160, 160 }, { 192, 192, 192 }, { 224, 224, 224 }, { 255, 255, 255 },
    },
    /* CS_CMAP_INFERNO (matplotlib perceptual) */
    {
        { 0, 0, 4 }, { 27, 12, 65 }, { 74, 12, 107 }, { 120, 28, 109 }, { 165, 44, 96 },
        { 207, 68, 70 }, { 237, 105, 37 }, { 251, 155, 6 }, { 252, 255, 164 },
    },
    /* CS_CMAP_VIRIDIS */
    {
        { 68, 1, 84 }, { 72, 36, 117 }, { 65, 68, 135 }, { 53, 95, 141 }, { 42, 120, 142 },
        { 33, 145, 140 }, { 53, 183, 121 }, { 144, 215, 67 }, { 253, 231, 37 },
    },
    /* CS_CMAP_MAGMA */
    {
        { 0, 0, 4 }, { 24, 15, 61 }, { 69, 16, 119 }, { 114, 31, 129 }, { 159, 47, 127 },
        { 205, 64, 113 }, { 241, 96, 93 }, { 253, 149, 103 }, { 252, 253, 191 },
    },
    /* CS_CMAP_RDBU_R (diverging blue -> white -> red) */
    {
        { 5, 48, 97 }, { 33, 102, 172 }, { 67, 147, 195 }, { 146, 197, 222 },
        { 247, 247, 247 }, { 244, 165, 130 }, { 214, 96, 77 }, { 178, 24, 43 },
        { 103, 0, 31 },
    },
    /* CS_CMAP_TURBO */
    {
        { 48, 18, 59 }, { 70, 107, 227 }, { 40, 188, 235 }, { 50, 242, 152 },
        { 164, 252, 60 }, { 238, 207, 58 }, { 251, 126, 33 }, { 208, 47, 5 },
        { 122, 4, 3 },
    },
    /* CS_CMAP_PLASMA */
    {
        { 13, 8, 135 }, { 70, 3, 159 }, { 114, 1, 168 }, { 156, 23, 158 }, { 189, 55, 134 },
        { 216, 87, 107 }, { 237, 121, 83 }, { 251, 159, 58 }, { 240, 249, 33 },
    },
};

cs_rgba_t cs_cmap_sample(cs_cmap_t cmap, float t)
{
    int ci = (cmap >= 0 && cmap < CS_CMAP_COUNT) ? (int) cmap : 0;
    if (ci == CS_CMAP_GRAY)
    {
        uint8_t v = (uint8_t) (cs_clamp_f(t, 0.0f, 1.0f) * 255.0f + 0.5f);
        return cs_rgb(v, v, v);
    }
    float f   = cs_clamp_f(t, 0.0f, 1.0f) * (float) (CS_CMAP_STOPS - 1);
    int   idx = (int) f;
    if (idx >= CS_CMAP_STOPS - 1)
    {
        const uint8_t *e = s_cmap_lut[ci][CS_CMAP_STOPS - 1];
        return cs_rgb(e[0], e[1], e[2]);
    }
    float          frac = f - (float) idx;
    const uint8_t *a    = s_cmap_lut[ci][idx];
    const uint8_t *b    = s_cmap_lut[ci][idx + 1];
    uint8_t        rr   = (uint8_t) ((float) a[0] + frac * (float) (b[0] - a[0]) + 0.5f);
    uint8_t        gg   = (uint8_t) ((float) a[1] + frac * (float) (b[1] - a[1]) + 0.5f);
    uint8_t        bb   = (uint8_t) ((float) a[2] + frac * (float) (b[2] - a[2]) + 0.5f);
    return cs_rgb(rr, gg, bb);
}

static float cs_map_value(float v, float vmin, float vmax, cs_scale_t scale)
{
    if (scale == CS_SCALE_LOG10)
    {
        float lv   = log10f(v > 1e-30f ? v : 1e-30f);
        float lmin = log10f(vmin > 1e-30f ? vmin : 1e-30f);
        float lmax = log10f(vmax > 1e-30f ? vmax : 1e-30f);
        float den  = lmax - lmin;
        return (fabsf(den) > 1e-12f) ? ((lv - lmin) / den) : 0.0f;
    }
    if (scale == CS_SCALE_SYMLOG)
    {
        float lt = 0.05f * fmaxf(fabsf(vmin), fabsf(vmax));
        if (lt < 1e-12f)
        {
            lt = 1e-12f;
        }
        float sv   = copysignf(log1pf(fabsf(v) / lt), v);
        float smin = copysignf(log1pf(fabsf(vmin) / lt), vmin);
        float smax = copysignf(log1pf(fabsf(vmax) / lt), vmax);
        float den  = smax - smin;
        return (fabsf(den) > 1e-12f) ? ((sv - smin) / den) : 0.5f;
    }
    float den = vmax - vmin;
    return (fabsf(den) > 1e-12f) ? ((v - vmin) / den) : 0.5f;
}

void cs_ras_blit_f32(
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
    cs_rgba_t    bad_col)
{
    if (r == NULL || r->rgb == NULL || img == NULL || dw <= 0 || dh <= 0 || iw <= 0 || ih <= 0)
    {
        return;
    }
    /* Precompute 256-entry RGB LUT for inner-loop speed */
    uint8_t lut[256][3];
    for (int i = 0; i < 256; i++)
    {
        cs_rgba_t c = cs_cmap_sample(cmap, (float) i / 255.0f);
        lut[i][0]   = c.r;
        lut[i][1]   = c.g;
        lut[i][2]   = c.b;
    }

    int x0 = cs_clamp_i(dx, 0, r->w);
    int y0 = cs_clamp_i(dy, 0, r->h);
    int x1 = cs_clamp_i(dx + dw, 0, r->w);
    int y1 = cs_clamp_i(dy + dh, 0, r->h);

    for (int py = y0; py < y1; py++)
    {
        float    vnorm = ((float) (py - dy) + 0.5f) / (float) dh;
        float    sy    = (flip_y ? (1.0f - vnorm) : vnorm) * (float) ih - 0.5f;
        int      iy0   = cs_clamp_i((int) floorf(sy), 0, ih - 1);
        int      iy1   = cs_clamp_i(iy0 + 1, 0, ih - 1);
        float    wy    = cs_clamp_f(sy - (float) iy0, 0.0f, 1.0f);
        uint8_t *dst   = r->rgb + ((size_t) py * (size_t) r->w + (size_t) x0) * 3u;

        for (int px = x0; px < x1; px++)
        {
            float sx  = (((float) (px - dx) + 0.5f) / (float) dw) * (float) iw - 0.5f;
            int   ix0 = cs_clamp_i((int) floorf(sx), 0, iw - 1);
            int   ix1 = cs_clamp_i(ix0 + 1, 0, iw - 1);
            float wx  = cs_clamp_f(sx - (float) ix0, 0.0f, 1.0f);

            float f00 = img[(size_t) iy0 * (size_t) iw + (size_t) ix0];
            float f10 = img[(size_t) iy0 * (size_t) iw + (size_t) ix1];
            float f01 = img[(size_t) iy1 * (size_t) iw + (size_t) ix0];
            float f11 = img[(size_t) iy1 * (size_t) iw + (size_t) ix1];
            float val = (1.0f - wy) * ((1.0f - wx) * f00 + wx * f10) +
                        wy * ((1.0f - wx) * f01 + wx * f11);

            if (!isfinite(val))
            {
                dst[0] = bad_col.r;
                dst[1] = bad_col.g;
                dst[2] = bad_col.b;
            }
            else
            {
                float t   = cs_clamp_f(cs_map_value(val, vmin, vmax, scale), 0.0f, 1.0f);
                int   idx = (int) (t * 255.0f + 0.5f);
                dst[0]    = lut[idx][0];
                dst[1]    = lut[idx][1];
                dst[2]    = lut[idx][2];
            }
            dst += 3;
        }
    }
}

/* ── Fast Pure-zlib PNG Writer & Directory Helper ─────────────────────────── */

int cs_mkdir_p(const char *dir_path)
{
    if (dir_path == NULL || dir_path[0] == '\0')
    {
        return 0;
    }
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", dir_path);
    size_t len = strlen(buf);
    while (len > 1u && buf[len - 1u] == '/')
    {
        buf[--len] = '\0';
    }
    for (char *p = buf + 1; *p != '\0'; p++)
    {
        if (*p == '/')
        {
            *p = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST)
            {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST)
    {
        return -1;
    }
    return 0;
}

static void cs_put_be32(uint8_t *dst, uint32_t v)
{
    dst[0] = (uint8_t) ((v >> 24) & 0xFFu);
    dst[1] = (uint8_t) ((v >> 16) & 0xFFu);
    dst[2] = (uint8_t) ((v >> 8) & 0xFFu);
    dst[3] = (uint8_t) (v & 0xFFu);
}

static int cs_write_png_chunk(FILE *fp, const char type[4], const uint8_t *data, uint32_t len)
{
    uint8_t hdr[8];
    cs_put_be32(hdr, len);
    memcpy(hdr + 4, type, 4);
    if (fwrite(hdr, 1u, 8u, fp) != 8u)
    {
        return -1;
    }
    if (len > 0u && fwrite(data, 1u, len, fp) != len)
    {
        return -1;
    }
    uLong crc = crc32(0L, Z_NULL, 0);
    crc       = crc32(crc, (const Bytef *) type, 4u);
    if (len > 0u)
    {
        crc = crc32(crc, (const Bytef *) data, len);
    }
    uint8_t crc_be[4];
    cs_put_be32(crc_be, (uint32_t) crc);
    return (fwrite(crc_be, 1u, 4u, fp) == 4u) ? 0 : -1;
}

int cs_ras_write_png(const cs_raster_t *r, const char *path)
{
    if (r == NULL || r->rgb == NULL || r->w <= 0 || r->h <= 0 || path == NULL || path[0] == '\0')
    {
        return -1;
    }

    /* Ensure parent directory exists */
    const char *slash = strrchr(path, '/');
    if (slash != NULL && slash > path)
    {
        char   dir[1024];
        size_t dlen = (size_t) (slash - path);
        if (dlen < sizeof(dir))
        {
            memcpy(dir, path, dlen);
            dir[dlen] = '\0';
            (void) cs_mkdir_p(dir);
        }
    }

    size_t   stride  = (size_t) r->w * 3u;
    size_t   raw_len = (size_t) r->h * (1u + stride);
    uint8_t *raw     = (uint8_t *) malloc(raw_len);
    if (raw == NULL)
    {
        return -1;
    }

    /* Apply PNG Sub filter (type 1) per scanline for 3-5x smaller UI/plot PNGs */
    for (int y = 0; y < r->h; y++)
    {
        const uint8_t *src = r->rgb + (size_t) y * stride;
        uint8_t       *dst = raw + (size_t) y * (1u + stride);
        dst[0]             = 1u;
        dst[1]             = src[0];
        dst[2]             = src[1];
        dst[3]             = src[2];
        for (size_t i = 3u; i < stride; i++)
        {
            dst[1u + i] = (uint8_t) (src[i] - src[i - 3u]);
        }
    }

    uLongf   zcap = compressBound((uLong) raw_len);
    uint8_t *zbuf = (uint8_t *) malloc((size_t) zcap);
    if (zbuf == NULL)
    {
        free(raw);
        return -1;
    }
    uLongf zlen = zcap;
    int    zrc  = compress2((Bytef *) zbuf, &zlen, (const Bytef *) raw, (uLong) raw_len, 1);
    free(raw);
    if (zrc != Z_OK)
    {
        free(zbuf);
        return -1;
    }

    char tmp_path[1088];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    FILE *fp = fopen(tmp_path, "wb");
    if (fp == NULL)
    {
        free(zbuf);
        return -1;
    }

    static const uint8_t png_sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    uint8_t              ihdr[13];
    cs_put_be32(ihdr, (uint32_t) r->w);
    cs_put_be32(ihdr + 4, (uint32_t) r->h);
    ihdr[8]  = 8u; /* 8-bit depth */
    ihdr[9]  = 2u; /* RGB24 */
    ihdr[10] = 0u;
    ihdr[11] = 0u;
    ihdr[12] = 0u;

    int rc = 0;
    if (fwrite(png_sig, 1u, 8u, fp) != 8u || cs_write_png_chunk(fp, "IHDR", ihdr, 13u) != 0 ||
        cs_write_png_chunk(fp, "IDAT", zbuf, (uint32_t) zlen) != 0 ||
        cs_write_png_chunk(fp, "IEND", NULL, 0u) != 0)
    {
        rc = -1;
    }
    if (fclose(fp) != 0)
    {
        rc = -1;
    }
    free(zbuf);
    if (rc != 0)
    {
        remove(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0)
    {
        remove(tmp_path);
        return -1;
    }
    return 0;
}
