// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_dag_layout.c
 * @brief   Compact 2D optical bench DAG schematic layout and canvas renderer
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

/* ── Interactive 2D Optical Schematic Canvas ──────────────────────────────── */

#define DAG_MAX_ROWS  128
#define DAG_MAX_COLS  512
#define DAG_MAX_FOLDS 32
#define DAG_MAX_LOCAL 32

typedef struct
{
    char beam[CACAOSIM_BENCH_NAME_LEN];
    char label[24];
    int  drop_x;    /* logical column of vertical drop stem */
    int  parent_y;  /* first row below parent where vertical stem starts (cur_y + 3) */
    int  stem_y0;   /* starting row of vertical stem (cur_y + 2 for arrow tap, cur_y + 3 for box) */
    int  patch_y;   /* row to patch with '┬'/'╤' (cur_y + 1 for arrow tap, cur_y + 2 for box) */
    int  patch_sel; /* 1 if parent chip was selected (use '╤' on double bottom border) */
    int  is_tap;    /* 1 = compact 1-row side-tap sensor, 0 = normal vertical branch */
    int  tap_idx;   /* cfg.nodes index for is_tap == 1 */
    int  depth;
} dag_local_br_t;

typedef struct
{
    char beam[CACAOSIM_BENCH_NAME_LEN];
    char label[24];
    int  depth;
} dag_fold_t;

/**
 * struct dag_draw_t - Ephemeral layout and viewport-clipping context for compact 2D schematic
 *
 * Uses 3-row embedded-title node chips, 3-col horizontal arrows, primary-trunk-first consumer
 * ordering, 1-row side-tap sensor strips, right-to-left 2D occupancy skyline packing, and
 * viewport-width stage folding so complex multi-stage AO benches (up to 32 nodes) display densely
 * with minimal wasted empty space.
 */
typedef struct
{
    cs_tui_app_t       *app;
    const cs_tui_pal_t *pal;
    int                 vx;
    int                 vy;
    int                 vw;
    int                 vh;
    int                 wrap_w;
    int                 wide_spec;
    int                 measure_only;
    int                 sel_found;
    int                 sel_lx;
    int                 sel_ly;
    int                 sel_bw;
    int                 sel_bh;
    int                 max_x;
    int                 max_y;
    uint8_t             visited[CACAOSIM_BENCH_MAX_NODES];
    uint8_t             occ[DAG_MAX_ROWS][DAG_MAX_COLS / 8];
    dag_fold_t          folds[DAG_MAX_FOLDS];
    int                 n_folds;
} dag_draw_t;

static int is_leaf_sensor_kind(cacaosim_node_kind_t k)
{
    return (k == CACAOSIM_NODE_PYRWFS || k == CACAOSIM_NODE_SHWFS || k == CACAOSIM_NODE_ZWFS ||
            k == CACAOSIM_NODE_FPCAM);
}

static int occ_is_free(const dag_draw_t *d, int x0, int x1, int y0, int y1)
{
    if (y0 < 0)
    {
        y0 = 0;
    }
    if (x0 < 0)
    {
        x0 = 0;
    }
    if (y1 >= DAG_MAX_ROWS)
    {
        y1 = DAG_MAX_ROWS - 1;
    }
    if (x1 >= DAG_MAX_COLS)
    {
        x1 = DAG_MAX_COLS - 1;
    }
    for (int y = y0; y <= y1; y++)
    {
        for (int x = x0; x <= x1; x++)
        {
            if ((d->occ[y][x >> 3] & (uint8_t) (1u << (x & 7))) != 0u)
            {
                return 0;
            }
        }
    }
    return 1;
}

static void occ_mark(dag_draw_t *d, int x0, int x1, int y0, int y1)
{
    if (y0 < 0)
    {
        y0 = 0;
    }
    if (x0 < 0)
    {
        x0 = 0;
    }
    if (y1 >= DAG_MAX_ROWS)
    {
        y1 = DAG_MAX_ROWS - 1;
    }
    if (x1 >= DAG_MAX_COLS)
    {
        x1 = DAG_MAX_COLS - 1;
    }
    for (int y = y0; y <= y1; y++)
    {
        for (int x = x0; x <= x1; x++)
        {
            d->occ[y][x >> 3] |= (uint8_t) (1u << (x & 7));
        }
    }
    if (x1 > d->max_x)
    {
        d->max_x = x1;
    }
    if (y1 > d->max_y)
    {
        d->max_y = y1;
    }
}

static int occ_find_row(
    const dag_draw_t *d,
    int               drop_x,
    int               stem_y0,
    int               start_y,
    int               x0,
    int               x1,
    int               h)
{
    if (start_y < 0)
    {
        start_y = 0;
    }
    for (int cy = start_y; cy + h <= DAG_MAX_ROWS; cy++)
    {
        int stem_end = (h >= 3) ? (cy + 1) : (cy + h - 1);
        if (drop_x >= 0 && stem_y0 <= stem_end)
        {
            if (!occ_is_free(d, drop_x, drop_x, stem_y0, stem_end))
            {
                continue;
            }
        }
        if (occ_is_free(d, x0, x1, cy, cy + h - 1))
        {
            return cy;
        }
    }
    return (d->max_y + 1 < DAG_MAX_ROWS - h) ? (d->max_y + 1) : (DAG_MAX_ROWS - h);
}

static void dc_put(
    dag_draw_t  *d,
    int          lx,
    int          ly,
    const char  *str,
    cs_tui_rgb_t fg,
    cs_tui_rgb_t bg,
    uint8_t      attrs)
{
    if (d->measure_only)
    {
        return;
    }
    int sy = d->vy + (ly - d->app->schem_scroll_y);
    if (sy < d->vy || sy >= d->vy + d->vh)
    {
        return;
    }
    int         col = 0;
    const char *p   = str;
    while (*p != '\0')
    {
        unsigned char b    = (unsigned char) *p;
        size_t        clen = ((b & 0x80u) == 0u)
                                 ? 1u
                                 : (((b & 0xE0u) == 0xC0u) ? 2u
                                                           : (((b & 0xF0u) == 0xE0u) ? 3u : 4u));
        char g[5] = { 0 };
        for (size_t i = 0u; i < clen && p[i] != '\0'; i++)
        {
            g[i] = p[i];
        }
        int sx = d->vx + (lx + col - d->app->schem_scroll_x);
        if (sx >= d->vx && sx < d->vx + d->vw)
        {
            cs_put_cell(&d->app->scr, sx, sy, g, fg, bg, attrs, 1);
        }
        p += clen;
        col++;
    }
}

/**
 * dc_chip_width() - Compute outer column width of a compact 3-row embedded-title node chip
 */
static int dc_chip_width(const char *tag, const char *title, const char *sub)
{
    int tlen  = cacaosim_term_utf8_cols(tag) + 1 + cacaosim_term_utf8_cols(title);
    int slen  = cacaosim_term_utf8_cols(sub);
    int inner = tlen + 2;
    if (slen > inner)
    {
        inner = slen;
    }
    if (inner < 10)
    {
        inner = 10;
    }
    if (inner > 20)
    {
        inner = 20;
    }
    return inner + 2;
}

/**
 * dc_draw_node_chip() - Draw and hit-register a compact 3-row embedded-title optical chip
 *
 * Row ly+0: ╭─TAG:title─╮  (selected: ╔═TAG:title═╗)
 * Row ly+1: │spec       │  (selected: ║spec       ║)
 * Row ly+2: ╰───────────╯  (selected: ╚═══════════╝)
 */
static int dc_draw_node_chip(
    dag_draw_t         *d,
    int                 lx,
    int                 ly,
    int                 item_idx,
    const char         *tag,
    const char         *title,
    const char         *sub,
    cs_tui_rgb_t        accent,
    const char         *tip)
{
    int          sel   = (d->app->sel_item == item_idx);
    cs_tui_rgb_t bg    = sel ? d->pal->bg_selected : d->pal->bg_panel_alt;
    cs_tui_rgb_t bfg   = sel ? d->pal->fg_bright : accent;
    uint8_t      at    = sel ? CS_ATTR_BOLD : 0u;
    int          bw    = dc_chip_width(tag, title, sub);
    int          inner = bw - 2;

    if (sel)
    {
        d->sel_found = 1;
        d->sel_lx    = lx;
        d->sel_ly    = ly;
        d->sel_bw    = bw;
        d->sel_bh    = 3;
    }
    occ_mark(d, lx, lx + bw - 1, ly, ly + 2);
    if (d->measure_only)
    {
        return bw;
    }

    const char *tl = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x94" : "\xe2\x95\xad");
    const char *tr = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x97" : "\xe2\x95\xae");
    const char *bl = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x9a" : "\xe2\x95\xb0");
    const char *br = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x9d" : "\xe2\x95\xaf");
    const char *hz = d->app->scr.ascii_only ? (sel ? "=" : "-")
                                            : (sel ? "\xe2\x95\x90" : "\xe2\x94\x80");
    const char *vt = d->app->scr.ascii_only ? "|" : (sel ? "\xe2\x95\x91" : "\xe2\x94\x82");

    /* Top and bottom borders + filled middle content row */
    dc_put(d, lx, ly, tl, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly, tr, bfg, bg, at);
    dc_put(d, lx, ly + 2, bl, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly + 2, br, bfg, bg, at);
    for (int i = 1; i < bw - 1; i++)
    {
        dc_put(d, lx + i, ly, hz, bfg, bg, at);
        dc_put(d, lx + i, ly + 2, hz, bfg, bg, at);
        dc_put(d, lx + i, ly + 1, " ", d->pal->fg_text, bg, 0u);
    }
    dc_put(d, lx, ly + 1, vt, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly + 1, vt, bfg, bg, at);

    /* Embed TAG:title cleanly inside top border starting at lx + 2 */
    int  max_hdr = inner - 2;
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "%s:%s", tag, title);
    int tag_c = cacaosim_term_utf8_cols(tag);
    if (max_hdr > 0)
    {
        char tag_clip[16];
        snprintf(tag_clip, sizeof(tag_clip), "%.*s", (tag_c < max_hdr) ? tag_c : max_hdr, tag);
        dc_put(d, lx + 2, ly, tag_clip, sel ? d->pal->fg_bright : accent, bg, CS_ATTR_BOLD);
        int rem = max_hdr - tag_c;
        if (rem > 1)
        {
            dc_put(d, lx + 2 + tag_c, ly, ":", d->pal->fg_dim, bg, 0u);
            char id_clip[32];
            snprintf(id_clip, sizeof(id_clip), "%.*s", rem - 1, title);
            dc_put(d, lx + 3 + tag_c, ly, id_clip, sel ? d->pal->fg_bright : d->pal->fg_text, bg,
                   CS_ATTR_BOLD);
        }
    }

    /* Spec line on row ly + 1 clipped cleanly to inner columns (UTF-8 aware) */
    {
        char        sclip[64];
        const char *p = sub;
        size_t      o = 0u;
        int         c = 0;
        while (*p != '\0' && c < inner && o + 5u < sizeof(sclip))
        {
            unsigned char b    = (unsigned char) *p;
            size_t        clen = ((b & 0x80u) == 0u)
                                     ? 1u
                                     : (((b & 0xE0u) == 0xC0u)
                                            ? 2u
                                            : (((b & 0xF0u) == 0xE0u) ? 3u : 4u));
            for (size_t i = 0u; i < clen && p[i] != '\0'; i++)
            {
                sclip[o++] = p[i];
            }
            p += clen;
            c++;
        }
        sclip[o] = '\0';
        dc_put(d, lx + 1, ly + 1, sclip, sel ? d->pal->fg_text : d->pal->fg_muted, bg, 0u);
    }

    /* Register clickable hit region clipped to viewport */
    int sx = d->vx + (lx - d->app->schem_scroll_x);
    int sy = d->vy + (ly - d->app->schem_scroll_y);
    int x0 = (sx < d->vx) ? d->vx : sx;
    int y0 = (sy < d->vy) ? d->vy : sy;
    int x1 = (sx + bw > d->vx + d->vw) ? (d->vx + d->vw) : (sx + bw);
    int y1 = (sy + 3 > d->vy + d->vh) ? (d->vy + d->vh) : (sy + 3);
    if (x1 > x0 && y1 > y0)
    {
        cs_tui_add_hit(d->app, CS_HIT_SCHEM_NODE, item_idx, x0, y0, x1 - x0, y1 - y0, tip);
    }
    return bw;
}

/**
 * dc_draw_harrow() - Draw a compact 3-column horizontal optical arrow (`──▶` / `-->`)
 */
static void dc_draw_harrow(dag_draw_t *d, int lx, int ly, const char *arm_tag, cs_tui_rgb_t fg)
{
    const char *dash = d->app->scr.ascii_only ? "-" : "\xe2\x94\x80";
    const char *arr  = d->app->scr.ascii_only ? ">" : "\xe2\x96\xb6";
    if (arm_tag != NULL && arm_tag[0] != '\0')
    {
        char lbuf[8];
        snprintf(lbuf, sizeof(lbuf), "%.3s", arm_tag);
        dc_put(d, lx, ly, lbuf, d->pal->fg_dim, d->pal->bg_panel, 0u);
    }
    dc_put(d, lx, ly + 1, dash, fg, d->pal->bg_panel, 0u);
    dc_put(d, lx + 1, ly + 1, dash, fg, d->pal->bg_panel, 0u);
    dc_put(d, lx + 2, ly + 1, arr, fg, d->pal->bg_panel, CS_ATTR_BOLD);
    occ_mark(d, lx, lx + 2, ly + 1, ly + 1);
}

static void dc_patch_junction(dag_draw_t *d, int lx, int ly, int double_hz, cs_tui_rgb_t fg,
                              cs_tui_rgb_t bg)
{
    const char *jn = d->app->scr.ascii_only ? "+"
                                            : (double_hz ? "\xe2\x95\xa4" : "\xe2\x94\xac");
    dc_put(d, lx, ly, jn, fg, bg, double_hz ? CS_ATTR_BOLD : 0u);
}

static void dc_enqueue_fold(dag_draw_t *d, const char *beam, const char *label, int depth)
{
    if (beam == NULL || beam[0] == '\0' || d->n_folds >= DAG_MAX_FOLDS)
    {
        return;
    }
    for (int i = 0; i < d->n_folds; i++)
    {
        if (strcmp(d->folds[i].beam, beam) == 0)
        {
            return;
        }
    }
    dag_fold_t *f = &d->folds[d->n_folds++];
    snprintf(f->beam, sizeof(f->beam), "%s", beam);
    snprintf(f->label, sizeof(f->label), "%s", (label != NULL) ? label : "");
    f->depth = depth;
}

/**
 * dc_draw_sensor_tail() - Draw compact spectrum sparkline & flux readout to the right of a sensor
 */
static void dc_draw_sensor_tail(
    dag_draw_t                *d,
    const cacaosim_node_cfg_t *nd,
    int                        nx,
    int                        ly)
{
    const cacaosim_spec_t       *sp    = cs_tui_find_beam_spec(d->app, nd->in_beam);
    const cacaosim_bench_node_t *an    = cs_tui_find_analyzed_node(d->app, nd->id);
    int                          avail = d->wrap_w - (nx + 2);
    int                          sw    = d->wide_spec ? 18 : 12;
    if (avail < sw)
    {
        sw = avail;
    }
    int tail_w = 0;

    if (sp != NULL && sw >= 6)
    {
        if (!d->measure_only)
        {
            int spx = d->vx + (nx + 1 - d->app->schem_scroll_x);
            int spy = d->vy + (ly - d->app->schem_scroll_y);
            if (spy >= d->vy && spy < d->vy + d->vh && spx >= d->vx && spx + sw <= d->vx + d->vw)
            {
                cs_draw_spectrum32(&d->app->scr, spx, spy, sw, sp, d->app->opts.theme,
                                   d->pal->bg_panel);
            }
        }
        if (sw > tail_w)
        {
            tail_w = sw;
        }
    }
    if (an != NULL && avail >= 4)
    {
        char fstr[20], info[56];
        cs_tui_fmt_flux(an->eff_flux_ph, fstr, sizeof(fstr));
        if (avail >= 18)
        {
            snprintf(info, sizeof(info), "%s->%s", fstr, nd->out_cam);
            if ((int) strlen(info) > avail)
            {
                info[avail] = '\0';
            }
        }
        else if (avail >= (int) strlen(fstr) + 3)
        {
            snprintf(info, sizeof(info), "%s ph", fstr);
        }
        else
        {
            snprintf(info, sizeof(info), "%.*s", avail, fstr);
        }
        dc_put(d, nx + 1, ly + 1, info, d->pal->fg_stream, d->pal->bg_panel, 0u);
        int il = (int) strlen(info);
        if (il > tail_w)
        {
            tail_w = il;
        }
    }
    if (tail_w > 0)
    {
        occ_mark(d, nx + 1, nx + tail_w, ly, ly + 1);
    }
}

/**
 * dc_draw_tap_sensor() - Render a compact 1-row side-tap diagnostic sensor beneath a beam arrow
 */
static int dc_draw_tap_sensor(
    dag_draw_t *d,
    int         node_idx,
    int         drop_x,
    int         ty,
    int         is_last)
{
    const cacaosim_node_cfg_t *nd   = &d->app->cfg.nodes[node_idx];
    int                        sel  = (d->app->sel_item == node_idx + 1);
    cs_tui_rgb_t               bg   = sel ? d->pal->bg_selected : d->pal->bg_panel;
    cs_tui_rgb_t               acc  = cs_tui_node_color(nd, d->pal);
    const char                *conn =
        is_last ? (d->app->scr.ascii_only ? "`>" : "\xe2\x95\xb0\xe2\x96\xb6")
                : (d->app->scr.ascii_only ? "|>" : "\xe2\x94\x9c\xe2\x96\xb6");
    char                       spec[32], fstr[20];
    cs_tui_node_short_spec(&d->app->cfg, nd, d->app->scr.ascii_only, spec, sizeof(spec));
    const cacaosim_bench_node_t *an = cs_tui_find_analyzed_node(d->app, nd->id);
    if (an != NULL)
    {
        cs_tui_fmt_flux(an->eff_flux_ph, fstr, sizeof(fstr));
    }
    else
    {
        fstr[0] = '\0';
    }

    char head[40];
    snprintf(head, sizeof(head), "%s:%s", cs_tui_node_badge(nd), nd->id);
    int hlen  = cacaosim_term_utf8_cols(head);
    int slen  = cacaosim_term_utf8_cols(spec);
    int flen  = (fstr[0] != '\0') ? (1 + (int) strlen(fstr)) : 0;
    int avail = d->wrap_w - (drop_x + 3);
    if (avail < hlen)
    {
        avail = hlen;
    }
    /* Progressively elide trailing sparkline / spec detail so tap never clips right border */
    int show_sp   = 0;
    int show_flux = (fstr[0] != '\0');
    int sw        = d->wide_spec ? 10 : 8;
    if (hlen + 1 + slen + flen > avail)
    {
        /* Drop rate suffix from spec (e.g. "256 1.65u 100Hz" -> "256 1.65u") to keep flux */
        char *sp2 = strrchr(spec, ' ');
        if (sp2 != NULL && hlen + 1 + (int) (sp2 - spec) + flen <= avail)
        {
            *sp2 = '\0';
            slen = cacaosim_term_utf8_cols(spec);
        }
        else if (hlen + flen <= avail)
        {
            spec[0] = '\0';
            slen    = 0;
        }
        else
        {
            show_flux = 0;
            flen      = 0;
            if (hlen + 1 + slen > avail)
            {
                spec[0] = '\0';
                slen    = 0;
            }
        }
    }
    int used_w = hlen + (slen > 0 ? (1 + slen) : 0) + flen;
    if (used_w + 1 + sw <= avail)
    {
        show_sp = 1;
        used_w += 1 + sw;
    }
    int total_w = 2 + used_w;

    if (sel)
    {
        d->sel_found = 1;
        d->sel_lx    = drop_x;
        d->sel_ly    = ty;
        d->sel_bw    = total_w;
        d->sel_bh    = 1;
    }
    occ_mark(d, drop_x, drop_x + total_w - 1, ty, ty);
    if (d->measure_only)
    {
        return total_w;
    }

    dc_put(d, drop_x, ty, conn, d->pal->fg_conn, d->pal->bg_panel, 0u);
    int cx = drop_x + 2;
    dc_put(d, cx, ty, head, sel ? d->pal->fg_bright : acc, bg, CS_ATTR_BOLD);
    cx += hlen;
    if (slen > 0)
    {
        dc_put(d, cx, ty, " ", d->pal->fg_text, bg, 0u);
        cx++;
        dc_put(d, cx, ty, spec, sel ? d->pal->fg_text : d->pal->fg_muted, bg, 0u);
        cx += slen;
    }
    if (show_flux)
    {
        dc_put(d, cx, ty, " ", d->pal->fg_text, bg, 0u);
        cx++;
        dc_put(d, cx, ty, fstr, d->pal->fg_stream, bg, 0u);
        cx += (int) strlen(fstr);
    }
    if (show_sp)
    {
        const cacaosim_spec_t *sp = cs_tui_find_beam_spec(d->app, nd->in_beam);
        if (sp != NULL)
        {
            int spx = d->vx + (cx + 1 - d->app->schem_scroll_x);
            int spy = d->vy + (ty - d->app->schem_scroll_y);
            if (spy >= d->vy && spy < d->vy + d->vh && spx >= d->vx && spx + sw <= d->vx + d->vw)
            {
                cs_draw_spectrum32(&d->app->scr, spx, spy, sw, sp, d->app->opts.theme, bg);
            }
        }
    }

    /* Register 1-row clickable hit box clipped to viewport */
    int sx = d->vx + (drop_x + 2 - d->app->schem_scroll_x);
    int sy = d->vy + (ty - d->app->schem_scroll_y);
    int x0 = (sx < d->vx) ? d->vx : sx;
    int x1 = (sx + total_w - 2 > d->vx + d->vw) ? (d->vx + d->vw) : (sx + total_w - 2);
    if (sy >= d->vy && sy < d->vy + d->vh && x1 > x0)
    {
        char tip[96];
        snprintf(tip, sizeof(tip), "Click to inspect [%s.%s] (tap on %s -> %s)",
                 cs_tui_node_badge(nd), nd->id, nd->in_beam, nd->out_cam);
        cs_tui_add_hit(d->app, CS_HIT_SCHEM_NODE, node_idx + 1, x0, sy, x1 - x0, 1, tip);
    }
    return total_w;
}

static int dc_collect_consumers(
    const dag_draw_t *d,
    const char       *beam,
    int              *out_cons,
    int               max_cons)
{
    int n_cons = 0;
    if (beam == NULL || beam[0] == '\0')
    {
        return 0;
    }
    for (uint32_t i = 0; i < d->app->cfg.n_nodes && n_cons < max_cons; i++)
    {
        if (!d->visited[i] && strcmp(d->app->cfg.nodes[i].in_beam, beam) == 0)
        {
            out_cons[n_cons++] = (int) i;
        }
    }
    /* Promote the first non-leaf optical relay/splitter/coro to index 0 so the main trunk stays
     * horizontal and leaf diagnostic monitor cameras branch cleanly as 1-row side-taps */
    if (n_cons > 1 && is_leaf_sensor_kind(d->app->cfg.nodes[out_cons[0]].kind))
    {
        for (int k = 1; k < n_cons; k++)
        {
            if (!is_leaf_sensor_kind(d->app->cfg.nodes[out_cons[k]].kind))
            {
                int main_idx = out_cons[k];
                for (int j = k; j > 0; j--)
                {
                    out_cons[j] = out_cons[j - 1];
                }
                out_cons[0] = main_idx;
                break;
            }
        }
    }
    return n_cons;
}

static void dc_layout_band(
    dag_draw_t *d,
    const char *start_beam,
    int         start_x,
    int         cur_y,
    int         has_in_arrow,
    int         depth)
{
    if (start_beam == NULL || start_beam[0] == '\0' || depth > 24)
    {
        return;
    }

    dag_local_br_t local[DAG_MAX_LOCAL];
    int            n_local = 0;

    const char *cur_beam      = start_beam;
    int         cur_x         = start_x;
    int         in_arrow_x    = has_in_arrow ? (start_x - 3) : -1;
    int         nodes_on_band = 0;

    while (cur_beam != NULL && cur_beam[0] != '\0')
    {
        int consumers[CACAOSIM_BENCH_MAX_NODES];
        int n_cons = dc_collect_consumers(d, cur_beam, consumers, CACAOSIM_BENCH_MAX_NODES);

        if (n_cons == 0)
        {
            char ubuf[28];
            snprintf(ubuf, sizeof(ubuf), "(%.18s)", cur_beam);
            dc_put(d, cur_x, cur_y + 1, ubuf, d->pal->fg_dim, d->pal->bg_panel, CS_ATTR_DIM);
            occ_mark(d, cur_x, cur_x + (int) strlen(ubuf) - 1, cur_y + 1, cur_y + 1);
            break;
        }

        int                        pidx  = consumers[0];
        const cacaosim_node_cfg_t *pnd   = &d->app->cfg.nodes[pidx];
        int                        pleaf = is_leaf_sensor_kind(pnd->kind);
        char                       pspec[40], ptip[96];
        cs_tui_node_short_spec(&d->app->cfg, pnd, d->app->scr.ascii_only, pspec, sizeof(pspec));
        snprintf(ptip, sizeof(ptip), "Click to inspect [%s.%s] (in=%s)",
                 cs_tui_node_badge(pnd), pnd->id, pnd->in_beam);

        /* Record secondary consumers (side-tap monitors or extra fan-out branches) */
        if (n_cons > 1 && in_arrow_x >= 0)
        {
            int tap_drop_x = in_arrow_x + 1;
            int added_tap  = 0;
            for (int ci = 1; ci < n_cons && n_local < DAG_MAX_LOCAL; ci++)
            {
                int                        cidx = consumers[ci];
                const cacaosim_node_cfg_t *cnd  = &d->app->cfg.nodes[cidx];
                if (!pleaf && is_leaf_sensor_kind(cnd->kind))
                {
                    dag_local_br_t *lb = &local[n_local++];
                    memset(lb, 0, sizeof(*lb));
                    snprintf(lb->beam, sizeof(lb->beam), "%s", cur_beam);
                    lb->drop_x   = tap_drop_x;
                    lb->stem_y0  = cur_y + 2;
                    lb->parent_y = cur_y + 3;
                    lb->patch_y  = cur_y + 1;
                    lb->is_tap   = 1;
                    lb->tap_idx  = cidx;
                    lb->depth    = depth;
                    d->visited[cidx] = 1u;
                    added_tap        = 1;
                }
                else
                {
                    dag_local_br_t *lb = &local[n_local++];
                    memset(lb, 0, sizeof(*lb));
                    snprintf(lb->beam, sizeof(lb->beam), "%s", cur_beam);
                    lb->drop_x   = tap_drop_x;
                    lb->stem_y0  = cur_y + 2;
                    lb->parent_y = cur_y + 3;
                    lb->patch_y  = cur_y + 1;
                    lb->is_tap   = 0;
                    lb->depth    = depth;
                    added_tap    = 1;
                    break;
                }
            }
            if (added_tap)
            {
                dc_patch_junction(d, tap_drop_x, cur_y + 1, 0, d->pal->fg_conn, d->pal->bg_panel);
            }
        }

        d->visited[pidx] = 1u;
        int bw = dc_draw_node_chip(d, cur_x, cur_y, pidx + 1, cs_tui_node_badge(pnd), pnd->id,
                                   pspec, cs_tui_node_color(pnd, d->pal), ptip);
        int nx = cur_x + bw;
        nodes_on_band++;

        /* Queue vertical downward arms (Splitter R arm / Coronagraph LOWFS arm) */
        if (pnd->kind == CACAOSIM_NODE_SPLITTER && pnd->out_refl[0] != '\0' &&
            n_local < DAG_MAX_LOCAL)
        {
            dag_local_br_t *lb = &local[n_local++];
            memset(lb, 0, sizeof(*lb));
            snprintf(lb->beam, sizeof(lb->beam), "%s", pnd->out_refl);
            snprintf(lb->label, sizeof(lb->label), "R");
            lb->drop_x    = cur_x + bw / 2;
            lb->stem_y0   = cur_y + 3;
            lb->parent_y  = cur_y + 3;
            lb->patch_y   = cur_y + 2;
            lb->patch_sel = (d->app->sel_item == pidx + 1);
            lb->depth     = depth;
        }
        else if (pnd->kind == CACAOSIM_NODE_CORO && pnd->out_lowfs[0] != '\0' &&
                 n_local < DAG_MAX_LOCAL)
        {
            dag_local_br_t *lb = &local[n_local++];
            memset(lb, 0, sizeof(*lb));
            snprintf(lb->beam, sizeof(lb->beam), "%s", pnd->out_lowfs);
            snprintf(lb->label, sizeof(lb->label),
                     (pnd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL) ? "Lyot" : "FPM");
            lb->drop_x    = cur_x + bw / 2;
            lb->stem_y0   = cur_y + 3;
            lb->parent_y  = cur_y + 3;
            lb->patch_y   = cur_y + 2;
            lb->patch_sel = (d->app->sel_item == pidx + 1);
            lb->depth     = depth;
        }

        /* Determine horizontal continuation beam */
        const char *next_beam = NULL;
        const char *arm_tag   = "";
        if (pnd->kind == CACAOSIM_NODE_DM || pnd->kind == CACAOSIM_NODE_WFE ||
            pnd->kind == CACAOSIM_NODE_ADC || pnd->kind == CACAOSIM_NODE_OPTIC ||
            pnd->kind == CACAOSIM_NODE_CORO)
        {
            next_beam = pnd->out_beam;
        }
        else if (pnd->kind == CACAOSIM_NODE_SPLITTER)
        {
            next_beam = pnd->out_trans;
            arm_tag   = "T";
        }
        else
        {
            dc_draw_sensor_tail(d, pnd, nx, cur_y);
            break;
        }

        if (next_beam == NULL || next_beam[0] == '\0')
        {
            break;
        }

        /* Peek next primary consumer to decide whether to continue right or fold cleanly */
        int ncons[CACAOSIM_BENCH_MAX_NODES];
        int nn = dc_collect_consumers(d, next_beam, ncons, CACAOSIM_BENCH_MAX_NODES);
        if (nn == 0)
        {
            dc_draw_harrow(d, nx, cur_y, arm_tag, d->pal->fg_conn);
            cur_x      = nx + 3;
            in_arrow_x = nx;
            cur_beam   = next_beam;
            continue;
        }

        const cacaosim_node_cfg_t *nnd = &d->app->cfg.nodes[ncons[0]];
        char                       nspec[40];
        cs_tui_node_short_spec(&d->app->cfg, nnd, d->app->scr.ascii_only, nspec, sizeof(nspec));
        int nbw   = dc_chip_width(cs_tui_node_badge(nnd), nnd->id, nspec);
        int nneed = nbw + (is_leaf_sensor_kind(nnd->kind) ? 14 : 3);

        if (nodes_on_band >= 1 && (nx + 3 + nneed > d->wrap_w))
        {
            /* Viewport-aware stage fold: mark compact exit stub and queue left-aligned band */
            const char *fstub =
                d->app->scr.ascii_only ? "->v" : "\xe2\x94\x80\xe2\x96\xb6\xe2\x86\xb4";
            dc_put(d, nx, cur_y + 1, fstub, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
            int fw  = 3;
            int rem = d->wrap_w - (nx + 4);
            if (rem >= 4)
            {
                char        bl[16];
                const char *bn = (strncmp(next_beam, "b_", 2) == 0 && (int) strlen(next_beam) > rem)
                                     ? (next_beam + 2)
                                     : next_beam;
                snprintf(bl, sizeof(bl), "%.*s", (rem > 12) ? 12 : rem, bn);
                dc_put(d, nx + 3, cur_y + 1, bl, d->pal->fg_dim, d->pal->bg_panel, 0u);
                fw += (int) strlen(bl);
            }
            occ_mark(d, nx, nx + fw - 1, cur_y + 1, cur_y + 1);
            dc_enqueue_fold(d, next_beam, arm_tag, depth + 1);
            break;
        }

        dc_draw_harrow(d, nx, cur_y, arm_tag, d->pal->fg_conn);
        cur_x      = nx + 3;
        in_arrow_x = nx;
        cur_beam   = next_beam;
    }

    /* Render local branches in right-to-left order with 2D skyline occupancy packing so upstream
     * vertical stems never collide with downstream branches and non-overlapping arms share rows */
    int bi = n_local - 1;
    while (bi >= 0)
    {
        if (local[bi].is_tap)
        {
            /* Gather contiguous group of 1-row side-tap sensors sharing the same drop_x */
            int g_end   = bi;
            int g_start = bi;
            while (g_start > 0 && local[g_start - 1].is_tap &&
                   local[g_start - 1].drop_x == local[g_end].drop_x)
            {
                g_start--;
            }
            int n_taps = g_end - g_start + 1;
            int drop_x = local[g_start].drop_x;
            int max_tw = 28;
            for (int t = g_start; t <= g_end; t++)
            {
                const cacaosim_node_cfg_t *tnd = &d->app->cfg.nodes[local[t].tap_idx];
                char                       tsp[32];
                cs_tui_node_short_spec(&d->app->cfg, tnd, d->app->scr.ascii_only, tsp, sizeof(tsp));
                int tw = 2 + cacaosim_term_utf8_cols(cs_tui_node_badge(tnd)) + 1 +
                         cacaosim_term_utf8_cols(tnd->id) + 1 +
                         cacaosim_term_utf8_cols(tsp) + 8;
                if (tw > max_tw)
                {
                    max_tw = tw;
                }
            }
            int est_x1 = drop_x + max_tw - 1;
            if (est_x1 >= d->wrap_w)
            {
                est_x1 = d->wrap_w - 1;
            }
            int ty = occ_find_row(d, drop_x, local[g_start].stem_y0, local[g_start].parent_y,
                                  drop_x, est_x1, n_taps);
            const char *vt = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
            for (int ry = local[g_start].stem_y0; ry < ty; ry++)
            {
                dc_put(d, drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
                occ_mark(d, drop_x, drop_x, ry, ry);
            }
            for (int t = g_start; t <= g_end; t++)
            {
                dc_draw_tap_sensor(d, local[t].tap_idx, drop_x, ty + (t - g_start), t == g_end);
            }
            bi = g_start - 1;
            continue;
        }

        const dag_local_br_t *br = &local[bi];
        bi--;

        int ccons[CACAOSIM_BENCH_MAX_NODES];
        int nc = dc_collect_consumers(d, br->beam, ccons, CACAOSIM_BENCH_MAX_NODES);
        if (nc == 0)
        {
            continue;
        }

        const cacaosim_node_cfg_t *cnd = &d->app->cfg.nodes[ccons[0]];
        char                       cspec[40];
        cs_tui_node_short_spec(&d->app->cfg, cnd, d->app->scr.ascii_only, cspec, sizeof(cspec));
        int cbw     = dc_chip_width(cs_tui_node_badge(cnd), cnd->id, cspec);
        int lbl_len = (int) strlen(br->label);
        int elbow_w = (lbl_len <= 1) ? 3 : (lbl_len + 2);
        int child_x = br->drop_x + elbow_w;
        int cneed   = cbw + (is_leaf_sensor_kind(cnd->kind) ? 8 : 10);

        /* Patch parent border junction */
        if (br->patch_y >= 0)
        {
            cs_tui_rgb_t jfg = br->patch_sel ? d->pal->fg_bright : d->pal->fg_conn;
            cs_tui_rgb_t jbg = br->patch_sel ? d->pal->bg_selected : d->pal->bg_panel_alt;
            if (br->patch_y == cur_y + 1)
            {
                jbg = d->pal->bg_panel;
            }
            dc_patch_junction(d, br->drop_x, br->patch_y, br->patch_sel, jfg, jbg);
        }

        /* Fold branch to left-aligned band when too close to right edge */
        if (child_x + cneed > d->wrap_w && br->drop_x > 16)
        {
            char ftag[24];
            if (br->label[0] != '\0')
            {
                snprintf(ftag, sizeof(ftag), "%s%.4s",
                         d->app->scr.ascii_only ? "`v" : "\xe2\x95\xb0\xe2\x86\xb4", br->label);
            }
            else
            {
                snprintf(ftag, sizeof(ftag), "%s",
                         d->app->scr.ascii_only ? "`v" : "\xe2\x95\xb0\xe2\x86\xb4");
            }
            int fy = occ_find_row(d, br->drop_x, br->stem_y0, br->parent_y, br->drop_x,
                                  br->drop_x + cacaosim_term_utf8_cols(ftag) - 1, 1);
            const char *vt = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
            for (int ry = br->stem_y0; ry < fy; ry++)
            {
                dc_put(d, br->drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
                occ_mark(d, br->drop_x, br->drop_x, ry, ry);
            }
            dc_put(d, br->drop_x, fy, ftag, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
            occ_mark(d, br->drop_x, br->drop_x + cacaosim_term_utf8_cols(ftag) - 1, fy, fy);
            dc_enqueue_fold(d, br->beam, br->label, br->depth + 1);
            continue;
        }

        int est_x1 = child_x + cbw + 10;
        if (est_x1 >= d->wrap_w)
        {
            est_x1 = d->wrap_w - 1;
        }
        int cy = occ_find_row(d, br->drop_x, br->stem_y0, br->parent_y, child_x, est_x1, 3);

        const char *vt  = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
        const char *cbl = d->app->scr.ascii_only ? "`" : "\xe2\x95\xb0";
        const char *hz  = d->app->scr.ascii_only ? "-" : "\xe2\x94\x80";
        const char *arr = d->app->scr.ascii_only ? ">" : "\xe2\x96\xb6";

        for (int ry = br->stem_y0; ry <= cy; ry++)
        {
            dc_put(d, br->drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
            occ_mark(d, br->drop_x, br->drop_x, ry, ry);
        }
        if (br->label[0] != '\0')
        {
            dc_put(d, br->drop_x + 1, cy, br->label, d->pal->fg_warn, d->pal->bg_panel, 0u);
        }
        dc_put(d, br->drop_x, cy + 1, cbl, d->pal->fg_conn, d->pal->bg_panel, 0u);
        for (int k = 1; k < elbow_w - 1; k++)
        {
            dc_put(d, br->drop_x + k, cy + 1, hz, d->pal->fg_conn, d->pal->bg_panel, 0u);
        }
        dc_put(d, br->drop_x + elbow_w - 1, cy + 1, arr, d->pal->fg_conn, d->pal->bg_panel,
               CS_ATTR_BOLD);
        occ_mark(d, br->drop_x, child_x - 1, cy, cy + 1);

        dc_layout_band(d, br->beam, child_x, cy, 1, br->depth + 1);
    }
}

static void dc_run_layout(dag_draw_t *d)
{
    char tel_sub[40], hz_s[16];
    cs_tui_fmt_hz((d->app->cfg.master_hz > 0.0f) ? d->app->cfg.master_hz : 2000.0f, hz_s,
                   sizeof(hz_s));
    snprintf(tel_sub, sizeof(tel_sub), "%.1fm V%.1f %s", d->app->cfg.tel_diam_m,
             d->app->cfg.star_mag, hz_s);
    const char *root_beam = d->app->cfg.out_beam[0] ? d->app->cfg.out_beam : "b_pup";

    int bw = dc_draw_node_chip(
        d, 1, 0, 0, "TEL", d->app->cfg.name[0] ? d->app->cfg.name : "bench", tel_sub,
        d->pal->fg_title, "Click to inspect [bench] telescope, pupil & guide star");
    dc_draw_harrow(d, 1 + bw, 0, "", d->pal->fg_conn);
    dc_layout_band(d, root_beam, 1 + bw + 3, 0, 1, 0);

    /* Drain viewport-folded optical bands, packing short terminal stubs side-by-side */
    int fold_ys[DAG_MAX_FOLDS];
    int fold_xends[DAG_MAX_FOLDS];
    int n_frows = 0;
    for (int fi = 0; fi < d->n_folds; fi++)
    {
        int ccons[CACAOSIM_BENCH_MAX_NODES];
        int nc = dc_collect_consumers(d, d->folds[fi].beam, ccons, CACAOSIM_BENCH_MAX_NODES);
        if (nc == 0)
        {
            continue;
        }
        const char *bn = d->folds[fi].beam;
        if (strncmp(bn, "b_", 2) == 0 && strlen(bn) > 8u)
        {
            bn += 2;
        }
        char lead[32];
        if (d->folds[fi].label[0] != '\0')
        {
            snprintf(lead, sizeof(lead), "%s%.4s:%.8s",
                     d->app->scr.ascii_only ? ">" : "\xe2\x86\xb3", d->folds[fi].label, bn);
        }
        else
        {
            snprintf(lead, sizeof(lead), "%s%.10s",
                     d->app->scr.ascii_only ? ">" : "\xe2\x86\xb3", bn);
        }
        int lcols = cacaosim_term_utf8_cols(lead);

        /* Pack single terminal sensor folds side-by-side onto any earlier fold band with room */
        const cacaosim_node_cfg_t *fnd           = &d->app->cfg.nodes[ccons[0]];
        int                        is_short_leaf = (nc == 1 && is_leaf_sensor_kind(fnd->kind));
        int                        est_w         = 0;
        if (is_short_leaf)
        {
            char fsp[40];
            cs_tui_node_short_spec(&d->app->cfg, fnd, d->app->scr.ascii_only, fsp, sizeof(fsp));
            est_w = lcols + 3 + dc_chip_width(cs_tui_node_badge(fnd), fnd->id, fsp) + 20;
        }

        int band_x = 1;
        int band_y = d->max_y + 1;
        int packed_slot = -1;
        if (is_short_leaf)
        {
            for (int sr = 0; sr < n_frows; sr++)
            {
                int cx = fold_xends[sr] + 3;
                if (cx + est_w <= d->wrap_w &&
                    occ_is_free(d, cx, d->wrap_w - 1, fold_ys[sr], fold_ys[sr] + 2))
                {
                    band_x      = cx;
                    band_y      = fold_ys[sr];
                    packed_slot = sr;
                    break;
                }
            }
        }
        if (band_y + 3 > DAG_MAX_ROWS)
        {
            break;
        }

        int before_max_y = d->max_y;
        dc_put(d, band_x, band_y + 1, lead, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
        dc_draw_harrow(d, band_x + lcols, band_y, "", d->pal->fg_conn);
        occ_mark(d, band_x, band_x + lcols + 2, band_y + 1, band_y + 1);
        dc_layout_band(d, d->folds[fi].beam, band_x + lcols + 3, band_y, 1, d->folds[fi].depth);

        /* Record/update rightmost occupied column on band_y if it remained a 3-row strip */
        if (d->max_y <= ((before_max_y > band_y + 2) ? before_max_y : (band_y + 2)))
        {
            int row_end = band_x + lcols + 3;
            for (int xscan = d->wrap_w - 1; xscan >= row_end; xscan--)
            {
                if (!occ_is_free(d, xscan, xscan, band_y, band_y + 2))
                {
                    row_end = xscan + 1;
                    break;
                }
            }
            if (packed_slot >= 0)
            {
                fold_xends[packed_slot] = row_end;
            }
            else if (n_frows < DAG_MAX_FOLDS)
            {
                fold_ys[n_frows]    = band_y;
                fold_xends[n_frows] = row_end;
                n_frows++;
            }
        }
    }

    /* Pack any disconnected/unwired nodes horizontally below main tree so user can click & wire */
    int ux = 1;
    int uy = -1;
    for (uint32_t i = 0; i < d->app->cfg.n_nodes; i++)
    {
        if (!d->visited[i])
        {
            const cacaosim_node_cfg_t *nd = &d->app->cfg.nodes[i];
            char                       sub[40];
            snprintf(sub, sizeof(sub), "UNWIRED %s", nd->in_beam);
            int ubw = dc_chip_width(cs_tui_node_badge(nd), nd->id, sub);
            if (uy < 0)
            {
                uy = d->max_y + 1;
            }
            else if (ux + ubw > d->wrap_w && ux > 1)
            {
                ux = 1;
                uy = d->max_y + 1;
            }
            if (uy + 3 > DAG_MAX_ROWS)
            {
                break;
            }
            dc_draw_node_chip(d, ux, uy, (int) i + 1, cs_tui_node_badge(nd), nd->id, sub,
                              d->pal->fg_error,
                              "Unwired optical element -- press 'w' to connect");
            ux += ubw + 2;
        }
    }
}

int cs_measure_dag_height(cs_tui_app_t *app, int w, int wide_spectra)
{
    if (app == NULL || w < 8)
    {
        return 3;
    }
    dag_draw_t md;
    memset(&md, 0, sizeof(md));
    md.app          = app;
    md.pal          = cs_tui_get_palette(app->opts.theme);
    md.vw           = w;
    md.vh           = DAG_MAX_ROWS;
    md.wrap_w       = (w >= 56) ? w : 56;
    md.wide_spec    = wide_spectra;
    md.measure_only = 1;
    dc_run_layout(&md);
    int rows = md.max_y + 1 + (!app->dag_valid ? 1 : 0);
    return (rows < 3) ? 3 : rows;
}

/**
 * cs_render_dag_canvas() - Auto-scroll and render the compact 2D optical bench schematic
 */
void cs_render_dag_canvas(
    cs_tui_app_t *app,
    int           x,
    int           y,
    int           w,
    int           h,
    int           wide_spectra)
{
    if (w < 8 || h < 3)
    {
        return;
    }
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    int                 cy  = y;
    int                 ch  = h;

    if (!app->dag_valid)
    {
        cs_fill_rect(&app->scr, x, cy, w, 1, pal->fg_error, pal->bg_selected);
        cs_printf_at(&app->scr, x + 1, cy, w - 2, pal->fg_error, pal->bg_selected, CS_ATTR_BOLD, 1,
                     "[!] DAG WIRING WARNING: %s (select node & press 'w' to rewire)",
                     app->dag_err);
        cy++;
        ch--;
    }

    int wrap_w = (w >= 56) ? w : 56;

    /* Pass 1: measure layout bounds and auto-follow selected element when not manually panning */
    {
        dag_draw_t md;
        memset(&md, 0, sizeof(md));
        md.app          = app;
        md.pal          = pal;
        md.vw           = w;
        md.vh           = ch;
        md.wrap_w       = wrap_w;
        md.wide_spec    = wide_spectra;
        md.measure_only = 1;
        dc_run_layout(&md);

        /* Clamp scroll offsets to actual content bounds so viewport never shows empty void */
        int max_sx = (md.max_x + 2 > w) ? (md.max_x + 2 - w) : 0;
        int max_sy = (md.max_y + 1 > ch) ? (md.max_y + 1 - ch) : 0;
        if (app->schem_scroll_x > max_sx)
        {
            app->schem_scroll_x = max_sx;
        }
        if (app->schem_scroll_x < 0)
        {
            app->schem_scroll_x = 0;
        }
        if (app->schem_scroll_y > max_sy)
        {
            app->schem_scroll_y = max_sy;
        }
        if (app->schem_scroll_y < 0)
        {
            app->schem_scroll_y = 0;
        }

        if (app->focus != CS_FOCUS_SCHEM && md.sel_found)
        {
            int rx_need = md.sel_lx + md.sel_bw + 12;
            if (md.sel_lx < app->schem_scroll_x)
            {
                app->schem_scroll_x = (md.sel_lx > 1) ? (md.sel_lx - 1) : 0;
            }
            else if (rx_need > app->schem_scroll_x + w)
            {
                app->schem_scroll_x = rx_need - w;
                if (app->schem_scroll_x > md.sel_lx)
                {
                    app->schem_scroll_x = (md.sel_lx > 1) ? (md.sel_lx - 1) : 0;
                }
            }
            if (app->schem_scroll_x > max_sx)
            {
                app->schem_scroll_x = max_sx;
            }

            int ry_need = md.sel_ly + md.sel_bh + 1;
            if (md.sel_ly < app->schem_scroll_y)
            {
                app->schem_scroll_y = md.sel_ly;
            }
            else if (ry_need > app->schem_scroll_y + ch)
            {
                app->schem_scroll_y = ry_need - ch;
                if (app->schem_scroll_y > md.sel_ly)
                {
                    app->schem_scroll_y = md.sel_ly;
                }
            }
            if (app->schem_scroll_y > max_sy)
            {
                app->schem_scroll_y = max_sy;
            }
        }
    }

    /* Pass 2: live draw onto virtual screen backbuffer */
    dag_draw_t d;
    memset(&d, 0, sizeof(d));
    d.app       = app;
    d.pal       = pal;
    d.vx        = x;
    d.vy        = cy;
    d.vw        = w;
    d.vh        = ch;
    d.wrap_w    = wrap_w;
    d.wide_spec = wide_spectra;
    dc_run_layout(&d);
}

