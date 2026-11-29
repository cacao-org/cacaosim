// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_screenshot.c
 * @brief   Direct cell-grid -> TrueColor PNG rasterizer for `cacaosim-CTRL` views (zero PTY)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "common/cacaosim_raster.h"
#include "tui/tui_internal.h"

static const cs_rgba_t k_outer_bg   = { 13u, 17u, 23u, 255u };
static const cs_rgba_t k_win_border = { 52u, 62u, 80u, 255u };
static const cs_rgba_t k_sep_col    = { 38u, 44u, 58u, 255u };
static const cs_rgba_t k_title_fg   = { 198u, 208u, 224u, 255u };

void cacaosim_tui_shot_opts_defaults(cacaosim_tui_shot_opts_t *opts)
{
    if (opts == NULL)
    {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->view_id  = CACAOSIM_TUI_VIEW_SCHEMATIC;
    opts->theme    = CACAOSIM_THEME_DARK;
    opts->cell_w   = 14;
    opts->cell_h   = 28;
    opts->sel_item = -1;
}

static int cs_tui_count_nodes(
    const cacaosim_bench_cfg_t *cfg,
    int                        *n_dm,
    int                        *n_sens,
    int                        *n_misc,
    int                        *first_dm)
{
    int dm = 0, sens = 0, misc = 0, fdm = 0;
    for (uint32_t i = 0; i < cfg->n_nodes; i++)
    {
        cacaosim_node_kind_t k = cfg->nodes[i].kind;
        if (k == CACAOSIM_NODE_DM)
        {
            dm++;
            if (fdm == 0)
            {
                fdm = (int) i + 1;
            }
        }
        else if (k == CACAOSIM_NODE_PYRWFS || k == CACAOSIM_NODE_SHWFS ||
                 k == CACAOSIM_NODE_ZWFS || k == CACAOSIM_NODE_FPCAM)
        {
            sens++;
        }
        else
        {
            misc++;
        }
    }
    if (n_dm != NULL)
    {
        *n_dm = dm;
    }
    if (n_sens != NULL)
    {
        *n_sens = sens;
    }
    if (n_misc != NULL)
    {
        *n_misc = misc;
    }
    if (first_dm != NULL)
    {
        *first_dm = fdm;
    }
    return (int) cfg->n_nodes;
}

int cacaosim_tui_probe_layout(
    const cacaosim_bench_cfg_t *cfg,
    int                         view_id,
    int                        *out_cols,
    int                        *out_rows,
    int                        *out_first_dm)
{
    if (cfg == NULL)
    {
        return -1;
    }
    int n_dm = 0, n_sens = 0, n_misc = 0, first_dm = 0;
    int n_nodes = cs_tui_count_nodes(cfg, &n_dm, &n_sens, &n_misc, &first_dm);
    if (out_first_dm != NULL)
    {
        *out_first_dm = first_dm;
    }

    int dag_w           = 152;
    int dag_h           = 26;
    int measured_deck_h = 0;
    int n_beams         = n_misc * 2 + n_dm + 1;
    if (n_beams < 4)
    {
        n_beams = 4;
    }

    /* Probe rendered schematic cell bounds directly in memory (zero PTY/ANSI overhead) */
    cs_tui_app_t *app = (cs_tui_app_t *) calloc(1u, sizeof(cs_tui_app_t));
    if (app != NULL)
    {
        const int probe_cols = 280;
        const int probe_rows = 100;
        cacaosim_tui_opts_defaults(&app->opts);
        app->cfg         = *cfg;
        app->view        = CACAOSIM_TUI_VIEW_SCHEMATIC;
        app->left_w      = 38;
        app->schem_h_pct = 56;
        app->ana_dirty   = 1;
        snprintf(app->file_path, sizeof(app->file_path), "probe.bench");

        if (cs_scr_init(&app->scr, probe_cols, probe_rows, 0, 0) == 0)
        {
            cs_tui_render_frame(app);
            int box_end = probe_rows - 16;
            for (int r = 3; r < probe_rows; r++)
            {
                const char *ch0 = app->scr.back[(size_t) r * (size_t) probe_cols].ch;
                if (strcmp(ch0, "╚") == 0)
                {
                    box_end = r;
                    break;
                }
            }
            int max_c = 80;
            int max_r = 8;
            for (int r = 3; r < box_end; r++)
            {
                int last_non_sp = 0;
                for (int c = 1; c < probe_cols - 1; c++)
                {
                    size_t      cidx = (size_t) r * (size_t) probe_cols + (size_t) c;
                    const char *ch   = app->scr.back[cidx].ch;
                    if (ch[0] != '\0' && !(ch[0] == ' ' && ch[1] == '\0'))
                    {
                        last_non_sp = c;
                    }
                }
                if (last_non_sp > 0)
                {
                    max_r = r - 2;
                    if (last_non_sp + 2 > max_c)
                    {
                        max_c = last_non_sp + 2;
                    }
                }
            }
            dag_w = max_c;
            dag_h = max_r;
            for (int r = box_end + 2; r < probe_rows; r++)
            {
                const char *ch0 = app->scr.back[(size_t) r * (size_t) probe_cols].ch;
                if (strcmp(ch0, "╰") == 0)
                {
                    measured_deck_h = r - box_end;
                    break;
                }
            }
            cs_scr_free(&app->scr);
        }
        free(app);
    }

    int deck_h = (measured_deck_h > 0)
                     ? measured_deck_h
                     : ((n_beams + 3 < 11) ? 11 : ((n_beams + 3 > 16) ? 16 : n_beams + 3));
    int cols   = 150;
    int rows   = 40;

    switch (view_id)
    {
        case CACAOSIM_TUI_VIEW_SCHEMATIC:
            cols = dag_w + 4;
            if (cols < 136)
            {
                cols = 136;
            }
            if (cols > 280)
            {
                cols = 280;
            }
            rows = dag_h + deck_h + 7;
            if (rows < 30)
            {
                rows = 30;
            }
            if (rows > 100)
            {
                rows = 100;
            }
            break;
        case CACAOSIM_TUI_VIEW_BUILDER:
            cols = (dag_w + 38 > 168) ? (dag_w + 38) : 168;
            if (cols < 154)
            {
                cols = 154;
            }
            if (cols > 206)
            {
                cols = 206;
            }
            rows = (n_nodes + 22 > 42) ? (n_nodes + 22) : 42;
            if (rows < 38)
            {
                rows = 38;
            }
            if (rows > 48)
            {
                rows = 48;
            }
            break;
        case CACAOSIM_TUI_VIEW_TABLES:
            cols = 134;
            rows = n_dm + n_sens + n_misc + 16;
            if (rows < 24)
            {
                rows = 24;
            }
            if (rows > 52)
            {
                rows = 52;
            }
            break;
        case CACAOSIM_TUI_VIEW_STATUS:
        {
            int n_exp    = 2 + n_dm * 2 + n_sens * 2;
            int stat_top = n_exp + 6;
            cols         = 148;
            rows         = (int) ((double) stat_top / 0.58) + 2;
            if (rows < 30)
            {
                rows = 30;
            }
            if (rows > 48)
            {
                rows = 48;
            }
            break;
        }
        case CACAOSIM_TUI_VIEW_SOURCE:
        default:
            cols = 124;
            rows = 44;
            break;
    }

    if (out_cols != NULL)
    {
        *out_cols = cols;
    }
    if (out_rows != NULL)
    {
        *out_rows = rows;
    }
    return 0;
}

/* ── Seamless Vector Box, Block, Shade & Symbol Glyphs ────────────────────── */

static int cs_draw_tui_vector_glyph(
    cs_raster_t *r,
    uint32_t     cp,
    int          x0,
    int          y0,
    int          cw,
    int          ch_px,
    cs_rgba_t    fg)
{
    int mx = x0 + cw / 2;
    int my = y0 + ch_px / 2;
    int x1 = x0 + cw;
    int y1 = y0 + ch_px;
    int lw = (cw / 7 > 2) ? (cw / 7) : 2;

    /* Upper/lower/left/right fractional block elements (U+2580..U+2590) */
    if (cp == 0x2580u) /* ▀ */
    {
        cs_ras_fill_rect(r, x0, y0, cw, my - y0, fg);
        return 1;
    }
    if (cp >= 0x2581u && cp <= 0x2588u) /* ▁..█ */
    {
        int h = (int) lround(((double) (cp - 0x2580u) / 8.0) * (double) ch_px);
        if (h < 1)
        {
            h = 1;
        }
        cs_ras_fill_rect(r, x0, y1 - h, cw, h, fg);
        return 1;
    }
    if (cp >= 0x2589u && cp <= 0x258Fu) /* ▉..▏ */
    {
        int w = (int) lround(((double) (0x2590u - cp) / 8.0) * (double) cw);
        if (w < 1)
        {
            w = 1;
        }
        cs_ras_fill_rect(r, x0, y0, w, ch_px, fg);
        return 1;
    }
    if (cp == 0x2590u) /* ▐ */
    {
        cs_ras_fill_rect(r, mx, y0, x1 - mx, ch_px, fg);
        return 1;
    }
    if (cp == 0x2591u || cp == 0x2592u || cp == 0x2593u) /* ░ ▒ ▓ */
    {
        uint8_t a = (cp == 0x2591u) ? 64u : ((cp == 0x2592u) ? 128u : 192u);
        cs_ras_fill_rect(r, x0, y0, cw, ch_px, cs_rgba(fg.r, fg.g, fg.b, a));
        return 1;
    }

    /* Single & heavy box-drawing lines: bitmask L=1, R=2, U=4, D=8, heavy=16 */
    unsigned mask = 0u;
    switch (cp)
    {
        case 0x2500u: mask = 1u | 2u; break;                 /* ─ */
        case 0x2501u: mask = 1u | 2u | 16u; break;           /* ━ */
        case 0x2502u: mask = 4u | 8u; break;                 /* │ */
        case 0x2503u: mask = 4u | 8u | 16u; break;           /* ┃ */
        case 0x250Cu: mask = 2u | 8u; break;                 /* ┌ */
        case 0x2510u: mask = 1u | 8u; break;                 /* ┐ */
        case 0x2514u: mask = 2u | 4u; break;                 /* └ */
        case 0x2518u: mask = 1u | 4u; break;                 /* ┘ */
        case 0x251Cu: mask = 2u | 4u | 8u; break;            /* ├ */
        case 0x2524u: mask = 1u | 4u | 8u; break;            /* ┤ */
        case 0x252Cu: mask = 1u | 2u | 8u; break;            /* ┬ */
        case 0x2534u: mask = 1u | 2u | 4u; break;            /* ┴ */
        case 0x253Cu: mask = 1u | 2u | 4u | 8u; break;       /* ┼ */
        default: break;
    }
    if (mask != 0u)
    {
        int w  = lw + ((mask & 16u) ? 1 : 0);
        int hw = w / 2;
        if (mask & 1u)
        {
            cs_ras_fill_rect(r, x0, my - hw, (mx + w - hw) - x0, w, fg);
        }
        if (mask & 2u)
        {
            cs_ras_fill_rect(r, mx - hw, my - hw, x1 - (mx - hw), w, fg);
        }
        if (mask & 4u)
        {
            cs_ras_fill_rect(r, mx - hw, y0, w, (my + w - hw) - y0, fg);
        }
        if (mask & 8u)
        {
            cs_ras_fill_rect(r, mx - hw, my - hw, w, y1 - (my - hw), fg);
        }
        return 1;
    }

    /* Rounded corners (╭ ╮ ╯ ╰) */
    if (cp >= 0x256Du && cp <= 0x2570u)
    {
        float rad = (float) ((cw < ch_px ? cw : ch_px) / 2);
        float wf  = (float) lw;
        if (cp == 0x256Du) /* ╭ */
        {
            cs_ras_line_aa(r, (float) mx, (float) y1, (float) mx, (float) my + rad * 0.5f, wf, fg);
            cs_ras_line_aa(r, (float) mx, (float) my + rad * 0.5f, (float) mx + rad * 0.5f,
                           (float) my, wf, fg);
            cs_ras_line_aa(r, (float) mx + rad * 0.5f, (float) my, (float) x1, (float) my, wf, fg);
        }
        else if (cp == 0x256Eu) /* ╮ */
        {
            cs_ras_line_aa(r, (float) mx, (float) y1, (float) mx, (float) my + rad * 0.5f, wf, fg);
            cs_ras_line_aa(r, (float) mx, (float) my + rad * 0.5f, (float) mx - rad * 0.5f,
                           (float) my, wf, fg);
            cs_ras_line_aa(r, (float) mx - rad * 0.5f, (float) my, (float) x0, (float) my, wf, fg);
        }
        else if (cp == 0x256Fu) /* ╯ */
        {
            cs_ras_line_aa(r, (float) mx, (float) y0, (float) mx, (float) my - rad * 0.5f, wf, fg);
            cs_ras_line_aa(r, (float) mx, (float) my - rad * 0.5f, (float) mx - rad * 0.5f,
                           (float) my, wf, fg);
            cs_ras_line_aa(r, (float) mx - rad * 0.5f, (float) my, (float) x0, (float) my, wf, fg);
        }
        else /* ╰ */
        {
            cs_ras_line_aa(r, (float) mx, (float) y0, (float) mx, (float) my - rad * 0.5f, wf, fg);
            cs_ras_line_aa(r, (float) mx, (float) my - rad * 0.5f, (float) mx + rad * 0.5f,
                           (float) my, wf, fg);
            cs_ras_line_aa(r, (float) mx + rad * 0.5f, (float) my, (float) x1, (float) my, wf, fg);
        }
        return 1;
    }

    /* Double-line box drawing (═ ║ ╔ ╗ ╚ ╝) */
    int   off = (cw / 5 > 2) ? (cw / 5) : 2;
    float w1  = (float) ((lw - 1 > 1) ? (lw - 1) : 1);
    if (cp == 0x2550u) /* ═ */
    {
        cs_ras_line_aa(r, (float) x0, (float) (my - off), (float) x1, (float) (my - off), w1, fg);
        cs_ras_line_aa(r, (float) x0, (float) (my + off), (float) x1, (float) (my + off), w1, fg);
        return 1;
    }
    if (cp == 0x2551u) /* ║ */
    {
        cs_ras_line_aa(r, (float) (mx - off), (float) y0, (float) (mx - off), (float) y1, w1, fg);
        cs_ras_line_aa(r, (float) (mx + off), (float) y0, (float) (mx + off), (float) y1, w1, fg);
        return 1;
    }
    if (cp == 0x2554u || cp == 0x2557u || cp == 0x255Au || cp == 0x255Du)
    {
        int sx     = (cp == 0x2554u || cp == 0x255Au) ? 1 : -1;
        int sy     = (cp == 0x2554u || cp == 0x2557u) ? 1 : -1;
        int hx_end = (sx > 0) ? x1 : x0;
        int vy_end = (sy > 0) ? y1 : y0;
        int ox     = mx - sx * off;
        int oy     = my - sy * off;
        int ix     = mx + sx * off;
        int iy     = my + sy * off;
        cs_ras_line_aa(r, (float) ox, (float) vy_end, (float) ox, (float) oy, w1, fg);
        cs_ras_line_aa(r, (float) ox, (float) oy, (float) hx_end, (float) oy, w1, fg);
        cs_ras_line_aa(r, (float) ix, (float) vy_end, (float) ix, (float) iy, w1, fg);
        cs_ras_line_aa(r, (float) ix, (float) iy, (float) hx_end, (float) iy, w1, fg);
        return 1;
    }

    /* Arrows & status dot/diamond symbols */
    if (cp == 0x25B6u) /* ▶ */
    {
        float px = (float) ((cw / 6 > 2) ? (cw / 6) : 2);
        float py = (float) ((ch_px / 4 > 5) ? (ch_px / 4) : 5);
        float xs[3] = { (float) x0 + px, (float) x1 - px, (float) x0 + px };
        float ys[3] = { (float) y0 + py, (float) my, (float) y1 - py };
        cs_ras_fill_poly(r, xs, ys, 3, fg);
        return 1;
    }
    if (cp == 0x25C0u) /* ◀ */
    {
        float px = (float) ((cw / 6 > 2) ? (cw / 6) : 2);
        float py = (float) ((ch_px / 4 > 5) ? (ch_px / 4) : 5);
        float xs[3] = { (float) x1 - px, (float) x0 + px, (float) x1 - px };
        float ys[3] = { (float) y0 + py, (float) my, (float) y1 - py };
        cs_ras_fill_poly(r, xs, ys, 3, fg);
        return 1;
    }
    if (cp == 0x25CFu) /* ● */
    {
        float rad = fmaxf(3.0f, 0.32f * (float) cw);
        cs_ras_fill_circle(r, (float) mx, (float) my, rad, fg);
        return 1;
    }
    if (cp == 0x25CBu) /* ○ */
    {
        float rad = fmaxf(3.0f, 0.32f * (float) cw);
        cs_ras_circle_aa(r, (float) mx, (float) my, rad, (float) (lw > 2 ? lw : 2), fg);
        return 1;
    }
    if (cp == 0x25C6u) /* ◆ */
    {
        float rx    = fmaxf(3.0f, 0.34f * (float) cw);
        float ry    = fmaxf(4.0f, 0.22f * (float) ch_px);
        float xs[4] = { (float) mx, (float) mx + rx, (float) mx, (float) mx - rx };
        float ys[4] = { (float) my - ry, (float) my, (float) my + ry, (float) my };
        cs_ras_fill_poly(r, xs, ys, 4, fg);
        return 1;
    }
    if (cp == 0x00B7u) /* · */
    {
        float rad = fmaxf(1.2f, (float) cw / 8.0f);
        cs_ras_fill_circle(r, (float) mx, (float) my, rad, fg);
        return 1;
    }
    return 0;
}

static void cs_build_default_title(
    int         view_id,
    const char *bench_label,
    char       *out,
    size_t      cap)
{
    const char *lbl = (bench_label != NULL && bench_label[0] != '\0') ? bench_label : "bench";
    switch (view_id)
    {
        case CACAOSIM_TUI_VIEW_SCHEMATIC:
            snprintf(out, cap, "cacaosim-CTRL --schematic %s", lbl);
            break;
        case CACAOSIM_TUI_VIEW_TABLES:
            snprintf(out, cap, "cacaosim-CTRL %s  [F4:TABLES]", lbl);
            break;
        case CACAOSIM_TUI_VIEW_BUILDER:
            snprintf(out, cap, "cacaosim-CTRL %s  [F2:BUILDER]", lbl);
            break;
        case CACAOSIM_TUI_VIEW_STATUS:
            snprintf(out, cap, "cacaosim-CTRL --status %s", lbl);
            break;
        case CACAOSIM_TUI_VIEW_SOURCE:
            snprintf(out, cap, "cacaosim-CTRL %s  [F6:SOURCE]", lbl);
            break;
        default:
            snprintf(out, cap, "cacaosim-CTRL %s", lbl);
            break;
    }
}

int cacaosim_tui_render_screenshot_png(
    const cacaosim_bench_cfg_t     *cfg,
    const cacaosim_tui_shot_opts_t *opts_in,
    const char                     *out_png_path)
{
    if (cfg == NULL || out_png_path == NULL || out_png_path[0] == '\0')
    {
        return -1;
    }
    cacaosim_tui_shot_opts_t opts;
    if (opts_in != NULL)
    {
        opts = *opts_in;
    }
    else
    {
        cacaosim_tui_shot_opts_defaults(&opts);
    }

    int view_id = (opts.view_id >= 0 && opts.view_id < CACAOSIM_TUI_VIEW_COUNT)
                      ? opts.view_id
                      : CACAOSIM_TUI_VIEW_SCHEMATIC;
    int cell_w  = (opts.cell_w > 0) ? opts.cell_w : 14;
    int cell_h  = (opts.cell_h > 0) ? opts.cell_h : 28;
    int cols    = opts.cols;
    int rows    = opts.rows;
    int first_dm = 0;

    if (cols <= 0 || rows <= 0 || opts.sel_item < 0)
    {
        int pcols = 0, prows = 0;
        cacaosim_tui_probe_layout(cfg, view_id, &pcols, &prows, &first_dm);
        if (cols <= 0)
        {
            cols = pcols;
        }
        if (rows <= 0)
        {
            rows = prows;
        }
    }

    cs_tui_app_t *app = (cs_tui_app_t *) calloc(1u, sizeof(cs_tui_app_t));
    if (app == NULL)
    {
        return -1;
    }
    cacaosim_tui_opts_defaults(&app->opts);
    app->opts.color_level = 3;
    app->opts.theme       = opts.theme;
    app->opts.ascii_only  = opts.ascii_only;
    app->cfg              = *cfg;
    app->view             = view_id;
    app->left_w           = 38;
    app->schem_h_pct      = 56;
    app->ana_dirty        = 1;
    if (opts.sel_item >= 0 && opts.sel_item <= (int) cfg->n_nodes)
    {
        app->sel_item = opts.sel_item;
    }
    else if (view_id == CACAOSIM_TUI_VIEW_BUILDER && first_dm > 0)
    {
        app->sel_item = first_dm;
    }

    const char *lbl = (opts.bench_label != NULL && opts.bench_label[0] != '\0')
                          ? opts.bench_label
                          : "bench";
    snprintf(app->file_path, sizeof(app->file_path), "%s", lbl);

    if (opts.scan_shm)
    {
        cs_shm_scan(&app->shm, &app->cfg, 1);
        if (view_id == CACAOSIM_TUI_VIEW_STATUS && app->shm.n_live_streams > 0)
        {
            usleep(80000);
            cs_shm_scan(&app->shm, &app->cfg, 1);
        }
    }

    if (cs_scr_init(&app->scr, cols, rows, 3, opts.ascii_only) != 0)
    {
        free(app);
        return -1;
    }
    cs_tui_render_frame(app);

    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    cs_rgba_t           win_bg = cs_rgb(pal->bg_panel.r, pal->bg_panel.g, pal->bg_panel.b);

    const int outer_pad   = 22;
    const int inner_pad_x = 16;
    const int inner_pad_y = 12;
    const int titlebar_h  = 42;
    const int term_w      = app->scr.cols * cell_w + 2 * inner_pad_x;
    const int term_h      = titlebar_h + app->scr.rows * cell_h + 2 * inner_pad_y;
    const int img_w       = term_w + 2 * outer_pad;
    const int img_h       = term_h + 2 * outer_pad;

    cs_raster_t ras;
    if (cs_ras_init(&ras, img_w, img_h, k_outer_bg) != 0)
    {
        cs_scr_free(&app->scr);
        free(app);
        return -1;
    }

    /* Framed macOS-style terminal window + traffic lights + centered title */
    int wx0 = outer_pad;
    int wy0 = outer_pad;
    cs_ras_fill_round_rect(&ras, wx0, wy0, term_w, term_h, 12, win_bg, k_win_border, 2);
    cs_ras_fill_rect(&ras, wx0 + 2, wy0 + titlebar_h, term_w - 4, 1, k_sep_col);

    static const cs_rgba_t dots[3] = {
        { 255u, 95u, 86u, 255u },
        { 255u, 189u, 46u, 255u },
        { 39u, 201u, 63u, 255u },
    };
    float cy_dot = (float) (wy0 + titlebar_h / 2);
    for (int d = 0; d < 3; d++)
    {
        cs_ras_fill_circle(&ras, (float) (wx0 + 22 + d * 20), cy_dot, 6.0f, dots[d]);
    }

    char title_buf[256];
    if (opts.title != NULL && opts.title[0] != '\0')
    {
        snprintf(title_buf, sizeof(title_buf), "%s", opts.title);
    }
    else
    {
        cs_build_default_title(view_id, lbl, title_buf, sizeof(title_buf));
    }
    int title_px = (int) lround((double) cell_h * 0.64);
    if (title_px < 12)
    {
        title_px = 12;
    }
    int tw = 0, tasc = 0, tdesc = 0;
    cs_font_measure_text(CS_FONT_MONO_BOLD, title_px, title_buf, &tw, &tasc, &tdesc);
    cs_ras_draw_text(&ras, wx0 + term_w / 2, wy0 + (titlebar_h - (tasc + tdesc)) / 2,
                     CS_FONT_MONO_BOLD, title_px, k_title_fg, CS_ALIGN_CENTER, title_buf);

    int ox      = wx0 + inner_pad_x;
    int oy      = wy0 + titlebar_h + inner_pad_y;
    int font_px = (int) lround((double) cell_h * 0.72);
    if (font_px < 12)
    {
        font_px = 12;
    }

    /* Render every cell's background fill, vector box/block primitive, or FreeType glyph */
    for (int r = 0; r < app->scr.rows; r++)
    {
        int              y0  = oy + r * cell_h;
        const cs_cell_t *row = &app->scr.back[(size_t) r * (size_t) app->scr.cols];
        for (int c = 0; c < app->scr.cols; c++)
        {
            const cs_cell_t *cell = &row[c];
            cs_rgba_t        fg   = cs_rgb(cell->fg.r, cell->fg.g, cell->fg.b);
            cs_rgba_t        bg   = cell->has_bg ? cs_rgb(cell->bg.r, cell->bg.g, cell->bg.b)
                                                 : win_bg;
            if (cell->attrs & CS_ATTR_REV)
            {
                cs_rgba_t tmp = fg;
                fg            = bg;
                bg            = tmp;
            }
            if (cell->attrs & CS_ATTR_DIM)
            {
                fg.r = (uint8_t) ((fg.r * 2 + bg.r) / 3);
                fg.g = (uint8_t) ((fg.g * 2 + bg.g) / 3);
                fg.b = (uint8_t) ((fg.b * 2 + bg.b) / 3);
            }
            int x0 = ox + c * cell_w;
            if (bg.r != win_bg.r || bg.g != win_bg.g || bg.b != win_bg.b)
            {
                cs_ras_fill_rect(&ras, x0, y0, cell_w, cell_h, bg);
            }
            if (cell->ch[0] != '\0' && !(cell->ch[0] == ' ' && cell->ch[1] == '\0'))
            {
                const char *p  = cell->ch;
                uint32_t    cp = cs_utf8_decode(&p);
                if (!cs_draw_tui_vector_glyph(&ras, cp, x0, y0, cell_w, cell_h, fg))
                {
                    cs_font_style_t sty = (cell->attrs & CS_ATTR_BOLD) ? CS_FONT_MONO_BOLD
                                                                       : CS_FONT_MONO;
                    cs_ras_draw_glyph_cell(&ras, x0, y0, cell_w, cell_h, sty, font_px, fg, cp);
                }
            }
            if (cell->attrs & CS_ATTR_UNDERLINE)
            {
                cs_ras_fill_rect(&ras, x0, y0 + cell_h - 3, cell_w, 1, fg);
            }
        }
    }

    int rc = cs_ras_write_png(&ras, out_png_path);
    cs_ras_free(&ras);
    cs_scr_free(&app->scr);
    free(app);
    return rc;
}
