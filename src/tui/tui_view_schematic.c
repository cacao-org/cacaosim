// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_view_schematic.c
 * @brief   F3:SCHEMATIC full-width optical schematic and 32-bin spectral deck
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

/* ── F3:SCHEMATIC — Full-Width Optical Schematic & 32-Bin Spectral Deck ───── */

/**
 * cs_render_view_schematic() - Render the `F3:SCHEMATIC` full-screen diagram and spectral deck
 * @app: Master TUI application state containing bench config, zero-FFT analysis, and pupil cache
 * @x:   Viewport left terminal column (0-based)
 * @y:   Viewport top terminal row (0-based)
 * @w:   Viewport width in columns
 * @h:   Viewport height in rows
 *
 * Role:
 *   Draws the dedicated full-width optical architecture view (`F3`), combining the interactive 2D
 *   DAG canvas (with wide 24-column terminal sensor sparklines enabled) on top with an 11-row
 *   optical summary deck on the bottom showing the 16x16 entrance pupil, pupil/focal/sky pixel
 *   scales, and 32-bin polychromatic (`0.40 .. 2.40 um`) spectral bars + integrated photon flux
 *   for every optical beam in `app->ctx.beams[]`.
 *
 * Rationale:
 *   In multi-stage benches with several dichroic splits and LOWFS arms, the right-hand schematic
 *   pane in `F2:BUILDER` may require horizontal scrolling. `F3:SCHEMATIC` gives the DAG the full
 *   terminal width while juxtaposing every intermediate beam's passband and flux budget below it,
 *   making missing throughput or misordered dichroic cutoffs immediately visible. On short
 *   terminals (`h < 24`), the bottom deck collapses gracefully (`deck_h = 0`) so the schematic
 *   remains usable.
 */
void cs_render_view_schematic(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal    = cs_tui_get_palette(app->opts.theme);
    int                 deck_h = 0;

    if (h >= 20)
    {
        /* Measure compact DAG height so neither schematic nor spectral deck wastes empty rows */
        int dag_h     = cs_measure_dag_height(app, w - 2, 1);
        int left_blk  = 49;
        int sw        = w - left_blk - 2;
        int nb        = app->dag_valid ? (int) app->ctx.n_beams : 0;
        int two_col   = (sw >= 76 && nb > 7);
        int beam_rows = two_col ? ((nb + 1) / 2) : nb;
        int need_deck = 10; /* 2 borders + 8 pupil rows (zero blank bottom row) */
        if (beam_rows + 3 > need_deck)
        {
            need_deck = beam_rows + 3;
        }
        int max_deck = h - (dag_h + 2);
        if (max_deck < 10)
        {
            max_deck = (h >= 28) ? 10 : 0;
        }
        if (max_deck > (h * 55) / 100)
        {
            max_deck = (h * 55) / 100;
        }
        deck_h = (need_deck <= max_deck) ? need_deck : max_deck;
        if (deck_h > 0 && deck_h < 10)
        {
            deck_h = 10;
        }
        if (h - deck_h < 6)
        {
            deck_h = 0;
        }
    }
    int schem_h = h - deck_h;

    cs_draw_box(&app->scr, x, y, w, schem_h, 1, "2D OPTICAL BENCH SCHEMATIC",
                "Click node  Enter->F2:Builder", pal->fg_border_focus, pal->fg_title,
                pal->fg_muted, pal->bg_panel);
    cs_render_dag_canvas(app, x + 1, y + 1, w - 2, schem_h - 2, 1);

    if (deck_h == 0)
    {
        return;
    }

    int dy = y + schem_h;
    cs_draw_box(&app->scr, x, dy, w, deck_h, 0,
                "PUPIL, PIXEL SCALES & 32-BIN SPECTRA (0.40..2.40 um)", NULL, pal->fg_border,
                pal->fg_title, pal->fg_muted, pal->bg_panel);

    cs_optical_scales_t sc;
    cs_tui_compute_scales(&app->cfg, app->sel_item, &sc);

    /* Left block (cols x+1 .. x+48): 16x8 anti-aliased pupil + compact physical scale lines */
    cs_draw_pupil16(&app->scr, x + 1, dy + 1, app->pup16, pal);
    int tx = x + 18;
    int tw = 30;
    cs_printf_at(&app->scr, tx, dy + 1, tw, pal->fg_bright, pal->bg_panel, CS_ATTR_BOLD, 1,
                 "Tel %.2fm (obs %.0f%% %dsp)", app->cfg.tel_diam_m, app->cfg.cobs * 100.0f,
                 app->cfg.nspider);
    cs_printf_at(&app->scr, tx, dy + 2, tw, pal->fg_text, pal->bg_panel, 0u, 1,
                 "%ux%u pix  Beam %.1f pix", app->cfg.nwf, app->cfg.nwf, sc.d_beam_px);
    cs_printf_at(&app->scr, tx, dy + 3, tw, pal->fg_stream, pal->bg_panel, 0u, 1,
                 "Pupil: %.4f m/pix (%.0f%%)", sc.pup_m_pix, app->cfg.pup_diam * 100.0f);
    cs_printf_at(&app->scr, tx, dy + 4, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                 "Focal: %.3f l/D/pix (%.7s)", sc.foc_ld_pix, sc.foc_src);
    cs_printf_at(&app->scr, tx, dy + 5, tw, pal->fg_muted, pal->bg_panel, 0u, 1,
                 "%.4f arcsec/pix @%.2fum", sc.foc_arcsec_pix, sc.ref_lam_um);
    cs_printf_at(&app->scr, tx, dy + 6, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                 "Star : mV=%.1f %.0fK %.0fHz", app->cfg.star_mag, app->cfg.star_teff,
                 app->cfg.master_hz);
    cs_printf_at(&app->scr, tx, dy + 7, tw, pal->fg_dim, pal->bg_panel, 0u, 1,
                 "SHM  : %s / %s", app->cfg.in_wf, app->cfg.in_pup);
    if (app->dag_valid && app->ctx.n_beams > 0u)
    {
        char f0[20];
        cs_tui_fmt_flux(cacaosim_spec_total(&app->ctx.beams[0].spec), f0, sizeof(f0));
        cs_printf_at(&app->scr, tx, dy + 8, tw, pal->fg_text, pal->bg_panel, 0u, 1,
                     "Flux : %s ph/s (%u beams)", f0, app->ctx.n_beams);
    }

    /* Right deck: 32-bin beam spectra (auto 2-column when many beams & wide terminal) */
    int sx = x + 49;
    int sw = w - 50;
    if (sw > 36 && app->dag_valid)
    {
        int max_rows = deck_h - 3;
        int nb       = (int) app->ctx.n_beams;
        int two_col  = (nb > max_rows && sw >= 76);

        if (two_col)
        {
            int cw   = (sw - 2) / 2;
            int id_c = (cw >= 46) ? 11 : 10;
            int sp_w = cw - (id_c + 1 + 1 + 5 + 1 + 7);
            if (sp_w > 24)
            {
                sp_w = 24;
            }
            if (sp_w < 10)
            {
                sp_w = 10;
            }
            for (int col = 0; col < 2; col++)
            {
                int cx = sx + col * (cw + 2);
                cs_printf_at(&app->scr, cx, dy + 1, cw, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-*s %-*s %4s %s", id_c, "BEAM", sp_w, "0.4..2.4u", "LAM", "FLUX");
            }
            int split = (nb + 1) / 2;
            if (split > max_rows)
            {
                split = max_rows;
            }
            for (int bi = 0; bi < nb && bi < max_rows * 2; bi++)
            {
                int col = (bi < split) ? 0 : 1;
                int row = (bi < split) ? bi : (bi - split);
                if (row >= max_rows)
                {
                    continue;
                }
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         cx = sx + col * (cw + 2);
                int                         ry = dy + 2 + row;
                char                        fl[16];
                cs_tui_fmt_flux(cacaosim_spec_total(&bs->spec), fl, sizeof(fl));
                cs_printf_at(&app->scr, cx, ry, id_c, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD,
                             1, "%-*.*s", id_c, id_c, bs->name);
                cs_draw_spectrum32(&app->scr, cx + id_c + 1, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, cx + id_c + 2 + sp_w, ry, cw - (id_c + 2 + sp_w),
                             pal->fg_text, pal->bg_panel, 0u, 1, "%.2f %s",
                             cs_tui_spec_mean_lambda(&bs->spec), fl);
            }
        }
        else
        {
            int sp_w = (sw >= 96) ? 32 : ((sw >= 76) ? 20 : (sw - 30));
            if (sp_w < 12)
            {
                sp_w = 12;
            }
            int tbl_end = 15 + sp_w + 14;
            cs_printf_at(&app->scr, sx, dy + 1, sw, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-14s %-*s %-5s %s", "BEAM", sp_w,
                         (sp_w >= 30) ? "0.4u      1.0u      1.6u    2.4u" : "0.4..2.4u", "LAM",
                         "FLUX/s");
            for (int bi = 0; bi < nb && bi < max_rows; bi++)
            {
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         ry = dy + 2 + bi;
                char                        fl[16];
                cs_tui_fmt_flux(cacaosim_spec_total(&bs->spec), fl, sizeof(fl));
                cs_printf_at(&app->scr, sx, ry, 14, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD, 1,
                             "%-14.14s", bs->name);
                cs_draw_spectrum32(&app->scr, sx + 15, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, sx + 16 + sp_w, ry, 14, pal->fg_text, pal->bg_panel, 0u, 1,
                             "%.2f %-7s", cs_tui_spec_mean_lambda(&bs->spec), fl);
            }

            /* Fill extra right-side space on >=128-col screens with live sensor flux summary */
            int rx_s = sx + tbl_end + 1;
            int rw_s = (x + w - 1) - rx_s;
            if (rw_s >= 28 && app->ctx.n_sensors > 0u)
            {
                cs_printf_at(&app->scr, rx_s, dy + 1, rw_s, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-9s %-5s %-5s %s", "SENSOR", "LAM", "RATE", "PH/FR");
                for (uint32_t si = 0; si < app->ctx.n_sensors && (int) si < max_rows; si++)
                {
                    const cacaosim_bench_node_t *sn = &app->ctx.nodes[app->ctx.sensor_node_idx[si]];
                    float lam = (sn->cfg.kind == CACAOSIM_NODE_PYRWFS)
                                    ? sn->cfg.pyrwfs.lambda_um
                                    : (sn->cfg.kind == CACAOSIM_NODE_SHWFS
                                           ? sn->cfg.shwfs.lambda_um
                                           : (sn->cfg.kind == CACAOSIM_NODE_ZWFS
                                                  ? sn->cfg.zwfs.lambda_um
                                                  : sn->cfg.fpcam.lambda_um));
                    float mhz = (app->cfg.master_hz > 0.0f) ? app->cfg.master_hz : 2000.0f;
                    float hz  = (sn->cfg.rate_hz > 0.0f)
                                    ? sn->cfg.rate_hz
                                    : (mhz / (float) (sn->eff_navg ? sn->eff_navg : 1u));
                    char  fl[16];
                    cs_tui_fmt_flux(sn->eff_flux_ph, fl, sizeof(fl));
                    cs_printf_at(&app->scr, rx_s, dy + 2 + (int) si, rw_s, pal->fg_active,
                                 pal->bg_panel, 0u, 1, "%-9.9s %.2fu %4.0fH %s", sn->cfg.id, lam,
                                 hz, fl);
                }
            }
        }
    }
}

