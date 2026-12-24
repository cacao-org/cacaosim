// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_view_tables.c
 * @brief   F4:TABLES active mirrors, sensors, optics, and beam spectra view
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

/* ── F4:TABLES — Hardware Active Mirrors, Sensors & Beams Summary ─────────── */

/**
 * cs_render_view_tables() - Render the `F4:TABLES` hardware and photometry summary tables
 * @app: Master TUI application state (non-NULL)
 * @x:   Viewport left terminal column (0-based)
 * @y:   Viewport top terminal row (0-based)
 * @w:   Viewport width in columns
 * @h:   Viewport height in rows
 *
 * Role:
 *   Draws three stacked, category-specialized hardware audit tables inside the `F4` workspace tab:
 *     1. `ACTIVE MIRRORS (DM & TIP-TILT)`: Actuator grid or 2-axis geometry, stroke saturation
 *        (`+/- um`), discrete ZOH servo dynamics (`instant`, 1st-order `rc`, or 2nd-order `osc`),
 *        fractional frame delay, input command SHM stream, and `in_beam -> out_beam` chain.
 *     2. `WAVEFRONT & FOCAL-PLANE SENSORS`: Detector pixel dimensions (`ncam` or
 *        `n_sub * pix_per_sub`), central wavelength & fractional bandwidth, effective readout
 *        rate (`Hz` and `navg` divisor), zero-FFT integrated flux (`ph/fr`), detector read noise
 *        (`e-`), output camera SHM stream, and upstream input beam.
 *     3. `BEAMSPLITTERS, CORONAGRAPHS & STATIC WFE`: Gray/dichroic split specs, analytic/custom
 *        coronagraph mask modes + `fpm_refl`/`lyot_refl` LOWFS pickoff descriptors, and inline
 *        `[meter]` OPD static WFE stream gains.
 *
 * Rationale:
 *   Different optical subsystem classes have fundamentally incompatible parameter sets (servo
 *   pole frequencies and DAC stroke for DMs vs. read noise and `ph/frame` for WFS detectors vs.
 *   dual output arms for splitters/coronagraphs). Grouping them into three domain-specific tables
 *   with aligned columns lets system engineers cross-check multi-stage timing, latency, and SNR
 *   budgets in a single glance, while registering `CS_HIT_ELEM_ROW` on every row so clicking any
 *   row highlights the element globally and `Enter` opens it in `F2:BUILDER`.
 */
static void draw_section_rule(
    cs_tui_app_t *app,
    int           x,
    int           y,
    int           w,
    const char   *title,
    cs_tui_rgb_t  fg,
    const cs_tui_pal_t *pal)
{
    const char *hz = app->scr.ascii_only ? "-" : "\xe2\x94\x80";
    for (int cx = x + 1; cx < x + w - 1; cx++)
    {
        cs_put_cell(&app->scr, cx, y, hz, pal->fg_border, pal->bg_panel, 0u, 1);
    }
    char hdr[96];
    snprintf(hdr, sizeof(hdr), " %s ", title);
    cs_put_str(&app->scr, x + 2, y, w - 4, hdr, fg, pal->bg_panel, CS_ATTR_BOLD, 1);
}

void cs_render_view_tables(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    cs_draw_box(&app->scr, x, y, w, h, 1, "OPTICAL BENCH HARDWARE & PHOTOMETRY TABLES",
                "Click:Select  Enter->F2:Builder", pal->fg_border_focus, pal->fg_title,
                pal->fg_muted, pal->bg_panel);

    int id_w  = (w >= 136) ? 15 : 12;
    int shm_w = (w >= 136) ? 17 : 14;
    int bm_w  = (w >= 136) ? 16 : 13;

    /* Count logical rows across all 4 sections to clamp app->table_scroll */
    int n_dm = 0, n_sens = 0, n_aux = 0;
    for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
    {
        cacaosim_node_kind_t k = app->cfg.nodes[i].kind;
        if (k == CACAOSIM_NODE_DM)
        {
            n_dm++;
        }
        else if (k == CACAOSIM_NODE_PYRWFS || k == CACAOSIM_NODE_SHWFS ||
                 k == CACAOSIM_NODE_ZWFS || k == CACAOSIM_NODE_FPCAM)
        {
            n_sens++;
        }
        else
        {
            n_aux++;
        }
    }
    int n_beams   = app->dag_valid ? (int) app->ctx.n_beams : 0;
    int two_bcol  = (w >= 130 && n_beams > 6);
    int beam_rows = two_bcol ? ((n_beams + 1) / 2) : n_beams;
    int tot_rows  = (n_dm > 0 ? (2 + n_dm) : 0) + (n_sens > 0 ? (2 + n_sens) : 0) +
                    (n_aux > 0 ? (2 + n_aux) : 0) + (beam_rows > 0 ? (2 + beam_rows) : 0);
    int view_h    = h - 2;
    if (app->table_scroll > tot_rows - view_h)
    {
        app->table_scroll = tot_rows - view_h;
    }
    if (app->table_scroll < 0)
    {
        app->table_scroll = 0;
    }

    int lrow = 0;
    int top  = y + 1;
    int bot  = y + h - 1;

    /* Section 1: Active Mirrors (DM & Tip-Tilt) */
    if (n_dm > 0)
    {
        char sec[48];
        snprintf(sec, sizeof(sec), "ACTIVE MIRRORS (%d)", n_dm);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_accent, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-4s %-7s %-8s %-14s %-8s %-*s %s", id_w, "ID", "KIND", "GRID",
                         "STROKE", "SERVO DYN", "DELAY", shm_w, "CMD SHM", "BEAMS");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_DM)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            char grid[16], strk[16], dyn[24], dly[16], bms[48];
            if (nd->dm.dm_mode == 1)
            {
                snprintf(grid, sizeof(grid), "2-axis");
            }
            else
            {
                snprintf(grid, sizeof(grid), "%ux%u", nd->dm.nact_x, nd->dm.nact_y);
            }
            snprintf(strk, sizeof(strk), "+/-%.1fu", nd->dm.max_stroke);
            if (nd->dm.dyn_mode == 0)
            {
                snprintf(dyn, sizeof(dyn), "instant");
            }
            else if (nd->dm.dyn_mode == 2)
            {
                snprintf(dyn, sizeof(dyn), "osc %.0fHz", nd->dm.f0_hz);
            }
            else if (nd->dm.dyn_mode == 3)
            {
                snprintf(dyn, sizeof(dyn), "plate %.0fHz", nd->dm.f0_hz);
            }
            else
            {
                snprintf(dyn, sizeof(dyn), "rc %.0fus", nd->dm.tau_sec * 1.0e6f);
            }
            if (nd->dm.delay_sec > 0.0f)
            {
                snprintf(dly, sizeof(dly), "%.0fus", nd->dm.delay_sec * 1.0e6f);
            }
            else
            {
                snprintf(dly, sizeof(dly), "%.2ffr", nd->dm.delay_frames);
            }
            snprintf(bms, sizeof(bms), "%s -> %s", nd->in_beam, nd->out_beam);

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-*.*s %-4s %-7s %-8s %-14s %-8s %-*.*s %s",
                         id_w, id_w, nd->id, (nd->dm.dm_mode == 1) ? "TTM" : "DM", grid, strk, dyn,
                         dly, shm_w, shm_w, nd->in_cmd, bms);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select active mirror");
        }
    }

    /* Section 2: Wavefront & Focal-Plane Sensors */
    if (n_sens > 0)
    {
        char sec[56];
        snprintf(sec, sizeof(sec), "WAVEFRONT & FOCAL-PLANE SENSORS (%d)", n_sens);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_stream, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-6s %-8s %-13s %-10s %-10s %-6s %-*s %s", id_w, "ID", "KIND",
                         "SIZE", "BAND/SLICE", "RATE [Hz]", "PH/FR", "RON", shm_w, "OUT SHM",
                         "IN BEAM");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_PYRWFS && nd->kind != CACAOSIM_NODE_SHWFS &&
                nd->kind != CACAOSIM_NODE_ZWFS && nd->kind != CACAOSIM_NODE_FPCAM)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            const char *kstr = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                   ? "PYRWFS"
                                   : (nd->kind == CACAOSIM_NODE_SHWFS
                                          ? "SHWFS"
                                          : (nd->kind == CACAOSIM_NODE_ZWFS ? "ZWFS" : "FPCAM"));
            uint32_t ncam = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                ? nd->pyrwfs.ncam
                                : (nd->kind == CACAOSIM_NODE_SHWFS
                                       ? (nd->shwfs.n_sub * nd->shwfs.pix_per_sub)
                                       : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.ncam
                                                                         : nd->fpcam.ncam));
            float lam = (nd->kind == CACAOSIM_NODE_PYRWFS)
                            ? nd->pyrwfs.lambda_um
                            : (nd->kind == CACAOSIM_NODE_SHWFS
                                   ? nd->shwfs.lambda_um
                                   : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.lambda_um
                                                                     : nd->fpcam.lambda_um));
            int32_t cfg_nl = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                 ? nd->pyrwfs.nlambda
                                 : (nd->kind == CACAOSIM_NODE_SHWFS
                                        ? nd->shwfs.nlambda
                                        : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.nlambda
                                                                          : nd->fpcam.nlambda));
            float ron = (nd->kind == CACAOSIM_NODE_PYRWFS)
                            ? nd->pyrwfs.det.ron_e
                            : (nd->kind == CACAOSIM_NODE_SHWFS
                                   ? nd->shwfs.det.ron_e
                                   : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.det.ron_e
                                                                     : nd->fpcam.det.ron_e));
            float mhz = (app->cfg.master_hz > 0.0f) ? app->cfg.master_hz : 2000.0f;
            float hz  = (nd->rate_hz > 0.0f) ? nd->rate_hz
                                             : (mhz / (float) (nd->navg ? nd->navg : 1u));

            float    flux     = 0.0f;
            uint32_t disp_nav = nd->navg ? nd->navg : 1u;
            int32_t  eff_nlam = cacaosim_resolve_nlambda(cfg_nl, 1u, nd->bw_frac);
            if (app->dag_valid)
            {
                for (uint32_t si = 0; si < app->ctx.n_nodes; si++)
                {
                    if (strcmp(app->ctx.nodes[si].cfg.id, nd->id) == 0)
                    {
                        flux     = app->ctx.nodes[si].eff_flux_ph;
                        disp_nav = app->ctx.nodes[si].eff_navg;
                        if (app->ctx.nodes[si].eff_nlam >= 1)
                        {
                            eff_nlam = app->ctx.nodes[si].eff_nlam;
                        }
                        break;
                    }
                }
            }

            char   dets[16], band[24], rstr[16], fstr[16], rons[12];
            double lam_c = (lam >= 0.0f && lam <= 99.9f) ? (double) lam : 0.0;
            double bw_p  = (nd->bw_frac >= 0.0f && nd->bw_frac <= 9.99f) ? nd->bw_frac * 100.0
                                                                         : 0.0;
            int    nl_c  = (eff_nlam >= 1 && eff_nlam <= 99) ? eff_nlam : 1;
            snprintf(dets, sizeof(dets), "%ux%u", ncam, ncam);
            snprintf(band, sizeof(band), "%.2f/%.0f%%/%dch", lam_c, bw_p, nl_c);
            snprintf(rstr, sizeof(rstr), "%.0f(/%u)", hz, disp_nav);
            cs_tui_fmt_flux(flux, fstr, sizeof(fstr));
            snprintf(rons, sizeof(rons), "%.1fe-", ron);

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1,
                         "%-*.*s %-6s %-8s %-13s %-10s %-10s %-6s %-*.*s %s", id_w, id_w, nd->id,
                         kstr, dets, band, rstr, fstr, rons, shm_w, shm_w, nd->out_cam,
                         nd->in_beam);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select wavefront/science sensor");
        }
    }

    /* Section 3: ADC, Optics, Beamsplitters, Coronagraphs & Static WFE */
    if (n_aux > 0)
    {
        char sec[64];
        snprintf(sec, sizeof(sec), "ADC, OPTICS, SPLITTERS, CORO & WFE (%d)", n_aux);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_proc, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-8s %-23s %-*s %s", id_w, "ID", "KIND", "MODE / SPEC", bm_w,
                         "IN BEAM", "OUTPUT ARMS / DETAILS");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_SPLITTER && nd->kind != CACAOSIM_NODE_CORO &&
                nd->kind != CACAOSIM_NODE_WFE && nd->kind != CACAOSIM_NODE_ADC &&
                nd->kind != CACAOSIM_NODE_OPTIC)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            const char *kstr = (nd->kind == CACAOSIM_NODE_SPLITTER)
                                   ? "SPLITTER"
                                   : (nd->kind == CACAOSIM_NODE_CORO
                                          ? "CORO"
                                          : (nd->kind == CACAOSIM_NODE_ADC
                                                 ? "ADC"
                                                 : (nd->kind == CACAOSIM_NODE_OPTIC ? "OPTIC"
                                                                                    : "WFE")));
            char mstr[36], arms[112];
            if (nd->kind == CACAOSIM_NODE_SPLITTER)
            {
                if (nd->split.mode == CACAOSIM_SPLIT_GRAY)
                {
                    snprintf(mstr, sizeof(mstr), "gray R=%.2f T=%.2f", nd->split.r_gray,
                             nd->split.t_gray);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "dichroic %.2f um", nd->split.lambda_cut);
                }
                snprintf(arms, sizeof(arms), "R:%s  T:%s", nd->out_refl, nd->out_trans);
            }
            else if (nd->kind == CACAOSIM_NODE_CORO)
            {
                static const char *const cm_names[7] = {
                    "lyot_spot", "dimple", "vortex", "4qpm", "custom_mft", "custom_fft",
                    "cone_ped"
                };
                const char *cm = (nd->coro.mode >= 0 && nd->coro.mode < 7) ? cm_names[nd->coro.mode]
                                                                           : "coro";
                if (nd->coro.nlambda > 1)
                {
                    snprintf(mstr, sizeof(mstr), "%s %dch %.2fu", cm, nd->coro.nlambda,
                             nd->coro.lambda_um);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "%s %.2fu", cm, nd->coro.lambda_um);
                }
                int  n_masks   = (nd->in_pup_amp[0] != '\0') + (nd->in_pup_pha[0] != '\0') +
                                 (nd->in_fpm_amp[0] != '\0') + (nd->in_fpm_pha[0] != '\0') +
                                 (nd->in_lyot[0] != '\0') + (nd->in_lyot_pha[0] != '\0');
                char ldesc[40] = "";
                if (nd->out_lowfs[0] != '\0')
                {
                    float ap = (nd->coro.lowfs_pup_diam > 0.0f) ? nd->coro.lowfs_pup_diam : 1.0f;
                    if (nd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL)
                    {
                        if (ap > 1.001f)
                        {
                            snprintf(ldesc, sizeof(ldesc), "lyot_refl %.2fD", ap);
                        }
                        else
                        {
                            snprintf(ldesc, sizeof(ldesc), "lyot_refl");
                        }
                    }
                    else
                    {
                        snprintf(ldesc, sizeof(ldesc), "fpm_refl ap=%.2fD", ap);
                    }
                }
                if (n_masks > 0 && nd->out_lowfs[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Sci:%s  LOWFS:%s (%s) +%dm", nd->out_beam,
                             nd->out_lowfs, ldesc, n_masks);
                }
                else if (nd->out_lowfs[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Sci:%s  LOWFS:%s (%s)", nd->out_beam,
                             nd->out_lowfs, ldesc);
                }
                else if (n_masks > 0)
                {
                    snprintf(arms, sizeof(arms), "Sci:%s (+%d masks)", nd->out_beam, n_masks);
                }
                else
                {
                    snprintf(arms, sizeof(arms), "Sci:%s", nd->out_beam);
                }
            }
            else if (nd->kind == CACAOSIM_NODE_ADC)
            {
                snprintf(mstr, sizeof(mstr), "%s %s(%s)", cacaosim_adc_preset_name(nd->adc.preset),
                         cacaosim_adc_mode_name(nd->adc.mode),
                         cacaosim_adc_opt_band_name(nd->adc.opt_band));
                if (nd->out_state[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Out:%s  State:%s", nd->out_beam, nd->out_state);
                }
                else
                {
                    snprintf(arms, sizeof(arms), "Out:%s", nd->out_beam);
                }
            }
            else if (nd->kind == CACAOSIM_NODE_OPTIC)
            {
                snprintf(mstr, sizeof(mstr), "%s [%s]",
                         cacaosim_optic_preset_name(nd->optic.preset),
                         nd->optic.enabled ? "IN" : "OUT");
                snprintf(arms, sizeof(arms), "Out:%s  %.2fmm %s @%.1fdeg", nd->out_beam,
                         nd->optic.thick1_mm, nd->optic.mat1[0] ? nd->optic.mat1 : "-",
                         nd->optic.aoi1_deg);
            }
            else
            {
                if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f && nd->wfe_rms_nm <= 1.0e-3f)
                {
                    snprintf(mstr, sizeof(mstr), "Z4=%+.0fnm x%.2f [OPD m]", nd->wfe_defocus_nm,
                             nd->wfe_gain);
                }
                else if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f)
                {
                    snprintf(mstr, sizeof(mstr), "%.0f/Z4=%+.0fnm x%.2f", nd->wfe_rms_nm,
                             nd->wfe_defocus_nm, nd->wfe_gain);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "%.0fnm x%.2f [OPD m]", nd->wfe_rms_nm,
                             nd->wfe_gain);
                }
                snprintf(arms, sizeof(arms), "Out:%s  SHM:%s", nd->out_beam, nd->in_wfe);
            }

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-*.*s %-8s %-23.23s %-*.*s %s", id_w, id_w,
                         nd->id, kstr, mstr, bm_w, bm_w, nd->in_beam, arms);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select splitter / coronagraph / optic / ADC / static WFE");
        }
    }

    /* Section 4: Polychromatic Optical Beams & Flux Budget (fills lower viewport usefully) */
    if (n_beams > 0)
    {
        char sec[56];
        snprintf(sec, sizeof(sec), "OPTICAL BEAMS & SPECTRA (%d)", n_beams);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_title, pal);
        }
        lrow++;

        float src_tot = cacaosim_spec_total(&app->ctx.beams[0].spec);
        int   sp_w    = two_bcol ? 20 : 32;
        int   cw      = two_bcol ? ((w - 6) / 2) : (w - 4);
        ry            = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            for (int col = 0; col < (two_bcol ? 2 : 1); col++)
            {
                int cx = x + 2 + col * (cw + 2);
                cs_printf_at(&app->scr, cx, ry, cw, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-14s %-*s %-5s %-8s %s", "BEAM", sp_w, "0.4..2.4 um", "LAM",
                             "FLUX/s", "TPUT");
            }
        }
        lrow++;

        for (int r = 0; r < beam_rows; r++)
        {
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            for (int col = 0; col < (two_bcol ? 2 : 1); col++)
            {
                int bi = two_bcol ? (r + col * beam_rows) : r;
                if (bi >= n_beams)
                {
                    continue;
                }
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         cx = x + 2 + col * (cw + 2);
                float                       bt = cacaosim_spec_total(&bs->spec);
                float                       pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;
                char                        fl[16];
                cs_tui_fmt_flux(bt, fl, sizeof(fl));
                cs_printf_at(&app->scr, cx, ry, 14, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD, 1,
                             "%-14.14s", bs->name);
                cs_draw_spectrum32(&app->scr, cx + 15, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, cx + 16 + sp_w, ry, cw - 16 - sp_w, pal->fg_text,
                             pal->bg_panel, 0u, 1, "%.2f  %-8s %5.1f%%",
                             cs_tui_spec_mean_lambda(&bs->spec), fl, pc);
            }
        }
    }
}

