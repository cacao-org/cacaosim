// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_report.c
 * @brief   Top-level bench overview, hardware tables, and error panel renderer
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pupil/cacaosim_pupil.h"
#include "view/view_internal.h"

/**
 * count_shm_streams() - Tally expected vs currently materialized SHM streams for a bench DAG
 * @ev:        Active rendering environment supplying @check_shm and @shm_dir (non-NULL)
 * @ctx:       Analyzed optical bench context (non-NULL)
 * @out_live:  Output count of configured SHM endpoints currently present in MILK_SHM_DIR (non-NULL)
 * @out_total: Output count of all primary SHM endpoints referenced by @ctx (non-NULL)
 *
 * Role: Computes the aggregate "N/M SHM LIVE" vs "STANDBY" summary pill rendered at the top of
 * Panel 1.
 *
 * Rationale: Counts primary hardware-facing SHM interfaces (entrance pupil stream, DM actuator
 * command streams, static WFE SHM maps, non-FITS coronagraph SHM masks, and sensor camera output
 * streams) while excluding disk FITS mask paths (cacaosim_mask_is_fits_path()) and optional
 * external turbulence streams (in_wf, which may legitimately be absent in static calibration runs).
 */
static void count_shm_streams(
    const view_env_t           *ev,
    const cacaosim_bench_ctx_t *ctx,
    int                        *out_live,
    int                        *out_total)
{
    int live  = 0;
    int total = 0;

    if (ctx->cfg.in_pup[0] != '\0')
    {
        total++;
        live += shm_stream_exists(ev, ctx->cfg.in_pup);
    }
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind == CACAOSIM_NODE_DM && nd->cfg.in_cmd[0] != '\0')
        {
            total++;
            live += shm_stream_exists(ev, nd->cfg.in_cmd);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_WFE && nd->cfg.in_wfe[0] != '\0')
        {
            total++;
            live += shm_stream_exists(ev, nd->cfg.in_wfe);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
        {
            if (nd->cfg.in_cmd[0] != '\0')
            {
                total++;
                live += shm_stream_exists(ev, nd->cfg.in_cmd);
            }
            if (nd->cfg.out_state[0] != '\0')
            {
                total++;
                live += shm_stream_exists(ev, nd->cfg.out_state);
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            /* Only count coronagraph mask specifiers backed by SHM streams, skipping FITS files */
            const char *ms[6] = {
                nd->cfg.in_pup_amp, nd->cfg.in_pup_pha, nd->cfg.in_fpm_amp,
                nd->cfg.in_fpm_pha, nd->cfg.in_lyot,    nd->cfg.in_lyot_pha
            };
            for (int m = 0; m < 6; m++)
            {
                if (ms[m][0] != '\0' && !cacaosim_mask_is_fits_path(ms[m]))
                {
                    total++;
                    live += shm_stream_exists(ev, ms[m]);
                }
            }
        }
        else if (nd->cfg.kind >= CACAOSIM_NODE_PYRWFS &&
                 nd->cfg.kind <= CACAOSIM_NODE_FPCAM && nd->cfg.out_cam[0] != '\0')
        {
            total++;
            live += shm_stream_exists(ev, nd->cfg.out_cam);
        }
    }
    *out_live  = live;
    *out_total = total;
}

/**
 * init_view_env() - Resolve all terminal capabilities, theme pointers, width, and MILK_SHM_DIR
 * @ev:   Output per-render environment struct to populate (non-NULL)
 * @opts: Optional caller rendering options (NULL falls back to cacaosim_view_opts_defaults())
 * @fp:   Destination output stream (non-NULL)
 *
 * Role: Populates @ev in a single pass before any panel formatting begins, shared between normal
 * schematic rendering (cacaosim_bench_render()) and diagnostic error panels
 * (cacaosim_bench_render_error()).
 *
 * Rationale: Centralizing option normalization, theme bounds clamping, TTY/locale probing, and
 * MILK_SHM_DIR fallback ("/milk/shm") guarantees identical visual behavior across success and
 * failure code paths.
 */
static void init_view_env(
    view_env_t                 *ev,
    const cacaosim_view_opts_t *opts,
    FILE                       *fp)
{
    cacaosim_view_opts_t def;
    if (opts == NULL)
    {
        cacaosim_view_opts_defaults(&def);
        opts = &def;
    }
    int tidx = opts->theme;
    if (tidx < 0 || tidx >= CACAOSIM_THEME_COUNT)
    {
        tidx = CACAOSIM_THEME_DARK;
    }

    ev->fp        = fp;
    ev->theme_idx = tidx;
    ev->pal       = cacaosim_term_palette(tidx);
    ev->lvl       = resolve_color_level(opts, fp);
    ev->ascii     = resolve_ascii_mode(opts);
    ev->check_shm = opts->check_shm;
    ev->width     = resolve_panel_width(opts, fp);

    const char *sd = getenv("MILK_SHM_DIR");
    snprintf(ev->shm_dir, sizeof(ev->shm_dir), "%s",
             (sd != NULL && sd[0] != '\0') ? sd : "/milk/shm");
}

/**
 * compute_bench_scales() - Derive pupil-plane and representative focal-plane physical plate scales
 * @ctx:                Analyzed optical bench context (non-NULL)
 * @out_beam_px:        Output clear pupil diameter across the nwf grid [pixels] (non-NULL)
 * @out_pup_m_pix:      Output pupil spatial sampling [meters / pixel] (non-NULL)
 * @out_foc_ld_pix:     Output focal-plane angular sampling [lambda/D per pixel] (non-NULL)
 * @out_foc_arcsec_pix: Output on-sky focal plate scale [arcseconds / pixel] (non-NULL)
 * @out_ref_lam_um:     Output reference wavelength used for focal plate scale [um] (non-NULL)
 * @out_src:            Output short label naming the optical node that defined focal scale
 * @src_cap:            Capacity of @out_src in bytes
 *
 * Role: Computes the physical pupil and focal sampling metrics displayed in Panel 1 rows 3-4
 * ("Pupil Sc" and "Focal Sc").
 *
 * Rationale: Different optical propagators in cacaosim parameterize focal sampling differently:
 *   - Padded FFT modes (FPCAM FFT, Vortex/4QPM/Custom-FFT CORO, PYRWFS): 1 / (pup_diam * pad)
 *     lambda/D per pixel.
 *   - Soummer Matrix-DFT modes (FPCAM MFT, Custom-MFT CORO): 1 / pixscale_ld lambda/D per pixel.
 *   - Analytic Lyot/dimple MFT modes (CORO spot/dimple, ZWFS): focal mask diameter in lambda/D
 *     divided by n_mft grid samples.
 *   - Diffractive lenslet SHWFS: n_sub / pad_factor full-aperture lambda/D per pixel (= 1 / pad
 *     subaperture lambda/d_sub per pixel).
 * Scanning nodes in priority order (FPCAM -> CORO -> SHWFS -> PYRWFS -> ZWFS, with a 2x-padded FFT
 * fallback for mirror-only benches) surfaces the primary science or WFS plate scale and converts
 * lambda/D to sky arcseconds via (lambda / D_tel) * (180 * 3600 / pi = 206264.8062 arcsec/rad).
 */
static void compute_bench_scales(
    const cacaosim_bench_ctx_t *ctx,
    float                      *out_beam_px,
    float                      *out_pup_m_pix,
    float                      *out_foc_ld_pix,
    float                      *out_foc_arcsec_pix,
    float                      *out_ref_lam_um,
    char                       *out_src,
    size_t                      src_cap)
{
    float nwf_f     = (ctx->nwf > 0u) ? (float) ctx->nwf : 128.0f;
    float pdia      = (ctx->cfg.pup_diam > 0.05f) ? ctx->cfg.pup_diam : 1.0f;
    float tel_d     = (ctx->cfg.tel_diam_m > 0.05f) ? ctx->cfg.tel_diam_m : 8.2f;
    *out_beam_px    = pdia * nwf_f;
    *out_pup_m_pix  = tel_d / *out_beam_px;
    *out_foc_ld_pix = 1.0f / (pdia * 2.0f);
    *out_ref_lam_um = (ctx->cfg.ref_lambda > 0.1f) ? ctx->cfg.ref_lambda : 1.65f;
    snprintf(out_src, src_cap, "2xFFT");

    /* Select highest-priority focal-plane instrument present on the bench */
    static const cacaosim_node_kind_t prio[5] = {
        CACAOSIM_NODE_FPCAM, CACAOSIM_NODE_CORO,   CACAOSIM_NODE_SHWFS,
        CACAOSIM_NODE_PYRWFS, CACAOSIM_NODE_ZWFS
    };
    int found = 0;
    for (int p = 0; p < 5 && !found; p++)
    {
        for (uint32_t i = 0; i < ctx->n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &ctx->nodes[i].cfg;
            if (nd->kind != prio[p])
            {
                continue;
            }
            if (nd->kind == CACAOSIM_NODE_FPCAM)
            {
                *out_ref_lam_um = (nd->fpcam.lambda_um > 0.1f) ? nd->fpcam.lambda_um : 1.65f;
                if (nd->fpcam.prop_mode == CACAOSIM_FPCAM_PROP_FFT)
                {
                    float pad = (nd->fpcam.pad_factor >= 2u) ? (float) nd->fpcam.pad_factor : 2.0f;
                    *out_foc_ld_pix = 1.0f / (pdia * pad);
                }
                else
                {
                    float px = (nd->fpcam.pixscale_ld > 0.05f) ? nd->fpcam.pixscale_ld : 3.0f;
                    *out_foc_ld_pix = 1.0f / px;
                }
                snprintf(out_src, src_cap, "%s", nd->id);
                found = 1;
                break;
            }
            if (nd->kind == CACAOSIM_NODE_CORO)
            {
                *out_ref_lam_um = (nd->coro.lambda_um > 0.1f) ? nd->coro.lambda_um : 1.65f;
                if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
                {
                    float px = (nd->coro.fpm_pixscale_ld > 0.05f) ? nd->coro.fpm_pixscale_ld : 8.0f;
                    *out_foc_ld_pix = 1.0f / px;
                }
                else if (nd->coro.mode == CACAOSIM_CORO_VORTEX ||
                         nd->coro.mode == CACAOSIM_CORO_4QPM ||
                         nd->coro.mode == CACAOSIM_CORO_CUSTOM_FFT)
                {
                    float pad = (nd->coro.pad_factor >= 2u) ? (float) nd->coro.pad_factor : 4.0f;
                    *out_foc_ld_pix = 1.0f / (pdia * pad);
                }
                else
                {
                    float r_ld = (nd->coro.fpm_rad_ld > 0.1f) ? nd->coro.fpm_rad_ld : 2.5f;
                    float nmft = (nd->coro.n_mft >= 8u) ? (float) nd->coro.n_mft : 32.0f;
                    *out_foc_ld_pix = (2.4f * r_ld) / nmft;
                }
                snprintf(out_src, src_cap, "%s", nd->id);
                found = 1;
                break;
            }
            if (nd->kind == CACAOSIM_NODE_SHWFS)
            {
                float nsub      = (nd->shwfs.n_sub >= 1u) ? (float) nd->shwfs.n_sub : 16.0f;
                float pad       = (nd->shwfs.pad_factor >= 1u) ? (float) nd->shwfs.pad_factor
                                                               : 2.0f;
                *out_ref_lam_um = (nd->shwfs.lambda_um > 0.1f) ? nd->shwfs.lambda_um : 0.75f;
                *out_foc_ld_pix = nsub / pad;
                snprintf(out_src, src_cap, "%s", nd->id);
                found = 1;
                break;
            }
            if (nd->kind == CACAOSIM_NODE_PYRWFS)
            {
                float pad       = (nd->pyrwfs.pad_factor >= 2u) ? (float) nd->pyrwfs.pad_factor
                                                                : 2.0f;
                *out_ref_lam_um = (nd->pyrwfs.lambda_um > 0.1f) ? nd->pyrwfs.lambda_um : 0.75f;
                *out_foc_ld_pix = 1.0f / (pdia * pad);
                snprintf(out_src, src_cap, "%s", nd->id);
                found = 1;
                break;
            }
            if (nd->kind == CACAOSIM_NODE_ZWFS)
            {
                float d_ld      = (nd->zwfs.dimple_ld > 0.1f) ? nd->zwfs.dimple_ld : 1.06f;
                float nmft      = (nd->zwfs.n_mft >= 8u) ? (float) nd->zwfs.n_mft : 32.0f;
                *out_ref_lam_um = (nd->zwfs.lambda_um > 0.1f) ? nd->zwfs.lambda_um : 0.85f;
                *out_foc_ld_pix = (1.2f * d_ld) / nmft;
                snprintf(out_src, src_cap, "%s", nd->id);
                found = 1;
                break;
            }
        }
    }
    /* Convert diffraction units [lambda/D] to sky angle [arcsec] via 206264.8062 arcsec/radian */
    *out_foc_arcsec_pix = *out_foc_ld_pix * (*out_ref_lam_um * 1.0e-6f / tel_d) * 206264.8062f;
}

/**
 * cacaosim_bench_render() - Render an analyzed or initialized optical bench DAG to a FILE stream
 * @ctx:         Analyzed or initialized optical bench context (safe no-op if NULL)
 * @source_path: Optional .bench configuration file path displayed in Panel 1 and workflow footer
 * @opts:        Optional rendering options (NULL uses cacaosim_view_opts_defaults())
 * @fp:          Destination output stream (safe no-op if NULL)
 *
 * Role: Top-level layout orchestrator emitting up to four sequential visual blocks to @fp:
 *   1. Panel 1 (Bench Overview, 16x16 Pupil Thumbnail, Physical Scales & 32-bin Star Spectrum).
 *   2. Panel 2 (2D Branching Optical Path & Light-Splitting Schematic via render_beam_subtree()).
 *   3. Panel 3 (Optional Hardware & Photon-Budget Tables for DMs/TTMs, Sensors, and Splitters/
 *      Coronagraphs/Static WFE when opts->show_tables != 0).
 *   4. Workflow Footer (Optional one-line CLI edit/deploy hint when opts->show_footer != 0).
 *
 * Rationale: Structuring the output into vertically stacked, self-contained cards -- overview
 * physics at the top, spatial/spectral signal flow in the middle, and dense tabular parameters at
 * the bottom -- lets operators grasp topology in 2 seconds (--compact) or audit full DAC/ZOH/RON
 * hardware budgets without horizontal scrolling.
 */
void cacaosim_bench_render(
    const cacaosim_bench_ctx_t *ctx,
    const char                 *source_path,
    const cacaosim_view_opts_t *opts,
    FILE                       *fp)
{
    if (ctx == NULL || fp == NULL)
    {
        return;
    }

    cacaosim_view_opts_t def;
    if (opts == NULL)
    {
        cacaosim_view_opts_defaults(&def);
        opts = &def;
    }

    view_env_t ev;
    init_view_env(&ev, opts, fp);

    /* Generate a 16x16 anti-aliased pupil miniature for Panel 1; clamp thin spider widths
     * (< 4% of pupil diameter) up to 0.04 so ~1%-wide spiders remain visible at 16x16 sampling */
    float                pup16[256] = { 0 };
    cacaosim_pupil_cfg_t pcfg       = {
        .nwf           = 16,
        .pup_diam      = ctx->cfg.pup_diam,
        .cobs          = ctx->cfg.cobs,
        .nspider       = ctx->cfg.nspider,
        .spider_w      = (ctx->cfg.spider_w > 0.0f && ctx->cfg.spider_w < 0.04f)
                             ? 0.04f
                             : ctx->cfg.spider_w,
        .spider_deg    = ctx->cfg.spider_deg,
        .spider_offset = ctx->cfg.spider_offset,
    };
    cacaosim_make_pupil(&pcfg, pup16);

    /* Compute entrance total flux [ph/s] and peak bin density for downstream normalization */
    float src_tot  = cacaosim_spec_total(&ctx->beams[0].spec);
    float src_peak = 0.0f;
    for (int b = 0; b < CACAOSIM_NSPEC; b++)
    {
        if (ctx->beams[0].spec.ph_s[b] > src_peak)
        {
            src_peak = ctx->beams[0].spec.ph_s[b];
        }
    }

    int shm_live  = 0;
    int shm_total = 0;
    count_shm_streams(&ev, ctx, &shm_live, &shm_total);

    float beam_px = 0.0f, pup_m_pix = 0.0f, foc_ld_pix = 0.0f;
    float foc_arcsec_pix = 0.0f, foc_lam_um = 1.65f;
    char  foc_src[32] = "";
    compute_bench_scales(ctx, &beam_px, &pup_m_pix, &foc_ld_pix, &foc_arcsec_pix, &foc_lam_um,
                         foc_src, sizeof(foc_src));

    /* -- Panel 1: Optical Bench Overview + 2D Pupil Preview + Star Spectrum -- */
    char hdr_title[128];
    snprintf(hdr_title, sizeof(hdr_title), "CACAOSIM OPTICAL BENCH : %s", ctx->cfg.name);
    panel_top(&ev, hdr_title, ev.pal->fg_title, ev.pal->fg_title);

    const char *sep = ev.ascii ? " | " : " │ ";
    for (int r = 0; r < 10; r++)
    {
        sbuf_t ln;
        sb_init(&ln);
        sb_puts(&ln, " ");
        /* Left 16-col pane: rows 0..7 show 16x16 pupil half-blocks; rows 8..9 show grid/beam px */
        if (r < 8)
        {
            sb_pupil_mini_row(&ln, &ev, pup16, r);
        }
        else if (r == 8)
        {
            char ptag[20];
            snprintf(ptag, sizeof(ptag), "%ux%u pix", ctx->nwf, ctx->nwf);
            sb_fg(&ln, ev.lvl, ev.pal->fg_stream);
            sb_printf(&ln, "%-16.16s", ptag);
        }
        else
        {
            char btag[20];
            snprintf(btag, sizeof(btag), "Beam %.1f pix", beam_px);
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_printf(&ln, "%-16.16s", btag);
        }
        sb_fg(&ln, ev.lvl, ev.pal->fg_dim);
        sb_puts(&ln, ev.ascii ? " | " : " │ ");
        sb_rst(&ln, ev.lvl);

        /* Right metadata pane: status pills, scales, clock, photometry & 32-bin spectrum */
        if (r == 0)
        {
            sb_pill(&ln, ev.lvl, ev.pal->fg_active,
                    ev.ascii ? "* VALID DAG" : "● VALID DAG");
            sb_puts(&ln, " ");
            if (ev.check_shm)
            {
                char sbadge[560];
                if (shm_live > 0)
                {
                    snprintf(sbadge, sizeof(sbadge), "%s %d/%d SHM LIVE",
                             ev.ascii ? "*" : "●", shm_live, shm_total);
                    sb_pill(&ln, ev.lvl, ev.pal->fg_stream, sbadge);
                }
                else
                {
                    snprintf(sbadge, sizeof(sbadge), "%s STANDBY (%s)",
                             ev.ascii ? "o" : "○", ev.shm_dir);
                    sb_soft_pill(&ln, ev.lvl, ev.pal->bg_panel, ev.pal->fg_muted, sbadge);
                }
                sb_puts(&ln, " ");
            }
            sb_soft_pill(&ln, ev.lvl, ev.pal->bg_panel, ev.pal->fg_fps,
                         ctx->use_cuda ? "CUDA GPU" : "CPU SIMD");
        }
        else if (r == 1)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Config   : ");
            sb_fg(&ln, ev.lvl, ev.pal->fg_bright);
            sb_puts(&ln, (source_path && source_path[0]) ? source_path : "(in-memory .bench)");
        }
        else if (r == 2)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Telescope: ");
            sb_fg(&ln, ev.lvl, ev.pal->fg_text);
            sb_printf(&ln, "D=%.2f m%scobs=%.0f%%%s%d spiders (%.0f%s)%sgrid %ux%u pix",
                      ctx->cfg.tel_diam_m, sep, 100.0f * ctx->cfg.cobs, sep, ctx->cfg.nspider,
                      ctx->cfg.spider_deg, ev.ascii ? "deg" : "°", sep, ctx->nwf, ctx->nwf);
        }
        else if (r == 3)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Pupil Sc : ");
            sb_fg(&ln, ev.lvl, ev.pal->fg_text);
            sb_printf(&ln, "Array %ux%u pix%sBeam %.1f pix (%.1f%%)%s", ctx->nwf, ctx->nwf, sep,
                      beam_px, 100.0f * ctx->cfg.pup_diam, sep);
            sb_bold(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_stream);
            sb_printf(&ln, "%.4f m/pix", pup_m_pix);
            sb_rst(&ln, ev.lvl);
        }
        else if (r == 4)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Focal Sc : ");
            sb_bold(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_accent);
            sb_printf(&ln, "%.3f l/D per pix", foc_ld_pix);
            sb_rst(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_printf(&ln, " (%s)%sSky ", foc_src, sep);
            sb_fg(&ln, ev.lvl, ev.pal->fg_text);
            sb_printf(&ln, "%.4f arcsec/pix", foc_arcsec_pix);
            sb_fg(&ln, ev.lvl, ev.pal->fg_dim);
            sb_printf(&ln, " @ %.2f um", foc_lam_um);
        }
        else if (r == 5)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Clock/In : ");
            sb_bold(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_accent);
            if (ctx->eff_oversample > 1u)
            {
                sb_printf(&ln, "%.1f Hz x%u", ctx->cfg.master_hz, ctx->eff_oversample);
            }
            else
            {
                sb_printf(&ln, "%.1f Hz", ctx->cfg.master_hz);
            }
            sb_rst(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            if (ctx->eff_oversample > 1u)
            {
                sb_printf(&ln, " (%.1fkHz, dt=%.0f us)%swf=", ctx->eff_master_hz * 1.0e-3f,
                          ctx->dt_master_s * 1.0e6f, sep);
            }
            else
            {
                sb_printf(&ln, " (dt=%.0f us)%swf=", ctx->dt_master_s * 1.0e6f, sep);
            }
            sb_stream_tag(&ln, &ev, ctx->cfg.in_wf);
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "  pup=");
            sb_stream_tag(&ln, &ev, ctx->cfg.in_pup);
        }
        else if (r == 6)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Star     : ");
            sb_fg(&ln, ev.lvl, ev.pal->fg_text);
            sb_printf(&ln, "mV=%.2f mag%sTeff=%.0f K (%s-type)%sT_tel=%.0f%%",
                      ctx->cfg.star_mag, sep, ctx->cfg.star_teff,
                      spectral_type_hint(ctx->cfg.star_teff), sep, 100.0f * ctx->cfg.tput_tel);
        }
        else if (r == 7)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Photons  : ");
            sb_bold(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_bright);
            sb_printf(&ln, "%.3e ph/s", src_tot);
            sb_rst(&ln, ev.lvl);
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_printf(&ln, "  (%u DMs/TTMs, %u sensors, %u beams)", ctx->n_dms, ctx->n_sensors,
                      ctx->n_beams);
        }
        else if (r == 8)
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_muted);
            sb_puts(&ln, "Spectrum : ");
            sb_spectrum_bar(&ln, &ev, &ctx->beams[0].spec, src_peak, 32);
            sb_fg(&ln, ev.lvl, ev.pal->fg_dim);
            sb_puts(&ln, " 0.4..2.4um");
        }
        else
        {
            sb_fg(&ln, ev.lvl, ev.pal->fg_dim);
            sb_printf(&ln, "        %s:  0.4    0.8     1.2     1.6     2.0    2.4 um",
                      ev.ascii ? "L" : "λ");
        }
        panel_row(&ev, ev.pal->fg_title, ln.data);
    }
    panel_bot(&ev, ev.pal->fg_title);

    /* -- Panel 2: 2D Branching Optical Path & Light-Splitting Schematic -- */
    panel_top(&ev, "OPTICAL PATH & LIGHT-SPLITTING SCHEMATIC", ev.pal->fg_conn, ev.pal->fg_fps);

    {
        /* Entrance atmosphere + telescope aperture root node feeding beams[0] */
        sbuf_t ent;
        sb_init(&ent);
        sb_fg(&ent, ev.lvl, ev.pal->fg_conn);
        sb_puts(&ent, ev.ascii ? "  +-- " : "  ╭── ");
        sb_soft_pill(&ent, ev.lvl, ev.pal->bg_panel, ev.pal->fg_title, "ATM + TELESCOPE");
        sb_puts(&ent, "  wf: ");
        sb_stream_tag(&ent, &ev, ctx->cfg.in_wf);
        sb_fg(&ent, ev.lvl, ev.pal->fg_dim);
        sb_printf(&ent, " (%s)  pup: ", (ctx->cfg.wf_unit == 1) ? "phase rad" : "OPD um");
        sb_stream_tag(&ent, &ev, ctx->cfg.in_pup);
        if (ctx->cfg.in_ncpa[0] != '\0')
        {
            sb_fg(&ent, ev.lvl, ev.pal->fg_dim);
            sb_puts(&ent, "  ncpa: ");
            sb_stream_tag(&ent, &ev, ctx->cfg.in_ncpa);
        }
        panel_row(&ev, ev.pal->fg_conn, ent.data);

        sbuf_t b0;
        sb_init(&b0);
        sb_fg(&b0, ev.lvl, ev.pal->fg_conn);
        sb_puts(&b0, ev.ascii ? "  |   beam " : "  │   beam ");
        sb_bold(&b0, ev.lvl);
        sb_fg(&b0, ev.lvl, ev.pal->fg_accent);
        sb_puts(&b0, ctx->beams[0].name);
        sb_rst(&b0, ev.lvl);
        sb_fg(&b0, ev.lvl, ev.pal->fg_dim);
        sb_printf(&b0, " (100.0%%, %.2e ph/s)  ", src_tot);
        sb_spectrum_bar(&b0, &ev, &ctx->beams[0].spec, src_peak, 24);
        panel_row(&ev, ev.pal->fg_conn, b0.data);

        uint8_t visited_beam[CACAOSIM_BENCH_MAX_BEAMS] = { 0 };
        render_beam_subtree(&ev, ctx, 0, "  ", src_tot, src_peak, visited_beam, 0);
    }
    panel_bot(&ev, ev.pal->fg_conn);

    /* -- Panel 3: Active Mirrors & Wavefront Sensors / Science Cameras -- */
    if (opts->show_tables)
    {
        if (ctx->n_dms > 0)
        {
            panel_top(&ev, "ACTIVE MIRRORS (DM / TTM)", ev.pal->fg_conn, ev.pal->fg_fps);

            sbuf_t th;
            sb_init(&th);
            sb_bold(&th, ev.lvl);
            sb_fg(&th, ev.lvl, ev.pal->fg_muted);
            sb_printf(&th, " %-2s %-10s %-5s %-21s %-14s %-7s %-8s %-5s %s", "#", "ID", "Kind",
                      "Optical Beam Path", "Command SHM", "Grid", "Stroke", "DAC", "ZOH / Delay");
            sb_rst(&th, ev.lvl);
            panel_row(&ev, ev.pal->fg_conn, th.data);
            panel_sep(&ev, ev.pal->fg_dim);

            for (uint32_t d = 0; d < ctx->n_dms; d++)
            {
                const cacaosim_bench_node_t *nd    = &ctx->nodes[ctx->dm_node_idx[d]];
                int                          is_tt = (nd->cfg.dm.dm_mode == 1);
                char                         bpath[64];
                char                         grid[24];
                char                         stroke[24];
                char                         dac[16];
                char                         dyn[48];

                snprintf(bpath, sizeof(bpath), "%s%s%s", nd->cfg.in_beam,
                         ev.ascii ? "->" : "→", nd->cfg.out_beam);
                snprintf(grid, sizeof(grid), "%ux%u", nd->cfg.dm.nact_x, nd->cfg.dm.nact_y);
                snprintf(stroke, sizeof(stroke), "%s%.1fum", ev.ascii ? "+-" : "±",
                         nd->cfg.dm.max_stroke);
                if (nd->cfg.dm.dac_bits > 0)
                {
                    snprintf(dac, sizeof(dac), "%db", nd->cfg.dm.dac_bits);
                }
                else
                {
                    snprintf(dac, sizeof(dac), "f32");
                }
                char dly_s[24];
                if (nd->cfg.dm.delay_sec > 0.0f)
                {
                    snprintf(dly_s, sizeof(dly_s), "%.0fus", nd->cfg.dm.delay_sec * 1.0e6f);
                }
                else
                {
                    snprintf(dly_s, sizeof(dly_s), "%.1ffr", nd->cfg.dm.delay_frames);
                }
                if (nd->cfg.dm.dyn_mode == 1)
                {
                    snprintf(dyn, sizeof(dyn), "RC %.0fus, %s", nd->cfg.dm.tau_sec * 1.0e6f,
                             dly_s);
                }
                else if (nd->cfg.dm.dyn_mode == 2)
                {
                    snprintf(dyn, sizeof(dyn), "2nd %.0fHz, %s", nd->cfg.dm.f0_hz, dly_s);
                }
                else if (nd->cfg.dm.dyn_mode == 3)
                {
                    snprintf(dyn, sizeof(dyn), "plate %.0fHz, %s", nd->cfg.dm.f0_hz, dly_s);
                }
                else
                {
                    snprintf(dyn, sizeof(dyn), "inst, %s", dly_s);
                }

                sbuf_t rline;
                sb_init(&rline);
                sb_fg(&rline, ev.lvl, ev.pal->fg_dim);
                sb_printf(&rline, " %-2u ", d);
                sb_bold(&rline, ev.lvl);
                sb_fg(&rline, ev.lvl, ev.pal->fg_bright);
                sb_pad_col(&rline, nd->cfg.id, 11);
                sb_rst(&rline, ev.lvl);
                sb_fg(&rline, ev.lvl, is_tt ? ev.pal->fg_proc : ev.pal->fg_fps);
                sb_pad_col(&rline, is_tt ? "TTM" : "DM", 6);
                sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                sb_pad_col(&rline, bpath, 22);

                /* Measure visible columns before/after sb_stream_tag() to pad exactly to col 15 */
                int c0 = vis_cols(rline.data);
                sb_stream_tag(&rline, &ev, nd->cfg.in_cmd);
                int c1 = vis_cols(rline.data);
                for (int sp = c1 - c0; sp < 15; sp++)
                {
                    sb_puts(&rline, " ");
                }

                sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                sb_pad_col(&rline, grid, 8);
                sb_pad_col(&rline, stroke, 9);
                sb_pad_col(&rline, dac, 6);
                sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                sb_puts(&rline, dyn);
                panel_row(&ev, ev.pal->fg_conn, rline.data);
            }
            panel_bot(&ev, ev.pal->fg_conn);
        }

        if (ctx->n_sensors > 0)
        {
            panel_top(&ev, "WAVEFRONT SENSORS & SCIENCE CAMERAS", ev.pal->fg_conn,
                      ev.pal->fg_active);

            sbuf_t th;
            sb_init(&th);
            sb_bold(&th, ev.lvl);
            sb_fg(&th, ev.lvl, ev.pal->fg_muted);
            sb_printf(&th, " %-2s %-9s %-6s %-12s %-14s %-7s %-9s %-10s %-8s %s", "#", "ID",
                      "Type", "Beam", "Output SHM", "Size", "Band [um]", "Rate", "Ph/Fr",
                      "RON / Mode");
            sb_rst(&th, ev.lvl);
            panel_row(&ev, ev.pal->fg_conn, th.data);
            panel_sep(&ev, ev.pal->fg_dim);

            for (uint32_t s = 0; s < ctx->n_sensors; s++)
            {
                const cacaosim_bench_node_t *nd   = &ctx->nodes[ctx->sensor_node_idx[s]];
                const char                  *ks   = "CAM";
                float                        ron  = 0.5f;
                cs_rgb_t                     kcol = ev.pal->fg_active;

                if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
                {
                    ks  = "PYRWFS";
                    ron = nd->cfg.pyrwfs.det.ron_e;
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
                {
                    ks  = "SHWFS";
                    ron = nd->cfg.shwfs.det.ron_e;
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
                {
                    ks   = "ZWFS";
                    ron  = nd->cfg.zwfs.det.ron_e;
                    kcol = ev.pal->fg_proc;
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
                {
                    ks   = "FPCAM";
                    ron  = nd->cfg.fpcam.det.ron_e;
                    kcol = ev.pal->fg_accent;
                }

                /* Classify detector SNR regime assuming ~25% effective illuminated pixel fill:
                 * Shot-limited if Poisson noise > 2*RON, Mixed if N_ph > RON^2, else RON-limited */
                float m_hz   = (ctx->eff_master_hz > 0.1f) ? ctx->eff_master_hz
                                                           : ctx->cfg.master_hz;
                float hz     = (nd->eff_navg > 0) ? (m_hz / (float) nd->eff_navg) : 0.0f;
                float bw     = (nd->cfg.bw_frac > 0.0f) ? nd->cfg.bw_frac : 0.0f;
                int   nch    = (nd->eff_nlam >= 1) ? nd->eff_nlam : 1;
                float ph_pix = nd->eff_flux_ph /
                               (float) ((nd->ncam > 0) ? (nd->ncam * nd->ncam / 4u + 1u) : 256u);
                const char *reg_lbl = (sqrtf(ph_pix) > 2.0f * ron) ? "Shot"
                                                                   : ((ph_pix > ron * ron)
                                                                          ? "Mixed"
                                                                          : "RON");

                char sz_s[20];
                char bd_s[24];
                char rt_s[24];
                char rn_s[32];
                snprintf(sz_s, sizeof(sz_s), "%ux%u", nd->ncam, nd->ncam);
                snprintf(bd_s, sizeof(bd_s), "%.2f%s%.2f", nd->eff_lambda_um,
                         ev.ascii ? "+-" : "±", 0.5f * bw * nd->eff_lambda_um);
                if (nd->eff_navg > 1u)
                {
                    snprintf(rt_s, sizeof(rt_s), "%.0fHz(/%u)", hz, nd->eff_navg);
                }
                else
                {
                    snprintf(rt_s, sizeof(rt_s), "%.0fHz", hz);
                }
                snprintf(rn_s, sizeof(rn_s), "%.1fe %s %dch", ron, reg_lbl, nch);

                sbuf_t rline;
                sb_init(&rline);
                sb_fg(&rline, ev.lvl, ev.pal->fg_dim);
                sb_printf(&rline, " %-2u ", s);
                sb_bold(&rline, ev.lvl);
                sb_fg(&rline, ev.lvl, ev.pal->fg_bright);
                sb_pad_col(&rline, nd->cfg.id, 10);
                sb_rst(&rline, ev.lvl);
                sb_fg(&rline, ev.lvl, kcol);
                sb_pad_col(&rline, ks, 7);
                sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                sb_pad_col(&rline, nd->cfg.in_beam, 13);

                int c0 = vis_cols(rline.data);
                sb_stream_tag(&rline, &ev, nd->cfg.out_cam);
                int c1 = vis_cols(rline.data);
                for (int sp = c1 - c0; sp < 15; sp++)
                {
                    sb_puts(&rline, " ");
                }

                sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                sb_pad_col(&rline, sz_s, 8);
                sb_fg(&rline, ev.lvl, lambda_color(&ev, nd->eff_lambda_um));
                sb_pad_col(&rline, bd_s, 10);
                sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                sb_pad_col(&rline, rt_s, 11);
                sb_fg(&rline, ev.lvl, ev.pal->fg_bright);
                sb_printf(&rline, "%-8.2e ", nd->eff_flux_ph);
                sb_fg(&rline, ev.lvl,
                      (strcmp(reg_lbl, "Shot") == 0) ? ev.pal->fg_active : ev.pal->fg_warn);
                sb_puts(&rline, rn_s);
                panel_row(&ev, ev.pal->fg_conn, rline.data);
            }
            panel_bot(&ev, ev.pal->fg_conn);
        }

        uint32_t n_aux = 0;
        for (uint32_t i = 0; i < ctx->n_nodes; i++)
        {
            cacaosim_node_kind_t k = ctx->nodes[i].cfg.kind;
            if (k == CACAOSIM_NODE_SPLITTER || k == CACAOSIM_NODE_CORO || k == CACAOSIM_NODE_WFE ||
                k == CACAOSIM_NODE_ADC || k == CACAOSIM_NODE_OPTIC)
            {
                n_aux++;
            }
        }
        if (n_aux > 0)
        {
            panel_top(&ev, "ADC, OPTICS, BEAMSPLITTERS, CORONAGRAPHS & STATIC WFE", ev.pal->fg_conn,
                      ev.pal->fg_proc);

            sbuf_t th;
            sb_init(&th);
            sb_bold(&th, ev.lvl);
            sb_fg(&th, ev.lvl, ev.pal->fg_muted);
            sb_printf(&th, " %-2s %-11s %-8s %-25s %-12s %s", "#", "ID", "Kind",
                      "Mode / Optical Spec", "In Beam", "Output Arms / SHM / Masks");
            sb_rst(&th, ev.lvl);
            panel_row(&ev, ev.pal->fg_conn, th.data);
            panel_sep(&ev, ev.pal->fg_dim);

            uint32_t aidx = 0;
            for (uint32_t i = 0; i < ctx->n_nodes; i++)
            {
                const cacaosim_bench_node_t *nd = &ctx->nodes[i];
                if (nd->cfg.kind != CACAOSIM_NODE_SPLITTER &&
                    nd->cfg.kind != CACAOSIM_NODE_CORO && nd->cfg.kind != CACAOSIM_NODE_WFE &&
                    nd->cfg.kind != CACAOSIM_NODE_ADC && nd->cfg.kind != CACAOSIM_NODE_OPTIC)
                {
                    continue;
                }

                sbuf_t rline;
                sb_init(&rline);
                sb_fg(&rline, ev.lvl, ev.pal->fg_dim);
                sb_printf(&rline, " %-2u ", aidx++);
                sb_bold(&rline, ev.lvl);
                sb_fg(&rline, ev.lvl, ev.pal->fg_bright);
                sb_pad_col(&rline, nd->cfg.id, 12);
                sb_rst(&rline, ev.lvl);

                char mspec[32] = "";
                if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
                {
                    sb_fg(&rline, ev.lvl, ev.pal->fg_warn);
                    sb_pad_col(&rline, "SPLITTER", 9);
                    if (nd->cfg.split.mode == CACAOSIM_SPLIT_GRAY)
                    {
                        snprintf(mspec, sizeof(mspec), "gray R=%.0f%% T=%.0f%%",
                                 100.0f * nd->cfg.split.r_gray, 100.0f * nd->cfg.split.t_gray);
                    }
                    else
                    {
                        const char *sm = (nd->cfg.split.mode == CACAOSIM_SPLIT_DICHROIC_BP)
                                             ? "BP"
                                             : ((nd->cfg.split.mode == CACAOSIM_SPLIT_DICHROIC_SP)
                                                    ? "SP"
                                                    : "LP");
                        snprintf(mspec, sizeof(mspec), "dichroic %s %.2fum", sm,
                                 nd->cfg.split.lambda_cut);
                    }
                    sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                    sb_pad_col(&rline, mspec, 26);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                    sb_pad_col(&rline, nd->cfg.in_beam, 13);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                    sb_printf(&rline, "R:%s  T:%s", nd->cfg.out_refl, nd->cfg.out_trans);
                    if (nd->cfg.trans_optic.enabled)
                    {
                        sb_printf(&rline, "  sub:%s",
                                  cacaosim_optic_preset_name(nd->cfg.trans_optic.preset));
                    }
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
                {
                    sb_fg(&rline, ev.lvl, ev.pal->fg_proc);
                    sb_pad_col(&rline, "CORO", 9);
                    if (nd->cfg.coro.nlambda > 1)
                    {
                        snprintf(mspec, sizeof(mspec), "%s %dch %.2fu",
                                 coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.nlambda,
                                 nd->cfg.coro.lambda_um);
                    }
                    else
                    {
                        snprintf(mspec, sizeof(mspec), "%s %.2fum",
                                 coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.lambda_um);
                    }
                    sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                    sb_pad_col(&rline, mspec, 26);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                    sb_pad_col(&rline, nd->cfg.in_beam, 13);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                    int n_m = (nd->cfg.in_pup_amp[0] != '\0') + (nd->cfg.in_pup_pha[0] != '\0') +
                              (nd->cfg.in_fpm_amp[0] != '\0') + (nd->cfg.in_fpm_pha[0] != '\0') +
                              (nd->cfg.in_lyot[0] != '\0') + (nd->cfg.in_lyot_pha[0] != '\0');
                    if (nd->cfg.out_lowfs[0] != '\0')
                    {
                        if (nd->cfg.coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL)
                        {
                            sb_printf(&rline, "Sci:%s  LOWFS:%s (lyot_refl)", nd->cfg.out_beam,
                                      nd->cfg.out_lowfs);
                        }
                        else
                        {
                            float ap = (nd->cfg.coro.lowfs_pup_diam > 0.0f)
                                           ? nd->cfg.coro.lowfs_pup_diam
                                           : 1.0f;
                            sb_printf(&rline, "Sci:%s  LOWFS:%s (fpm_refl, %.2fD)",
                                      nd->cfg.out_beam, nd->cfg.out_lowfs, ap);
                        }
                    }
                    else
                    {
                        sb_printf(&rline, "Sci:%s", nd->cfg.out_beam);
                    }
                    if (n_m > 0)
                    {
                        sb_fg(&rline, ev.lvl, ev.pal->fg_stream);
                        sb_printf(&rline, " +%dM", n_m);
                    }
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
                {
                    sb_fg(&rline, ev.lvl, ev.pal->fg_stream);
                    sb_pad_col(&rline, "ADC", 9);
                    snprintf(mspec, sizeof(mspec), "%s %s(%s)",
                             cacaosim_adc_preset_name(nd->cfg.adc.preset),
                             cacaosim_adc_mode_name(nd->cfg.adc.mode),
                             cacaosim_adc_opt_band_name(nd->cfg.adc.opt_band));
                    sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                    sb_pad_col(&rline, mspec, 26);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                    sb_pad_col(&rline, nd->cfg.in_beam, 13);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                    sb_printf(&rline, "Out:%s  res(H)=%.2fmas", nd->cfg.out_beam,
                              nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_RES_H]);
                    if (nd->cfg.out_state[0] != '\0')
                    {
                        sb_puts(&rline, "  SHM:");
                        sb_stream_tag(&rline, &ev, nd->cfg.out_state);
                    }
                }
                else if (nd->cfg.kind == CACAOSIM_NODE_OPTIC)
                {
                    sb_fg(&rline, ev.lvl,
                          nd->cfg.optic.enabled ? ev.pal->fg_proc : ev.pal->fg_dim);
                    sb_pad_col(&rline, "OPTIC", 9);
                    snprintf(mspec, sizeof(mspec), "%s [%s]",
                             cacaosim_optic_preset_name(nd->cfg.optic.preset),
                             nd->cfg.optic.enabled ? "IN" : "OUT");
                    sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                    sb_pad_col(&rline, mspec, 26);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                    sb_pad_col(&rline, nd->cfg.in_beam, 13);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                    if (nd->cfg.optic.enabled)
                    {
                        double sp_mas = cacaosim_disp_band_span_mas(
                            &nd->optic_ctx.cached_optic_disp, 0.75, 1.65);
                        double z4_nm = cacaosim_disp_zern_span_nm(&nd->optic_ctx.cached_optic_disp,
                                                                  0, 0.75, 1.65);
                        sb_printf(&rline, "Out:%s  %.1fmas dZ4=%.1fnm", nd->cfg.out_beam, sp_mas,
                                  z4_nm);
                    }
                    else
                    {
                        sb_printf(&rline, "Out:%s  bypass", nd->cfg.out_beam);
                    }
                }
                else
                {
                    sb_fg(&rline, ev.lvl, ev.pal->fg_warn);
                    sb_pad_col(&rline, "WFE", 9);
                    if (fabsf(nd->cfg.wfe_defocus_nm) > 1.0e-3f && nd->cfg.wfe_rms_nm <= 1.0e-3f)
                    {
                        snprintf(mspec, sizeof(mspec), "OPD [m] Z4=%+.0fnm x%.2f",
                                 nd->cfg.wfe_defocus_nm, nd->cfg.wfe_gain);
                    }
                    else
                    {
                        snprintf(mspec, sizeof(mspec), "OPD [m] %.0fnm x%.2f", nd->cfg.wfe_rms_nm,
                                 nd->cfg.wfe_gain);
                    }
                    sb_fg(&rline, ev.lvl, ev.pal->fg_text);
                    sb_pad_col(&rline, mspec, 26);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_accent);
                    sb_pad_col(&rline, nd->cfg.in_beam, 13);
                    sb_fg(&rline, ev.lvl, ev.pal->fg_muted);
                    sb_printf(&rline, "Out:%s  SHM:", nd->cfg.out_beam);
                    sb_stream_tag(&rline, &ev, nd->cfg.in_wfe);
                }
                panel_row(&ev, ev.pal->fg_conn, rline.data);
            }
            panel_bot(&ev, ev.pal->fg_conn);
        }
    }

    /* -- Workflow Footer -- */
    if (opts->show_footer)
    {
        const char *p = (source_path && source_path[0]) ? source_path : "<file.bench>";
        sbuf_t      f1;
        sb_init(&f1);
        sb_fg(&f1, ev.lvl, ev.pal->fg_dim);
        sb_puts(&f1, "  Workflow: ");
        sb_fg(&f1, ev.lvl, ev.pal->fg_fps);
        sb_printf(&f1, "cacaosim-bench-view -i %s", p);
        sb_fg(&f1, ev.lvl, ev.pal->fg_dim);
        sb_puts(&f1, " (edit+TUI)  |  ");
        sb_fg(&f1, ev.lvl, ev.pal->fg_active);
        sb_printf(&f1, "cacaosim-bench start --config %s --atmturb", p);
        sb_rst(&f1, ev.lvl);
        fprintf(fp, "%s\n", f1.data);
    }
}

/**
 * cacaosim_bench_render_error() - Render a milk-styled .bench configuration error diagnostic panel
 * @source_path: Optional path to the .bench file being parsed or validated (NULL/"" safe)
 * @partial_cfg: Optional partially parsed bench configuration (NULL when file I/O or INI syntax
 *               parsing failed before DAG analysis)
 * @err_msg:     Syntax or topological DAG validation diagnostic message (NULL/"" safe)
 * @opts:        Optional rendering options (NULL uses cacaosim_view_opts_defaults())
 * @fp:          Destination output stream (safe no-op if NULL)
 *
 * Role: Emits a bordered error card showing the failed file path, specific parser/DAG error text,
 * and (when INI parsing succeeded but topological analysis failed, @partial_cfg != NULL) a compact
 * table of every parsed node's input/output beam identifiers.
 *
 * Rationale: In --watch live-reload workflows, saving a mid-edit .bench file temporarily breaks
 * beam names. Displaying the partial beam wiring table inside a fixed-width panel keeps the
 * screen visually stable and immediately shows which upstream/downstream beam identifier failed to
 * match.
 */
void cacaosim_bench_render_error(
    const char                 *source_path,
    const cacaosim_bench_cfg_t *partial_cfg,
    const char                 *err_msg,
    const cacaosim_view_opts_t *opts,
    FILE                       *fp)
{
    if (fp == NULL)
    {
        return;
    }

    view_env_t ev;
    init_view_env(&ev, opts, fp);

    panel_top(&ev, "CACAOSIM .BENCH CONFIGURATION ERROR", ev.pal->fg_error, ev.pal->fg_error);

    sbuf_t r0;
    sb_init(&r0);
    sb_pill(&r0, ev.lvl, ev.pal->fg_error, ev.ascii ? "X INVALID CONFIG" : "✖ INVALID CONFIG");
    sb_puts(&r0, "  ");
    sb_fg(&r0, ev.lvl, ev.pal->fg_bright);
    sb_puts(&r0, (source_path && source_path[0]) ? source_path : "(in-memory .bench)");
    panel_row(&ev, ev.pal->fg_error, r0.data);

    panel_sep(&ev, ev.pal->fg_error);

    sbuf_t r1;
    sb_init(&r1);
    sb_bold(&r1, ev.lvl);
    sb_fg(&r1, ev.lvl, ev.pal->fg_warn);
    sb_puts(&r1, "Diagnostic : ");
    sb_fg(&r1, ev.lvl, ev.pal->fg_bright);
    sb_puts(&r1, (err_msg && err_msg[0]) ? err_msg : "Unknown configuration error");
    sb_rst(&r1, ev.lvl);
    panel_row(&ev, ev.pal->fg_error, r1.data);

    /* If syntax parsing succeeded, list each section's beam endpoints to aid topology debugging */
    if (partial_cfg != NULL && partial_cfg->n_nodes > 0)
    {
        sbuf_t r2;
        sb_init(&r2);
        sb_fg(&r2, ev.lvl, ev.pal->fg_muted);
        sb_printf(&r2, "Parsed     : bench '%s' (%u sections)  entrance out_beam='%s'",
                  partial_cfg->name, partial_cfg->n_nodes, partial_cfg->out_beam);
        panel_row(&ev, ev.pal->fg_error, r2.data);

        for (uint32_t i = 0; i < partial_cfg->n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nc = &partial_cfg->nodes[i];
            sbuf_t                     rn;
            sb_init(&rn);
            sb_fg(&rn, ev.lvl, ev.pal->fg_dim);
            sb_printf(&rn, "  [%2u] ", i);
            sb_fg(&rn, ev.lvl, ev.pal->fg_fps);
            sb_printf(&rn, "%-14s", nc->id);
            sb_fg(&rn, ev.lvl, ev.pal->fg_muted);
            sb_printf(&rn, " in='%s'", nc->in_beam);
            if (nc->out_beam[0] != '\0')
            {
                sb_printf(&rn, " -> out='%s'", nc->out_beam);
            }
            if (nc->out_refl[0] != '\0' || nc->out_trans[0] != '\0')
            {
                sb_printf(&rn, " -> refl='%s', trans='%s'", nc->out_refl, nc->out_trans);
            }
            if (nc->out_lowfs[0] != '\0')
            {
                sb_printf(&rn, " (lowfs='%s')", nc->out_lowfs);
            }
            panel_row(&ev, ev.pal->fg_error, rn.data);
        }
    }

    panel_bot(&ev, ev.pal->fg_error);
}

/**
 * cacaosim_bench_render_file() - Load, analyze, and render a .bench file in one zero-FFT call
 * @path: Filesystem path to the declarative .bench configuration file (non-NULL)
 * @opts: Optional rendering options (NULL uses cacaosim_view_opts_defaults())
 * @fp:   Destination output stream (non-NULL)
 *
 * Role: Executes the end-to-end file-to-schematic pipeline: parses @path into a stack
 * cacaosim_bench_cfg_t, runs zero-allocation topological & spectral analysis into a stack
 * cacaosim_bench_ctx_t, and renders either the full schematic or a structured error panel.
 *
 * Rationale: Keeping both cfg and ctx on the stack with cacaosim_bench_analyze() avoids any
 * dynamic memory, FFTW/cuFFT planning, or SHM creation overhead, enabling sub-millisecond CLI
 * invocations and flicker-free 150 ms --watch polling loops.
 *
 * Return: 0 if a valid .bench schematic was rendered, -1 on NULL arguments, file/parse error, or
 *         DAG validation failure.
 */
int cacaosim_bench_render_file(
    const char                 *path,
    const cacaosim_view_opts_t *opts,
    FILE                       *fp)
{
    if (path == NULL || fp == NULL)
    {
        return -1;
    }

    cacaosim_bench_cfg_t cfg;
    char                 err_buf[256] = { 0 };
    if (cacaosim_bench_load_file(path, &cfg, err_buf, sizeof(err_buf)) != 0)
    {
        cacaosim_bench_render_error(path, NULL, err_buf, opts, fp);
        return -1;
    }

    cacaosim_bench_ctx_t ctx;
    if (cacaosim_bench_analyze(&ctx, &cfg, err_buf, sizeof(err_buf)) != 0)
    {
        cacaosim_bench_render_error(path, &cfg, err_buf, opts, fp);
        return -1;
    }

    cacaosim_bench_render(&ctx, path, opts, fp);
    return 0;
}
