// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_bench_tui.c
 * @brief   Multi-stage .bench DAG, configurator/TUI snapshots, and options schema coverage
 */

#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "milkcacaosim.h"
#include "tui/tui_internal.h"
#include "validate/test_harness.h"

/**
 * @brief Sections 10 & 11: Validate multi-stage .bench DAG, 2-stage AO & schematic visualizer.
 *
 * Role:
 *   Exercises the declarative `.bench` engine (`cacaosim_bench_*`) and schematic renderer
 *   (`cacaosim_bench_render_*`) across five end-to-end tests:
 *     - 10a (Topological Guardrails): Rejects cyclic/duplicate optical beam graphs (`b1->b2->b1`).
 *     - 10b (Multi-Rate Cadence): Verifies exact `navg` decimation ratios (`30` Vis @ `3 kHz`,
 *       `10` NIR @ `1 kHz`, `1` H-band science @ `100 Hz` over `30` master ticks).
 *     - 10c (Optical Causality & 2-Stage Cascaded AO): Verifies downstream Tweeter pokes produce
 *       zero upstream NIR WFS crosstalk (`< 1e-7`), calibrates both stages, and demonstrates
 *       monotonic H-band Strehl gain (`open < 0.35 -> Woofer > 0.55 -> Woofer+Tweeter > 0.88`) on
 *       composite low-order + `(7, 4)`-cycle/D high-spatial-frequency turbulence.
 *     - 10d (ExAO Coronagraphic Bench): Steps `examples/exao_coro_lowfs.bench` verifying `2 kHz`
 *       SHWFS, `500 Hz` Z-LOWFS, `100 Hz` CoroCam cadence, and `< 2e-3` raw stellar core peak.
 *     - 11 (Zero-FFT Analyzer & ANSI/ASCII Visualizer): Verifies `cacaosim_bench_analyze()` matches
 *       full-init sensor fluxes without FFT allocation, and tests TrueColor ANSI, pure 7-bit ASCII
 *       (zero bytes `> 0x7F` or `ESC`), and diagnostic `INVALID CONFIG` error panels.
 *
 * Rationale:
 *   Injecting `(7, 4)` cycles/D ripple exceeds the `12x12` Woofer's `6`-cycle/D Nyquist limit, so
 *   Stage 1 alone is physically fitting-error limited while Stage 2 (`24x24`, `12` cycles/D) locks
 *   onto the residual and recovers diffraction-limited Strehl—proving physical multi-rate, multi-
 *   stage DAG scheduling end-to-end.
 */
void test_multistage_bench_dag(void)
{
    printf("\n=== 10. Multi-Stage .bench DAG & 2-Stage Cascaded Closed-Loop AO ===\n");
    char err[256];
    char buf[128];

    /* 10a. Topological cycle & missing-beam rejection */
    const char *bad_cycle =
        "[bench]\nnwf = 64\nout_beam = \"b0\"\n"
        "[splitter.s0]\nin = \"b0\"\nout_refl = \"b1\"\n"
        "[dm.d1]\nin = \"b1\"\nout = \"b2\"\n"
        "[dm.d2]\nin = \"b2\"\nout = \"b1\"\n";
    cacaosim_bench_cfg_t bad_cfg;
    cacaosim_bench_ctx_t bad_ctx;
    int prc = cacaosim_bench_parse_str(bad_cycle, &bad_cfg, err, sizeof(err));
    int irc = (prc == 0) ? cacaosim_bench_init(&bad_ctx, &bad_cfg, NULL, 0, err, sizeof(err)) : -1;
    snprintf(buf, sizeof(buf), "rejected with: %.60s", err);
    check_cond(irc != 0, "DAG rejects duplicate/cyclic optical beam graph", buf);

    const char *src_dir = getenv("CACAOSIM_SRC_DIR");
    if (src_dir == NULL || src_dir[0] == '\0')
    {
        src_dir = ".";
    }
    char path_2stg[512];
    char path_exao[512];
    snprintf(path_2stg, sizeof(path_2stg), "%s/examples/two_stage_ao.bench", src_dir);
    snprintf(path_exao, sizeof(path_exao), "%s/examples/exao_coro_lowfs.bench", src_dir);

    /* 10b. Load two_stage_ao.bench & verify multi-rate cadence (3 kHz / 1 kHz / 100 Hz) */
    cacaosim_bench_cfg_t cfg2;
    if (cacaosim_bench_load_file(path_2stg, &cfg2, err, sizeof(err)) != 0)
    {
        check_cond(0, "Load examples/two_stage_ao.bench", err);
        return;
    }

    cacaosim_bench_ctx_t ctx_rate;
    if (cacaosim_bench_init(&ctx_rate, &cfg2, NULL, 0, err, sizeof(err)) != 0)
    {
        check_cond(0, "Init examples/two_stage_ao.bench", err);
        return;
    }

    int s_nir = cacaosim_bench_find_sensor(&ctx_rate, "wfs_nir");
    int s_vis = cacaosim_bench_find_sensor(&ctx_rate, "wfs_vis");
    int s_sci = cacaosim_bench_find_sensor(&ctx_rate, "sci_h");
    int cnt_nir = 0, cnt_vis = 0, cnt_sci = 0;
    for (int t = 0; t < 30; t++)
    {
        cacaosim_bench_step(&ctx_rate, NULL, NULL, 0.0f, NULL);
        cnt_nir += ctx_rate.nodes[ctx_rate.sensor_node_idx[s_nir]].ready_this_tick;
        cnt_vis += ctx_rate.nodes[ctx_rate.sensor_node_idx[s_vis]].ready_this_tick;
        cnt_sci += ctx_rate.nodes[ctx_rate.sensor_node_idx[s_sci]].ready_this_tick;
    }
    snprintf(buf, sizeof(buf), "30 ticks -> vis=%d, nir=%d, sci=%d readouts", cnt_vis, cnt_nir,
             cnt_sci);
    check_cond(cnt_vis == 30 && cnt_nir == 10 && cnt_sci == 1,
               "Multi-rate sensor cadence (3kHz / 1kHz / 100Hz)", buf);
    cacaosim_bench_free(&ctx_rate);

    /* 10c. Optical causality & 2-stage cascaded closed-loop AO */
    cfg2.wf_unit = CACAOSIM_WFUNIT_OPD_UM;
    for (uint32_t i = 0; i < cfg2.n_nodes; i++)
    {
        cacaosim_node_cfg_t *nd = &cfg2.nodes[i];
        if (nd->kind == CACAOSIM_NODE_DM)
        {
            nd->dm.dyn_mode     = 0;
            nd->dm.delay_frames = 0.0f;
            nd->dm.dac_bits     = 0;
        }
        else if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->navg                    = 1;
            nd->pyrwfs.mod_npts         = 8;
            nd->pyrwfs.det.photon_noise = 0;
            nd->pyrwfs.det.ron_e        = 0.0f;
            nd->pyrwfs.det.bias_adu     = 0.0f;
            nd->pyrwfs.det.sat_adu      = 1e12f;
            nd->pyrwfs.det.out_dtype    = 1;
        }
        else if (nd->kind == CACAOSIM_NODE_FPCAM)
        {
            nd->navg                   = 1;
            nd->fpcam.det.photon_noise = 0;
            nd->fpcam.det.ron_e        = 0.0f;
            nd->fpcam.det.bias_adu     = 0.0f;
            nd->fpcam.det.sat_adu      = 1e12f;
            nd->fpcam.det.out_dtype    = 1;
        }
    }

    cacaosim_bench_ctx_t ctx;
    if (cacaosim_bench_init(&ctx, &cfg2, NULL, 0, err, sizeof(err)) != 0)
    {
        check_cond(0, "Init calibration 2-stage bench", err);
        return;
    }

    int    d_woof   = cacaosim_bench_find_dm(&ctx, "woofer");
    int    d_twet   = cacaosim_bench_find_dm(&ctx, "tweeter");
    s_nir           = cacaosim_bench_find_sensor(&ctx, "wfs_nir");
    s_vis           = cacaosim_bench_find_sensor(&ctx, "wfs_vis");
    s_sci           = cacaosim_bench_find_sensor(&ctx, "sci_h");
    float *cmd_woof = cacaosim_bench_dm_cmd_ptr(&ctx, d_woof);
    float *cmd_twet = cacaosim_bench_dm_cmd_ptr(&ctx, d_twet);

    const uint32_t nw_act = 12 * 12;
    const uint32_t nt_act = 24 * 24;
    const uint32_t npwfs  = 64 * 64;

    float *ref_nir = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *ref_vis = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
    memcpy(ref_nir, cacaosim_bench_sensor_f32(&ctx, s_nir), npwfs * sizeof(float));
    memcpy(ref_vis, cacaosim_bench_sensor_f32(&ctx, s_vis), npwfs * sizeof(float));

    /* Optical causality check: downstream tweeter must NOT affect upstream NIR WFS */
    cmd_twet[12 * 24 + 17] = 0.20f;
    cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
    double twet_on_nir = rel_l2_f32(ref_nir, cacaosim_bench_sensor_f32(&ctx, s_nir), npwfs);
    double twet_on_vis = rel_l2_f32(ref_vis, cacaosim_bench_sensor_f32(&ctx, s_vis), npwfs);
    cmd_twet[12 * 24 + 17] = 0.0f;

    /* Upstream woofer MUST affect BOTH NIR WFS and downstream Visible WFS */
    cmd_woof[6 * 12 + 8] = 0.20f;
    cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
    double woof_on_nir = rel_l2_f32(ref_nir, cacaosim_bench_sensor_f32(&ctx, s_nir), npwfs);
    double woof_on_vis = rel_l2_f32(ref_vis, cacaosim_bench_sensor_f32(&ctx, s_vis), npwfs);
    cmd_woof[6 * 12 + 8] = 0.0f;

    snprintf(buf, sizeof(buf), "twet->(nir=%.1e,vis=%.2e) woof->(nir=%.2e,vis=%.2e)", twet_on_nir,
             twet_on_vis, woof_on_nir, woof_on_vis);
    check_cond(twet_on_nir < 1e-7 && twet_on_vis > 1e-2 && woof_on_nir > 1e-2 && woof_on_vis > 1e-2,
               "2-stage optical causality (Woofer -> NIR -> Tweeter -> Vis)", buf);

    /* Calibrate Stage-1 (Woofer -> NIR WFS) and Stage-2 (Tweeter -> Vis WFS) control matrices */
    float *imat1 = (float *) cacaosim_aligned_calloc((size_t) nw_act * npwfs, sizeof(float));
    float *cmat1 = (float *) cacaosim_aligned_calloc((size_t) nw_act * npwfs, sizeof(float));
    float *imat2 = (float *) cacaosim_aligned_calloc((size_t) nt_act * npwfs, sizeof(float));
    float *cmat2 = (float *) cacaosim_aligned_calloc((size_t) nt_act * npwfs, sizeof(float));

    const float poke1 = 0.04f;
    for (uint32_t a = 0; a < nw_act; a++)
    {
        cmd_woof[a] = poke1;
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
        const float *im_p = cacaosim_bench_sensor_f32(&ctx, s_nir);
        for (uint32_t p = 0; p < npwfs; p++)
        {
            imat1[(size_t) a * npwfs + p] = (im_p[p] - ref_nir[p]) / poke1;
        }
        cmd_woof[a] = 0.0f;
    }
    build_tikhonov_cmat(imat1, nw_act, npwfs, 0.02f, cmat1);

    const float poke2 = 0.02f;
    for (uint32_t a = 0; a < nt_act; a++)
    {
        cmd_twet[a] = poke2;
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
        const float *im_p = cacaosim_bench_sensor_f32(&ctx, s_vis);
        for (uint32_t p = 0; p < npwfs; p++)
        {
            imat2[(size_t) a * npwfs + p] = (im_p[p] - ref_vis[p]) / poke2;
        }
        cmd_twet[a] = 0.0f;
    }
    build_tikhonov_cmat(imat2, nt_act, npwfs, 0.03f, cmat2);

    /* Composite aberration: 0.45 um low-order + 0.14 um 7-cycle/D high-spatial-freq ripple */
    const uint32_t nwf  = ctx.nwf;
    float         *turb = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    cacaosim_make_ncpa(nwf, cfg2.pup_diam, ctx.pup_ptr, 0.45f, 707ULL, turb);
    float d_pup = cfg2.pup_diam * (float) nwf;
    float c_wf  = 0.5f * (float) (nwf - 1);
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            float ux = ((float) x - c_wf) / d_pup;
            float uy = ((float) y - c_wf) / d_pup;
            turb[y * nwf + x] += 0.16f * sinf(2.0f * CACAOSIM_PI_F * 7.0f * ux) *
                                 cosf(2.0f * CACAOSIM_PI_F * 4.0f * uy);
        }
    }

    /* 1) Open-loop H-band Strehl */
    cacaosim_bench_step(&ctx, turb, NULL, 1.0f, NULL);
    float strehl_open = ctx.last_strehl_inst;

    /* Enable realistic multi-rate cadence (1 kHz Stage 1, 3 kHz Stage 2) + 1-frame delay + RC */
    cacaosim_bench_node_t *nd_woof = &ctx.nodes[ctx.dm_node_idx[d_woof]];
    cacaosim_bench_node_t *nd_twet = &ctx.nodes[ctx.dm_node_idx[d_twet]];
    cacaosim_bench_node_t *nd_nir  = &ctx.nodes[ctx.sensor_node_idx[s_nir]];
    cacaosim_bench_node_t *nd_vis  = &ctx.nodes[ctx.sensor_node_idx[s_vis]];

    nd_woof->cfg.dm.dyn_mode     = 1;
    nd_woof->cfg.dm.delay_frames = 1.0f;
    nd_woof->dm_ctx.cfg.dyn_mode = 1;
    nd_twet->cfg.dm.dyn_mode     = 1;
    nd_twet->cfg.dm.delay_frames = 1.0f;
    nd_twet->dm_ctx.cfg.dyn_mode = 1;
    nd_nir->eff_navg             = 3;
    nd_vis->eff_navg             = 1;

    float *ds   = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *dw   = (float *) cacaosim_aligned_calloc(nw_act, sizeof(float));
    float *dt_c = (float *) cacaosim_aligned_calloc(nt_act, sizeof(float));

    /* 2) Stage-1 Woofer loop ONLY (12x12 @ 1 kHz, Tweeter OFF) */
    cacaosim_dm_reset(&nd_woof->dm_ctx);
    cacaosim_dm_reset(&nd_twet->dm_ctx);
    memset(cmd_woof, 0, nw_act * sizeof(float));
    memset(cmd_twet, 0, nt_act * sizeof(float));
    nd_nir->pyrwfs_ctx.subframe_cnt = 0;

    for (int t = 0; t < 90; t++)
    {
        cacaosim_bench_step(&ctx, turb, NULL, 1.0f, NULL);
        if (nd_nir->ready_this_tick)
        {
            const float *im_n = cacaosim_bench_sensor_f32(&ctx, s_nir);
            for (uint32_t p = 0; p < npwfs; p++)
            {
                ds[p] = (im_n[p] / 3.0f) - ref_nir[p];
            }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) nw_act, (int) npwfs, 1.0f, cmat1,
                        (int) npwfs, ds, 1, 0.0f, dw, 1);
            float mean_w = 0.0f;
            for (uint32_t a = 0; a < nw_act; a++)
            {
                cmd_woof[a] = 0.998f * cmd_woof[a] - 0.45f * dw[a];
                mean_w += cmd_woof[a];
            }
            mean_w /= (float) nw_act;
            for (uint32_t a = 0; a < nw_act; a++)
            {
                cmd_woof[a] -= mean_w;
            }
        }
    }
    float strehl_stg1 = ctx.last_strehl_inst;

    /* 3) Full 2-Stage Cascaded Loop (Woofer @ 1 kHz + Tweeter @ 3 kHz) */
    cacaosim_dm_reset(&nd_woof->dm_ctx);
    cacaosim_dm_reset(&nd_twet->dm_ctx);
    memset(cmd_woof, 0, nw_act * sizeof(float));
    memset(cmd_twet, 0, nt_act * sizeof(float));
    nd_nir->pyrwfs_ctx.subframe_cnt = 0;
    nd_vis->pyrwfs_ctx.subframe_cnt = 0;

    for (int t = 0; t < 90; t++)
    {
        cacaosim_bench_step(&ctx, turb, NULL, 1.0f, NULL);
        if (nd_nir->ready_this_tick)
        {
            const float *im_n = cacaosim_bench_sensor_f32(&ctx, s_nir);
            for (uint32_t p = 0; p < npwfs; p++)
            {
                ds[p] = (im_n[p] / 3.0f) - ref_nir[p];
            }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) nw_act, (int) npwfs, 1.0f, cmat1,
                        (int) npwfs, ds, 1, 0.0f, dw, 1);
            float mean_w = 0.0f;
            for (uint32_t a = 0; a < nw_act; a++)
            {
                cmd_woof[a] = 0.998f * cmd_woof[a] - 0.45f * dw[a];
                mean_w += cmd_woof[a];
            }
            mean_w /= (float) nw_act;
            for (uint32_t a = 0; a < nw_act; a++)
            {
                cmd_woof[a] -= mean_w;
            }
        }
        if (t >= 15 && nd_vis->ready_this_tick)
        {
            const float *im_v = cacaosim_bench_sensor_f32(&ctx, s_vis);
            for (uint32_t p = 0; p < npwfs; p++)
            {
                ds[p] = im_v[p] - ref_vis[p];
            }
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) nt_act, (int) npwfs, 1.0f, cmat2,
                        (int) npwfs, ds, 1, 0.0f, dt_c, 1);
            float mean_t = 0.0f;
            for (uint32_t a = 0; a < nt_act; a++)
            {
                cmd_twet[a] = 0.998f * cmd_twet[a] - 0.35f * dt_c[a];
                mean_t += cmd_twet[a];
            }
            mean_t /= (float) nt_act;
            for (uint32_t a = 0; a < nt_act; a++)
            {
                cmd_twet[a] -= mean_t;
            }
        }
    }
    float strehl_2stg = ctx.last_strehl_inst;

    snprintf(buf, sizeof(buf), "H-Strehl: open=%.3f -> stg1=%.3f -> 2-stage=%.3f", strehl_open,
             strehl_stg1, strehl_2stg);
    check_cond(strehl_open < 0.35f && strehl_stg1 > 0.55f && strehl_2stg > strehl_stg1 + 0.08f &&
                   strehl_2stg > 0.88f,
               "2-stage cascaded AO loop (Woofer + Tweeter)", buf);

    free(dt_c);
    free(dw);
    free(ds);
    free(turb);
    free(cmat2);
    free(imat2);
    free(cmat1);
    free(imat1);
    free(ref_vis);
    free(ref_nir);
    cacaosim_bench_free(&ctx);

    /* 10d. Load & step examples/exao_coro_lowfs.bench (TTM + DM + SHWFS + Coro + ZWFS + FPcam) */
    cacaosim_bench_cfg_t cfg_exao;
    if (cacaosim_bench_load_file(path_exao, &cfg_exao, err, sizeof(err)) != 0)
    {
        check_cond(0, "Load examples/exao_coro_lowfs.bench", err);
        return;
    }
    cacaosim_bench_ctx_t ctx_exao;
    if (cacaosim_bench_init(&ctx_exao, &cfg_exao, NULL, 0, err, sizeof(err)) != 0)
    {
        check_cond(0, "Init examples/exao_coro_lowfs.bench", err);
        return;
    }

    int s_ho   = cacaosim_bench_find_sensor(&ctx_exao, "wfs_ho");
    int s_low  = cacaosim_bench_find_sensor(&ctx_exao, "lowfs_z");
    int s_ccam = cacaosim_bench_find_sensor(&ctx_exao, "coro_cam");
    int n_ho = 0, n_low = 0, n_ccam = 0;
    for (int t = 0; t < 20; t++)
    {
        cacaosim_bench_step(&ctx_exao, NULL, NULL, 0.0f, NULL);
        n_ho += ctx_exao.nodes[ctx_exao.sensor_node_idx[s_ho]].ready_this_tick;
        n_low += ctx_exao.nodes[ctx_exao.sensor_node_idx[s_low]].ready_this_tick;
        n_ccam += ctx_exao.nodes[ctx_exao.sensor_node_idx[s_ccam]].ready_this_tick;
    }
    snprintf(buf, sizeof(buf), "SHWFS=%d, Z-LOWFS=%d, CoroCam=%d, rawPeak=%.2e", n_ho, n_low,
             n_ccam, ctx_exao.last_strehl_inst);
    check_cond(n_ho == 20 && n_low == 5 && n_ccam == 1 && ctx_exao.last_strehl_inst < 2e-3f,
               "ExAO Coro + TTM + SHWFS + Z-LOWFS bench execution", buf);

    /* 11. Zero-FFT bench analyzer & milk-styled ANSI / UTF-8 / ASCII visualizer */
    printf("\n=== 11. Optical Bench ANSI / UTF-8 / ASCII Visualizer ===\n");
    cacaosim_bench_ctx_t dry_exao;
    int                  dry_rc = cacaosim_bench_analyze(&dry_exao, &cfg_exao, err, sizeof(err));
    int                  flux_ok = (dry_rc == 0 && dry_exao.n_beams == ctx_exao.n_beams &&
                                    dry_exao.n_nodes == ctx_exao.n_nodes &&
                                    dry_exao.n_sensors == ctx_exao.n_sensors);
    for (uint32_t s = 0; flux_ok && s < dry_exao.n_sensors; s++)
    {
        float f_dry  = dry_exao.nodes[dry_exao.sensor_node_idx[s]].eff_flux_ph;
        float f_init = ctx_exao.nodes[ctx_exao.sensor_node_idx[s]].eff_flux_ph;
        if (fabsf(f_dry - f_init) > 1e-3f * (f_init + 1.0f))
        {
            flux_ok = 0;
        }
    }
    snprintf(buf, sizeof(buf), "beams=%u, nodes=%u, sensors=%u, zero-FFT flux match",
             dry_exao.n_beams, dry_exao.n_nodes, dry_exao.n_sensors);
    check_cond(flux_ok, "Zero-FFT cacaosim_bench_analyze() parity", buf);
    cacaosim_bench_free(&ctx_exao);

    /* Render TrueColor, Monochrome UTF-8, Pure 7-bit ASCII, and Invalid Config Error Panel */
    char  *vbuf   = NULL;
    size_t vlen   = 0;
    FILE  *mfp    = open_memstream(&vbuf, &vlen);
    int    tc_ok  = 0;
    if (mfp != NULL)
    {
        cacaosim_view_opts_t vopts;
        cacaosim_view_opts_defaults(&vopts);
        vopts.color_level = 3;
        vopts.theme       = CACAOSIM_THEME_DARK;
        vopts.width       = 104;
        int rrc           = cacaosim_bench_render_file(path_2stg, &vopts, mfp);
        fflush(mfp);
        fclose(mfp);
        tc_ok = (rrc == 0 && vbuf != NULL && strstr(vbuf, "\033[38;2;") != NULL &&
                 strstr(vbuf, "dichroic_stg1") != NULL && strstr(vbuf, "aol1_wfsim") != NULL &&
                 strstr(vbuf, "aol2_wfsim") != NULL);
        snprintf(buf, sizeof(buf), "bytes=%zu, TrueColor CSI + 2-stage schematic verified", vlen);
        free(vbuf);
    }
    check_cond(tc_ok, "TrueColor ANSI optical schematic render", buf);

    vbuf = NULL;
    vlen = 0;
    mfp  = open_memstream(&vbuf, &vlen);
    int as_ok = 0;
    if (mfp != NULL)
    {
        cacaosim_view_opts_t vopts;
        cacaosim_view_opts_defaults(&vopts);
        vopts.color_level = 0;
        vopts.ascii_only  = 1;
        vopts.width       = 104;
        int rrc           = cacaosim_bench_render_file(path_exao, &vopts, mfp);
        fflush(mfp);
        fclose(mfp);
        int pure_7bit = (rrc == 0 && vbuf != NULL && vlen > 200);
        for (size_t k = 0; pure_7bit && k < vlen; k++)
        {
            unsigned char uc = (unsigned char) vbuf[k];
            if (uc > 0x7Fu || uc == 0x1Bu)
            {
                pure_7bit = 0;
            }
        }
        as_ok = pure_7bit && strstr(vbuf, "coro_h") != NULL && strstr(vbuf, "lowfs_z") != NULL;
        snprintf(buf, sizeof(buf), "bytes=%zu, 100%% 7-bit ASCII, zero ESC bytes", vlen);
        free(vbuf);
    }
    check_cond(as_ok, "Monochrome 7-bit ASCII fallback render", buf);

    vbuf = NULL;
    vlen = 0;
    mfp  = open_memstream(&vbuf, &vlen);
    int er_ok = 0;
    if (mfp != NULL)
    {
        cacaosim_bench_cfg_t bad_cfg;
        const char          *bad_txt = "[bench]\nname=\"bad\"\n[pyrwfs.w]\nin=\"b_missing\"\n";
        cacaosim_bench_parse_str(bad_txt, &bad_cfg, err, sizeof(err));
        cacaosim_bench_ctx_t bad_ctx;
        int                  arc = cacaosim_bench_analyze(&bad_ctx, &bad_cfg, err, sizeof(err));
        cacaosim_view_opts_t vopts;
        cacaosim_view_opts_defaults(&vopts);
        vopts.color_level = 0;
        cacaosim_bench_render_error("bad.bench", &bad_cfg, err, &vopts, mfp);
        fflush(mfp);
        fclose(mfp);
        er_ok = (arc != 0 && vbuf != NULL && strstr(vbuf, "INVALID CONFIG") != NULL &&
                 strstr(vbuf, "b_missing") != NULL);
        snprintf(buf, sizeof(buf), "detected missing beam & rendered error panel (%zu B)", vlen);
        free(vbuf);
    }
    check_cond(er_ok, "Diagnostic error panel on invalid .bench", buf);
}


/**
 * @brief Section 12: Validate .bench presets, topological splicing editor & headless TUI renderer.
 *
 * Role:
 *   Validates the interactive bench-building backend (`cacaosim_bench_*` & `cacaosim_tui_*`):
 *     - 12a: Formats and re-parses all `CACAOSIM_PRESET_COUNT` built-in presets, checking lossless
 *       node/beam/sensor topology and `< 0.1%` photometric flux agreement.
 *     - 12b: Constructs a 7-node ExAO bench (`TTM -> DM -> Splitter -> PyWFS + Coro -> ZWFS + FP`)
 *       via smart auto-wiring (`cacaosim_bench_add_node`), then exercises upstream/downstream node
 *       moves across both inline elements and branch splitters, branch swapping, cloning, renaming,
 *       and bridge-healing node deletion (`cacaosim_bench_remove_node`).
 *     - 12c: Renders `cacaosim-CTRL` headlessly into memory (`cacaosim_tui_render_headless`),
 *       verifying UTF-8 box-drawing 3-pane Builder layout and pure 7-bit ASCII across all 5 views.
 *
 * Rationale:
 *   Interactive optical splicing rewrites upstream/downstream beam names across splitters and
 *   coronagraphs; automated invariants ensure no sequence of GUI edits can orphan a sensor or
 *   corrupt `.bench` serialization, and headless rendering tests TUI layout geometry in CI without
 *   requiring an interactive terminal.
 */
void test_bench_configurator_and_tui(void)
{
    printf("\n=== 12. Hardware Configurator, Optical Splicing & cacaosim-CTRL TUI ===\n");
    char err[256];
    char detail[128];

    /* 12a. All 6 built-in presets + format_str / parse_str lossless round-trip */
    int presets_ok = 1;
    for (int p = 0; p < CACAOSIM_PRESET_COUNT; p++)
    {
        cacaosim_bench_cfg_t cfg0, cfg1;
        cacaosim_bench_ctx_t ctx0, ctx1;
        if (cacaosim_bench_preset(&cfg0, p) != 0 ||
            cacaosim_bench_analyze(&ctx0, &cfg0, err, sizeof(err)) != 0)
        {
            presets_ok = 0;
            break;
        }
        char txt[16384];
        int  flen = cacaosim_bench_format_str(&cfg0, txt, sizeof(txt));
        if (flen <= 0 || flen >= (int) sizeof(txt) ||
            cacaosim_bench_parse_str(txt, &cfg1, err, sizeof(err)) != 0 ||
            cacaosim_bench_analyze(&ctx1, &cfg1, err, sizeof(err)) != 0 ||
            ctx0.n_nodes != ctx1.n_nodes || ctx0.n_beams != ctx1.n_beams ||
            ctx0.n_sensors != ctx1.n_sensors)
        {
            presets_ok = 0;
            break;
        }
        for (uint32_t s = 0; s < ctx0.n_sensors; s++)
        {
            float f0 = ctx0.nodes[ctx0.sensor_node_idx[s]].eff_flux_ph;
            float f1 = ctx1.nodes[ctx1.sensor_node_idx[s]].eff_flux_ph;
            if (fabsf(f0 - f1) > 1e-3f * (f0 + 1.0f))
            {
                presets_ok = 0;
                break;
            }
        }
    }
    snprintf(detail, sizeof(detail), "%d presets formatted, re-parsed & flux-matched",
             CACAOSIM_PRESET_COUNT);
    check_cond(presets_ok, "All .bench presets & INI/TOML round-trip", detail);

    /* 12b. Smart element insertion, optical chain splicing, branch swap, clone & removal */
    cacaosim_bench_cfg_t bcfg;
    cacaosim_bench_ctx_t bctx;
    cacaosim_bench_cfg_defaults(&bcfg);

    int i_ttm  = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_DM, 1, -1, NULL);
    int i_dm   = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_DM, 0, i_ttm, NULL);
    int i_bs   = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_SPLITTER, 0, i_dm, NULL);
    int i_pyr  = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_PYRWFS, 0, i_bs, NULL);
    int i_coro = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_CORO, 0, i_bs, NULL);
    int i_zwfs = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_ZWFS, 0, i_coro, NULL);
    int i_sci  = cacaosim_bench_add_node(&bcfg, CACAOSIM_NODE_FPCAM, 0, i_coro, NULL);

    int build_ok = (i_ttm >= 0 && i_dm >= 0 && i_bs >= 0 && i_pyr >= 0 && i_coro >= 0 &&
                    i_zwfs >= 0 && i_sci >= 0 && bcfg.n_nodes == 7u &&
                    cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0 &&
                    bctx.n_dms == 2u && bctx.n_sensors == 3u);
    snprintf(detail, sizeof(detail), "nodes=%u, dms=%u, sensors=%u, beams=%u", bcfg.n_nodes,
             bctx.n_dms, bctx.n_sensors, bctx.n_beams);
    check_cond(build_ok, "Smart auto-wired ExAO bench construction", detail);

    /* Reorder DM upstream across TTM, back downstream, across Splitter, and back */
    int mv1 = cacaosim_bench_move_node(&bcfg, 1u, -1);
    int ok1 = (mv1 == 0 && strcmp(bcfg.nodes[0].id, "dm0") == 0 &&
               cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0);
    int mv2 = cacaosim_bench_move_node(&bcfg, 0u, +1);
    int ok2 = (mv2 == 1 && strcmp(bcfg.nodes[1].id, "dm0") == 0 &&
               cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0);
    int mv3 = cacaosim_bench_move_node(&bcfg, 1u, +1);
    int ok3 = (mv3 >= 2 && cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0);
    int mv4 = (mv3 >= 0) ? cacaosim_bench_move_node(&bcfg, (uint32_t) mv3, -1) : -1;
    int ok4 = (mv4 >= 0 && cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0);

    int sw_ok = (cacaosim_bench_swap_branches(&bcfg, 2u) == 0 &&
                 cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0 &&
                 cacaosim_bench_swap_branches(&bcfg, 2u) == 0);
    int cl_idx = cacaosim_bench_clone_node(&bcfg, 1u);
    int rn_ok  = (cl_idx >= 0 &&
                  cacaosim_bench_rename_node(&bcfg, (uint32_t) cl_idx, "tweeter_hi", err,
                                             sizeof(err)) == 0);
    int rm_ok  = (cacaosim_bench_remove_node(&bcfg, 0u) == 0 &&
                  cacaosim_bench_analyze(&bctx, &bcfg, err, sizeof(err)) == 0);

    snprintf(detail, sizeof(detail), "move=%d/%d/%d/%d, swap=%d, clone+rename=%d, bridge_del=%d",
             ok1, ok2, ok3, ok4, sw_ok, rn_ok, rm_ok);
    check_cond(ok1 && ok2 && ok3 && ok4 && sw_ok && rn_ok && rm_ok,
               "Optical chain splicing, swap, clone & delete", detail);

    /* 12c. Headless cacaosim-CTRL frame renderer across all 5 views (UTF-8 + 7-bit ASCII) */
    char *hbuf = (char *) malloc(65536u);
    int   tui_utf8_ok = 0;
    if (hbuf != NULL)
    {
        int n = cacaosim_tui_render_headless(&bcfg, CACAOSIM_TUI_VIEW_BUILDER, 128, 40, 0, hbuf,
                                             65536u);
        tui_utf8_ok = (n > 2000 && strstr(hbuf, "cacaosim-CTRL") != NULL &&
                       strstr(hbuf, "ELEMENTS & ARRANGER") != NULL &&
                       strstr(hbuf, "2D OPTICAL SCHEMATIC") != NULL &&
                       strstr(hbuf, "INSPECTOR") != NULL && strstr(hbuf, "tweeter_hi") != NULL &&
                       strstr(hbuf, "\xe2\x95") != NULL);
        snprintf(detail, sizeof(detail), "bytes=%d, UTF-8 3-pane Builder + DAG verified", n);
    }
    check_cond(tui_utf8_ok, "cacaosim-CTRL UTF-8 3-pane Builder snapshot", detail);

    int    tui_ascii_ok      = (hbuf != NULL);
    size_t total_ascii_bytes = 0u;
    for (int v = 0; tui_ascii_ok && v < CACAOSIM_TUI_VIEW_COUNT; v++)
    {
        int n = cacaosim_tui_render_headless(&bcfg, v, 120, 36, 1, hbuf, 65536u);
        if (n < 1000)
        {
            tui_ascii_ok = 0;
            break;
        }
        for (int k = 0; k < n; k++)
        {
            unsigned char uc = (unsigned char) hbuf[k];
            if (uc > 0x7Fu || uc == 0x1Bu)
            {
                tui_ascii_ok = 0;
                break;
            }
        }
        total_ascii_bytes += (size_t) n;
    }
    free(hbuf);
    snprintf(detail, sizeof(detail), "all %d views rendered (%zu B), 100%% 7-bit ASCII",
             CACAOSIM_TUI_VIEW_COUNT, total_ascii_bytes);
    check_cond(tui_ascii_ok, "cacaosim-CTRL 5 views 7-bit ASCII render", detail);
}


static const char *sample_val_for_opt(const cacaosim_bench_opt_t *o, char *buf, size_t cap)
{
    if (strcmp(o->key, "nwf") == 0)
    {
        return "64";
    }
    if (o->enum_values[0] != '\0')
    {
        const char *bar = strchr(o->enum_values, '|');
        size_t      len = (bar != NULL) ? (size_t) (bar - o->enum_values) : strlen(o->enum_values);
        if (len >= cap)
        {
            len = cap - 1u;
        }
        memcpy(buf, o->enum_values, len);
        buf[len] = '\0';
        return buf;
    }
    if (strcmp(o->type, "string") == 0)
    {
        return "test_tok";
    }
    if (strcmp(o->type, "bool") == 0)
    {
        return "1";
    }
    return "1";
}


static int tui_has_key_for_item(const cacaosim_bench_cfg_t *cfg, int sel_item, const char *key)
{
    cs_param_desc_t pds[CS_MAX_PARAMS];
    for (int st = 0; st < 3; st++)
    {
        int n = cs_params_build(cfg, sel_item, st, 1, pds, CS_MAX_PARAMS);
        for (int i = 0; i < n; i++)
        {
            if (pds[i].key != NULL && strcmp(pds[i].key, key) == 0)
            {
                return 1;
            }
        }
    }
    return 0;
}


void test_options_schema_and_tui_coverage(void)
{
    printf("\n[18] Options Schema SSOT, FPS Introspection & TUI Advanced Coverage\n");

    /* 1. Verify every canonical .bench key and alias parses cleanly through cacaosim_bench_parse */
    size_t n_opts      = cacaosim_schema_bench_count();
    int    parse_fails = 0;
    char   first_fail[256] = { 0 };

    for (size_t i = 0u; i < n_opts; i++)
    {
        const cacaosim_bench_opt_t *o = cacaosim_schema_bench_get(i);
        char                        sec_tok[32];
        const char                 *comma = strchr(o->applies_to, ',');
        size_t                      slen =
            (comma != NULL) ? (size_t) (comma - o->applies_to) : strlen(o->applies_to);
        if (slen >= sizeof(sec_tok))
        {
            slen = sizeof(sec_tok) - 1u;
        }
        memcpy(sec_tok, o->applies_to, slen);
        sec_tok[slen] = '\0';

        char        sval_buf[64];
        const char *sval = sample_val_for_opt(o, sval_buf, sizeof(sval_buf));

        /* Test canonical key + each comma-separated alias */
        char key_list[128];
        if (o->aliases[0] != '\0')
        {
            snprintf(key_list, sizeof(key_list), "%s,%s", o->key, o->aliases);
        }
        else
        {
            snprintf(key_list, sizeof(key_list), "%s", o->key);
        }
        char *p = key_list;
        while (*p != '\0')
        {
            char *next = strchr(p, ',');
            if (next != NULL)
            {
                *next = '\0';
            }
            char                 doc[512];
            cacaosim_bench_cfg_t tcfg;
            char                 err[160] = { 0 };
            if (strcmp(sec_tok, "bench") == 0)
            {
                snprintf(doc, sizeof(doc),
                         "[bench]\n%s = \"%s\"\n[fpcam.d0]\nin = \"b_pup\"\n", p, sval);
            }
            else
            {
                snprintf(doc, sizeof(doc),
                         "[bench]\nnwf = 64\n[%s.t0]\nin = \"b_pup\"\n%s = \"%s\"\n", sec_tok,
                         p, sval);
            }
            if (cacaosim_bench_parse_str(doc, &tcfg, err, sizeof(err)) != 0)
            {
                if (parse_fails == 0)
                {
                    snprintf(first_fail, sizeof(first_fail), "%s.%s: %s", sec_tok, p, err);
                }
                parse_fails++;
            }
            p = (next != NULL) ? (next + 1) : (p + strlen(p));
        }
    }
    char det[256];
    snprintf(det, sizeof(det), "checked=%zu keys+aliases, fails=%d %s", n_opts, parse_fails,
             first_fail);
    check_cond(n_opts >= 120u && parse_fails == 0,
               "Every schema .bench key & alias accepted by parser", det);

    /* 2. Build exhaustive non-default .bench covering every node/mode & check schema + TUI */
    cacaosim_bench_cfg_t ecfg;
    cacaosim_bench_cfg_defaults(&ecfg);
    ecfg.spider_offset    = 0.08f;
    ecfg.oversample       = 4u;
    ecfg.atm_interp       = 0;
    ecfg.telemetry_stride = 2u;
    snprintf(ecfg.in_amp, sizeof(ecfg.in_amp), "atm_amp");
    snprintf(ecfg.in_ncpa, sizeof(ecfg.in_ncpa), "ent_ncpa");
    ecfg.wf_unit              = CACAOSIM_WFUNIT_OPD_UM;
    ecfg.ref_lambda           = 0.65f;
    ecfg.turb_gain            = 0.8f;
    ecfg.perturb.vib_enable   = 1;
    ecfg.perturb.vib_rms_nm   = 35.0f;
    ecfg.perturb.vib_seed     = 111ULL;
    ecfg.perturb.petal_enable = 1;
    ecfg.perturb.petal_rms_nm = 180.0f;
    ecfg.perturb.petal_tau_s  = 2.5f;
    ecfg.perturb.petal_seed   = 222ULL;
    ecfg.backend              = CACAOSIM_BACKEND_CPU;

    cacaosim_node_cfg_t *nd;
    /* 0: DM zonal RC + delay_frames + reg */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_DM, "dm_rc", 0, 0);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_pup");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_1");
    snprintf(nd->out_opd, sizeof(nd->out_opd), "dm_opd");
    snprintf(nd->in_flat, sizeof(nd->in_flat), "dm_flat");
    nd->dm.dm_diam     = 14.0f;
    nd->dm.refl_scale  = 1.8f;
    nd->dm.nonlin_quad = 0.05f;
    nd->reg.shift_x    = 0.5f;
    nd->reg.shift_y    = -0.5f;
    nd->reg.rot_deg    = 2.0f;
    nd->reg.scale      = 1.02f;

    /* 1: DM zonal OSC + delay_us + zoh_mean=0 */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_DM, "dm_osc", 0, 1);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_1");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_2");
    nd->dm.dyn_mode    = 2;
    nd->dm.delay_sec   = 2.5e-4f;
    nd->dm.no_zoh_mean = 1;

    /* 1b: DM zonal PLATE PDE (ALPAO 64x64 coupled facesheet) */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_DM, "dm_plt", 0, 1);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_2");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_2p");
    nd->dm.dyn_mode = 3;

    /* 2: TTM */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_DM, "ttm0", 1, 2);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_2p");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_3");

    /* 3: Splitter dichroic_bp with all per-arm reg/ncpa/pup */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_SPLITTER, "bs_bp", 0, 3);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_3");
    snprintf(nd->out_refl, sizeof(nd->out_refl), "b_r1");
    snprintf(nd->out_trans, sizeof(nd->out_trans), "b_t1");
    nd->split.mode        = CACAOSIM_SPLIT_DICHROIC_BP;
    nd->split.roll_um     = 0.05f;
    nd->reg_refl.shift_x  = 0.2f;
    nd->reg_refl.shift_y  = 0.3f;
    nd->reg_refl.rot_deg  = 1.0f;
    nd->reg_refl.scale    = 0.99f;
    nd->reg_trans.shift_x = -0.2f;
    nd->reg_trans.shift_y = -0.3f;
    nd->reg_trans.rot_deg = -1.0f;
    nd->reg_trans.scale   = 1.01f;
    snprintf(nd->ncpa_refl, sizeof(nd->ncpa_refl), "nr");
    snprintf(nd->ncpa_trans, sizeof(nd->ncpa_trans), "nt");
    snprintf(nd->pup_refl, sizeof(nd->pup_refl), "pr");
    snprintf(nd->pup_trans, sizeof(nd->pup_trans), "pt");

    /* 4: Splitter gray */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_SPLITTER, "bs_g", 0, 4);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_t1");
    snprintf(nd->out_refl, sizeof(nd->out_refl), "b_r2");
    snprintf(nd->out_trans, sizeof(nd->out_trans), "b_t2");
    nd->split.mode = CACAOSIM_SPLIT_GRAY;

    /* 5: Coro phase_dimple + pre_lyot + custom masks + lyot_spider_offset */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_CORO, "co_pd", 0, 5);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_t2");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_c1");
    snprintf(nd->out_lowfs, sizeof(nd->out_lowfs), "b_lo1");
    snprintf(nd->out_pre_lyot, sizeof(nd->out_pre_lyot), "pl_s");
    snprintf(nd->out_pre_lyot_long, sizeof(nd->out_pre_lyot_long), "pl_l");
    snprintf(nd->in_pup_amp, sizeof(nd->in_pup_amp), "pa");
    snprintf(nd->in_pup_pha, sizeof(nd->in_pup_pha), "pp");
    snprintf(nd->in_fpm_amp, sizeof(nd->in_fpm_amp), "fa");
    snprintf(nd->in_fpm_pha, sizeof(nd->in_fpm_pha), "fp");
    snprintf(nd->in_lyot, sizeof(nd->in_lyot), "la");
    snprintf(nd->in_lyot_pha, sizeof(nd->in_lyot_pha), "lp");
    nd->coro.mode               = CACAOSIM_CORO_PHASE_DIMPLE;
    nd->coro.bw_frac            = 0.15f;
    nd->coro.nlambda            = 3;
    nd->coro.mask_pha_unit      = 1;
    nd->coro.n_mft              = 64u;
    nd->coro.lowfs_pup_diam     = 0.9f;
    nd->coro.lyot_spider_deg    = 51.0f;
    nd->coro.lyot_spider_offset = 0.08f;

    /* 6: Coro vortex + lyot_refl + pad_factor */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_CORO, "co_vx", 0, 6);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_c1");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_c2");
    nd->coro.mode       = CACAOSIM_CORO_VORTEX;
    nd->coro.pad_factor = 6u;
    nd->coro.lowfs_mode = CACAOSIM_LOWFS_LYOT_REFL;

    /* 7: Coro custom_mft */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_CORO, "co_cm", 0, 7);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_c2");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_c3");
    nd->coro.mode = CACAOSIM_CORO_CUSTOM_MFT;

    /* 7b: Coro cone_pedestal (SCExAO IP-S) + wide-FOV lyot_refl + roughness seed */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_CORO, "co_cp", 0, 8);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_c3");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_c4");
    nd->coro.mode           = CACAOSIM_CORO_CONE_PEDESTAL;
    cacaosim_coro_apply_fpm_preset(&nd->coro, CACAOSIM_CORO_FPM_SCEXAO_IPS_170);
    nd->coro.fpm_rough_seed = 42ULL;
    nd->coro.lowfs_mode     = CACAOSIM_LOWFS_LYOT_REFL;
    nd->coro.lowfs_pup_diam = 2.2222f;

    /* 8: WFE */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_WFE, "wfe0", 0, 9);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_c4");
    snprintf(nd->out_beam, sizeof(nd->out_beam), "b_w1");
    nd->wfe_defocus_nm = 25.0f;
    nd->wfe_alpha      = 2.2f;

    /* 9: PyWFS with all advanced fields + det + timing + sim_hz */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_PYRWFS, "pyr0", 0, 9);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_r1");
    snprintf(nd->in_ncpa, sizeof(nd->in_ncpa), "p_ncpa");
    nd->tput                     = 0.90f;
    nd->rate_hz                  = 1000.0f;
    nd->clock_offset_us          = 125.0f;
    nd->clock_drift_ppm          = 15.0f;
    nd->sim_hz                   = 4000.0f;
    nd->use_beam_flux            = 0;
    nd->pyrwfs.pad_factor        = 4u;
    nd->pyrwfs.mod_subframe_mode = CACAOSIM_PYRMOD_FULL;
    nd->pyrwfs.mod_rev           = 2;
    nd->pyrwfs.mod_phase_deg     = 30.0f;
    nd->pyrwfs.pup_sep           = 0.45f;
    nd->pyrwfs.roof_ld           = 0.2f;
    nd->pyrwfs.fstop_frac        = 0.40f;
    nd->pyrwfs.chrom_sep         = 0.05f;
    nd->pyrwfs.nlambda           = 3;
    nd->pyrwfs.det.dark_e        = 1.5f;
    nd->pyrwfs.det.gain_eadu     = 2.0f;
    nd->pyrwfs.det.bias_adu      = 200.0f;
    nd->pyrwfs.det.sat_adu       = 32000.0f;
    nd->pyrwfs.det.shutter       = 0;

    /* 10: SHWFS with subframe_stride & navg */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_SHWFS, "sh0", 0, 10);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_r2");
    nd->subframe_stride  = 2u;
    nd->shwfs.pad_factor = 4u;
    nd->shwfs.nlambda    = 2;

    /* 11: ZWFS with dimple_amp & achrom_dimple */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_ZWFS, "zw0", 0, 11);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_lo1");
    nd->zwfs.n_mft         = 48u;
    nd->zwfs.dimple_rad    = 1.2f;
    nd->zwfs.dimple_amp    = 0.8f;
    nd->zwfs.achrom_dimple = 1;
    nd->zwfs.nlambda       = 2;

    /* 12: FPCAM fft + is_wfs + out_long */
    nd = &ecfg.nodes[ecfg.n_nodes++];
    cacaosim_bench_node_defaults(nd, CACAOSIM_NODE_FPCAM, "fp0", 0, 12);
    snprintf(nd->in_beam, sizeof(nd->in_beam), "b_w1");
    snprintf(nd->out_long, sizeof(nd->out_long), "fp0_long");
    nd->is_wfs           = 1;
    nd->fpcam.prop_mode  = CACAOSIM_FPCAM_PROP_FFT;
    nd->fpcam.pad_factor = 4u;
    nd->fpcam.nlambda    = 3;

    int   need = cacaosim_bench_format_str(&ecfg, NULL, 0u);
    char *sbuf = (char *) malloc((size_t) need + 16u);
    cacaosim_bench_format_str(&ecfg, sbuf, (size_t) need + 16u);

    int  emitted_keys  = 0;
    int  schema_misses = 0;
    int  tui_misses    = 0;
    char miss_msg[160] = { 0 };
    char cur_sec[32]   = { 0 };
    int  cur_sel       = 0;

    char *lp = sbuf;
    while (*lp != '\0')
    {
        char *nl = strchr(lp, '\n');
        if (nl != NULL)
        {
            *nl = '\0';
        }
        while (*lp == ' ' || *lp == '\t')
        {
            lp++;
        }
        if (lp[0] == '[')
        {
            char *rb = strchr(lp, ']');
            if (rb != NULL)
            {
                *rb = '\0';
                char *dot = strchr(lp + 1, '.');
                if (dot == NULL)
                {
                    snprintf(cur_sec, sizeof(cur_sec), "%s", lp + 1);
                    cur_sel = 0;
                }
                else
                {
                    *dot = '\0';
                    snprintf(cur_sec, sizeof(cur_sec), "%s", lp + 1);
                    const char *nid = dot + 1;
                    cur_sel         = 0;
                    for (uint32_t ni = 0; ni < ecfg.n_nodes; ni++)
                    {
                        if (strcmp(ecfg.nodes[ni].id, nid) == 0)
                        {
                            cur_sel = (int) ni + 1;
                            break;
                        }
                    }
                }
            }
        }
        else if (lp[0] != '\0' && lp[0] != '#')
        {
            char *eq = strchr(lp, '=');
            if (eq != NULL)
            {
                *eq = '\0';
                char *ke = eq;
                while (ke > lp && (ke[-1] == ' ' || ke[-1] == '\t'))
                {
                    *--ke = '\0';
                }
                emitted_keys++;
                if (cacaosim_schema_find_bench_opt(cur_sec, lp) == NULL)
                {
                    if (schema_misses == 0)
                    {
                        snprintf(miss_msg, sizeof(miss_msg), "schema miss: %s.%s", cur_sec, lp);
                    }
                    schema_misses++;
                }
                if (!tui_has_key_for_item(&ecfg, cur_sel, lp))
                {
                    if (tui_misses == 0 && miss_msg[0] == '\0')
                    {
                        snprintf(miss_msg, sizeof(miss_msg), "tui miss: %s.%s (sel=%d)", cur_sec,
                                 lp, cur_sel);
                    }
                    tui_misses++;
                }
            }
        }
        lp = (nl != NULL) ? (nl + 1) : (lp + strlen(lp));
    }
    free(sbuf);

    snprintf(det, sizeof(det), "emitted=%d, schema_miss=%d, tui_miss=%d %s", emitted_keys,
             schema_misses, tui_misses, miss_msg);
    check_cond(emitted_keys >= 140 && schema_misses == 0 && tui_misses == 0,
               "100% serializer -> schema & TUI Advanced inspector coverage", det);

    /* 3. Verify runtime introspection of all 12 MILK_RUNNABLE FPS units & exporters */
    size_t                      n_units   = 0u;
    const MILK_RUNNABLE *const *units     = cacaosim_list_runnables(&n_units);
    size_t                      n_bindings = 0u;
    for (size_t u = 0u; u < n_units; u++)
    {
        n_bindings += (size_t) units[u]->nb_bindings;
    }

    FILE  *jf       = tmpfile();
    int    jrc      = (jf != NULL) ? cacaosim_schema_render_json(NULL, jf) : -1;
    long   jsz      = 0;
    int    j_has_ok = 0;
    if (jf != NULL && jrc == 0)
    {
        fflush(jf);
        jsz = ftell(jf);
        rewind(jf);
        char *jb = (char *) malloc((size_t) jsz + 1u);
        if (jb != NULL)
        {
            size_t nr = fread(jb, 1u, (size_t) jsz, jf);
            jb[nr]    = '\0';
            j_has_ok  = (strstr(jb, "\"bench_options\"") != NULL &&
                         strstr(jb, "\"fps_units\"") != NULL &&
                         strstr(jb, "\"wfstat\"") != NULL &&
                         strstr(jb, "\"adc\"") != NULL &&
                         strstr(jb, "\"clock_offset_us\"") != NULL);
            free(jb);
        }
        fclose(jf);
    }

    FILE *mf  = tmpfile();
    int   mrc = (mf != NULL) ? cacaosim_schema_render_markdown(NULL, mf) : -1;
    long  msz = (mf != NULL) ? (fflush(mf), ftell(mf)) : 0;
    if (mf != NULL)
    {
        fclose(mf);
    }

    FILE *tf  = tmpfile();
    int   trc = (tf != NULL) ? cacaosim_schema_render_table(NULL, 0, tf) : -1;
    long  tsz = (tf != NULL) ? (fflush(tf), ftell(tf)) : 0;
    if (tf != NULL)
    {
        fclose(tf);
    }

    snprintf(det, sizeof(det), "units=%zu, fps_params=%zu, json=%ldB, md=%ldB, tbl=%ldB", n_units,
             n_bindings, jsz, msz, tsz);
    check_cond(n_units == 14u && n_bindings >= 400u && jrc == 0 && j_has_ok && mrc == 0 &&
                   msz > 10000L && trc == 0 && tsz > 10000L,
               "14 MILK_RUNNABLE FPS units introspected & JSON/MD/Table exported", det);
}


