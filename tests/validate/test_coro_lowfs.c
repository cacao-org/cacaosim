// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_coro_lowfs.c
 * @brief   Coronagraphic LOWFS pickoffs, WFE scales, and Subaru Lyot + LLOWFS tests
 */

#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "milkcacaosim.h"
#include "validate/test_harness.h"

/**
 * @brief Section 14: Validate dual LOWFS pickoffs, SI [meter] static WFE & TUI pixel scales.
 *
 * Role:
 *   Validates three ExAO hardware/UI subsystems:
 *     - 14a (`CACAOSIM_LOWFS_LYOT_REFL`): Confirms pure-phase Vortex FPM reflects zero focal light
 *       (`< 1e-8`) under `fpm_refl` while `lyot_refl` captures `> 25%` of total pupil energy from
 *       the rejected outer Lyot ring, and verifies exact two-port power conservation
 *       `|A_sci|^2 + |A_lowfs|^2 == |A_in|^2` (`rmse < 1e-6`).
 *     - 14b (`CACAOSIM_LOWFS_FPM_REFL` + `lowfs_pup_diam`): Confirms monotonic energy filtering
 *       (`E(1.00D) > E(0.75D) > E(0.45D)`) and zero exterior leakage (`< 1e-12`) when stopping down
 *       the LOWFS relay pupil stop on a partially transmitting (`fpm_amp = 0.20`) Lyot spot.
 *     - 14c: CPU vs CUDA parity (`rel_L2 < 5e-5`) across MFT `fpm_refl`, FFT `fpm_refl`, and FFT
 *       `lyot_refl` modes.
 *     - 14d (`cacaosim_make_wfe_m` & `[wfe.<id>]`): Verifies SI `[meter]` power-law WFE synthesis
 *       (`80 nm = 8.0e-8 m` RMS), `.bench` round-trip serialization, Maréchal Strehl agreement
 *       (`exp(-(2*pi*0.080/1.65)^2) = 0.911` vs `1.000` at `wfe_gain = 0`), CUDA parity, and
 *       topological add/clone/move/remove editing.
 *     - 14e: Verifies `cacaosim-CTRL` pupil `[m/pix]` and focal `[l/D/pix]` & `[arcsec/pix]` panel.
 *
 * Rationale:
 *   Supports both reflective-spot LOWFS benches (SCExAO Lyot/alc) and reflective-Lyot-stop vortex
 *   benches (KPIC/MagAO-X/SCExAO VVC), ensures error-free SI `[meter]` WFE interoperability with
 *   external optical modeling tools, and locks down physical plate-scale readouts in the TUI.
 */
void test_coro_lowfs_wfe_and_scales(void)
{
    printf("\n=== 14. CORO+LOWFS Dual Pickoff, Static WFE [OPD m] & TUI Pixel Scales ===\n");
    char detail[160];
    char err[256];

    const uint32_t nwf  = 64u;
    const uint64_t npix = (uint64_t) nwf * nwf;
    const float    pdia = 0.875f;

    float *pup    = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *wf     = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *sc_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *sc_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *lo_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *lo_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = { .nwf = nwf, .pup_diam = pdia, .cobs = 0.0f };
    cacaosim_make_pupil(&pcfg, pup);
    cacaosim_make_ncpa(nwf, pdia, pup, 0.05f, 4040ULL, wf);

    /* 14a. Option (1): Reflective Lyot stop (lyot_refl) vs Option (2) on phase-only Vortex */
    cacaosim_coro_cfg_t vcfg_fpm = {
        .nwf            = nwf,
        .mode           = CACAOSIM_CORO_VORTEX,
        .pad_factor     = 4u,
        .pup_diam       = pdia,
        .lambda_um      = 1.65f,
        .vortex_charge  = 2,
        .lowfs_mode     = CACAOSIM_LOWFS_FPM_REFL,
        .lowfs_pup_diam = 1.0f,
        .lowfs_refl     = 0.90f,
        .lyot_outer     = 0.82f,
        .backend        = CACAOSIM_BACKEND_CPU,
    };
    cacaosim_coro_cfg_t vcfg_lyot = vcfg_fpm;
    vcfg_lyot.lowfs_mode          = CACAOSIM_LOWFS_LYOT_REFL;

    cacaosim_coro_ctx_t vctx_fpm, vctx_lyot;
    cacaosim_coro_init(&vctx_fpm, &vcfg_fpm, NULL, NULL);
    cacaosim_coro_init(&vctx_lyot, &vcfg_lyot, NULL, NULL);

    memset(wf, 0, npix * sizeof(float));
    cacaosim_coro_step_cpu(&vctx_fpm, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double e_vortex_fpm = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        e_vortex_fpm += (double) lo_amp[p] * (double) lo_amp[p];
    }

    cacaosim_coro_step_cpu(&vctx_lyot, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double e_vortex_lyot = 0.0;
    double e_pup_in      = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        e_vortex_lyot += (double) lo_amp[p] * (double) lo_amp[p];
        e_pup_in += (double) pup[p] * (double) pup[p];
    }
    cacaosim_coro_free(&vctx_fpm);
    cacaosim_coro_free(&vctx_lyot);

    /* Also verify exact Lyot power partition |L|^2 + (1 - |L|^2) == 1 in skip_fpm mode */
    float               *p_apod     = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    cacaosim_coro_cfg_t  sk_cfg     = vcfg_lyot;
    sk_cfg.mode                     = CACAOSIM_CORO_CUSTOM_MFT;
    sk_cfg.lowfs_refl               = 1.0f;
    for (uint64_t p = 0; p < npix; p++)
    {
        p_apod[p] = 1.0f;
    }
    cacaosim_coro_masks_t sk_m = { 0 };
    sk_m.pup_amp               = cacaosim_mask_view_2d(p_apod, nwf, nwf);
    cacaosim_coro_ctx_t sk_ctx;
    cacaosim_coro_init_masks(&sk_ctx, &sk_cfg, &sk_m, NULL);
    cacaosim_make_ncpa(nwf, pdia, pup, 0.05f, 4040ULL, wf);
    cacaosim_coro_step_cpu(&sk_ctx, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double lyot_part_err = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        double ein  = (double) pup[p] * (double) pup[p];
        double esum = (double) sc_amp[p] * (double) sc_amp[p] +
                      (double) lo_amp[p] * (double) lo_amp[p];
        lyot_part_err += (esum - ein) * (esum - ein);
    }
    lyot_part_err = sqrt(lyot_part_err / (double) npix);
    cacaosim_coro_free(&sk_ctx);
    free(p_apod);

    snprintf(detail, sizeof(detail),
             "Vortex fpm/Ein=%.1e, lyot_refl/Ein=%.3f, part_rmse=%.2e",
             e_vortex_fpm / e_pup_in, e_vortex_lyot / e_pup_in, lyot_part_err);
    check_cond((e_vortex_fpm / e_pup_in) < 1e-8 && (e_vortex_lyot / e_pup_in) > 0.25 &&
                   lyot_part_err < 1e-6,
               "CORO Option 1: Reflective Lyot stop LOWFS", detail);

    /* 14b. Option (2): Reflective FPM (absorbed light reflected) + lowfs_pup_diam stop */
    cacaosim_coro_cfg_t lcfg_full = {
        .nwf            = nwf,
        .mode           = CACAOSIM_CORO_LYOT_SPOT,
        .n_mft          = 40u,
        .pup_diam       = pdia,
        .lambda_um      = 1.65f,
        .fpm_rad_ld     = 3.0f,
        .fpm_amp        = 0.20f,
        .lowfs_mode     = CACAOSIM_LOWFS_FPM_REFL,
        .lowfs_pup_diam = 1.00f,
        .lowfs_refl     = 1.00f,
        .lyot_outer     = 0.85f,
        .backend        = CACAOSIM_BACKEND_CPU,
    };
    cacaosim_coro_cfg_t lcfg_mid  = lcfg_full;
    lcfg_mid.lowfs_pup_diam       = 0.75f;
    cacaosim_coro_cfg_t lcfg_stop = lcfg_full;
    lcfg_stop.lowfs_pup_diam      = 0.45f;

    cacaosim_coro_ctx_t lctx_full, lctx_mid, lctx_stop;
    cacaosim_coro_init(&lctx_full, &lcfg_full, NULL, NULL);
    cacaosim_coro_init(&lctx_mid, &lcfg_mid, NULL, NULL);
    cacaosim_coro_init(&lctx_stop, &lcfg_stop, NULL, NULL);

    cacaosim_coro_step_cpu(&lctx_full, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double e_lo_100 = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        e_lo_100 += (double) lo_amp[p] * (double) lo_amp[p];
    }

    cacaosim_coro_step_cpu(&lctx_mid, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double e_lo_075 = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        e_lo_075 += (double) lo_amp[p] * (double) lo_amp[p];
    }

    cacaosim_coro_step_cpu(&lctx_stop, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
    double e_lo_045    = 0.0;
    double leak_outside = 0.0;
    float  c_wf        = 0.5f * (float) (nwf - 1u);
    float  r_stop_px   = 0.5f * pdia * 0.45f * (float) nwf + 1.5f;
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            uint64_t p = (uint64_t) y * nwf + x;
            double   e = (double) lo_amp[p] * (double) lo_amp[p];
            e_lo_045 += e;
            if (hypotf((float) x - c_wf, (float) y - c_wf) > r_stop_px)
            {
                leak_outside += e;
            }
        }
    }
    cacaosim_coro_free(&lctx_stop);
    cacaosim_coro_free(&lctx_mid);
    cacaosim_coro_free(&lctx_full);

    snprintf(detail, sizeof(detail), "E(1.00D)=%.1f > E(0.75D)=%.1f > E(0.45D)=%.1f, leak=%.1e",
             e_lo_100, e_lo_075, e_lo_045, leak_outside);
    check_cond(e_lo_100 > e_lo_075 && e_lo_075 > e_lo_045 && e_lo_045 > 10.0 &&
                   leak_outside < 1e-12,
               "CORO Option 2: FPM-refl + lowfs_pup_diam stop", detail);

    /* 14c. CPU vs CUDA parity on both LOWFS modes (MFT fpm_refl, FFT fpm_refl, FFT lyot_refl) */
    if (cacaosim_cuda_available())
    {
        float *g_sc_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *g_sc_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *g_lo_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *g_lo_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));

        /* 1) MFT Lyot spot + fpm_refl + lowfs_pup_diam=0.72 */
        cacaosim_coro_cfg_t c1_cpu = lcfg_mid;
        c1_cpu.lowfs_pup_diam      = 0.72f;
        cacaosim_coro_cfg_t c1_gpu = c1_cpu;
        c1_gpu.backend             = CACAOSIM_BACKEND_CUDA;
        cacaosim_coro_ctx_t x1_c, x1_g;
        cacaosim_coro_init(&x1_c, &c1_cpu, NULL, NULL);
        cacaosim_coro_init(&x1_g, &c1_gpu, NULL, NULL);
        cacaosim_coro_step_cpu(&x1_c, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
        cacaosim_coro_step_beam(&x1_g, wf, pup, g_sc_opd, g_sc_amp, g_lo_opd, g_lo_amp, NULL, NULL,
                                NULL, NULL, NULL, NULL);
        double err_mft_fpm = rel_l2_f32(lo_amp, g_lo_amp, npix);
        cacaosim_coro_free(&x1_g);
        cacaosim_coro_free(&x1_c);

        /* 2) Custom FFT focal amplitude spot + fpm_refl + lowfs_pup_diam=0.75 */
        const uint32_t nfft2 = nwf * 2u;
        float         *fft_a = (float *) cacaosim_aligned_calloc(
            (size_t) nfft2 * nfft2, sizeof(float));
        float cf2 = 0.5f * (float) (nfft2 - 1u);
        for (uint32_t v = 0; v < nfft2; v++)
        {
            for (uint32_t u = 0; u < nfft2; u++)
            {
                float r               = hypotf((float) u - cf2, (float) v - cf2);
                fft_a[v * nfft2 + u]  = (r <= 5.5f) ? 0.15f : 1.0f;
            }
        }
        cacaosim_coro_cfg_t c2_cpu = {
            .nwf            = nwf,
            .mode           = CACAOSIM_CORO_CUSTOM_FFT,
            .pad_factor     = 2u,
            .pup_diam       = pdia,
            .lambda_um      = 1.65f,
            .lowfs_mode     = CACAOSIM_LOWFS_FPM_REFL,
            .lowfs_pup_diam = 0.75f,
            .lowfs_refl     = 0.95f,
            .lyot_outer     = 0.84f,
            .backend        = CACAOSIM_BACKEND_CPU,
        };
        cacaosim_coro_cfg_t   c2_gpu = c2_cpu;
        c2_gpu.backend               = CACAOSIM_BACKEND_CUDA;
        cacaosim_coro_masks_t m2     = { 0 };
        m2.fpm_amp                   = cacaosim_mask_view_2d(fft_a, nfft2, nfft2);
        cacaosim_coro_ctx_t x2_c, x2_g;
        cacaosim_coro_init_masks(&x2_c, &c2_cpu, &m2, NULL);
        cacaosim_coro_init_masks(&x2_g, &c2_gpu, &m2, NULL);
        cacaosim_coro_step_cpu(&x2_c, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
        cacaosim_coro_step_beam(&x2_g, wf, pup, g_sc_opd, g_sc_amp, g_lo_opd, g_lo_amp, NULL, NULL,
                                NULL, NULL, NULL, NULL);
        double err_fft_fpm = rel_l2_f32(lo_amp, g_lo_amp, npix);
        cacaosim_coro_free(&x2_g);
        cacaosim_coro_free(&x2_c);
        free(fft_a);

        /* 3) Vortex FFT + lyot_refl */
        cacaosim_coro_cfg_t c3_cpu = vcfg_lyot;
        cacaosim_coro_cfg_t c3_gpu = c3_cpu;
        c3_gpu.backend             = CACAOSIM_BACKEND_CUDA;
        cacaosim_coro_ctx_t x3_c, x3_g;
        cacaosim_coro_init(&x3_c, &c3_cpu, NULL, NULL);
        cacaosim_coro_init(&x3_g, &c3_gpu, NULL, NULL);
        cacaosim_coro_step_cpu(&x3_c, wf, pup, sc_opd, sc_amp, lo_opd, lo_amp);
        cacaosim_coro_step_beam(&x3_g, wf, pup, g_sc_opd, g_sc_amp, g_lo_opd, g_lo_amp, NULL, NULL,
                                NULL, NULL, NULL, NULL);
        double err_fft_lyot = rel_l2_f32(lo_amp, g_lo_amp, npix);
        cacaosim_coro_free(&x3_g);
        cacaosim_coro_free(&x3_c);

        snprintf(detail, sizeof(detail), "MFT_fpm=%.2e, FFT_fpm=%.2e, FFT_lyot=%.2e",
                 err_mft_fpm, err_fft_fpm, err_fft_lyot);
        check_cond(err_mft_fpm < 5e-5 && err_fft_fpm < 5e-5 && err_fft_lyot < 5e-5,
                   "CORO+LOWFS dual modes CPU vs CUDA parity", detail);

        free(g_lo_amp);
        free(g_lo_opd);
        free(g_sc_amp);
        free(g_sc_opd);
    }

    /* 14d. Static Wavefront Error [OPD m]: synthesis, Maréchal Strehl, .bench round-trip & CUDA */
    float *wfe_m = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    const float target_rms_m = 80.0e-9f;
    cacaosim_make_wfe_m(nwf, pdia, pup, target_rms_m, 1.6f, 2026ULL, wfe_m);

    double w_sum = 0.0, w_mean = 0.0, w_var = 0.0;
    for (uint64_t p = 0; p < npix; p++)
    {
        double w = (double) pup[p];
        w_sum += w;
        w_mean += w * (double) wfe_m[p];
    }
    w_mean /= w_sum;
    for (uint64_t p = 0; p < npix; p++)
    {
        double w = (double) pup[p];
        double d = (double) wfe_m[p] - w_mean;
        w_var += w * d * d;
    }
    double meas_rms_m = sqrt(w_var / w_sum);
    double rms_rel    = fabs(meas_rms_m - (double) target_rms_m) / (double) target_rms_m;
    snprintf(detail, sizeof(detail), "target=%.2e m, measured=%.2e m, rel_err=%.2e",
             (double) target_rms_m, meas_rms_m, rms_rel);
    check_cond(rms_rel < 1e-5 && fabs(w_mean) < 1e-12,
               "cacaosim_make_wfe_m pupil RMS in [meter]", detail);

    const char *wfe_bench_txt =
        "[bench]\n"
        "name = \"wfe_opd_meter_test\"\n"
        "nwf = 64\n"
        "pup_diam = 0.875\n"
        "cobs = 0.0\n"
        "nspider = 0\n"
        "backend = \"cpu\"\n"
        "out_beam = \"b_in\"\n"
        "[wfe.stat0]\n"
        "in = \"b_in\"\n"
        "out = \"b_wfe\"\n"
        "in_wfe = \"csim_val_wfe_m\"\n"
        "rms_nm = 80.0\n"
        "psd_alpha = 1.6\n"
        "wfe_gain = 1.0\n"
        "wfe_seed = 2026\n"
        "[coro.c0]\n"
        "in = \"b_wfe\"\n"
        "out = \"b_sci\"\n"
        "out_lowfs = \"b_lo\"\n"
        "mode = \"lyot_spot\"\n"
        "lowfs_mode = \"lyot_refl\"\n"
        "lowfs_pup_diam = 0.80\n"
        "[zwfs.lo]\n"
        "in = \"b_lo\"\n"
        "out_cam = \"lo_cam\"\n"
        "ncam = 32\n"
        "photon_noise = 0\n"
        "ron_e = 0.0\n"
        "out_dtype = \"float32\"\n"
        "[fpcam.sci]\n"
        "in = \"b_wfe\"\n"
        "out_cam = \"sci_cam\"\n"
        "ncam = 64\n"
        "lambda_um = 1.65\n"
        "bw_frac = 0.01\n"
        "nlambda = 1\n"
        "pixscale_ld = 3.0\n"
        "photon_noise = 0\n"
        "ron_e = 0.0\n"
        "bias_adu = 0.0\n"
        "out_dtype = \"float32\"\n";

    cacaosim_bench_cfg_t wcfg0, wcfg1;
    char                 wfmt[8192];
    int wp_ok = (cacaosim_bench_parse_str(wfe_bench_txt, &wcfg0, err, sizeof(err)) == 0);
    int wf_ln = wp_ok ? cacaosim_bench_format_str(&wcfg0, wfmt, sizeof(wfmt)) : -1;
    int wr_ok = (wf_ln > 0 && cacaosim_bench_parse_str(wfmt, &wcfg1, err, sizeof(err)) == 0 &&
                 wcfg1.nodes[0].kind == CACAOSIM_NODE_WFE &&
                 fabsf(wcfg1.nodes[0].wfe_rms_nm - 80.0f) < 1e-4f &&
                 wcfg1.nodes[1].coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL &&
                 fabsf(wcfg1.nodes[1].coro.lowfs_pup_diam - 0.80f) < 1e-4f);

    cacaosim_bench_ctx_t wctx;
    int wi_ok = wr_ok && (cacaosim_bench_init(&wctx, &wcfg1, NULL, 0, err, sizeof(err)) == 0);
    float sr_80nm = 0.0f;
    float sr_zero = 0.0f;
    double sr_mar = exp(-pow(2.0 * M_PI * 0.080 / 1.65, 2.0));
    double wfe_gpu_err = 0.0;

    if (wi_ok)
    {
        cacaosim_bench_step(&wctx, NULL, NULL, 0.0f, NULL);
        sr_80nm = wctx.last_strehl_inst;

        wctx.nodes[0].cfg.wfe_gain = 0.0f;
        cacaosim_bench_step(&wctx, NULL, NULL, 0.0f, NULL);
        sr_zero = wctx.last_strehl_inst;
        wctx.nodes[0].cfg.wfe_gain = 1.0f;
        cacaosim_bench_step(&wctx, NULL, NULL, 0.0f, NULL);

        if (cacaosim_cuda_available())
        {
            cacaosim_bench_cfg_t wcfg_gpu = wcfg1;
            wcfg_gpu.backend              = CACAOSIM_BACKEND_CUDA;
            cacaosim_bench_ctx_t wctx_gpu;
            if (cacaosim_bench_init(&wctx_gpu, &wcfg_gpu, NULL, 0, err, sizeof(err)) == 0)
            {
                cacaosim_bench_step(&wctx_gpu, NULL, NULL, 0.0f, NULL);
                int s_sci = cacaosim_bench_find_sensor(&wctx, "sci");
                wfe_gpu_err = rel_l2_f32(cacaosim_bench_sensor_f32(&wctx, s_sci),
                                         cacaosim_bench_sensor_f32(&wctx_gpu, s_sci), 64u * 64u);
                cacaosim_bench_free(&wctx_gpu);
            }
        }
        cacaosim_bench_free(&wctx);
    }

    /* Also test topological add/move/clone/remove of CACAOSIM_NODE_WFE */
    cacaosim_bench_cfg_t ecfg;
    cacaosim_bench_ctx_t ectx;
    cacaosim_bench_preset(&ecfg, CACAOSIM_PRESET_SINGLE_PYRWFS);
    int iw   = cacaosim_bench_add_node(&ecfg, CACAOSIM_NODE_WFE, 0, 0, NULL);
    int ic   = (iw >= 0) ? cacaosim_bench_clone_node(&ecfg, (uint32_t) iw) : -1;
    int im   = (iw >= 0) ? cacaosim_bench_move_node(&ecfg, (uint32_t) iw, -1) : -1;
    int ed_ok = (iw >= 0 && ic >= 0 && im == 0 &&
                 cacaosim_bench_analyze(&ectx, &ecfg, err, sizeof(err)) == 0 &&
                 cacaosim_bench_remove_node(&ecfg, 0u) == 0 &&
                 cacaosim_bench_analyze(&ectx, &ecfg, err, sizeof(err)) == 0);

    snprintf(detail, sizeof(detail), "SR(0)=%.3f, SR(80nm)=%.3f (Mar=%.3f), gpu_err=%.2e, ed=%d",
             sr_zero, sr_80nm, sr_mar, wfe_gpu_err, ed_ok);
    check_cond(wi_ok && ed_ok && fabsf(sr_zero - 1.0f) < 1e-4f &&
                   fabs((double) sr_80nm - sr_mar) < 0.015 && wfe_gpu_err < 5e-5,
               "Static WFE [wfe.<id>] OPD [m] DAG, CUDA & edit", detail);

    /* 14e. cacaosim-CTRL lower-left pupil panel: Array, Beam [pix], [m/pix], [l/D/pix], ["/pix] */
    cacaosim_bench_cfg_t scfg;
    cacaosim_bench_preset(&scfg, CACAOSIM_PRESET_TWO_STAGE);
    /* TWO_STAGE: nwf=128, pup_diam=0.9375 (120.0 pix), tel_diam_m=8.2 (0.0683 m/pix),
     * sci_h: lambda_um=1.65, pixscale_ld=3.0 -> 0.333 l/D/pix, 0.0138 arcsec/pix @1.65um */
    char *sbuf = (char *) malloc(65536u);
    int   sc_ok = 0;
    if (sbuf != NULL)
    {
        int n_b = cacaosim_tui_render_headless(&scfg, CACAOSIM_TUI_VIEW_BUILDER, 128, 38, 1, sbuf,
                                               65536u);
        int ok_b = (n_b > 1500 && strstr(sbuf, "128x128 pix") != NULL &&
                    strstr(sbuf, "120.0 pix") != NULL && strstr(sbuf, "0.0683 m/pix") != NULL &&
                    strstr(sbuf, "0.333 l/D/pix") != NULL &&
                    strstr(sbuf, "0.0138 arcsec/pix @1.65um") != NULL);

        int n_s = cacaosim_tui_render_headless(&scfg, CACAOSIM_TUI_VIEW_SCHEMATIC, 128, 38, 1, sbuf,
                                               65536u);
        int ok_s = (n_s > 1500 && strstr(sbuf, "128x128 pix") != NULL &&
                    strstr(sbuf, "120.0 pix") != NULL && strstr(sbuf, "0.0683 m/pix") != NULL &&
                    strstr(sbuf, "0.333 l/D/pix") != NULL &&
                    strstr(sbuf, "0.0138 arcsec/pix @1.65um") != NULL);
        sc_ok = ok_b && ok_s;
        snprintf(detail, sizeof(detail),
                 "128x128 pix, 120.0 pix, 0.0683 m/pix, 0.333 l/D/pix, 0.0138 arcsec/pix");
        free(sbuf);
    }
    check_cond(sc_ok, "cacaosim-CTRL pupil & focal pixel scale panel", detail);

    free(wfe_m);
    free(lo_amp);
    free(lo_opd);
    free(sc_amp);
    free(sc_opd);
    free(wf);
    free(pup);
}


void test_subaru_lyot_coro_and_llowfs(void)
{
    printf("\n[17] Subaru Telescope Pupil, Lyot Coronagraph & Defocused Lyot-Refl LLOWFS\n");

    const uint32_t nwf  = 128u;
    const uint64_t npix = (uint64_t) nwf * nwf;
    float         *pup  = (float *) calloc(npix, sizeof(float));
    float         *opd  = (float *) calloc(npix, sizeof(float));
    char           err[256] = { 0 };
    char           det[256] = { 0 };

    /* 1. Subaru Nasmyth-IR offset-V spider geometry & 4-quadrant mirror symmetry */
    cacaosim_pupil_cfg_t scfg = {
        .nwf           = nwf,
        .pup_diam      = 0.9375f,
        .cobs          = 0.307f,
        .nspider       = 4,
        .spider_w      = 0.02314f,
        .spider_deg    = 51.75f,
        .spider_offset = 0.08289f,
    };
    double clear_area = cacaosim_make_pupil(&scfg, pup);

    double max_sym_err = 0.0;
    for (uint32_t y = 0; y < nwf; y++)
    {
        uint32_t ym = nwf - 1u - y;
        for (uint32_t x = 0; x < nwf; x++)
        {
            uint32_t xm = nwf - 1u - x;
            float    v  = pup[y * nwf + x];
            max_sym_err = fmax(max_sym_err, fabs((double) v - (double) pup[y * nwf + xm]));
            max_sym_err = fmax(max_sym_err, fabs((double) v - (double) pup[ym * nwf + x]));
        }
    }

    const float ctr    = 0.5f * (float) (nwf - 1u);
    const float d_px   = scfg.pup_diam * (float) nwf;
    const float ang    = 51.75f * (CACAOSIM_PI_F / 180.0f);
    /* Sample midpoint along the Q1 Subaru V-vane: (off_px + s*cos(51.75), s*sin(51.75)) */
    const float s_test = 0.32f * d_px;
    uint32_t    vx     = (uint32_t) lroundf(ctr + 0.08289f * d_px + s_test * cosf(ang));
    uint32_t    vy     = (uint32_t) lroundf(ctr + s_test * sinf(ang));
    /* Sample radial 45-deg point at r = 0.25*D (clear on Subaru because V-vane is offset +X) */
    uint32_t    dx45   = (uint32_t) lroundf(ctr + 0.175f * d_px);
    uint32_t    dy45   = (uint32_t) lroundf(ctr + 0.175f * d_px);
    float       v_vane = pup[vy * nwf + vx];
    float       v_diag = pup[dy45 * nwf + dx45];

    snprintf(det, sizeof(det), "area=%.1f px, sym_err=%.1e, amp_subaru_vane=%.3f, amp_45deg=%.3f",
             clear_area, max_sym_err, v_vane, v_diag);
    check_cond(clear_area > 8000.0 && max_sym_err < 1e-6 && v_vane < 0.05f && v_diag > 0.99f,
               "Subaru Nasmyth-IR offset-V spider pupil geometry", det);

    /* 2. .bench round-trip, skip_fpcam & calib_fast focal-plane WFS, and LLOWFS sensitivity */
    const char *bench_txt =
        "[bench]\n"
        "name          = \"subaru_coro_llowfs\"\n"
        "nwf           = 128\n"
        "pup_diam      = 0.9375\n"
        "pupil_geom    = \"subaru\"\n"
        "tput_tel      = 0.20\n"
        "star_mag      = 5.0\n"
        "master_hz     = 2000.0\n"
        "backend       = \"cpu\"\n"
        "\n"
        "[coro.coro_nir]\n"
        "in                 = \"b_pup\"\n"
        "out                = \"b_coro\"\n"
        "out_lowfs          = \"b_lowfs\"\n"
        "out_pre_lyot       = \"coro_pre_lyot\"\n"
        "out_pre_lyot_long  = \"coro_pre_lyot_long\"\n"
        "mode               = \"lyot_spot\"\n"
        "lambda_um          = 1.65\n"
        "bw_frac            = 0.18\n"
        "nlambda            = 3\n"
        "fpm_rad_ld         = 3.0\n"
        "fpm_amp            = 0.0\n"
        "lowfs_mode         = \"lyot_refl\"\n"
        "lowfs_refl         = 0.95\n"
        "tput               = 0.92\n"
        "lyot_outer         = 0.85\n"
        "lyot_obs           = 0.38\n"
        "lyot_nspider       = 4\n"
        "lyot_spider_w      = 0.040\n"
        "lyot_spider_deg    = 51.75\n"
        "lyot_spider_offset = 0.08289\n"
        "\n"
        "[fpcam.nir_coro]\n"
        "in            = \"b_coro\"\n"
        "out_cam       = \"psf_nir_coro\"\n"
        "out_long      = \"psf_nir_coro_long\"\n"
        "ncam          = 64\n"
        "prop_mode     = \"mft\"\n"
        "lambda_um     = 1.65\n"
        "bw_frac       = 0.18\n"
        "nlambda       = 3\n"
        "pixscale_ld   = 2.5\n"
        "photon_noise  = 0\n"
        "ron_e         = 0.0\n"
        "bias_adu      = 0.0\n"
        "out_dtype     = \"float32\"\n"
        "\n"
        "[wfe.lowfs_defoc]\n"
        "in         = \"b_lowfs\"\n"
        "out        = \"b_lowfs_defoc\"\n"
        "in_wfe     = \"csim_lowfs_defoc\"\n"
        "rms_nm     = 0.0\n"
        "defocus_nm = 200.0\n"
        "wfe_gain   = 1.0\n"
        "tput       = 0.98\n"
        "\n"
        "[fpcam.wfs_lowfs]\n"
        "in            = \"b_lowfs_defoc\"\n"
        "out_cam       = \"csim_wfs_lowfs\"\n"
        "is_wfs        = 1\n"
        "ncam          = 64\n"
        "prop_mode     = \"mft\"\n"
        "lambda_um     = 1.65\n"
        "bw_frac       = 0.18\n"
        "nlambda       = 3\n"
        "pixscale_ld   = 2.0\n"
        "photon_noise  = 0\n"
        "ron_e         = 0.0\n"
        "bias_adu      = 0.0\n"
        "out_dtype     = \"float32\"\n";

    cacaosim_bench_cfg_t b0, b1;
    char                 fmt_buf[8192];
    int ok_p0 = (cacaosim_bench_parse_str(bench_txt, &b0, err, sizeof(err)) == 0);
    int flen  = ok_p0 ? cacaosim_bench_format_str(&b0, fmt_buf, sizeof(fmt_buf)) : -1;
    int ok_rt = (flen > 0 && cacaosim_bench_parse_str(fmt_buf, &b1, err, sizeof(err)) == 0 &&
                 fabsf(b1.tel_diam_m - 7.95f) < 1e-4f &&
                 fabsf(b1.cobs - 0.307f) < 1e-4f &&
                 fabsf(b1.spider_offset - 0.08289f) < 1e-4f &&
                 fabsf(b1.tput_tel - 0.20f) < 1e-4f &&
                 fabsf(b1.nodes[0].coro.lyot_spider_offset - 0.08289f) < 1e-4f &&
                 strcmp(b1.nodes[0].out_pre_lyot, "coro_pre_lyot") == 0 &&
                 strcmp(b1.nodes[0].out_pre_lyot_long, "coro_pre_lyot_long") == 0 &&
                 fabsf(b1.nodes[2].wfe_defocus_nm - 200.0f) < 1e-3f &&
                 b1.nodes[3].is_wfs == 1);

    cacaosim_bench_ctx_t ctx;
    int ok_init = ok_rt && (cacaosim_bench_init(&ctx, &b1, NULL, 0, err, sizeof(err)) == 0);
    if (ok_init)
    {
        /* Verify oversized Lyot stop masks 100% of entrance spider vanes inside [0.39, 0.84] D */
        const float *lyot = ctx.nodes[0].coro_ctx.lyot_mask;
        float        leak = 0.0f;
        for (uint32_t y = 0; y < nwf; y++)
        {
            float dy = ((float) y - ctr) / (0.5f * d_px);
            for (uint32_t x = 0; x < nwf; x++)
            {
                float dx = ((float) x - ctr) / (0.5f * d_px);
                float r  = hypotf(dx, dy);
                if (r > 0.39f && r < 0.84f)
                {
                    float blocked_in = 1.0f - ctx.pup_ptr[y * nwf + x];
                    if (blocked_in > 0.5f && lyot[y * nwf + x] > leak)
                    {
                        leak = lyot[y * nwf + x];
                    }
                }
            }
        }

        /* Nominal flat wavefront step: check coronagraph rejection & skip_fpcam WFS preservation */
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
        float  coro_sr    = ctx.last_strehl_inst;
        float  f_pre_dl   = ctx.nodes[0].coro_ctx.last_frac_pre_lyot;
        float  f_tr_dl    = ctx.nodes[0].coro_ctx.last_frac_lyot_trans;
        float  f_lo_dl    = ctx.nodes[0].coro_ctx.last_frac_lowfs;
        double e_part_err = fabs((double) f_tr_dl + (double) f_lo_dl / (0.95 * 0.95) -
                                 (double) f_pre_dl);

        int s_coro  = cacaosim_bench_find_sensor(&ctx, "nir_coro");
        int s_lowfs = cacaosim_bench_find_sensor(&ctx, "wfs_lowfs");
        float *i0   = (float *) calloc(64u * 64u, sizeof(float));
        float *ip   = (float *) calloc(64u * 64u, sizeof(float));
        float *im   = (float *) calloc(64u * 64u, sizeof(float));
        memcpy(i0, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        ctx.skip_fpcam = 1;
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
        int skip_ok = (ctx.nodes[ctx.sensor_node_idx[s_coro]].ready_this_tick == 0 &&
                       ctx.nodes[ctx.sensor_node_idx[s_lowfs]].ready_this_tick == 1 &&
                       fabsf(ctx.last_strehl_inst - coro_sr) < 1e-7f);
        ctx.skip_fpcam = 0;

        /* Test +/-10 nm tip and +/-10 nm defocus push-pull linearity in calib_fast mode */
        ctx.calib_fast = 1;
        snprintf(ctx.calib_wfs_out, sizeof(ctx.calib_wfs_out), "csim_wfs_lowfs");
        b1.wf_unit = CACAOSIM_WFUNIT_OPD_UM;
        ctx.cfg.wf_unit = CACAOSIM_WFUNIT_OPD_UM;

        for (uint32_t y = 0; y < nwf; y++)
        {
            for (uint32_t x = 0; x < nwf; x++)
            {
                float xn         = ((float) x - ctr) / (0.5f * d_px);
                opd[y * nwf + x] = 0.010f * 2.0f * xn; /* +10 nm RMS Tip */
            }
        }
        cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);
        memcpy(ip, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));
        cacaosim_bench_step(&ctx, opd, NULL, -1.0f, NULL);
        memcpy(im, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        double tip_dot = 0.0, tip_np = 0.0, tip_nm = 0.0;
        for (size_t k = 0; k < 64u * 64u; k++)
        {
            double dp = (double) ip[k] - (double) i0[k];
            double dm = (double) im[k] - (double) i0[k];
            tip_dot += dp * dm;
            tip_np += dp * dp;
            tip_nm += dm * dm;
        }
        double tip_cos = tip_dot / (sqrt(tip_np * tip_nm) + 1e-30);

        for (uint32_t y = 0; y < nwf; y++)
        {
            float yn = ((float) y - ctr) / (0.5f * d_px);
            for (uint32_t x = 0; x < nwf; x++)
            {
                float xn         = ((float) x - ctr) / (0.5f * d_px);
                float r2         = xn * xn + yn * yn;
                opd[y * nwf + x] = 0.010f * 1.7320508f * (2.0f * r2 - 1.0f); /* +10 nm Z4 */
            }
        }
        cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);
        memcpy(ip, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));
        cacaosim_bench_step(&ctx, opd, NULL, -1.0f, NULL);
        memcpy(im, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        double foc_dot = 0.0, foc_np = 0.0, foc_nm = 0.0;
        for (size_t k = 0; k < 64u * 64u; k++)
        {
            double dp = (double) ip[k] - (double) i0[k];
            double dm = (double) im[k] - (double) i0[k];
            foc_dot += dp * dm;
            foc_np += dp * dp;
            foc_nm += dm * dm;
        }
        double foc_cos = foc_dot / (sqrt(foc_np * foc_nm) + 1e-30);

        double gpu_err = 0.0;
        if (cacaosim_cuda_available())
        {
            ctx.calib_fast       = 0;
            ctx.calib_wfs_out[0] = '\0';
            cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);

            cacaosim_bench_cfg_t bg = b1;
            bg.backend              = CACAOSIM_BACKEND_CUDA;
            bg.wf_unit              = CACAOSIM_WFUNIT_OPD_UM;
            cacaosim_bench_ctx_t cg;
            if (cacaosim_bench_init(&cg, &bg, NULL, 0, err, sizeof(err)) == 0)
            {
                cacaosim_bench_step(&cg, opd, NULL, 1.0f, NULL);
                gpu_err = fmax(rel_l2_f32(cacaosim_bench_sensor_f32(&ctx, s_coro),
                                          cacaosim_bench_sensor_f32(&cg, s_coro), 64u * 64u),
                               rel_l2_f32(cacaosim_bench_sensor_f32(&ctx, s_lowfs),
                                          cacaosim_bench_sensor_f32(&cg, s_lowfs), 64u * 64u));
                gpu_err = fmax(gpu_err,
                               rel_l2_f32(ctx.nodes[0].coro_ctx.cpu_pre_lyot_int,
                                          cg.nodes[0].coro_ctx.cpu_pre_lyot_int, nwf * nwf));
                gpu_err = fmax(gpu_err,
                               fabs((double) ctx.nodes[0].coro_ctx.last_frac_lowfs -
                                    (double) cg.nodes[0].coro_ctx.last_frac_lowfs));
                cacaosim_bench_free(&cg);
            }
            else
            {
                gpu_err = 1.0;
            }
        }

        snprintf(det, sizeof(det),
                 "f_pre=%.3f, f_lo=%.3f, part=%.2e, coro_sr=%.2e, tip=%.3f, foc=%.3f, gpu=%.2e",
                 f_pre_dl, f_lo_dl, e_part_err, coro_sr, tip_cos, foc_cos, gpu_err);
        check_cond(leak < 1e-6f && coro_sr < 3e-3f && f_pre_dl > 0.08f && f_pre_dl < 0.20f &&
                       f_lo_dl > 0.07f && f_lo_dl < 0.18f && e_part_err < 1e-5 && skip_ok &&
                       tip_np > 1.0 && tip_cos < -0.98 && foc_np > 1.0 && foc_cos < -0.95 &&
                       gpu_err < 5e-5,
                   "Subaru Lyot coro rejection, pre-Lyot/LOWFS budget & GPU parity", det);

        free(im);
        free(ip);
        free(i0);
        cacaosim_bench_free(&ctx);
    }
    else
    {
        check_cond(0, "Subaru Lyot coro .bench parse/init", err);
    }

    free(opd);
    free(pup);
}


/**
 * @brief Section 17b: Validate Nanoscribe IP-S dispersion, SCExAO cone-on-pedestal FPM & LOWFS.
 *
 * Role:
 *   Verifies four physical and numerical contracts for the transparent refractive cone-on-pedestal
 *   SCExAO focal-plane mask architecture:
 *     - IP-S optical constants (`n_hybrid`, `k_PMMA`, 18 um Beer-Lambert transmission at 2.3 um,
 *       and smooth Cauchy extension below 1.0 um).
 *     - All 4 SCExAO mask presets (`170`, `200`, `240`, `290` um) parse/apply/round-trip `.bench`
 *       cleanly and deliver `> 45%` pre-Lyot and `> 40%` LOWFS flux capture with `< 3%` Lyot
 *       leakage on Subaru H-band (`f/28.33`, `20 mm` reflective Lyot stop = `2.2222 D_pup`).
 *     - Full wide-FOV reflective Lyot LOWFS (`lowfs_wide_lyot = 1`, propagated `pup_diam`),
 *       energy conservation `f_tr + f_lo / R^2 == f_pre`, `+/-10 nm` Tip & Z4 Defocus linearity,
 *       and CPU vs CUDA parity (`rel_L2 < 5e-5`).
 *     - Deterministic seeded surface roughness (`fpm_rough_nm`, `fpm_rough_seed`).
 *
 * Rationale:
 *   The cone deflects on-axis starlight to `~2.3-2.4 R_pup` at the Lyot stop; validating both
 *   wide-FOV resampling and CPU/GPU parity locks down the coronagraphic LOWFS radiometry and
 *   interaction-matrix fidelity across all four SCExAO masks.
 */
void test_scexao_ips_cone_pedestal_coro(void)
{
    printf("\n[17b] SCExAO Nanoscribe IP-S Cone-on-Pedestal FPM & Wide-FOV Reflective LOWFS\n");

    char err[256] = { 0 };
    char det[256] = { 0 };

    /* 1. Nanoscribe IP-S optical constants (n_hybrid & k_PMMA) */
    const double lam_ref[6] = { 1.0, 1.65, 1.7, 2.0, 2.3, 2.4 };
    const double n_ref[6]   = { 1.50172, 1.49256, 1.49214, 1.49096, 1.48613, 1.48806 };
    const double k_ref[6]   = { 1.21e-7, 1.82e-5, 6.74e-5, 2.34e-5, 5.01e-3, 5.18e-3 };

    double max_n_err = 0.0;
    double max_k_err = 0.0;
    for (int i = 0; i < 6; i++)
    {
        double nv = cacaosim_optic_glass_n("IP-S", lam_ref[i]);
        double kv = cacaosim_optic_glass_k("IP-S", lam_ref[i]);
        max_n_err = fmax(max_n_err, fabs(nv - n_ref[i]));
        max_k_err = fmax(max_k_err, fabs(kv - k_ref[i]));
    }
    double n_alias  = cacaosim_optic_glass_n("Nanoscribe_IP-S", 1.65);
    double k_alias  = cacaosim_optic_glass_k("IPS", 2.30);
    double n_080    = cacaosim_optic_glass_n("IP-S", 0.80);
    double k_080    = cacaosim_optic_glass_k("IP-S", 0.80);
    double t18_230  = exp(-4.0 * M_PI * k_alias * 18.0 / 2.30);
    int    ips_ok   = (max_n_err < 1e-6 && max_k_err < 1e-8 && fabs(n_alias - 1.49256) < 1e-6 &&
                       n_080 > 1.50172 && fabs(k_080 - 1.21e-7) < 1e-9 &&
                       fabs(t18_230 - 0.6111) < 1e-3);
    snprintf(det, sizeof(det), "max_dn=%.1e, max_dk=%.1e, n(0.8)=%.5f, T18um(2.3)=%.2f%%",
             max_n_err, max_k_err, n_080, 100.0 * t18_230);
    check_cond(ips_ok, "Nanoscribe IP-S n_hybrid & k_PMMA dispersion", det);

    /* 2. All 4 SCExAO mask presets: parse/apply + Subaru H-band flux & rejection sweep */
    static const int    k_presets[4] = { CACAOSIM_CORO_FPM_SCEXAO_IPS_170,
                                         CACAOSIM_CORO_FPM_SCEXAO_IPS_200,
                                         CACAOSIM_CORO_FPM_SCEXAO_IPS_240,
                                         CACAOSIM_CORO_FPM_SCEXAO_IPS_290 };
    static const char  *k_tokens[4]  = { "170", "scexao_ips_200", "240", "scexao_ips_290" };
    static const float  k_diams[4]   = { 170.0f, 200.0f, 240.0f, 290.0f };
    static const float  k_hcones[4]  = { 7.37f, 8.14f, 10.14f, 12.06f };

    int   preset_ok  = 1;
    float min_f_lo   = 1.0f;
    float max_f_tr   = 0.0f;
    float max_corosr = 0.0f;

    const char *bench_tpl =
        "[bench]\n"
        "name          = \"scexao_ips_cone_test\"\n"
        "nwf           = 128\n"
        "pup_diam      = 0.9375\n"
        "pupil_geom    = \"subaru\"\n"
        "tput_tel      = 0.20\n"
        "star_mag      = 5.0\n"
        "master_hz     = 2000.0\n"
        "backend       = \"cpu\"\n"
        "\n"
        "[coro.coro_nir]\n"
        "in                 = \"b_pup\"\n"
        "out                = \"b_coro\"\n"
        "out_lowfs          = \"b_lowfs\"\n"
        "out_pre_lyot       = \"coro_pre_lyot\"\n"
        "out_pre_lyot_long  = \"coro_pre_lyot_long\"\n"
        "mode               = \"cone_pedestal\"\n"
        "fpm_preset         = \"%s\"\n"
        "fpm_rough_seed     = 12345\n"
        "lambda_um          = 1.65\n"
        "bw_frac            = 0.18\n"
        "nlambda            = 5\n"
        "n_mft              = 96\n"
        "lowfs_mode         = \"lyot_refl\"\n"
        "lowfs_pup_diam     = 2.2222\n"
        "lowfs_refl         = 0.95\n"
        "tput               = 0.92\n"
        "lyot_outer         = 0.85\n"
        "lyot_obs           = 0.38\n"
        "lyot_nspider       = 4\n"
        "lyot_spider_w      = 0.040\n"
        "lyot_spider_deg    = 51.75\n"
        "lyot_spider_offset = 0.08289\n"
        "\n"
        "[fpcam.nir_coro]\n"
        "in            = \"b_coro\"\n"
        "out_cam       = \"psf_nir_coro\"\n"
        "ncam          = 64\n"
        "prop_mode     = \"mft\"\n"
        "lambda_um     = 1.65\n"
        "bw_frac       = 0.18\n"
        "nlambda       = 5\n"
        "pixscale_ld   = 2.5\n"
        "photon_noise  = 0\n"
        "ron_e         = 0.0\n"
        "bias_adu      = 0.0\n"
        "out_dtype     = \"float32\"\n"
        "\n"
        "[wfe.lowfs_defoc]\n"
        "in         = \"b_lowfs\"\n"
        "out        = \"b_lowfs_defoc\"\n"
        "in_wfe     = \"csim_lowfs_defoc\"\n"
        "rms_nm     = 0.0\n"
        "defocus_nm = 200.0\n"
        "wfe_gain   = 1.0\n"
        "tput       = 0.98\n"
        "\n"
        "[fpcam.wfs_lowfs]\n"
        "in            = \"b_lowfs_defoc\"\n"
        "out_cam       = \"csim_wfs_lowfs\"\n"
        "is_wfs        = 1\n"
        "ncam          = 64\n"
        "prop_mode     = \"mft\"\n"
        "lambda_um     = 1.65\n"
        "bw_frac       = 0.18\n"
        "nlambda       = 5\n"
        "pixscale_ld   = 2.0\n"
        "photon_noise  = 0\n"
        "ron_e         = 0.0\n"
        "bias_adu      = 0.0\n"
        "out_dtype     = \"float32\"\n";

    char bench_buf[4096];
    char fmt_buf[8192];

    for (int m = 0; m < 4; m++)
    {
        int parsed = cacaosim_coro_parse_fpm_preset(k_tokens[m]);
        cacaosim_coro_cfg_t tcfg = { 0 };
        cacaosim_coro_apply_fpm_preset(&tcfg, parsed);
        if (parsed != k_presets[m] || fabsf(tcfg.fpm_diam_um - k_diams[m]) > 1e-4f ||
            fabsf(tcfg.fpm_cone_h_um - k_hcones[m]) > 1e-4f ||
            fabsf(tcfg.fpm_ped_h_um - 6.0f) > 1e-4f ||
            fabsf(tcfg.fpm_apex_rad_um - 1.0f) > 1e-4f ||
            fabsf(tcfg.fpm_rough_nm - 7.5f) > 1e-4f ||
            fabsf(tcfg.fpm_f_num - 28.33f) > 1e-4f || strcmp(tcfg.fpm_mat, "IP-S") != 0)
        {
            preset_ok = 0;
        }

        snprintf(bench_buf, sizeof(bench_buf), bench_tpl,
                 cacaosim_coro_fpm_preset_name(k_presets[m]));
        cacaosim_bench_cfg_t c0, c1;
        if (cacaosim_bench_parse_str(bench_buf, &c0, err, sizeof(err)) != 0 ||
            cacaosim_bench_format_str(&c0, fmt_buf, sizeof(fmt_buf)) <= 0 ||
            cacaosim_bench_parse_str(fmt_buf, &c1, err, sizeof(err)) != 0)
        {
            preset_ok = 0;
            continue;
        }
        if (c1.nodes[0].coro.mode != CACAOSIM_CORO_CONE_PEDESTAL ||
            c1.nodes[0].coro.fpm_preset != k_presets[m] ||
            fabsf(c1.nodes[0].coro.fpm_diam_um - k_diams[m]) > 1e-3f ||
            fabsf(c1.nodes[0].coro.fpm_cone_h_um - k_hcones[m]) > 1e-3f ||
            fabsf(c1.nodes[0].coro.lowfs_pup_diam - 2.2222f) > 1e-4f ||
            c1.nodes[0].coro.fpm_rough_seed != 12345ULL)
        {
            preset_ok = 0;
            continue;
        }

        cacaosim_bench_ctx_t ctx;
        if (cacaosim_bench_init(&ctx, &c1, NULL, 0, err, sizeof(err)) != 0)
        {
            preset_ok = 0;
            continue;
        }
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);
        float f_lo = ctx.nodes[0].coro_ctx.last_frac_lowfs;
        float f_tr = ctx.nodes[0].coro_ctx.last_frac_lyot_trans;
        float sr   = ctx.last_strehl_inst;
        if (f_lo < min_f_lo)
        {
            min_f_lo = f_lo;
        }
        if (f_tr > max_f_tr)
        {
            max_f_tr = f_tr;
        }
        if (sr > max_corosr)
        {
            max_corosr = sr;
        }
        if (!ctx.nodes[0].coro_ctx.lowfs_wide_lyot || f_lo < 0.45f || f_tr > 0.025f ||
            sr > 1.5e-2f)
        {
            preset_ok = 0;
        }
        cacaosim_bench_free(&ctx);
    }

    snprintf(det, sizeof(det), "4 masks (170..290um): min_f_lo=%.3f, max_f_tr=%.3f, max_SR=%.2e",
             min_f_lo, max_f_tr, max_corosr);
    check_cond(preset_ok, "All 4 SCExAO IP-S presets round-trip & flux budget", det);

    /* 3. Default 170 um mask: wide-FOV LOWFS budget, linearity & CPU/CUDA parity */
    const uint32_t nwf  = 128u;
    const uint64_t npix = (uint64_t) nwf * nwf;
    float         *opd  = (float *) calloc(npix, sizeof(float));

    snprintf(bench_buf, sizeof(bench_buf), bench_tpl, "scexao_ips_170");
    cacaosim_bench_cfg_t cfg170;
    cacaosim_bench_ctx_t ctx;
    int ok_init = (cacaosim_bench_parse_str(bench_buf, &cfg170, err, sizeof(err)) == 0 &&
                   cacaosim_bench_init(&ctx, &cfg170, NULL, 0, err, sizeof(err)) == 0);
    if (ok_init)
    {
        cacaosim_bench_step(&ctx, NULL, NULL, 0.0f, NULL);

        float  f_pre      = ctx.nodes[0].coro_ctx.last_frac_pre_lyot;
        float  f_tr       = ctx.nodes[0].coro_ctx.last_frac_lyot_trans;
        float  f_lo       = ctx.nodes[0].coro_ctx.last_frac_lowfs;
        float  coro_sr    = ctx.last_strehl_inst;
        double e_part_err = fabs((double) f_tr + (double) f_lo / (0.95 * 0.95) - (double) f_pre);
        float  lo_pd_exp  = 0.9375f / 2.2222f;
        float  lo_pd_got  = ctx.beams[ctx.nodes[0].lowfs_idx].pup_diam;
        float  fp_pd_got  = ctx.nodes[3].fpcam_ctx.cfg.pup_diam;

        int    s_coro  = cacaosim_bench_find_sensor(&ctx, "nir_coro");
        int    s_lowfs = cacaosim_bench_find_sensor(&ctx, "wfs_lowfs");
        float *i0      = (float *) calloc(64u * 64u, sizeof(float));
        float *ip      = (float *) calloc(64u * 64u, sizeof(float));
        float *im      = (float *) calloc(64u * 64u, sizeof(float));
        memcpy(i0, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        ctx.calib_fast = 1;
        snprintf(ctx.calib_wfs_out, sizeof(ctx.calib_wfs_out), "csim_wfs_lowfs");
        ctx.cfg.wf_unit = CACAOSIM_WFUNIT_OPD_UM;
        const float ctr  = 0.5f * (float) (nwf - 1u);
        const float d_px = 0.9375f * (float) nwf;

        for (uint32_t y = 0; y < nwf; y++)
        {
            for (uint32_t x = 0; x < nwf; x++)
            {
                float xn         = ((float) x - ctr) / (0.5f * d_px);
                opd[y * nwf + x] = 0.010f * 2.0f * xn; /* +10 nm RMS Tip */
            }
        }
        cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);
        memcpy(ip, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));
        cacaosim_bench_step(&ctx, opd, NULL, -1.0f, NULL);
        memcpy(im, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        double tip_dot = 0.0, tip_np = 0.0, tip_nm = 0.0;
        for (size_t k = 0; k < 64u * 64u; k++)
        {
            double dp = (double) ip[k] - (double) i0[k];
            double dm = (double) im[k] - (double) i0[k];
            tip_dot += dp * dm;
            tip_np += dp * dp;
            tip_nm += dm * dm;
        }
        double tip_cos = tip_dot / (sqrt(tip_np * tip_nm) + 1e-30);

        for (uint32_t y = 0; y < nwf; y++)
        {
            float yn = ((float) y - ctr) / (0.5f * d_px);
            for (uint32_t x = 0; x < nwf; x++)
            {
                float xn         = ((float) x - ctr) / (0.5f * d_px);
                float r2         = xn * xn + yn * yn;
                opd[y * nwf + x] = 0.010f * 1.7320508f * (2.0f * r2 - 1.0f); /* +10 nm Z4 */
            }
        }
        cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);
        memcpy(ip, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));
        cacaosim_bench_step(&ctx, opd, NULL, -1.0f, NULL);
        memcpy(im, cacaosim_bench_sensor_f32(&ctx, s_lowfs), 64u * 64u * sizeof(float));

        double foc_dot = 0.0, foc_np = 0.0, foc_nm = 0.0;
        for (size_t k = 0; k < 64u * 64u; k++)
        {
            double dp = (double) ip[k] - (double) i0[k];
            double dm = (double) im[k] - (double) i0[k];
            foc_dot += dp * dm;
            foc_np += dp * dp;
            foc_nm += dm * dm;
        }
        double foc_cos = foc_dot / (sqrt(foc_np * foc_nm) + 1e-30);

        /* CPU vs CUDA parity under 10 nm Z4 aberration */
        double gpu_err = 0.0;
        if (cacaosim_cuda_available())
        {
            ctx.calib_fast       = 0;
            ctx.calib_wfs_out[0] = '\0';
            cacaosim_bench_step(&ctx, opd, NULL, 1.0f, NULL);

            cacaosim_bench_cfg_t bg = cfg170;
            bg.backend              = CACAOSIM_BACKEND_CUDA;
            bg.wf_unit              = CACAOSIM_WFUNIT_OPD_UM;
            cacaosim_bench_ctx_t cg;
            if (cacaosim_bench_init(&cg, &bg, NULL, 0, err, sizeof(err)) == 0)
            {
                cacaosim_bench_step(&cg, opd, NULL, 1.0f, NULL);
                gpu_err = fmax(rel_l2_f32(cacaosim_bench_sensor_f32(&ctx, s_coro),
                                          cacaosim_bench_sensor_f32(&cg, s_coro), 64u * 64u),
                               rel_l2_f32(cacaosim_bench_sensor_f32(&ctx, s_lowfs),
                                          cacaosim_bench_sensor_f32(&cg, s_lowfs), 64u * 64u));
                gpu_err = fmax(gpu_err,
                               rel_l2_f32(ctx.nodes[0].coro_ctx.cpu_pre_lyot_int,
                                          cg.nodes[0].coro_ctx.cpu_pre_lyot_int, nwf * nwf));
                gpu_err = fmax(gpu_err,
                               fabs((double) ctx.nodes[0].coro_ctx.last_frac_lowfs -
                                    (double) cg.nodes[0].coro_ctx.last_frac_lowfs));
                cacaosim_bench_free(&cg);
            }
            else
            {
                gpu_err = 1.0;
            }
        }

        snprintf(det, sizeof(det),
                 "f_pre=%.3f, f_lo=%.3f, f_tr=%.3f, sr=%.2e, tip=%.3f, foc=%.3f, gpu=%.2e", f_pre,
                 f_lo, f_tr, coro_sr, tip_cos, foc_cos, gpu_err);
        /* Fine science Lyot grid vs wide 2.2222x LOWFS Lyot grid differ by < 1e-3 in Lyot edge */
        check_cond(f_pre > 0.48f && f_lo > 0.45f && coro_sr < 1.5e-2f && e_part_err < 2e-3 &&
                       fabsf(lo_pd_got - lo_pd_exp) < 1e-4f &&
                       fabsf(fp_pd_got - lo_pd_exp) < 1e-4f && tip_np > 1.0 && tip_cos < -0.97 &&
                       foc_np > 1.0 && foc_cos < -0.95 && gpu_err < 5e-5,
                   "SCExAO 170um cone FPM wide-FOV LOWFS & GPU parity", det);

        free(im);
        free(ip);
        free(i0);
        cacaosim_bench_free(&ctx);
    }
    else
    {
        check_cond(0, "SCExAO 170um cone FPM .bench init", err);
    }

    /* 4. Deterministic surface roughness & zero-roughness invariance */
    cacaosim_bench_cfg_t rcfg_a = cfg170;
    cacaosim_bench_cfg_t rcfg_b = cfg170;
    cacaosim_bench_cfg_t rcfg_z = cfg170;
    rcfg_a.nodes[0].coro.fpm_rough_seed = 777ULL;
    rcfg_b.nodes[0].coro.fpm_rough_seed = 888ULL;
    rcfg_z.nodes[0].coro.fpm_rough_nm   = 0.0f;
    rcfg_z.nodes[0].coro.fpm_rough_seed = 777ULL;

    cacaosim_bench_ctx_t ra1, ra2, rb, rz1, rz2;
    cacaosim_bench_cfg_t rcfg_z2 = rcfg_z;
    rcfg_z2.nodes[0].coro.fpm_rough_seed = 999ULL;

    int r_ok = (cacaosim_bench_init(&ra1, &rcfg_a, NULL, 0, err, sizeof(err)) == 0 &&
                cacaosim_bench_init(&ra2, &rcfg_a, NULL, 0, err, sizeof(err)) == 0 &&
                cacaosim_bench_init(&rb, &rcfg_b, NULL, 0, err, sizeof(err)) == 0 &&
                cacaosim_bench_init(&rz1, &rcfg_z, NULL, 0, err, sizeof(err)) == 0 &&
                cacaosim_bench_init(&rz2, &rcfg_z2, NULL, 0, err, sizeof(err)) == 0);
    if (r_ok)
    {
        cacaosim_bench_step(&ra1, NULL, NULL, 0.0f, NULL);
        cacaosim_bench_step(&ra2, NULL, NULL, 0.0f, NULL);
        cacaosim_bench_step(&rb, NULL, NULL, 0.0f, NULL);
        cacaosim_bench_step(&rz1, NULL, NULL, 0.0f, NULL);
        cacaosim_bench_step(&rz2, NULL, NULL, 0.0f, NULL);

        int    sc       = cacaosim_bench_find_sensor(&ra1, "nir_coro");
        double err_same = rel_l2_f32(cacaosim_bench_sensor_f32(&ra1, sc),
                                     cacaosim_bench_sensor_f32(&ra2, sc), 64u * 64u);
        double err_diff = rel_l2_f32(cacaosim_bench_sensor_f32(&ra1, sc),
                                     cacaosim_bench_sensor_f32(&rb, sc), 64u * 64u);
        double err_zero = rel_l2_f32(cacaosim_bench_sensor_f32(&rz1, sc),
                                     cacaosim_bench_sensor_f32(&rz2, sc), 64u * 64u);
        snprintf(det, sizeof(det), "same_seed=%.1e, diff_seed=%.2e, zero_rough=%.1e", err_same,
                 err_diff, err_zero);
        check_cond(err_same < 1e-7 && err_diff > 1e-4 && err_zero < 1e-7,
                   "Cone FPM surface roughness seed determinism", det);

        cacaosim_bench_free(&rz2);
        cacaosim_bench_free(&rz1);
        cacaosim_bench_free(&rb);
        cacaosim_bench_free(&ra2);
        cacaosim_bench_free(&ra1);
    }
    else
    {
        check_cond(0, "Cone FPM roughness init", err);
    }

    free(opd);
}


