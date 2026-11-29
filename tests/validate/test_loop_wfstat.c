// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_loop_wfstat.c
 * @brief   Closed-loop AO convergence and wavefront statistics CPU/GPU parity tests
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
 * @brief Section 6: Validate end-to-end single-stage closed-loop AO calibration and control.
 *
 * Role:
 *   Couples `cacaosim_dm` (`8x8`), `cacaosim_pyrwfs` (`32x32`, `3 lambda/D` modulation), and
 *   `cacaosim_fpcam` (`64x64` H-band) through a complete AO calibration + real-time control cycle:
 *     1. Push-pull (`+/- 0.02 um`) interaction matrix `I` measurement in noiseless static mode.
 *     2. `2%`-trace Tikhonov-regularized Gauss-Jordan reconstructor
 *        `C = (I^T I + reg * Id)^(-1) I^T`.
 *     3. `120`-frame closed-loop leaky-integrator (`g = 0.35`, leak `0.998`, piston projection)
 *        under `1.0`-frame hardware delay, `100 us` ZOH lag, photon shot noise, and read noise on
 *        a drifting `0.35 um` RMS aberration.
 *
 * Rationale:
 *   Component-level tests cannot detect subtle coordinate-transpose, sign-convention, or scaling
 *   mismatches between DM commands and WFS intensities. Demonstrating H-band Strehl improvement
 *   from degraded open-loop (`< 0.40`) to diffraction-limited closed-loop (`> 0.85`) proves full
 *   physical closed-loop compatibility with `cacao`-style linear matrix reconstruction.
 */
void test_closed_loop_ao(void)
{
    printf("\n=== 6. Closed-Loop AO Calibration & Turbulence Rejection ===\n");
    const uint32_t nwf   = 64;
    const uint32_t nact  = 8;
    const uint32_t nacts = nact * nact;
    const uint32_t nwfs  = 32;
    const uint32_t npwfs = nwfs * nwfs;
    const uint32_t nfp   = 64;

    float *pup = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    cacaosim_pupil_cfg_t pcfg = {
        .nwf = nwf, .pup_diam = 0.90f, .cobs = 0.20f, .nspider = 0, .spider_w = 0.0f,
        .spider_deg = 0.0f
    };
    cacaosim_make_pupil(&pcfg, pup);

    cacaosim_dm_cfg_t dcfg = {
        .nact_x = nact, .nact_y = nact, .nwf = nwf, .dm_diam = 0.90f, .if_coupling = 0.22f,
        .refl_scale = 2.0f, .max_stroke = 5.0f, .dac_bits = 16, .nonlin_quad = 0.0f,
        .dyn_mode = 1, .dt_sec = 0.0005f, .tau_sec = 0.0001f, .f0_hz = 2500.0f, .zeta = 0.7f,
        .delay_frames = 1.0f, .backend = CACAOSIM_BACKEND_AUTO
    };
    cacaosim_pyrwfs_cfg_t wcfg = {
        .nwf = nwf, .pad_factor = 2, .ncam = nwfs, .pup_diam = 0.90f, .lambda_um = 0.80f,
        .mod_rad_ld = 3.0f, .mod_npts = 16, .pup_sep = 0.50f, .roof_ld = 0.0f, .fstop_frac = 0.45f,
        .wf_unit = CACAOSIM_WFUNIT_OPD_UM, .ref_lambda = 0.80f, .rng_seed = 42ULL,
        .backend = CACAOSIM_BACKEND_AUTO,
        .det = { .flux_ph = 200000.0f, .dark_e = 0.0f, .ron_e = 0.2f, .gain_eadu = 1.0f,
                 .bias_adu = 0.0f, .sat_adu = 65535.0f, .shutter = 1, .photon_noise = 1,
                 .out_dtype = 1 }
    };
    cacaosim_fpcam_cfg_t fcfg = {
        .nwf = nwf, .ncam = nfp, .prop_mode = CACAOSIM_FPCAM_PROP_MFT, .pad_factor = 2,
        .pup_diam = 0.90f, .lambda_um = 1.65f, .bw_frac = 0.0f, .nlambda = 1, .pixscale_ld = 3.0f,
        .wf_unit = CACAOSIM_WFUNIT_OPD_UM, .ref_lambda = 1.65f, .rng_seed = 99ULL,
        .backend = CACAOSIM_BACKEND_AUTO,
        .det = { .flux_ph = 500000.0f, .dark_e = 0.0f, .ron_e = 0.5f, .gain_eadu = 1.0f,
                 .bias_adu = 0.0f, .sat_adu = 65535.0f, .shutter = 1, .photon_noise = 1,
                 .out_dtype = 1 }
    };

    cacaosim_dm_ctx_t     dm;
    cacaosim_pyrwfs_ctx_t wfs;
    cacaosim_fpcam_ctx_t  fp;
    cacaosim_dm_init(&dm, &dcfg, NULL);
    cacaosim_pyrwfs_init(&wfs, &wcfg, pup, NULL, dm.cuda_stream);
    cacaosim_fpcam_init(&fp, &fcfg, pup, NULL, dm.cuda_stream);

    float *cmd     = (float *) cacaosim_aligned_calloc(nacts, sizeof(float));
    float *dm_opd  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *wfs_ref = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *wfs_p   = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *wfs_m   = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *imat    = (float *) cacaosim_aligned_calloc((size_t) npwfs * nacts, sizeof(float));
    float *ata     = (float *) cacaosim_aligned_calloc((size_t) nacts * nacts, sizeof(float));
    float *cmat    = (float *) cacaosim_aligned_calloc((size_t) nacts * npwfs, sizeof(float));

    /* Push-pull calibration with noiseless instantaneous DM */
    cacaosim_det_cfg_t cal_det = wcfg.det;
    cal_det.photon_noise       = 0;
    cal_det.ron_e              = 0.0f;
    dm.cfg.dyn_mode            = 0;

    cacaosim_dm_reset(&dm);
    cacaosim_dm_step(&dm, cmd, NULL, 0.0f, 0.0f, 5.0f, dm_opd);
    cacaosim_pyrwfs_step(&wfs, pup, NULL, NULL, dm.use_cuda ? NULL : dm_opd, NULL,
                         dm.use_cuda ? dm.d_opd_out : NULL, 0.0f, 3.0f, &cal_det, NULL, wfs_ref);

    const float poke = 0.02f;
    for (uint32_t a = 0; a < nacts; a++)
    {
        __builtin_memset(cmd, 0, nacts * sizeof(float));
        cmd[a] = poke;
        cacaosim_dm_step(&dm, cmd, NULL, 0.0f, 0.0f, 5.0f, dm_opd);
        cacaosim_pyrwfs_step(&wfs, pup, NULL, NULL, dm.use_cuda ? NULL : dm_opd, NULL,
                             dm.use_cuda ? dm.d_opd_out : NULL, 0.0f, 3.0f, &cal_det, NULL, wfs_p);

        cmd[a] = -poke;
        cacaosim_dm_step(&dm, cmd, NULL, 0.0f, 0.0f, 5.0f, dm_opd);
        cacaosim_pyrwfs_step(&wfs, pup, NULL, NULL, dm.use_cuda ? NULL : dm_opd, NULL,
                             dm.use_cuda ? dm.d_opd_out : NULL, 0.0f, 3.0f, &cal_det, NULL, wfs_m);

        for (uint32_t p = 0; p < npwfs; p++)
        {
            imat[(size_t) p * nacts + a] = (wfs_p[p] - wfs_m[p]) / (2.0f * poke);
        }
    }

    /* Tikhonov regularized reconstructor: C = (I^T I + reg * Id)^(-1) I^T via Gauss-Jordan */
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) nacts, (int) nacts, (int) npwfs,
                1.0f, imat, (int) nacts, imat, (int) nacts, 0.0f, ata, (int) nacts);
    float trace = 0.0f;
    for (uint32_t a = 0; a < nacts; a++)
    {
        trace += ata[(size_t) a * nacts + a];
    }
    float reg = 0.02f * (trace / (float) nacts);
    for (uint32_t a = 0; a < nacts; a++)
    {
        ata[(size_t) a * nacts + a] += reg;
    }

    float *inv = (float *) cacaosim_aligned_calloc((size_t) nacts * nacts, sizeof(float));
    for (uint32_t a = 0; a < nacts; a++)
    {
        inv[(size_t) a * nacts + a] = 1.0f;
    }
    for (uint32_t col = 0; col < nacts; col++)
    {
        float piv = ata[(size_t) col * nacts + col];
        for (uint32_t j = 0; j < nacts; j++)
        {
            ata[(size_t) col * nacts + j] /= piv;
            inv[(size_t) col * nacts + j] /= piv;
        }
        for (uint32_t row = 0; row < nacts; row++)
        {
            if (row == col)
            {
                continue;
            }
            float f = ata[(size_t) row * nacts + col];
            for (uint32_t j = 0; j < nacts; j++)
            {
                ata[(size_t) row * nacts + j] -= f * ata[(size_t) col * nacts + j];
                inv[(size_t) row * nacts + j] -= f * inv[(size_t) col * nacts + j];
            }
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) nacts, (int) npwfs, (int) nacts,
                1.0f, inv, (int) nacts, imat, (int) nacts, 0.0f, cmat, (int) npwfs);

    /* Create 0.35 um RMS evolving low-order aberration & compare open vs closed loop Strehl */
    float *turb_base = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *turb_cur  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *fp_img    = (float *) cacaosim_aligned_calloc((size_t) nfp * nfp, sizeof(float));
    float *ds        = (float *) cacaosim_aligned_calloc(npwfs, sizeof(float));
    float *dcmd      = (float *) cacaosim_aligned_calloc(nacts, sizeof(float));
    cacaosim_make_ncpa(nwf, 0.90f, pup, 0.35f, 2026ULL, turb_base);

    /* Open-loop Strehl */
    cacaosim_fpcam_reset_long(&fp);
    cacaosim_fpcam_step(&fp, pup, NULL, turb_base, NULL, NULL, NULL, 1.0f, &fcfg.det, NULL, fp_img,
                        NULL);
    float strehl_open = fp.last_strehl_peak;

    /* Closed-loop with realistic 1-frame hardware delay + 100 us RC + photon & readout noise */
    dm.cfg.dyn_mode = 1;
    cacaosim_dm_reset(&dm);
    __builtin_memset(cmd, 0, nacts * sizeof(float));
    cacaosim_fpcam_reset_long(&fp);

    for (int iter = 0; iter < 120; iter++)
    {
        float drift = 1.0f + 0.05f * sinf(0.04f * (float) iter);
        for (uint32_t i = 0; i < nwf * nwf; i++)
        {
            turb_cur[i] = drift * turb_base[i];
        }

        cacaosim_dm_step(&dm, cmd, NULL, 1.0f, 0.0001f, 5.0f, dm_opd);
        cacaosim_pyrwfs_step(&wfs, pup, NULL, turb_cur, dm.use_cuda ? NULL : dm_opd, NULL,
                             dm.use_cuda ? dm.d_opd_out : NULL, 1.0f, 3.0f, &wcfg.det, NULL, wfs_p);

        for (uint32_t p = 0; p < npwfs; p++)
        {
            ds[p] = wfs_p[p] - wfs_ref[p];
        }
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int) nacts, (int) npwfs, 1.0f, cmat, (int) npwfs,
                    ds, 1, 0.0f, dcmd, 1);

        float mean_c = 0.0f;
        for (uint32_t a = 0; a < nacts; a++)
        {
            cmd[a] = 0.998f * cmd[a] - 0.35f * dcmd[a];
            mean_c += cmd[a];
        }
        mean_c /= (float) nacts;
        for (uint32_t a = 0; a < nacts; a++)
        {
            cmd[a] -= mean_c;
        }

        if (iter >= 40)
        {
            cacaosim_fpcam_step(&fp, pup, NULL, turb_cur, dm.use_cuda ? NULL : dm_opd, NULL,
                                dm.use_cuda ? dm.d_opd_out : NULL, 1.0f, &fcfg.det, NULL, fp_img,
                                NULL);
        }
    }

    float strehl_closed = fp.long_strehl_peak;
    char  buf[128];
    snprintf(buf, sizeof(buf), "Strehl open=%.3f -> closed=%.3f (1-frame delay + noise)",
             strehl_open, strehl_closed);
    check_cond(strehl_open < 0.40f && strehl_closed > 0.85f,
               "Closed-loop AO calibration & wavefront control", buf);

    cacaosim_fpcam_free(&fp);
    cacaosim_pyrwfs_free(&wfs);
    cacaosim_dm_free(&dm);
    free(dcmd);
    free(ds);
    free(fp_img);
    free(turb_cur);
    free(turb_base);
    free(inv);
    free(cmat);
    free(ata);
    free(imat);
    free(wfs_m);
    free(wfs_p);
    free(wfs_ref);
    free(dm_opd);
    free(cmd);
    free(pup);
}


/**
 * @brief Section 14: CPU vs CUDA parity of the shared wavefront statistics engine.
 *
 * Feeds identical deterministic pseudo-random OPD frames (with per-frame piston offsets) to the
 * CPU path (`cacaosim.wfstat`) and the CUDA in-DAG path (`csim_htsim.wfstat_enable`) of
 * `cacaosim_wfstat_core`, then compares FP64 per-pixel sums, per-frame RMS accumulators, and
 * the 5 captured sample maps. Both paths must agree to round-off since htsim replaces csim_wfstat
 * in fused mode.
 */
void test_wfstat_cpu_gpu_parity(void)
{
    printf("\n[14] Wavefront statistics engine: CPU vs CUDA parity\n");
    if (!cacaosim_cuda_available())
    {
        printf("  [SKIP] No CUDA GPU available\n");
        return;
    }
    const uint32_t nwf = 128, nframes = 200;
    const uint64_t npix = (uint64_t) nwf * nwf;
    float         *pup  = (float *) calloc(npix, sizeof(float));
    float         *h_fr = (float *) calloc(3 * npix, sizeof(float));
    cacaosim_pupil_cfg_t pcfg = { .nwf = nwf, .pup_diam = 0.9375f, .cobs = 0.30f,
                                  .nspider = 4, .spider_w = 0.01f, .spider_deg = 45.0f };
    cacaosim_make_pupil(&pcfg, pup);

    void  *stream = cacaosim_cuda_stream_create();
    float *d_fr[3];
    for (int k = 0; k < 3; k++)
    {
        d_fr[k] = cacaosim_cuda_alloc_f32(npix);
    }
    cacaosim_wfstat_t wc, wg;
    int rc_c = cacaosim_wfstat_init(&wc, nwf, pup, nframes, 0, 0, NULL);
    int rc_g = cacaosim_wfstat_init(&wg, nwf, pup, nframes, 0, 1, stream);
    const uint64_t clip_s0  = 95ULL;
    const uint32_t clip_len = 16u;
    const double   full_stp = 10.0;
    const uint32_t full_cap = 32u;
    if (rc_c == 0)
    {
        rc_c = cacaosim_wfstat_enable_clip(&wc, clip_s0, clip_len);
    }
    if (rc_c == 0)
    {
        rc_c = cacaosim_wfstat_enable_full(&wc, full_stp, full_cap);
    }
    if (rc_g == 0)
    {
        rc_g = cacaosim_wfstat_enable_clip(&wg, clip_s0, clip_len);
    }
    if (rc_g == 0)
    {
        rc_g = cacaosim_wfstat_enable_full(&wg, full_stp, full_cap);
    }
    check_cond(rc_c == 0 && rc_g == 0 && d_fr[2] != NULL, "wfstat CPU + CUDA engines initialize",
               rc_g == 0 ? "ok" : "gpu init failed");
    if (rc_c != 0 || rc_g != 0)
    {
        free(pup);
        free(h_fr);
        return;
    }

    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    for (uint32_t f = 0; f < nframes; f++)
    {
        for (int k = 0; k < 3; k++)
        {
            float piston = 0.05f * (float) (k + 1) * sinf(0.1f * (float) f);
            for (uint64_t i = 0; i < npix; i++)
            {
                seed            = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                float u         = (float) ((seed >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f;
                h_fr[k * npix + i] = piston + (0.6f / (float) (k + 1)) * u;
            }
            cacaosim_cuda_h2d_f32(d_fr[k], h_fr + k * npix, npix, stream);
        }
        const float *hc[3] = { h_fr, h_fr + npix, h_fr + 2 * npix };
        const float *dg[3] = { d_fr[0], d_fr[1], d_fr[2] };
        cacaosim_wfstat_frame(&wc, hc);
        cacaosim_wfstat_frame(&wg, dg);
        cacaosim_cuda_stream_sync(stream);
    }

    double   acc[6];
    uint64_t gpu_ts_len = 0;
    int      rc_f = cacaosim_wfstat_gpu_fetch_sums(wg.gpu, wg.sum_wf, wg.sum2_wf, acc,
                                                   wg.ts_rms, &gpu_ts_len);
    wg.ts_len     = gpu_ts_len;
    double max_rel_sum = 0.0, max_rel_acc = 0.0, max_abs_samp = 0.0, max_rel_ptv = 0.0;
    double max_rel_ts  = 0.0;
    for (int k = 0; k < 3; k++)
    {
        for (uint64_t i = 0; i < npix; i++)
        {
            double ref = fabs(wc.sum2_wf[k][i]) + 1e-12;
            double d1  = fabs(wg.sum_wf[k][i] - wc.sum_wf[k][i]) / sqrt(ref * nframes);
            double d2  = fabs(wg.sum2_wf[k][i] - wc.sum2_wf[k][i]) / ref;
            max_rel_sum = fmax(max_rel_sum, fmax(d1, d2));
        }
        max_rel_acc = fmax(max_rel_acc, fabs(acc[2 * k] - wc.sum_srms[k]) / wc.sum_srms[k]);
        max_rel_acc = fmax(max_rel_acc, fabs(acc[2 * k + 1] - wc.sum_svar[k]) / wc.sum_svar[k]);
        for (uint32_t f = 0; f < nframes; f++)
        {
            double dt = fabs((double) wg.ts_rms[k][f] - (double) wc.ts_rms[k][f]) /
                        fmax((double) wc.ts_rms[k][f], 1e-9);
            max_rel_ts = fmax(max_rel_ts, dt);
        }
        for (int s = 0; s < wc.nsamp; s++)
        {
            max_rel_ptv = fmax(max_rel_ptv, fabs(wg.samp_sptv[s][k] - wc.samp_sptv[s][k]) /
                                                wc.samp_sptv[s][k]);
            for (uint64_t i = 0; i < npix; i++)
            {
                double d = fabs((double) wg.samp_wf[k][s * npix + i] -
                                (double) wc.samp_wf[k][s * npix + i]);
                max_abs_samp = fmax(max_abs_samp, d);
            }
        }
    }
    char det[160];
    snprintf(det, sizeof(det), "frames %lu/%lu, samples %d/%d, ts %lu/%lu",
             (unsigned long) wg.n_frames, (unsigned long) wc.n_frames, wg.nsamp, wc.nsamp,
             (unsigned long) wg.ts_len, (unsigned long) wc.ts_len);
    check_cond(rc_f == 0 && wg.n_frames == nframes && wg.nsamp == 5 && wc.nsamp == 5 &&
                   wg.ts_len == nframes && wc.ts_len == nframes,
               "wfstat GPU/CPU frame + sample + ts bookkeeping", det);
    snprintf(det, sizeof(det), "max rel = %.2e", max_rel_sum);
    check_cond(max_rel_sum < 1e-9, "wfstat per-pixel FP64 sum/sum2 parity", det);
    snprintf(det, sizeof(det), "max rel = %.2e", max_rel_acc);
    check_cond(max_rel_acc < 1e-9, "wfstat per-frame RMS/variance accumulators", det);
    snprintf(det, sizeof(det), "max rel = %.2e", max_rel_ts);
    check_cond(max_rel_ts < 1e-6, "wfstat per-frame RMS time-series GPU/CPU parity", det);
    snprintf(det, sizeof(det), "max |dmap| = %.2e nm, max rel dPTV = %.2e", max_abs_samp,
             max_rel_ptv);
    check_cond(max_abs_samp < 1e-3 && max_rel_ptv < 1e-9, "wfstat sample maps + PTV parity", det);

    double max_abs_clip = 0.0;
    if (wc.clip_n == clip_len && wg.clip_n == clip_len)
    {
        for (uint32_t ci = 0; ci < clip_len; ci++)
        {
            for (uint64_t i = 0; i < npix; i++)
            {
                double dr = fabs((double) wg.clip_wf_raw[ci * npix + i] -
                                 (double) wc.clip_wf_raw[ci * npix + i]);
                double df = fabs((double) wg.clip_wf_final[ci * npix + i] -
                                 (double) wc.clip_wf_final[ci * npix + i]);
                max_abs_clip = fmax(max_abs_clip, fmax(dr, df));
            }
        }
    }
    snprintf(det, sizeof(det), "clip_n=%u/%u (expect %u), max |dclip| = %.2e nm", wg.clip_n,
             wc.clip_n, clip_len, max_abs_clip);
    check_cond(wc.clip_n == clip_len && wg.clip_n == clip_len && max_abs_clip < 1e-3 &&
                   wg.clip_frame[0] == clip_s0 &&
                   wg.clip_frame[clip_len - 1] == clip_s0 + clip_len - 1,
               "wfstat contiguous short-timescale clip GPU/CPU parity", det);

    double max_abs_full = 0.0;
    if (wc.full_n > 0u && wc.full_n == wg.full_n)
    {
        for (uint32_t fi = 0; fi < wg.full_n; fi++)
        {
            for (uint64_t i = 0; i < npix; i++)
            {
                double dr = fabs((double) wg.full_wf_raw[fi * npix + i] -
                                 (double) wc.full_wf_raw[fi * npix + i]);
                double df = fabs((double) wg.full_wf_final[fi * npix + i] -
                                 (double) wc.full_wf_final[fi * npix + i]);
                max_abs_full = fmax(max_abs_full, fmax(dr, df));
            }
        }
    }
    snprintf(det, sizeof(det), "full_n=%u/%u, first=%llu, max |dfull| = %.2e nm", wg.full_n,
             wc.full_n, (unsigned long long) ((wg.full_n > 0u) ? wg.full_frame[0] : 0ULL),
             max_abs_full);
    check_cond(wc.full_n >= 10u && wg.full_n == wc.full_n && max_abs_full < 1e-3 &&
                   wg.full_frame[0] == 1ULL,
               "wfstat strided full-duration capture GPU/CPU parity", det);

    char tmpd[128], pbuf[256];
    snprintf(tmpd, sizeof(tmpd), "/tmp/cacaosim_wfstat_ut_%ld", (long) getpid());
    int rc_w = cacaosim_wfstat_write(&wg, tmpd, 0.0005);
    snprintf(pbuf, sizeof(pbuf), "%s/wf_timeseries.csv", tmpd);
    FILE    *cfp   = fopen(pbuf, "r");
    uint32_t lines = 0;
    if (cfp != NULL)
    {
        char lbuf[256];
        while (fgets(lbuf, sizeof(lbuf), cfp) != NULL)
        {
            lines++;
        }
        fclose(cfp);
    }
    snprintf(pbuf, sizeof(pbuf), "%s/wf_stats.json", tmpd);
    FILE *jfp  = fopen(pbuf, "r");
    int   j_ok = (jfp != NULL);
    if (jfp != NULL)
    {
        fclose(jfp);
    }
    snprintf(pbuf, sizeof(pbuf), "%s/wf_clip_meta.json", tmpd);
    FILE *cmfp  = fopen(pbuf, "r");
    int   cm_ok = (cmfp != NULL);
    if (cmfp != NULL)
    {
        fclose(cmfp);
    }
    snprintf(pbuf, sizeof(pbuf), "%s/wf_full_meta.json", tmpd);
    FILE *fmfp  = fopen(pbuf, "r");
    int   fm_ok = (fmfp != NULL);
    if (fmfp != NULL)
    {
        fclose(fmfp);
    }
    snprintf(det, sizeof(det), "write rc=%d, csv lines=%u (expect %u), clip=%d, full=%d", rc_w,
             lines, nframes + 1, cm_ok, fm_ok);
    check_cond(rc_w == 0 && j_ok && cm_ok && fm_ok && lines == nframes + 1,
               "wfstat writes wf_stats.json + csv + wf_clip_meta + wf_full_meta", det);

    static const char *const ut_files[] = {
        "wf_pupil_mask.fits", "wf_stats.json",     "wf_timeseries.csv",
        "wf_mean_raw.fits",   "wf_std_raw.fits",   "wf_samples_raw.fits",
        "wf_mean_stg1.fits",  "wf_std_stg1.fits",  "wf_samples_stg1.fits",
        "wf_mean_final.fits", "wf_std_final.fits", "wf_samples_final.fits",
        "wf_clip_raw.fits",   "wf_clip_final.fits", "wf_clip_meta.json",
        "wf_full_raw.fits",   "wf_full_final.fits", "wf_full_meta.json",
    };
    for (size_t i = 0; i < sizeof(ut_files) / sizeof(ut_files[0]); i++)
    {
        snprintf(pbuf, sizeof(pbuf), "%s/%s", tmpd, ut_files[i]);
        remove(pbuf);
    }
    rmdir(tmpd);

    cacaosim_wfstat_free(&wc);
    cacaosim_wfstat_free(&wg);

    /* Control-mode orthogonal projection parity (CPU vs CUDA + Parseval identity) */
    cacaosim_wfstat_t wcc, wcg;
    int rc_cc = cacaosim_wfstat_init(&wcc, nwf, pup, nframes, 0, 0, NULL);
    int rc_cg = cacaosim_wfstat_init(&wcg, nwf, pup, nframes, 0, 1, stream);
    if (rc_cc == 0 && rc_cg == 0 && wcc.act_pix > 16)
    {
        uint64_t ap   = wcc.act_pix;
        uint32_t n1   = 4;
        uint32_t ntot = 8;
        float   *Q    = (float *) calloc((size_t) ap * ntot, sizeof(float));
        /* Build 8 orthonormal columns on active pixels via modified Gram-Schmidt */
        for (uint32_t m = 0; m < ntot; m++)
        {
            double mean = 0.0;
            for (uint64_t p = 0; p < ap; p++)
            {
                uint32_t pix = wcc.act_idx[p];
                double   x   = ((double) (pix % nwf) / (double) nwf) - 0.5;
                double   y   = ((double) (pix / nwf) / (double) nwf) - 0.5;
                double   v   = cos((double) (m + 1) * 3.14159 * x + 0.7 * (double) m * y);
                Q[m * ap + p] = (float) v;
                mean += wcc.weights[pix] * v;
            }
            for (uint64_t p = 0; p < ap; p++)
            {
                Q[m * ap + p] = (float) (((double) Q[m * ap + p] - mean) * (double) wcc.act_sw[p]);
            }
            for (uint32_t prev = 0; prev < m; prev++)
            {
                double dot = 0.0;
                for (uint64_t p = 0; p < ap; p++)
                {
                    dot += (double) Q[prev * ap + p] * (double) Q[m * ap + p];
                }
                for (uint64_t p = 0; p < ap; p++)
                {
                    Q[m * ap + p] -= (float) (dot * (double) Q[prev * ap + p]);
                }
            }
            double nrm2 = 0.0;
            for (uint64_t p = 0; p < ap; p++)
            {
                nrm2 += (double) Q[m * ap + p] * (double) Q[m * ap + p];
            }
            double invn = 1.0 / sqrt(fmax(nrm2, 1e-24));
            for (uint64_t p = 0; p < ap; p++)
            {
                Q[m * ap + p] = (float) ((double) Q[m * ap + p] * invn);
            }
        }
        int rb_c = cacaosim_wfstat_set_ctrl_basis(&wcc, Q, n1, ntot, n1, ntot);
        int rb_g = cacaosim_wfstat_set_ctrl_basis(&wcg, Q, n1, ntot, n1, ntot);
        for (uint32_t f = 0; f < nframes && rb_c == 0 && rb_g == 0; f++)
        {
            for (int k = 0; k < 3; k++)
            {
                for (uint64_t i = 0; i < npix; i++)
                {
                    seed               = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                    float u            = (float) ((seed >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f;
                    h_fr[k * npix + i] = (0.5f / (float) (k + 1)) * u;
                }
                /* Inject known in-space mode 0 (within Stg1) and mode 6 (only in Stg2) */
                for (uint64_t p = 0; p < ap; p++)
                {
                    uint32_t pix = wcc.act_idx[p];
                    double   inv = 1.0 / fmax((double) wcc.act_sw[p], 1e-12);
                    h_fr[k * npix + pix] += (float) (0.04 * (double) Q[0 * ap + p] * inv +
                                                     0.03 * (double) Q[6 * ap + p] * inv);
                }
                cacaosim_cuda_h2d_f32(d_fr[k], h_fr + k * npix, npix, stream);
            }
            const float *hc[3] = { h_fr, h_fr + npix, h_fr + 2 * npix };
            const float *dg[3] = { d_fr[0], d_fr[1], d_fr[2] };
            cacaosim_wfstat_frame(&wcc, hc);
            cacaosim_wfstat_frame(&wcg, dg);
            cacaosim_cuda_stream_sync(stream);
        }
        cacaosim_wfstat_sync_gpu(&wcg);
        double max_rel_ctrl = 0.0, max_parseval = 0.0;
        for (int k = 0; k < 3; k++)
        {
            for (uint32_t f = 0; f < nframes; f++)
            {
                double di = fabs((double) wcg.ts_in[k][f] - (double) wcc.ts_in[k][f]) /
                            fmax((double) wcc.ts_in[k][f], 1e-6);
                double do_ = fabs((double) wcg.ts_out[k][f] - (double) wcc.ts_out[k][f]) /
                             fmax((double) wcc.ts_out[k][f], 1e-6);
                max_rel_ctrl = fmax(max_rel_ctrl, fmax(di, do_));
                double tot2  = (double) wcc.ts_rms[k][f] * (double) wcc.ts_rms[k][f];
                double sum2  = (double) wcc.ts_in[k][f] * (double) wcc.ts_in[k][f] +
                               (double) wcc.ts_out[k][f] * (double) wcc.ts_out[k][f];
                max_parseval = fmax(max_parseval, fabs(sum2 - tot2) / fmax(tot2, 1e-9));
            }
        }
        snprintf(det, sizeof(det),
                 "max rel CPU/GPU = %.2e, Parseval = %.2e, stg1_in=%.1f < fin_in=%.1f",
                 max_rel_ctrl, max_parseval, wcc.sum_in_rms[1] / nframes,
                 wcc.sum_in_rms[2] / nframes);
        check_cond(rb_c == 0 && rb_g == 0 && max_rel_ctrl < 1e-4 && max_parseval < 1e-4,
                   "wfstat control-mode in/out projection CPU/GPU parity & Parseval", det);
        free(Q);
    }
    cacaosim_wfstat_free(&wcc);
    cacaosim_wfstat_free(&wcg);
    for (int k = 0; k < 3; k++)
    {
        cacaosim_cuda_free_f32(d_fr[k]);
    }
    cacaosim_cuda_stream_destroy(stream);
    free(pup);
    free(h_fr);
}


