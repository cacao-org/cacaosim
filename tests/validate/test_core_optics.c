// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_core_optics.c
 * @brief   Pupil anti-aliasing, detector noise, beam photometry, TTM, and perturbations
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
 * @brief Section 1: Validate anti-aliased annular pupil geometry and static NCPA RMS calibration.
 *
 * Role:
 *   Verifies `cacaosim_make_pupil()` grayscale aperture integration against exact continuum annulus
 *   area `pi * R_out^2 * (1 - cobs^2)` and checks `cacaosim_make_ncpa()` pupil-weighted mean and
 *   RMS wavefront amplitude (`target_rms = 0.085 um`).
 *
 * Rationale:
 *   Binary (non-anti-aliased) pupil masks suffer `O(1 / N_wf)` perimeter staircase errors (~1..2%
 *   area bias at `N_wf = 128`) and inject spurious high-spatial-frequency diffraction ripples into
 *   coronagraphic Lyot planes and Zernike/Pyramid WFS pupils. Requiring `< 0.4%` area error proves
 *   sub-pixel edge supersampling is active, while `< 1e-6 um` piston residual and `< 1e-4 um` RMS
 *   error guarantee exact wavefront scaling for downstream Maréchal Strehl tests.
 */
void test_pupil_and_ncpa(void)
{
    printf("\n=== 1. Pupil Anti-Aliasing & Static NCPA ===\n");
    const uint32_t nwf  = 128;
    const float    diam = 0.90f;
    const float    cobs = 0.30f;
    float         *pup  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float         *ncpa = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = {
        .nwf        = nwf,
        .pup_diam   = diam,
        .cobs       = cobs,
        .nspider    = 0,
        .spider_w   = 0.0f,
        .spider_deg = 0.0f,
    };
    double area_meas = cacaosim_make_pupil(&pcfg, pup);
    double r_out     = 0.5 * (double) diam * (double) nwf;
    double area_ref  = M_PI * r_out * r_out * (1.0 - (double) cobs * (double) cobs);
    double rel_err   = fabs(area_meas - area_ref) / area_ref;

    char buf[128];
    snprintf(buf, sizeof(buf), "meas=%.1f px, ref=%.1f px, err=%.4f%%", area_meas, area_ref,
             100.0 * rel_err);
    check_cond(rel_err < 0.004, "Annular pupil area matches pi*(R^2-r^2)", buf);

    const float target_rms = 0.085f;
    cacaosim_make_ncpa(nwf, diam, pup, target_rms, 42ULL, ncpa);

    double wsum  = 0.0;
    double wmean = 0.0;
    for (uint32_t i = 0; i < nwf * nwf; i++)
    {
        wsum += pup[i];
        wmean += pup[i] * ncpa[i];
    }
    wmean /= wsum;
    double wvar = 0.0;
    for (uint32_t i = 0; i < nwf * nwf; i++)
    {
        double d = ncpa[i] - wmean;
        wvar += pup[i] * d * d;
    }
    double meas_rms = sqrt(wvar / wsum);
    snprintf(buf, sizeof(buf), "mean=%.2e um, rms=%.5f um vs %.5f um", wmean, meas_rms, target_rms);
    check_cond(fabs(wmean) < 1e-6 && fabs(meas_rms - target_rms) < 1e-4,
               "NCPA Zernike map is zero-mean & exact RMS", buf);

    free(ncpa);
    free(pup);
}


/**
 * @brief Section 2: Validate detector readout noise statistics (shutter darks, Poisson + RON).
 *
 * Role:
 *   Tests `cacaosim_detector_readout_cpu()` across `262,144` uniform pixels in two physical modes:
 *     1. Closed shutter (`shutter = 0`): verifies optical flux isolation, pedestal `bias_adu`, and
 *        Gaussian readout standard deviation `sigma_ADU = ron_e / gain_eadu`.
 *     2. Open shutter (`shutter = 1`): verifies compound Poisson photo-electron + dark current +
 *        Gaussian read-noise mean `bias + (flux + dark) / gain` and variance
 *        `Var(ADU) = (flux + dark + ron_e^2) / gain^2`.
 *
 * Rationale:
 *   WFS thresholded center-of-gravity and optimal linear reconstructor weighting depend directly on
 *   accurate photon-to-ADU gain scaling and uncorrelated Poisson + Gaussian variance addition.
 *   Sampling `N = 2^18 = 262,144` pixels reduces 1-sigma Monte Carlo uncertainty on the sample
 *   mean to `sigma / sqrt(N) < 0.01 ADU` and on sample variance to `sqrt(2 / N) ~ 0.28%`, enabling
 *   tight deterministic tolerances (`0.05..0.35`) with a fixed PRNG seed (`77777ULL`).
 */
void test_detector_stats(void)
{
    printf("\n=== 2. Detector Readout Physics (Poisson + RON + Shutter) ===\n");
    const uint64_t      npix = 262144ULL;
    cacaosim_det_pool_t pool;
    cacaosim_det_pool_init(&pool, 4, 77777ULL);

    float *opt = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *out = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    for (uint64_t i = 0; i < npix; i++)
    {
        opt[i] = 1.0f;
    }

    /* Closed shutter dark frame: bias=200 ADU, RON=2.5 e-, gain=0.5 e-/ADU -> sigma_ADU = 5.0 */
    cacaosim_det_cfg_t dcfg = {
        .flux_ph      = 1000.0f,
        .dark_e       = 0.0f,
        .ron_e        = 2.5f,
        .gain_eadu    = 0.5f,
        .bias_adu     = 200.0f,
        .sat_adu      = 65535.0f,
        .shutter      = 0,
        .photon_noise = 1,
        .out_dtype    = 1,
    };
    cacaosim_detector_readout_cpu(&pool, &dcfg, opt, npix, 0.0f, NULL, out);

    double mean = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        mean += out[i];
    }
    mean /= (double) npix;
    double var = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        double d = out[i] - mean;
        var += d * d;
    }
    double std_adu = sqrt(var / (double) npix);
    char   buf[128];
    snprintf(buf, sizeof(buf), "mean=%.2f ADU (200), std=%.3f ADU (5.000)", mean, std_adu);
    check_cond(fabs(mean - 200.0) < 0.05 && fabs(std_adu - 5.0) < 0.06,
               "Closed-shutter dark frame bias & RON sigma", buf);

    /* Open shutter: 100 ph/pix + dark=4 e-, RON=3 e-, gain=2 e-/ADU -> var_e = 104+9 = 113 */
    dcfg.shutter   = 1;
    dcfg.flux_ph   = 100.0f;
    dcfg.dark_e    = 4.0f;
    dcfg.ron_e     = 3.0f;
    dcfg.gain_eadu = 2.0f;
    dcfg.bias_adu  = 100.0f;
    cacaosim_detector_readout_cpu(&pool, &dcfg, opt, npix, 0.0f, NULL, out);

    mean = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        mean += out[i];
    }
    mean /= (double) npix;
    var = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        double d = out[i] - mean;
        var += d * d;
    }
    var /= (double) npix;
    double exp_mean = 100.0 + 104.0 / 2.0;
    double exp_var  = (104.0 + 9.0) / 4.0;
    snprintf(buf, sizeof(buf), "mean=%.2f (%.2f), var=%.2f (%.2f)", mean, exp_mean, var, exp_var);
    check_cond(fabs(mean - exp_mean) < 0.08 && fabs(var - exp_var) < 0.35,
               "Poisson + dark + RON mean and variance", buf);

    cacaosim_det_pool_free(&pool);
    free(out);
    free(opt);
}


/**
 * @brief Section 7: Validate stellar photometry, dichroic splitters, 2-axis TTM & 2D registration.
 *
 * Role:
 *   Verifies four common-optics and beam-routing subsystems:
 *     1. 32-bin (`0.40..2.40 um`) blackbody/Vega photometry (`cacaosim_spec_star()`): exact `100x`
 *        photon rate ratio across a `5.0`-magnitude step (`m_V = 8` vs `m_V = 13`).
 *     2. Spectral photon conservation (`R + T <= 1`, `R, T >= 0`) across gray, LP, SP, and J-notch
 *        band-reflect (`dichroic_bp` at `1.22 um`) splitters (`> 85%` J refl, `> 90%` V & H trans).
 *     3. 2-axis Tip-Tilt mirror (`dm_mode = 1`): exact planar `X/Y` OPD slopes `2 * stroke / R`.
 *     4. 2D affine pupil relay (`cacaosim_beam_relay_*`): exact sub-pixel translation shift and
 *        rotated/scaled bilinear interpolation parity (`rel_L2 < 1e-5`) between CPU and CUDA.
 *
 * Rationale:
 *   Multi-arm AO benches rely on radiometrically consistent dichroic photon budgets across Visible,
 *   J, and H bands to model realistic WFS SNR limits, and require accurate sub-pixel shift,
 *   rotation, and magnification relays to simulate DM-to-WFS misregistration effects.
 */
void test_beam_photometry_and_ttm(void)
{
    printf("\n=== 7. Spectral Photometry, Beamsplitters, TTM & Registration ===\n");
    char buf[128];

    cacaosim_spec_t s8, s13;
    cacaosim_spec_star(&s8, 8.2f, 0.30f, 8.0f, 5778.0f, 0.75f);
    cacaosim_spec_star(&s13, 8.2f, 0.30f, 13.0f, 5778.0f, 0.75f);
    double tot8  = cacaosim_spec_total(&s8);
    double tot13 = cacaosim_spec_total(&s13);
    double ratio = tot8 / tot13;
    snprintf(buf, sizeof(buf), "mV=8 (%.2e ph/s) / mV=13 = %.5f", tot8, ratio);
    check_cond(tot8 > 1e8 && fabs(ratio - 100.0) < 1e-3,
               "Vega 5-mag step equals exact 100x photon rate", buf);

    cacaosim_split_cfg_t modes[4] = {
        { .mode = CACAOSIM_SPLIT_GRAY, .r_gray = 0.35f, .t_gray = 0.62f },
        { .mode = CACAOSIM_SPLIT_DICHROIC_LP, .lambda_cut = 1.00f, .roll_um = 0.03f,
          .eff_refl = 0.95f, .eff_trans = 0.95f },
        { .mode = CACAOSIM_SPLIT_DICHROIC_SP, .lambda_cut = 1.00f, .roll_um = 0.03f,
          .eff_refl = 0.95f, .eff_trans = 0.95f },
        { .mode = CACAOSIM_SPLIT_DICHROIC_BP, .lambda_cut = 1.22f, .band_width = 0.30f,
          .roll_um = 0.03f, .eff_refl = 0.95f, .eff_trans = 0.95f },
    };
    int conserve_ok = 1;
    for (int m = 0; m < 4; m++)
    {
        cacaosim_spec_t sr, st;
        cacaosim_spec_split(&s8, &modes[m], &sr, &st);
        for (int b = 0; b < CACAOSIM_NSPEC; b++)
        {
            if (sr.ph_s[b] < -1e-6f || st.ph_s[b] < -1e-6f ||
                (sr.ph_s[b] + st.ph_s[b]) > s8.ph_s[b] * 1.00001f)
            {
                conserve_ok = 0;
            }
        }
    }

    cacaosim_spec_t bp_r, bp_t;
    cacaosim_spec_split(&s8, &modes[3], &bp_r, &bp_t);
    float j_in    = cacaosim_spec_band_flux(&s8, 1.22f, 0.16f, 0.001f, 1.0f, NULL);
    float j_refl  = cacaosim_spec_band_flux(&bp_r, 1.22f, 0.16f, 0.001f, 1.0f, NULL);
    float v_in    = cacaosim_spec_band_flux(&s8, 0.75f, 0.20f, 0.001f, 1.0f, NULL);
    float v_trans = cacaosim_spec_band_flux(&bp_t, 0.75f, 0.20f, 0.001f, 1.0f, NULL);
    float h_in    = cacaosim_spec_band_flux(&s8, 1.65f, 0.18f, 0.001f, 1.0f, NULL);
    float h_trans = cacaosim_spec_band_flux(&bp_t, 1.65f, 0.18f, 0.001f, 1.0f, NULL);
    snprintf(buf, sizeof(buf), "J_refl=%.1f%%, V_trans=%.1f%%, H_trans=%.1f%%",
             100.0f * j_refl / j_in, 100.0f * v_trans / v_in, 100.0f * h_trans / h_in);
    check_cond(conserve_ok && (j_refl / j_in) > 0.85f && (v_trans / v_in) > 0.90f &&
                   (h_trans / h_in) > 0.90f,
               "Splitter photon conservation & J-notch dichroic", buf);

    /* 2-axis Tip-Tilt mirror (dm_mode = 1) */
    const uint32_t    nwf  = 128;
    cacaosim_dm_cfg_t tcfg = {
        .nact_x = 2, .nact_y = 1, .nwf = nwf, .dm_diam = 0.9375f, .if_coupling = 0.20f,
        .refl_scale = 2.0f, .max_stroke = 10.0f, .dac_bits = 0, .dyn_mode = 0, .dt_sec = 0.0005f,
        .dm_mode = 1, .backend = CACAOSIM_BACKEND_CPU
    };
    cacaosim_dm_ctx_t ttm;
    cacaosim_dm_init(&ttm, &tcfg, NULL);
    float  tt_cmd[2] = { 0.40f, -0.25f };
    float *tt_opd    = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    cacaosim_dm_step(&ttm, tt_cmd, NULL, 0.0f, 0.0f, 10.0f, tt_opd);

    float r_pup  = 0.5f * 0.9375f * (float) nwf;
    float dx_opd = tt_opd[64 * nwf + 94] - tt_opd[64 * nwf + 34];
    float dy_opd = tt_opd[94 * nwf + 64] - tt_opd[34 * nwf + 64];
    float ref_dx = 2.0f * 0.40f * (60.0f / r_pup);
    float ref_dy = 2.0f * (-0.25f) * (60.0f / r_pup);
    snprintf(buf, sizeof(buf), "dOPD_x=%.5f vs %.5f, dOPD_y=%.5f vs %.5f", dx_opd, ref_dx, dy_opd,
             ref_dy);
    check_cond(fabsf(dx_opd - ref_dx) < 1e-5f && fabsf(dy_opd - ref_dy) < 1e-5f,
               "2-axis Tip-Tilt mirror linear X/Y OPD plane", buf);

    /* 2D beam relay registration + CUDA parity */
    float *in_opd  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *in_amp  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *out_opd = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *out_amp = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            float dx             = (float) x - 60.0f;
            float dy             = (float) y - 66.0f;
            in_opd[y * nwf + x]  = expf(-0.08f * (dx * dx + dy * dy));
            in_amp[y * nwf + x]  = 1.0f;
        }
    }
    cacaosim_reg_t reg = { .shift_x = 4.0f, .shift_y = -3.0f, .rot_deg = 0.0f, .scale = 1.0f };
    cacaosim_beam_relay_cpu(in_opd, in_amp, NULL, NULL, &reg, nwf, out_opd, out_amp);
    float shifted_peak = out_opd[63 * nwf + 64];
    snprintf(buf, sizeof(buf), "peak@(64,63)=%.6f after (+4,-3) shift", shifted_peak);
    check_cond(fabsf(shifted_peak - 1.0f) < 1e-5f, "2D pupil registration translation relay", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_reg_t rot_reg = {
            .shift_x = 2.25f, .shift_y = -1.5f, .rot_deg = 12.0f, .scale = 0.98f
        };
        cacaosim_beam_relay_cpu(tt_opd, in_amp, in_opd, NULL, &rot_reg, nwf, out_opd, out_amp);

        uint64_t np      = (uint64_t) nwf * nwf;
        float   *d_iopd  = cacaosim_cuda_alloc_f32(np);
        float   *d_iamp  = cacaosim_cuda_alloc_f32(np);
        float   *d_ncpa  = cacaosim_cuda_alloc_f32(np);
        float   *d_oopd  = cacaosim_cuda_alloc_f32(np);
        float   *d_oamp  = cacaosim_cuda_alloc_f32(np);
        float   *gpu_opd = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        cacaosim_cuda_h2d_f32(d_iopd, tt_opd, np, NULL);
        cacaosim_cuda_h2d_f32(d_iamp, in_amp, np, NULL);
        cacaosim_cuda_h2d_f32(d_ncpa, in_opd, np, NULL);
        cacaosim_cuda_beam_relay(d_iopd, d_iamp, d_ncpa, NULL, &rot_reg, nwf, d_oopd, d_oamp, NULL);
        cacaosim_cuda_d2h_f32(gpu_opd, d_oopd, np, NULL);
        cacaosim_cuda_stream_sync(NULL);

        double err = rel_l2_f32(out_opd, gpu_opd, np);
        snprintf(buf, sizeof(buf), "rel_L2(CPU, CUDA) = %.3e", err);
        check_cond(err < 1e-5, "Beam affine relay CPU vs CUDA parity", buf);

        free(gpu_opd);
        cacaosim_cuda_free_f32(d_oamp);
        cacaosim_cuda_free_f32(d_oopd);
        cacaosim_cuda_free_f32(d_ncpa);
        cacaosim_cuda_free_f32(d_iamp);
        cacaosim_cuda_free_f32(d_iopd);
    }

    free(out_amp);
    free(out_opd);
    free(in_amp);
    free(in_opd);
    free(tt_opd);
    cacaosim_dm_free(&ttm);
}


void test_entrance_perturbations(void)
{
    printf("\n[19] Entrance-Pupil Vibrations & Thermally Induced Petaling (LWE)\n");

    const uint32_t       nwf  = 128u;
    const uint64_t       npix = (uint64_t) nwf * nwf;
    float               *pup  = (float *) calloc(npix, sizeof(float));
    float               *opd  = (float *) calloc(npix, sizeof(float));
    cacaosim_pupil_cfg_t pcfg = {
        .nwf           = nwf,
        .pup_diam      = 0.9375f,
        .cobs          = 0.307f,
        .nspider       = 4,
        .spider_w      = 0.02314f,
        .spider_deg    = 51.75f,
        .spider_offset = 0.08289f,
    };
    cacaosim_make_pupil(&pcfg, pup);

    cacaosim_perturb_cfg_t cfg;
    cacaosim_perturb_cfg_defaults(&cfg);
    cfg.vib_enable   = 1;
    cfg.vib_rms_nm   = 45.0f;
    cfg.petal_enable = 1;
    cfg.petal_rms_nm = 250.0f;
    cfg.petal_tau_s  = 2.0f;

    cacaosim_perturb_ctx_t ctx;
    int                    irc = cacaosim_perturb_init(&ctx, nwf, pcfg.pup_diam, pup, &cfg, 0,
                                                       NULL);
    char                   det[256];
    snprintf(det, sizeof(det), "irc=%d, n_petals=%d, n_modes=%d", irc, ctx.n_petals, ctx.n_modes);
    check_cond(irc == 0 && ctx.n_petals == 4 && ctx.n_modes == 17,
               "Subaru 4-V-spider pupil segmented into 4 petals (17 modes)", det);

    /* Scale == 0 must leave OPD identically zero (flat calibration safety) */
    memset(opd, 0, npix * sizeof(float));
    cacaosim_perturb_step_apply(&ctx, &cfg, 0.0005, 0.0f, opd, NULL, NULL);
    double zmax = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        if (fabs((double) opd[i]) > zmax)
        {
            zmax = fabs((double) opd[i]);
        }
    }
    snprintf(det, sizeof(det), "max |opd| = %.2e um", zmax);
    check_cond(zmax == 0.0, "Zero perturbation injected when turb_gain == 0", det);

    /* Measure vibration RMS & 49.5 Hz resonant tone over 4.0 s @ 2 kHz */
    cfg.petal_enable = 0;
    const int nstep  = 8000;
    double    dt_s   = 0.0005;
    double    sum_v2 = 0.0;
    double    re49 = 0.0, im49 = 0.0, re200 = 0.0, im200 = 0.0;
    for (int t = 0; t < nstep; t++)
    {
        memset(opd, 0, npix * sizeof(float));
        cacaosim_perturb_step_apply(&ctx, &cfg, dt_s, 1.0f, opd, NULL, NULL);
        sum_v2 += (double) ctx.tlm.vib_rms_nm * (double) ctx.tlm.vib_rms_nm;
        double ang49  = 2.0 * 3.14159265358979323846 * 49.5 * (double) t * dt_s;
        double ang200 = 2.0 * 3.14159265358979323846 * 200.0 * (double) t * dt_s;
        re49 += (double) ctx.tlm.vib_tip_nm * cos(ang49);
        im49 += (double) ctx.tlm.vib_tip_nm * sin(ang49);
        re200 += (double) ctx.tlm.vib_tip_nm * cos(ang200);
        im200 += (double) ctx.tlm.vib_tip_nm * sin(ang200);
    }
    double vib_rms = sqrt(sum_v2 / (double) nstep);
    double p49     = re49 * re49 + im49 * im49;
    double p200    = re200 * re200 + im200 * im200;
    snprintf(det, sizeof(det), "rms=%.1f nm (target 45), P(49.5Hz)/P(200Hz)=%.1fx", vib_rms,
             (p200 > 1e-12) ? (p49 / p200) : 9999.0);
    check_cond(vib_rms > 32.0 && vib_rms < 58.0 && p49 > 10.0 * p200,
               "Stochastic vibrations match target RMS and 49.5 Hz resonant PSD peak", det);

    /* Measure thermal petaling: zero global mean, slow temporal evolution, realistic RMS */
    cfg.vib_enable   = 0;
    cfg.petal_enable = 1;
    double prev_p0 = 0.0, sum_dp2 = 0.0, sum_p02 = 0.0, mean_abs = 0.0;
    for (int t = 0; t < 2000; t++)
    {
        memset(opd, 0, npix * sizeof(float));
        cacaosim_perturb_step_apply(&ctx, &cfg, dt_s, 1.0f, opd, NULL, NULL);
        if (t == 0)
        {
            double s = 0.0, cnt = 0.0;
            for (uint64_t i = 0; i < npix; i++)
            {
                if (pup[i] > 0.5f)
                {
                    s += (double) opd[i];
                    cnt += 1.0;
                }
            }
            mean_abs = (cnt > 0.0) ? fabs(s / cnt) : 0.0;
        }
        else
        {
            double d = (double) ctx.tlm.petal_p_nm[0] - prev_p0;
            sum_dp2 += d * d;
        }
        prev_p0 = (double) ctx.tlm.petal_p_nm[0];
        sum_p02 += prev_p0 * prev_p0;
    }
    double step_rms = sqrt(sum_dp2 / 1999.0);
    double p0_rms   = sqrt(sum_p02 / 2000.0);
    snprintf(det, sizeof(det), "|mean|=%.2e um, step_rms=%.3f nm vs p0_rms=%.1f nm", mean_abs,
             step_rms, p0_rms);
    check_cond(mean_abs < 1.0e-3 && step_rms < 0.02 * (p0_rms + 1.0) &&
                   ctx.tlm.petal_rms_nm > 10.0f,
               "Thermal petaling has zero global piston & smooth slow temporal evolution", det);

    cacaosim_perturb_free(&ctx);
    free(pup);
    free(opd);
}


