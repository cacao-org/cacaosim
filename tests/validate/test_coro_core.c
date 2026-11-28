// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_coro_core.c
 * @brief   Zernike WFS, analytic coronagraphs, custom FITS/SHM masks, and 3D cubes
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
 * @brief Section 9: Validate Babinet Zernike WFS & analytic Lyot/Vortex coronagraphs + GPU parity.
 *
 * Role:
 *   Validates two complementary phase-contrast / starlight-suppression subsystems:
 *     1. Zernike WFS (`cacaosim_zwfs_*`): verifies small-phase (`5 nm` RMS) Babinet MFT linear
 *        antisymmetry (`corr(dI(+phi), -dI(-phi)) > 0.995`) for a `1.06 lambda/D`, `pi/2` dimple,
 *        plus CPU vs cuBLAS MFT parity (`rel_L2 < 1e-5`).
 *     2. Coronagraph (`cacaosim_coro_*`):
 *        - `3 lambda/D` Lyot spot: verifies `> 500x` on-axis raw peak suppression (`< 2e-3`),
 *          high off-axis companion throughput at `6 lambda/D` (`Strehl > 0.85`), and `> 40%` core
 *          energy reflection into `out_lowfs`.
 *        - Charge-2 Optical Vortex on an unobscured circular pupil: verifies `> 98%` total
 *          starlight rejection inside the post-Lyot pupil (`< 0.02` on 4x-padded FFT grid).
 *        - CPU vs CUDA parity (`< 1e-5 .. 5e-5`) across Lyot, LOWFS, and Vortex propagators.
 *
 * Rationale:
 *   Zernike LOWFS closed-loop convergence requires odd-symmetric linear intensity response around
 *   the flat-wavefront reference, while exoplanet coronagraph simulation must simultaneously reject
 *   on-axis starlight, preserve off-axis planet Strehl, and conserve reflected LOWFS core photons.
 */
void test_zwfs_and_coro_physics(void)
{
    printf("\n=== 9. Zernike WFS & Coronagraphic Starlight Suppression ===\n");
    const uint32_t nwf  = 128;
    const uint32_t ncam = 64;
    char           buf[128];

    float *pup   = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *wf    = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *z_ref = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
    float *z_pos = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
    float *z_neg = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = {
        .nwf = nwf, .pup_diam = 0.9375f, .cobs = 0.30f, .nspider = 4, .spider_w = 0.01f,
        .spider_deg = 45.0f
    };
    cacaosim_make_pupil(&pcfg, pup);
    cacaosim_make_ncpa(nwf, 0.9375f, pup, 0.005f, 404ULL, wf);

    cacaosim_zwfs_cfg_t zcfg = {
        .nwf        = nwf,
        .ncam       = ncam,
        .n_mft      = 32,
        .pup_diam   = 0.9375f,
        .lambda_um  = 1.65f,
        .dimple_ld  = 1.06f,
        .dimple_rad = 0.5f * CACAOSIM_PI_F,
        .dimple_amp = 1.0f,
        .wf_unit    = CACAOSIM_WFUNIT_OPD_UM,
        .ref_lambda = 1.65f,
        .rng_seed   = 505ULL,
        .backend    = CACAOSIM_BACKEND_CPU,
        .det        = {
            .flux_ph = 100000.0f, .dark_e = 0.0f, .ron_e = 0.0f, .gain_eadu = 1.0f,
            .bias_adu = 0.0f, .sat_adu = 1e9f, .shutter = 1, .photon_noise = 0, .out_dtype = 1
        },
    };

    cacaosim_zwfs_ctx_t zw_cpu;
    cacaosim_zwfs_init(&zw_cpu, &zcfg, pup, NULL, NULL);
    cacaosim_zwfs_step(&zw_cpu, pup, NULL, NULL, NULL, NULL, NULL, 0.0f, &zcfg.det, NULL, z_ref);
    cacaosim_zwfs_step(&zw_cpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &zcfg.det, NULL, z_pos);
    cacaosim_zwfs_step(&zw_cpu, pup, NULL, wf, NULL, NULL, NULL, -1.0f, &zcfg.det, NULL, z_neg);

    double dot_pn = 0.0, n_p = 0.0, n_n = 0.0;
    for (uint32_t i = 0; i < ncam * ncam; i++)
    {
        double dp = (double) z_pos[i] - (double) z_ref[i];
        double dn = -((double) z_neg[i] - (double) z_ref[i]);
        dot_pn += dp * dn;
        n_p += dp * dp;
        n_n += dn * dn;
    }
    double z_corr = dot_pn / sqrt(n_p * n_n);
    snprintf(buf, sizeof(buf), "corr(dI(+phi), -dI(-phi)) = %.6f", z_corr);
    check_cond(n_p > 100.0 && z_corr > 0.995, "ZWFS Babinet MFT small-phase linear contrast", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_zwfs_cfg_t gzcfg = zcfg;
        gzcfg.backend             = CACAOSIM_BACKEND_CUDA;
        cacaosim_zwfs_ctx_t zw_gpu;
        cacaosim_zwfs_init(&zw_gpu, &gzcfg, pup, NULL, NULL);
        cacaosim_zwfs_step(&zw_gpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &gzcfg.det, NULL, z_neg);

        double err = rel_l2_f32(z_pos, z_neg, (uint64_t) ncam * ncam);
        snprintf(buf, sizeof(buf), "rel_L2(CPU, CUDA) = %.3e", err);
        check_cond(zw_gpu.use_cuda && err < 1e-5, "ZWFS cuBLAS MFT vs CPU parity", buf);
        cacaosim_zwfs_free(&zw_gpu);
    }
    cacaosim_zwfs_free(&zw_cpu);

    /* Lyot-spot coronagraph: on-axis suppression, off-axis companion, and LOWFS core energy */
    cacaosim_coro_cfg_t ccfg = {
        .nwf             = nwf,
        .mode            = CACAOSIM_CORO_LYOT_SPOT,
        .n_mft           = 48,
        .pad_factor      = 4,
        .pup_diam        = 0.9375f,
        .lambda_um       = 1.65f,
        .fpm_rad_ld      = 3.0f,
        .fpm_amp         = 0.0f,
        .fpm_phase_rad   = CACAOSIM_PI_F,
        .vortex_charge   = 2,
        .lowfs_refl      = 0.95f,
        .lyot_outer      = 0.85f,
        .lyot_obs        = 0.36f,
        .lyot_nspider    = 4,
        .lyot_spider_w   = 0.02f,
        .lyot_spider_deg = 45.0f,
        .backend         = CACAOSIM_BACKEND_CPU,
    };

    cacaosim_coro_ctx_t coro_cpu;
    cacaosim_coro_init(&coro_cpu, &ccfg, NULL, NULL);

    float *zero_opd = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *tilt_opd = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *lyot_opd = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *lyot_amp = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *low_opd  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *low_amp  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *psf_img  = (float *) cacaosim_aligned_calloc(128 * 128, sizeof(float));

    /* Initialize FPcam normalized to unocculted Lyot pupil to measure raw contrast */
    float *lyot_pup = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    double pup_e    = 0.0;
    for (uint32_t i = 0; i < nwf * nwf; i++)
    {
        lyot_pup[i] = pup[i] * coro_cpu.lyot_mask[i];
        pup_e += (double) pup[i] * pup[i];
    }

    cacaosim_fpcam_cfg_t fcfg = {
        .nwf = nwf, .ncam = 128, .prop_mode = CACAOSIM_FPCAM_PROP_MFT, .pad_factor = 2,
        .pup_diam = 0.9375f, .lambda_um = 1.65f, .bw_frac = 0.0f, .nlambda = 1, .pixscale_ld = 3.0f,
        .wf_unit = CACAOSIM_WFUNIT_OPD_UM, .ref_lambda = 1.65f, .rng_seed = 606ULL,
        .backend = CACAOSIM_BACKEND_CPU,
        .det = { .flux_ph = 1e6f, .shutter = 1, .photon_noise = 0, .gain_eadu = 1.0f,
                 .sat_adu = 1e12f, .out_dtype = 1 }
    };
    cacaosim_fpcam_ctx_t fp_coro;
    cacaosim_fpcam_init(&fp_coro, &fcfg, lyot_pup, NULL, NULL);

    /* On-axis star through Lyot spot */
    cacaosim_coro_step_cpu(&coro_cpu, zero_opd, pup, lyot_opd, lyot_amp, low_opd, low_amp);
    cacaosim_fpcam_accum_beam(&fp_coro, lyot_opd, lyot_amp, NULL, NULL, NULL);
    cacaosim_fpcam_readout(&fp_coro, &fcfg.det, NULL, psf_img, NULL);
    float onaxis_peak = fp_coro.last_strehl_peak;

    double low_e = 0.0;
    for (uint32_t i = 0; i < nwf * nwf; i++)
    {
        low_e += (double) low_amp[i] * low_amp[i];
    }

    /* Off-axis companion at 6.0 lambda/D */
    float d_pup = 0.9375f * (float) nwf;
    float c_wf  = 0.5f * (float) (nwf - 1);
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            tilt_opd[y * nwf + x] = 6.0f * 1.65f * ((float) x - c_wf) / d_pup;
        }
    }
    cacaosim_coro_step_cpu(&coro_cpu, tilt_opd, pup, lyot_opd, lyot_amp, NULL, NULL);
    cacaosim_fpcam_accum_beam(&fp_coro, lyot_opd, lyot_amp, NULL, NULL, NULL);
    cacaosim_fpcam_readout(&fp_coro, &fcfg.det, NULL, psf_img, NULL);
    float offaxis_peak = fp_coro.last_strehl_peak;

    snprintf(buf, sizeof(buf), "on-axis=%.2e, 6l/D=%.3f, LOWFS_E=%.1f%%", onaxis_peak,
             offaxis_peak, 100.0 * low_e / pup_e);
    check_cond(onaxis_peak < 2e-3f && offaxis_peak > 0.85f && (low_e / pup_e) > 0.40,
               "Lyot spot rejection, 6l/D throughput & LOWFS port", buf);

    /* Charge-2 Vortex coronagraph on clear circular aperture */
    float               *clear_pup = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf,
                                                                       sizeof(float));
    cacaosim_pupil_cfg_t cpcfg     = { .nwf = nwf, .pup_diam = 0.9375f, .cobs = 0.0f };
    cacaosim_make_pupil(&cpcfg, clear_pup);

    cacaosim_coro_cfg_t vcfg = ccfg;
    vcfg.mode                = CACAOSIM_CORO_VORTEX;
    vcfg.vortex_charge       = 2;
    vcfg.lyot_obs            = 0.0f;
    vcfg.lyot_nspider        = 0;
    cacaosim_coro_ctx_t vcoro;
    cacaosim_coro_init(&vcoro, &vcfg, NULL, NULL);
    cacaosim_coro_step_cpu(&vcoro, zero_opd, clear_pup, lyot_opd, lyot_amp, NULL, NULL);

    double clear_lyot_e = 0.0, vort_res_e = 0.0;
    for (uint32_t i = 0; i < nwf * nwf; i++)
    {
        double lp = (double) clear_pup[i] * vcoro.lyot_mask[i];
        clear_lyot_e += lp * lp;
        vort_res_e += (double) lyot_amp[i] * lyot_amp[i];
    }
    snprintf(buf, sizeof(buf), "post-Lyot total starlight energy = %.3e",
             vort_res_e / clear_lyot_e);
    check_cond((vort_res_e / clear_lyot_e) < 0.02,
               "Charge-2 Optical Vortex Lyot pupil suppression", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_coro_step_cpu(&coro_cpu, wf, pup, lyot_opd, lyot_amp, low_opd, low_amp);

        cacaosim_coro_cfg_t gccfg = ccfg;
        gccfg.backend             = CACAOSIM_BACKEND_CUDA;
        cacaosim_coro_ctx_t coro_gpu;
        cacaosim_coro_init(&coro_gpu, &gccfg, NULL, NULL);

        float *g_lyot_amp = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
        float *g_lyot_opd = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
        float *g_low_amp  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
        float *g_low_opd  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
        cacaosim_coro_step_beam(&coro_gpu, wf, pup, g_lyot_opd, g_lyot_amp, g_low_opd, g_low_amp,
                                NULL, NULL, NULL, NULL, NULL, NULL);

        double err_lyot = rel_l2_f32(lyot_amp, g_lyot_amp, (uint64_t) nwf * nwf);
        double err_low  = rel_l2_f32(low_amp, g_low_amp, (uint64_t) nwf * nwf);
        snprintf(buf, sizeof(buf), "rel_L2 lyot=%.2e, lowfs=%.2e", err_lyot, err_low);
        check_cond(coro_gpu.use_cuda && err_lyot < 1e-5 && err_low < 1e-5,
                   "Coronagraph Lyot + LOWFS CPU vs CUDA parity", buf);

        cacaosim_coro_cfg_t gvcfg = vcfg;
        gvcfg.backend             = CACAOSIM_BACKEND_CUDA;
        cacaosim_coro_ctx_t vcoro_gpu;
        cacaosim_coro_init(&vcoro_gpu, &gvcfg, NULL, NULL);
        cacaosim_coro_step_cpu(&vcoro, wf, clear_pup, lyot_opd, lyot_amp, NULL, NULL);
        cacaosim_coro_step_beam(&vcoro_gpu, wf, clear_pup, g_lyot_opd, g_lyot_amp, NULL, NULL,
                                NULL, NULL, NULL, NULL, NULL, NULL);
        double err_vort = rel_l2_f32(lyot_amp, g_lyot_amp, (uint64_t) nwf * nwf);
        snprintf(buf, sizeof(buf), "rel_L2 vortex_amp=%.2e", err_vort);
        check_cond(vcoro_gpu.use_cuda && err_vort < 5e-5,
                   "Vortex coronagraph FFT CPU vs CUDA parity", buf);

        cacaosim_coro_free(&vcoro_gpu);
        cacaosim_coro_free(&coro_gpu);
        free(g_low_opd);
        free(g_low_amp);
        free(g_lyot_opd);
        free(g_lyot_amp);
    }

    cacaosim_coro_free(&vcoro);
    cacaosim_fpcam_free(&fp_coro);
    cacaosim_coro_free(&coro_cpu);
    free(clear_pup);
    free(lyot_pup);
    free(psf_img);
    free(low_amp);
    free(low_opd);
    free(lyot_amp);
    free(lyot_opd);
    free(tilt_opd);
    free(zero_opd);
    free(z_neg);
    free(z_pos);
    free(z_ref);
    free(wf);
    free(pup);
}


/**
 * @brief Section 13: Validate custom 2D & 3D polychromatic pupil/focal/Lyot amplitude/phase masks.
 *
 * Role:
 *   Validates user-supplied FITS/memory coronagraphic masks (`cacaosim_mask_*` & `CUSTOM_MFT/FFT`):
 *     - 13a: 3D `[32 x 32 x 5]` FITS cube writer/reader round-trip including spectral WCS axis-3
 *       cards (`CRPIX3`, `CRVAL3`, `CDELT3`, `CUNIT3 = 'um'`).
 *     - 13b: Exact equivalence (`rel_L2 < 1e-5`) between 2D `CUSTOM_MFT` (`8x8` supersampled
 *       complex dimple) and analytic `PHASE_DIMPLE`, and between `CUSTOM_FFT` and analytic `4QPM`.
 *     - 13c: Pupil-only + Lyot-only complex `[amp, OPD_um]` apodizer relay (`skip_fpm == 1`),
 *       checking multiplicative amplitude `pup * p_amp * l_amp` and additive OPD
 *       `wf + p_opd + l_opd`.
 *     - 13d: Broadband (`20%` BW, `5` channels) stellar core suppression comparing an achromatic
 *       3D half-wave 4QPM OPD cube (`0.5 * lambda_c` per slice) against a chromatic 2D half-wave
 *       plate (`0.5 * lambda_0`), verifying `> 25x` core leakage reduction.
 *     - 13e: 3D polychromatic `coro + fpcam` CPU vs CUDA parity (`rel_L2 < 5e-5`) for both FFT/MFT.
 *
 * Rationale:
 *   Modern coronagraph designs (shaped-pupil/APLC apodizers, scalar/vector vortex or multi-zone
 *   masks) exhibit wavelength-dependent amplitude/OPD responses stored as 3D FITS cubes; comparing
 *   achromatic 3D OPD slices against chromatic 2D OPD physically proves per-wavelength slice
 *   indexing and phase conversion (`2 * pi * OPD / lambda_c`).
 */
void test_custom_coro_masks_and_poly_cube(void)
{
    printf("\n=== 13. Custom Pupil/Focal Amplitude & Phase Masks + 3D Polychromatic Cubes ===\n");
    char detail[160];
    char err[256];

    const uint32_t nwf  = 64u;
    const uint64_t npix = (uint64_t) nwf * nwf;
    const float    pdia = 0.875f;

    /* 13a. 3D FITS cube writer/reader round-trip with spectral WCS keywords */
    const uint32_t nz_test     = 5u;
    const float    lam_wcs[5]  = { 1.485f, 1.5675f, 1.650f, 1.7325f, 1.815f };
    const size_t   cube_n      = 32u * 32u * nz_test;
    float         *cube_src    = (float *) cacaosim_aligned_calloc(cube_n, sizeof(float));
    const char    *fits_rt_pth = "/tmp/cacaosim_val_3dcube_rt.fits";

    for (size_t i = 0; i < cube_n; i++)
    {
        cube_src[i] = 0.5f + 0.4f * sinf(0.13f * (float) i);
    }
    int save_ok = (cacaosim_mask_save_fits(fits_rt_pth, cube_src, 32u, 32u, nz_test, lam_wcs) == 0);
    cacaosim_mask_cube_t loaded = { 0 };
    int load_ok = save_ok && (cacaosim_mask_load(fits_rt_pth, 0, &loaded, err, sizeof(err)) == 0);
    double rt_err  = (load_ok && loaded.data) ? rel_l2_f32(cube_src, loaded.data, cube_n) : 1.0;
    float  lam_err = 0.0f;
    if (load_ok && loaded.has_wcs_lam && loaded.nz == nz_test)
    {
        for (uint32_t c = 0; c < nz_test; c++)
        {
            float de = fabsf(loaded.lam_um[c] - lam_wcs[c]);
            if (de > lam_err)
            {
                lam_err = de;
            }
        }
    }
    else
    {
        lam_err = 1.0f;
    }
    snprintf(detail, sizeof(detail), "32x32x%u FITS rel_L2=%.2e, max_dlam=%.2e um", loaded.nz,
             rt_err, lam_err);
    check_cond(load_ok && loaded.nx == 32u && loaded.ny == 32u && loaded.nz == nz_test &&
                   loaded.has_wcs_lam && rt_err < 1e-7 && lam_err < 1e-5f,
               "3D polychromatic FITS mask WCS round-trip", detail);
    cacaosim_mask_free(&loaded);
    remove(fits_rt_pth);
    free(cube_src);

    /* Common entrance pupil and test aberration */
    float *pup = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *wf  = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    cacaosim_pupil_cfg_t pcfg = { .nwf = nwf, .pup_diam = pdia, .cobs = 0.0f };
    cacaosim_make_pupil(&pcfg, pup);
    cacaosim_make_ncpa(nwf, pdia, pup, 0.06f, 2026ULL, wf);

    /* 13b. Custom 2D focal amp+phase MFT vs analytic PHASE_DIMPLE & custom FFT vs analytic 4QPM */
    const uint32_t nmft   = 48u;
    const float    r_ld   = 2.5f;
    const float    fov    = 2.4f * r_ld;
    const float    px_ld  = (float) nmft / fov;
    float         *c_famp = (float *) cacaosim_aligned_calloc((size_t) nmft * nmft, sizeof(float));
    float         *c_fpha = (float *) cacaosim_aligned_calloc((size_t) nmft * nmft, sizeof(float));
    const float    du_mft = 1.0f / px_ld;
    const float    c_mft  = 0.5f * (float) (nmft - 1u);

    for (uint32_t v = 0; v < nmft; v++)
    {
        float vc = ((float) v - c_mft) * du_mft;
        for (uint32_t u = 0; u < nmft; u++)
        {
            float uc   = ((float) u - c_mft) * du_mft;
            int   hits = 0;
            for (int sy = 0; sy < 8; sy++)
            {
                float vs = vc + (((float) sy + 0.5f) / 8.0f - 0.5f) * du_mft;
                for (int sx = 0; sx < 8; sx++)
                {
                    float us = uc + (((float) sx + 0.5f) / 8.0f - 0.5f) * du_mft;
                    if (us * us + vs * vs <= r_ld * r_ld)
                    {
                        hits++;
                    }
                }
            }
            float w              = (float) hits / 64.0f;
            float re             = 1.0f + w * (-0.30f - 1.0f);
            c_famp[v * nmft + u] = fabsf(re);
            c_fpha[v * nmft + u] = (re < 0.0f) ? CACAOSIM_PI_F : 0.0f;
        }
    }

    cacaosim_coro_cfg_t ref_dcfg = {
        .nwf           = nwf,
        .mode          = CACAOSIM_CORO_PHASE_DIMPLE,
        .n_mft         = nmft,
        .pup_diam      = pdia,
        .lambda_um     = 1.65f,
        .fpm_rad_ld    = r_ld,
        .fpm_amp       = 0.30f,
        .fpm_phase_rad = CACAOSIM_PI_F,
        .lowfs_refl    = 0.90f,
        .lyot_outer    = 0.85f,
        .backend       = CACAOSIM_BACKEND_CPU,
    };
    cacaosim_coro_cfg_t cus_mcfg  = ref_dcfg;
    cus_mcfg.mode                 = CACAOSIM_CORO_CUSTOM_MFT;
    cus_mcfg.fpm_pixscale_ld      = px_ld;
    cacaosim_coro_masks_t m_dimp  = { 0 };
    m_dimp.fpm_amp                = cacaosim_mask_view_2d(c_famp, nmft, nmft);
    m_dimp.fpm_pha                = cacaosim_mask_view_2d(c_fpha, nmft, nmft);

    cacaosim_coro_ctx_t ctx_ref_d, ctx_cus_m;
    cacaosim_coro_init(&ctx_ref_d, &ref_dcfg, NULL, NULL);
    cacaosim_coro_init_masks(&ctx_cus_m, &cus_mcfg, &m_dimp, NULL);

    float *o_opd1 = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *o_amp1 = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *o_opd2 = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *o_amp2 = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    cacaosim_coro_step_cpu(&ctx_ref_d, wf, pup, o_opd1, o_amp1, NULL, NULL);
    cacaosim_coro_step_cpu(&ctx_cus_m, wf, pup, o_opd2, o_amp2, NULL, NULL);
    double err_mft = rel_l2_f32(o_amp1, o_amp2, npix);

    /* Phase-only custom FFT mask reproducing analytic 4QPM */
    const uint32_t nfft    = nwf * 4u;
    float         *qpm_pha = (float *) cacaosim_aligned_calloc((size_t) nfft * nfft, sizeof(float));
    const float    c_fft   = 0.5f * (float) (nfft - 1u);
    for (uint32_t v = 0; v < nfft; v++)
    {
        float fy = (float) v - c_fft;
        for (uint32_t u = 0; u < nfft; u++)
        {
            float fx              = (float) u - c_fft;
            qpm_pha[v * nfft + u] = (fx * fy < 0.0f) ? CACAOSIM_PI_F : 0.0f;
        }
    }
    cacaosim_coro_cfg_t ref_qcfg = {
        .nwf        = nwf,
        .mode       = CACAOSIM_CORO_4QPM,
        .pad_factor = 4u,
        .pup_diam   = pdia,
        .lambda_um  = 1.65f,
        .lyot_outer = 0.85f,
        .backend    = CACAOSIM_BACKEND_CPU,
    };
    cacaosim_coro_cfg_t   cus_fcfg = ref_qcfg;
    cus_fcfg.mode                  = CACAOSIM_CORO_CUSTOM_FFT;
    cacaosim_coro_masks_t m_qpm    = { 0 };
    m_qpm.fpm_pha                  = cacaosim_mask_view_2d(qpm_pha, nfft, nfft);

    cacaosim_coro_ctx_t ctx_ref_q, ctx_cus_f;
    cacaosim_coro_init(&ctx_ref_q, &ref_qcfg, NULL, NULL);
    cacaosim_coro_init_masks(&ctx_cus_f, &cus_fcfg, &m_qpm, NULL);
    cacaosim_coro_step_cpu(&ctx_ref_q, wf, pup, o_opd1, o_amp1, NULL, NULL);
    cacaosim_coro_step_cpu(&ctx_cus_f, wf, pup, o_opd2, o_amp2, NULL, NULL);
    double err_fft = rel_l2_f32(o_amp1, o_amp2, npix);

    snprintf(detail, sizeof(detail), "MFT vs dimple=%.2e, FFT phase-only vs 4QPM=%.2e", err_mft,
             err_fft);
    check_cond(err_mft < 1e-5 && err_fft < 1e-5,
               "Custom 2D focal amp+phase MFT & FFT exact match", detail);

    cacaosim_coro_free(&ctx_cus_f);
    cacaosim_coro_free(&ctx_ref_q);
    cacaosim_coro_free(&ctx_cus_m);
    cacaosim_coro_free(&ctx_ref_d);
    free(qpm_pha);
    free(c_fpha);
    free(c_famp);

    /* 13c. Custom pupil-plane apodizer (amp + OPD) + Lyot (amp + OPD) in skip_fpm mode */
    float *p_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *p_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *l_amp = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float *l_opd = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float  c_wf  = 0.5f * (float) (nwf - 1u);
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            float rx            = ((float) x - c_wf) / (0.5f * pdia * (float) nwf);
            float ry            = ((float) y - c_wf) / (0.5f * pdia * (float) nwf);
            float r2            = rx * rx + ry * ry;
            size_t idx          = (size_t) y * nwf + x;
            p_amp[idx]          = expf(-0.6f * r2);
            p_opd[idx]          = 0.08f * rx;
            l_amp[idx]          = (r2 <= 0.75f) ? 0.90f : 0.0f;
            l_opd[idx]          = -0.05f * ry;
        }
    }
    cacaosim_coro_cfg_t ponly_cfg = {
        .nwf           = nwf,
        .mode          = CACAOSIM_CORO_CUSTOM_MFT,
        .pup_diam      = pdia,
        .lambda_um     = 1.65f,
        .mask_pha_unit = 1, /* OPD [um] */
        .backend       = CACAOSIM_BACKEND_CPU,
    };
    cacaosim_coro_masks_t m_ponly = { 0 };
    m_ponly.pup_amp               = cacaosim_mask_view_2d(p_amp, nwf, nwf);
    m_ponly.pup_pha               = cacaosim_mask_view_2d(p_opd, nwf, nwf);
    m_ponly.lyot_amp              = cacaosim_mask_view_2d(l_amp, nwf, nwf);
    m_ponly.lyot_pha              = cacaosim_mask_view_2d(l_opd, nwf, nwf);

    cacaosim_coro_ctx_t ctx_ponly;
    cacaosim_coro_init_masks(&ctx_ponly, &ponly_cfg, &m_ponly, NULL);
    cacaosim_coro_step_cpu(&ctx_ponly, wf, pup, o_opd1, o_amp1, NULL, NULL);

    double err_pamp = 0.0;
    double err_popd = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        float exp_a = pup[i] * p_amp[i] * l_amp[i];
        err_pamp += (double) (o_amp1[i] - exp_a) * (double) (o_amp1[i] - exp_a);
        if (exp_a > 0.1f)
        {
            float exp_o = wf[i] + p_opd[i] + l_opd[i];
            err_popd += (double) (o_opd1[i] - exp_o) * (double) (o_opd1[i] - exp_o);
        }
    }
    err_pamp = sqrt(err_pamp / (double) npix);
    err_popd = sqrt(err_popd / (double) npix);
    snprintf(detail, sizeof(detail), "skip_fpm=%d, rmse_amp=%.2e, rmse_opd=%.2e um",
             ctx_ponly.skip_fpm, err_pamp, err_popd);
    check_cond(ctx_ponly.skip_fpm == 1 && err_pamp < 1e-6 && err_popd < 1e-6,
               "Custom pupil & Lyot amp+OPD apodizer (skip_fpm)", detail);
    cacaosim_coro_free(&ctx_ponly);

    /* 13d. Polychromatic 3D [Nx, Ny, Nlambda] pupil + focal cubes in .bench DAG (CPU & CUDA) */
    const uint32_t nl3          = 5u;
    const uint32_t nfft3        = nwf * 2u;
    const float    lam3[5]      = { 1.485f, 1.5675f, 1.650f, 1.7325f, 1.815f };
    float         *pup3_amp     = (float *) cacaosim_aligned_calloc(npix * nl3, sizeof(float));
    float         *fpm3_achrom  = (float *) cacaosim_aligned_calloc(
        (size_t) nfft3 * nfft3 * nl3, sizeof(float));
    float         *fpm2_chrom   = (float *) cacaosim_aligned_calloc(
        (size_t) nfft3 * nfft3, sizeof(float));
    float         *fpm3_mft_amp = (float *) cacaosim_aligned_calloc(32u * 32u * nl3, sizeof(float));
    float         *fpm3_mft_pha = (float *) cacaosim_aligned_calloc(32u * 32u * nl3, sizeof(float));

    const float c_f3 = 0.5f * (float) (nfft3 - 1u);
    for (uint32_t v = 0; v < nfft3; v++)
    {
        float fy = (float) v - c_f3;
        for (uint32_t u = 0; u < nfft3; u++)
        {
            float fx = (float) u - c_f3;
            /* Chromatic 2D half-wave plate OPD: 0.5 * lambda0 -> phase = pi * (lambda0 / lambda) */
            fpm2_chrom[v * nfft3 + u] = (fx * fy < 0.0f) ? (0.5f * 1.65f) : 0.0f;
            for (uint32_t c = 0; c < nl3; c++)
            {
                /* Achromatic 3D cube: exact half-wave OPD 0.5 * lambda_c in every slice! */
                fpm3_achrom[((size_t) c * nfft3 + v) * nfft3 + u] =
                    (fx * fy < 0.0f) ? (0.5f * lam3[c]) : 0.0f;
            }
        }
    }
    for (uint32_t c = 0; c < nl3; c++)
    {
        /* Wavelength-dependent pupil apodization cube across 3rd axis */
        float alpha = 0.15f + 0.03f * (float) c;
        for (uint32_t y = 0; y < nwf; y++)
        {
            for (uint32_t x = 0; x < nwf; x++)
            {
                float rx = ((float) x - c_wf) / (0.5f * pdia * (float) nwf);
                float ry = ((float) y - c_wf) / (0.5f * pdia * (float) nwf);
                pup3_amp[(size_t) c * npix + (size_t) y * nwf + x] =
                    1.0f - alpha * 0.2f * (rx * rx + ry * ry);
            }
        }
        /* 3D MFT focal mask cube for CPU/CUDA parity test */
        for (uint32_t v = 0; v < 32u; v++)
        {
            float vy = ((float) v - 15.5f) / 6.0f;
            for (uint32_t u = 0; u < 32u; u++)
            {
                float ux = ((float) u - 15.5f) / 6.0f;
                float r  = hypotf(ux, vy);
                size_t idx = ((size_t) c * 32u + v) * 32u + u;
                fpm3_mft_amp[idx] = (r < 2.2f) ? (0.15f + 0.04f * (float) c) : 1.0f;
                fpm3_mft_pha[idx] = (r < 2.2f) ? (0.5f * lam3[c]) : 0.0f;
            }
        }
    }

    const char *pth_p3   = "/tmp/cacaosim_val_pup3d.fits";
    const char *pth_f3   = "/tmp/cacaosim_val_fpm3d_achrom.fits";
    const char *pth_f2   = "/tmp/cacaosim_val_fpm2d_chrom.fits";
    const char *pth_m3a  = "/tmp/cacaosim_val_mft3d_amp.fits";
    const char *pth_m3p  = "/tmp/cacaosim_val_mft3d_pha.fits";
    cacaosim_mask_save_fits(pth_p3, pup3_amp, nwf, nwf, nl3, lam3);
    cacaosim_mask_save_fits(pth_f3, fpm3_achrom, nfft3, nfft3, nl3, lam3);
    cacaosim_mask_save_fits(pth_f2, fpm2_chrom, nfft3, nfft3, 1u, NULL);
    cacaosim_mask_save_fits(pth_m3a, fpm3_mft_amp, 32u, 32u, nl3, lam3);
    cacaosim_mask_save_fits(pth_m3p, fpm3_mft_pha, 32u, 32u, nl3, lam3);

    char bench_achrom[2048];
    char bench_chrom[2048];
    snprintf(bench_achrom, sizeof(bench_achrom),
             "[bench]\nname = \"poly_3d_coro\"\nnwf = %u\npup_diam = %.4f\ncobs = 0.0\n"
             "nspider = 0\nbackend = \"cpu\"\nout_beam = \"b0\"\n"
             "[coro.c0]\nin = \"b0\"\nout = \"b1\"\nmode = \"custom_fft\"\npad_factor = 2\n"
             "lambda_um = 1.65\nbw_frac = 0.20\npha_unit = \"um\"\n"
             "in_pup_amp = \"%s\"\nin_fpm_pha = \"%s\"\nlyot_outer = 0.82\nlyot_obs = 0.0\n"
             "lyot_nspider = 0\n"
             "[fpcam.sci]\nin = \"b1\"\nout_cam = \"sci_cam\"\nncam = 64\nlambda_um = 1.65\n"
             "bw_frac = 0.20\npixscale_ld = 3.0\nphoton_noise = 0\nron_e = 0.0\nbias_adu = 0.0\n"
             "out_dtype = \"float32\"\n",
             nwf, pdia, pth_p3, pth_f3);

    snprintf(bench_chrom, sizeof(bench_chrom),
             "[bench]\nname = \"poly_2d_chrom\"\nnwf = %u\npup_diam = %.4f\ncobs = 0.0\n"
             "nspider = 0\nbackend = \"cpu\"\nout_beam = \"b0\"\n"
             "[coro.c0]\nin = \"b0\"\nout = \"b1\"\nmode = \"custom_fft\"\npad_factor = 2\n"
             "lambda_um = 1.65\nbw_frac = 0.20\nnlambda = 5\npha_unit = \"um\"\n"
             "in_pup_amp = \"%s\"\nin_fpm_pha = \"%s\"\nlyot_outer = 0.82\nlyot_obs = 0.0\n"
             "lyot_nspider = 0\n"
             "[fpcam.sci]\nin = \"b1\"\nout_cam = \"sci_cam\"\nncam = 64\nlambda_um = 1.65\n"
             "bw_frac = 0.20\npixscale_ld = 3.0\nphoton_noise = 0\nron_e = 0.0\nbias_adu = 0.0\n"
             "out_dtype = \"float32\"\n",
             nwf, pdia, pth_p3, pth_f2);

    cacaosim_bench_cfg_t cfg_3d, cfg_2d;
    cacaosim_bench_ctx_t ctx_3d, ctx_2d;
    cacaosim_bench_parse_str(bench_achrom, &cfg_3d, err, sizeof(err));
    cacaosim_bench_parse_str(bench_chrom, &cfg_2d, err, sizeof(err));

    int ok_3d = (cacaosim_bench_init(&ctx_3d, &cfg_3d, NULL, 0, err, sizeof(err)) == 0);
    int ok_2d = (cacaosim_bench_init(&ctx_2d, &cfg_2d, NULL, 0, err, sizeof(err)) == 0);

    double core_3d = 1.0, core_2d = 0.0;
    if (ok_3d && ok_2d)
    {
        cacaosim_bench_step(&ctx_3d, NULL, NULL, 0.0f, NULL);
        cacaosim_bench_step(&ctx_2d, NULL, NULL, 0.0f, NULL);
        const float *psf_3d = cacaosim_bench_sensor_f32(&ctx_3d, 0);
        const float *psf_2d = cacaosim_bench_sensor_f32(&ctx_2d, 0);
        core_3d             = 0.0;
        core_2d             = 0.0;
        /* Integrate inner 2x2 central PSF core around optical axis (31..32, 31..32) */
        for (int yy = 30; yy <= 33; yy++)
        {
            for (int xx = 30; xx <= 33; xx++)
            {
                core_3d += (double) psf_3d[yy * 64 + xx];
                core_2d += (double) psf_2d[yy * 64 + xx];
            }
        }
    }
    double gain_achrom = (core_3d > 0.0) ? (core_2d / core_3d) : 0.0;
    snprintf(detail, sizeof(detail), "eff_nlam=%d, broadband core leakage ratio 2D/3D=%.1fx",
             ok_3d ? ctx_3d.nodes[0].coro_ctx.eff_nlam : 0, gain_achrom);
    check_cond(ok_3d && ok_2d && ctx_3d.nodes[0].coro_ctx.eff_nlam == 5 &&
                   ctx_3d.nodes[1].fpcam_ctx.cfg.nlambda == 5 && gain_achrom > 25.0,
               "3D polychromatic FITS mask broadband suppression", detail);

    /* 13e. 3D polychromatic CPU vs CUDA parity for both CUSTOM_FFT and CUSTOM_MFT */
    if (cacaosim_cuda_available() && ok_3d)
    {
        cacaosim_bench_cfg_t cfg_3d_gpu = cfg_3d;
        cfg_3d_gpu.backend              = CACAOSIM_BACKEND_CUDA;
        cacaosim_bench_ctx_t ctx_3d_gpu;
        int ok_g1 = (cacaosim_bench_init(&ctx_3d_gpu, &cfg_3d_gpu, NULL, 0, err, sizeof(err)) == 0);
        if (ok_g1)
        {
            cacaosim_bench_step(&ctx_3d, wf, NULL, 1.0f, NULL);
            cacaosim_bench_step(&ctx_3d_gpu, wf, NULL, 1.0f, NULL);
            double err_psf_fft = rel_l2_f32(cacaosim_bench_sensor_f32(&ctx_3d, 0),
                                            cacaosim_bench_sensor_f32(&ctx_3d_gpu, 0), 64u * 64u);
            cacaosim_bench_free(&ctx_3d_gpu);

            /* Also test 3D CUSTOM_MFT (3D pupil amp + 3D focal amp + 3D focal phase) CPU vs GPU */
            cacaosim_bench_cfg_t cfg_m3_cpu = cfg_3d;
            cfg_m3_cpu.nodes[0].coro.mode            = CACAOSIM_CORO_CUSTOM_MFT;
            cfg_m3_cpu.nodes[0].coro.fpm_pixscale_ld = 6.0f;
            snprintf(cfg_m3_cpu.nodes[0].in_fpm_amp, sizeof(cfg_m3_cpu.nodes[0].in_fpm_amp), "%s",
                     pth_m3a);
            snprintf(cfg_m3_cpu.nodes[0].in_fpm_pha, sizeof(cfg_m3_cpu.nodes[0].in_fpm_pha), "%s",
                     pth_m3p);
            cacaosim_bench_cfg_t cfg_m3_gpu = cfg_m3_cpu;
            cfg_m3_gpu.backend              = CACAOSIM_BACKEND_CUDA;

            cacaosim_bench_ctx_t ctx_mc, ctx_mg;
            cacaosim_bench_init(&ctx_mc, &cfg_m3_cpu, NULL, 0, err, sizeof(err));
            cacaosim_bench_init(&ctx_mg, &cfg_m3_gpu, NULL, 0, err, sizeof(err));
            cacaosim_bench_step(&ctx_mc, wf, NULL, 1.0f, NULL);
            cacaosim_bench_step(&ctx_mg, wf, NULL, 1.0f, NULL);
            double err_psf_mft = rel_l2_f32(cacaosim_bench_sensor_f32(&ctx_mc, 0),
                                            cacaosim_bench_sensor_f32(&ctx_mg, 0), 64u * 64u);
            cacaosim_bench_free(&ctx_mg);
            cacaosim_bench_free(&ctx_mc);

            snprintf(detail, sizeof(detail), "3D PSF rel_L2: FFT=%.2e, MFT=%.2e", err_psf_fft,
                     err_psf_mft);
            check_cond(err_psf_fft < 5e-5 && err_psf_mft < 5e-5,
                       "3D polychromatic coro+fpcam CPU vs CUDA parity", detail);
        }
    }

    if (ok_3d)
    {
        cacaosim_bench_free(&ctx_3d);
    }
    if (ok_2d)
    {
        cacaosim_bench_free(&ctx_2d);
    }
    remove(pth_p3);
    remove(pth_f3);
    remove(pth_f2);
    remove(pth_m3a);
    remove(pth_m3p);
    free(fpm3_mft_pha);
    free(fpm3_mft_amp);
    free(fpm2_chrom);
    free(fpm3_achrom);
    free(pup3_amp);
    free(l_opd);
    free(l_amp);
    free(p_opd);
    free(p_amp);
    free(o_amp2);
    free(o_opd2);
    free(o_amp1);
    free(o_opd1);
    free(wf);
    free(pup);
}


