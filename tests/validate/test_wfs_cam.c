// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_wfs_cam.c
 * @brief   Pyramid WFS, Shack-Hartmann WFS, and focal-plane science camera validation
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
 * @brief Section 4: Validate 4-sided Pyramid WFS symmetry, slope linearity, gain & CUDA Graphs.
 *
 * Role:
 *   Verifies four physical and algorithmic properties of `cacaosim_pyrwfs_*`:
 *     1. Flat-wavefront total photon flux conservation (`100,000 ph`) and 4-quadrant symmetry
 *        (`quad_asym < 1e-5`).
 *     2. Small-signal tip slope linearity (`S(+0.2) / S(+0.1) == 2.0`) and antisymmetry
 *        (`S(-0.2) + S(+0.2) == 0`).
 *     3. Optical sensitivity gain boost in unmodulated (`mod = 0`) vs modulated (`mod = 3 l/D`)
 *        operation (`g_0 > 1.8 * g_3`).
 *     4. CPU vs CUDA Graph execution parity (`rel_L2 < 1e-5` after graph capture and replay).
 *
 * Rationale:
 *   Even a 0.5-pixel misalignment between the discrete FFT origin and the pyramid apex splits a
 *   flat-wavefront PSF unequally across quadrants (`asym >> 1e-2`), injecting a huge false tip-tilt
 *   offset in closed loop. Testing both modulation regimes confirms that `mod_rad_ld` properly
 *   trades sensitivity against linear range, while stepping the CUDA context twice verifies that
 *   cached `cudaGraphExec_t` replay produces identical pixels to the initial stream-capture pass.
 */
void test_pyrwfs_physics(void)
{
    printf("\n=== 4. Pyramid WFS Optical & Detector Simulator ===\n");
    const uint32_t nwf  = 128;
    const uint32_t ncam = 64;
    float         *pup  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float         *wf   = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float         *cam0 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
    float         *cam1 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = {
        .nwf = nwf, .pup_diam = 0.9375f, .cobs = 0.25f, .nspider = 4, .spider_w = 0.01f,
        .spider_deg = 45.0f
    };
    cacaosim_make_pupil(&pcfg, pup);

    cacaosim_pyrwfs_cfg_t wcfg = {
        .nwf        = nwf,
        .pad_factor = 2,
        .ncam       = ncam,
        .pup_diam   = 0.9375f,
        .lambda_um  = 0.75f,
        .mod_rad_ld = 3.0f,
        .mod_npts   = 24,
        .pup_sep    = 0.50f,
        .roof_ld    = 0.0f,
        .fstop_frac = 0.45f,
        .wf_unit    = CACAOSIM_WFUNIT_OPD_UM,
        .ref_lambda = 0.75f,
        .rng_seed   = 101ULL,
        .backend    = CACAOSIM_BACKEND_CPU,
        .det        = {
            .flux_ph = 100000.0f, .dark_e = 0.0f, .ron_e = 0.0f, .gain_eadu = 1.0f,
            .bias_adu = 0.0f, .sat_adu = 1e9f, .shutter = 1, .photon_noise = 0, .out_dtype = 1
        },
    };

    cacaosim_pyrwfs_ctx_t cpu_wfs;
    cacaosim_pyrwfs_init(&cpu_wfs, &wcfg, pup, NULL, NULL);
    cacaosim_pyrwfs_step(&cpu_wfs, pup, NULL, NULL, NULL, NULL, NULL, 0.0f, 3.0f, &wcfg.det, NULL,
                         cam0);

    double q00 = 0.0, q01 = 0.0, q10 = 0.0, q11 = 0.0;
    for (uint32_t y = 0; y < ncam; y++)
    {
        for (uint32_t x = 0; x < ncam; x++)
        {
            double v = cam0[y * ncam + x];
            if (y < ncam / 2)
            {
                if (x < ncam / 2)
                {
                    q00 += v;
                }
                else
                {
                    q01 += v;
                }
            }
            else
            {
                if (x < ncam / 2)
                {
                    q10 += v;
                }
                else
                {
                    q11 += v;
                }
            }
        }
    }
    double qtot = q00 + q01 + q10 + q11;
    double asym = (fabs(q00 - q01) + fabs(q00 - q10) + fabs(q00 - q11)) / qtot;
    char   buf[128];
    snprintf(buf, sizeof(buf), "total=%.1f ph, quad_asym=%.2e", qtot, asym);
    check_cond(fabs(qtot - 100000.0) < 5.0 && asym < 1e-5,
               "Flat-WF total flux & 4-quadrant symmetry", buf);

    /* Tip ramp slope linearity & unmodulated vs modulated sensitivity gain */
    float dpix = 0.9375f * (float) nwf;
    float p0   = 0.5f * (float) (nwf - 1u);
    float sx_mod[3];
    float alphas[3] = { -0.2f, 0.1f, 0.2f }; /* small-signal linear regime in lambda/D */

    for (int m = 0; m < 3; m++)
    {
        for (uint32_t y = 0; y < nwf; y++)
        {
            for (uint32_t x = 0; x < nwf; x++)
            {
                wf[y * nwf + x] = alphas[m] * 0.75f * (((float) x - p0) / dpix);
            }
        }
        cacaosim_pyrwfs_step(&cpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 3.0f, &wcfg.det,
                             NULL, cam1);
        double left = 0.0, right = 0.0;
        for (uint32_t y = 0; y < ncam; y++)
        {
            for (uint32_t x = 0; x < ncam; x++)
            {
                if (x < ncam / 2)
                {
                    left += cam1[y * ncam + x];
                }
                else
                {
                    right += cam1[y * ncam + x];
                }
            }
        }
        sx_mod[m] = (float) ((right - left) / (right + left));
    }

    /* Small tip (0.15 lambda/D) sensitivity: unmodulated (mod=0) > modulated (mod=3) */
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            wf[y * nwf + x] = 0.15f * 0.75f * (((float) x - p0) / dpix);
        }
    }
    cacaosim_pyrwfs_step(&cpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 3.0f, &wcfg.det, NULL,
                         cam0);
    cacaosim_pyrwfs_step(&cpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 0.0f, &wcfg.det, NULL,
                         cam1);
    double l3 = 0.0, r3 = 0.0, l0 = 0.0, r0 = 0.0;
    for (uint32_t i = 0; i < ncam * ncam; i++)
    {
        if ((i % ncam) < ncam / 2)
        {
            l3 += cam0[i];
            l0 += cam1[i];
        }
        else
        {
            r3 += cam0[i];
            r0 += cam1[i];
        }
    }
    double g3 = fabs((r3 - l3) / (r3 + l3));
    double g0 = fabs((r0 - l0) / (r0 + l0));
    float  lin_ratio = fabsf(sx_mod[2] / sx_mod[1]);

    snprintf(buf, sizeof(buf), "S(+0.2)/S(+0.1)=%.3f, S(-0.2)+S(+0.2)=%.2e, g0/g3=%.2f",
             lin_ratio, sx_mod[0] + sx_mod[2], g0 / g3);
    check_cond(fabsf(lin_ratio - 2.0f) < 0.08f && fabsf(sx_mod[0] + sx_mod[2]) < 1e-5f &&
                   g0 > 1.8 * g3,
               "PyWFS linear tip response & modulation gain", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_make_ncpa(nwf, 0.9375f, pup, 0.08f, 99ULL, wf);
        cacaosim_pyrwfs_step(&cpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 3.0f, &wcfg.det,
                             NULL, cam0);

        cacaosim_pyrwfs_cfg_t gcfg = wcfg;
        gcfg.backend               = CACAOSIM_BACKEND_CUDA;
        cacaosim_pyrwfs_ctx_t gpu_wfs;
        cacaosim_pyrwfs_init(&gpu_wfs, &gcfg, pup, NULL, NULL);
        /* Run twice to exercise both warmup/capture and CUDA Graph replay! */
        cacaosim_pyrwfs_step(&gpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 3.0f, &gcfg.det,
                             NULL, cam1);
        cacaosim_pyrwfs_step(&gpu_wfs, pup, NULL, wf, NULL, NULL, NULL, 1.0f, 3.0f, &gcfg.det,
                             NULL, cam1);

        double n_diff = 0.0, n_ref = 0.0;
        for (uint32_t i = 0; i < ncam * ncam; i++)
        {
            double d = (double) cam0[i] - (double) cam1[i];
            n_diff += d * d;
            n_ref += (double) cam0[i] * (double) cam0[i];
        }
        double rel_l2 = sqrt(n_diff / n_ref);
        snprintf(buf, sizeof(buf), "rel_L2(CPU, CUDA+Graph) = %.3e", rel_l2);
        check_cond(gpu_wfs.use_cuda && rel_l2 < 1e-5, "PyWFS CPU vs CUDA Graph parity", buf);
        cacaosim_pyrwfs_free(&gpu_wfs);
    }

    cacaosim_pyrwfs_free(&cpu_wfs);
    free(cam1);
    free(cam0);
    free(wf);
    free(pup);
}


/**
 * @brief Section 5: Validate focal-plane camera MFT vs FFT, Strehl, Maréchal & broadband PSFs.
 *
 * Role:
 *   Validates four optical invariants of `cacaosim_fpcam_*`:
 *     1. Exact numerical equivalence (`max_diff < 1e-5`) between Soummer Matrix-DFT and 2x-padded
 *        FFT at matched focal sampling (`pixscale_ld = pad_factor / pup_diam = 2.5`), with exact
 *        diffraction-limited flat-wavefront `Strehl = 1.000000`.
 *     2. Absolute on-axis Strehl calibration against Maréchal's extended approximation
 *        `S ~ exp(-sigma_phi^2) = 0.8847` for `sigma_phi = 0.35 rad` RMS NCPA at `1.65 um`.
 *     3. Polychromatic radial speckle dispersion (`20%` bandwidth across `5` spectral channels)
 *        attenuating a `10`-cycle/pupil cosine satellite speckle peak by `> 1.35x` relative to
 *        monochromatic illumination.
 *     4. Pointwise parity (`< 1e-5`) between CPU OpenMP/CBLAS MFT and GPU strided-batched cuBLAS.
 *
 * Rationale:
 *   Science PSF Strehl telemetry and post-coronagraphic speckle morphology require exact energy
 *   and spatial-scale consistency between MFT and FFT propagators, accurate `OPD -> rad` phase
 *   conversion (`2 * pi / lambda_c`), and physical `1 / lambda_c` angular scaling per channel.
 */
void test_fpcam_physics(void)
{
    printf("\n=== 5. Focal Plane Camera (Soummer MFT, FFT, Broadband, Marechal) ===\n");
    const uint32_t nwf  = 128;
    const uint32_t ncam = 128;
    float         *pup  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float         *wf   = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float         *psf0 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
    float         *psf1 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = {
        .nwf = nwf, .pup_diam = 0.80f, .cobs = 0.20f, .nspider = 4, .spider_w = 0.01f,
        .spider_deg = 0.0f
    };
    cacaosim_make_pupil(&pcfg, pup);

    /* Match MFT pixscale_ld to 2x-padded FFT (pad_factor / pup_diam = 2.0 / 0.80 = 2.5) */
    cacaosim_fpcam_cfg_t mcfg = {
        .nwf         = nwf,
        .ncam        = ncam,
        .prop_mode   = CACAOSIM_FPCAM_PROP_MFT,
        .pad_factor  = 2,
        .pup_diam    = 0.80f,
        .lambda_um   = 1.65f,
        .bw_frac     = 0.0f,
        .nlambda     = 1,
        .pixscale_ld = 2.5f,
        .wf_unit     = CACAOSIM_WFUNIT_OPD_UM,
        .ref_lambda  = 1.65f,
        .rng_seed    = 1ULL,
        .backend     = CACAOSIM_BACKEND_CPU,
        .det         = {
            .flux_ph = -1.0f, .dark_e = 0.0f, .ron_e = 0.0f, .gain_eadu = 1.0f,
            .bias_adu = 0.0f, .sat_adu = 1e9f, .shutter = 1, .photon_noise = 0, .out_dtype = 1
        },
    };
    cacaosim_fpcam_cfg_t fcfg = mcfg;
    fcfg.prop_mode            = CACAOSIM_FPCAM_PROP_FFT;

    cacaosim_fpcam_ctx_t mft_ctx, fft_ctx;
    cacaosim_fpcam_init(&mft_ctx, &mcfg, pup, NULL, NULL);
    cacaosim_fpcam_init(&fft_ctx, &fcfg, pup, NULL, NULL);

    cacaosim_fpcam_step(&mft_ctx, pup, NULL, NULL, NULL, NULL, NULL, 0.0f, &mcfg.det, NULL, psf0,
                        NULL);
    cacaosim_fpcam_step(&fft_ctx, pup, NULL, NULL, NULL, NULL, NULL, 0.0f, &fcfg.det, NULL, psf1,
                        NULL);

    double max_mft_fft = 0.0;
    for (uint32_t i = 0; i < ncam * ncam; i++)
    {
        double d = fabs((double) psf0[i] - (double) psf1[i]);
        if (d > max_mft_fft)
        {
            max_mft_fft = d;
        }
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "Strehl_MFT=%.6f, Strehl_FFT=%.6f, max_diff=%.2e",
             mft_ctx.last_strehl_peak, fft_ctx.last_strehl_peak, max_mft_fft);
    check_cond(fabsf(mft_ctx.last_strehl_peak - 1.0f) < 1e-5f &&
                   fabsf(fft_ctx.last_strehl_peak - 1.0f) < 1e-5f && max_mft_fft < 1e-5,
               "Flat-WF Strehl=1.000000 & MFT == FFT exactness", buf);

    /* Marechal Strehl test: sigma_phi = 0.35 rad -> S ~ exp(-0.1225) = 0.8847 */
    const float sigma_rad = 0.35f;
    const float rms_um    = sigma_rad * (1.65f / CACAOSIM_TWO_PI_F);
    cacaosim_make_ncpa(nwf, 0.80f, pup, rms_um, 1234ULL, wf);
    cacaosim_fpcam_step(&mft_ctx, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &mcfg.det, NULL, psf0,
                        NULL);
    float s_marechal = expf(-sigma_rad * sigma_rad);
    snprintf(buf, sizeof(buf), "Strehl_meas=%.4f vs exp(-sigma^2)=%.4f", mft_ctx.last_strehl_axis,
             s_marechal);
    check_cond(fabsf(mft_ctx.last_strehl_axis - s_marechal) < 0.012f,
               "Marechal Strehl ratio exp(-sigma_phi^2)", buf);

    /* Broadband 20% 5-channel MFT CPU vs CUDA parity & chromatic speckle broadening */
    cacaosim_fpcam_cfg_t bcfg = mcfg;
    bcfg.bw_frac              = 0.20f;
    bcfg.nlambda              = 5;
    bcfg.pixscale_ld          = 3.0f;
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            /* 10 cycles/pupil cosine ripple puts satellite speckles at +/- 10 lambda/D */
            float xt        = ((float) x - 63.5f) / (0.80f * (float) nwf);
            wf[y * nwf + x] = 0.08f * cosf(CACAOSIM_TWO_PI_F * 10.0f * xt);
        }
    }

    cacaosim_fpcam_ctx_t mono_ctx, poly_cpu;
    cacaosim_fpcam_cfg_t m3cfg = mcfg;
    m3cfg.pixscale_ld          = 3.0f;
    cacaosim_fpcam_init(&mono_ctx, &m3cfg, pup, NULL, NULL);
    cacaosim_fpcam_init(&poly_cpu, &bcfg, pup, NULL, NULL);

    cacaosim_fpcam_step(&mono_ctx, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &m3cfg.det, NULL, psf0,
                        NULL);
    cacaosim_fpcam_step(&poly_cpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &bcfg.det, NULL, psf1,
                        NULL);

    /* Satellite peak at (y=64, x=64+30=94) drops in peak height when dispersed over 20% BW */
    float spk_mono = psf0[64 * ncam + 94];
    float spk_poly = psf1[64 * ncam + 94];
    snprintf(buf, sizeof(buf), "speckle_peak mono=%.4e -> 20%%_BW=%.4e", spk_mono, spk_poly);
    check_cond(spk_mono > 1.35f * spk_poly && spk_poly > 0.0f,
               "Broadband chromatic speckle radial dispersion", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_fpcam_cfg_t gcfg = bcfg;
        gcfg.backend              = CACAOSIM_BACKEND_CUDA;
        cacaosim_fpcam_ctx_t poly_gpu;
        cacaosim_fpcam_init(&poly_gpu, &gcfg, pup, NULL, NULL);
        cacaosim_fpcam_step(&poly_gpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &gcfg.det, NULL,
                            psf0, NULL);

        double max_d = 0.0;
        for (uint32_t i = 0; i < ncam * ncam; i++)
        {
            double d = fabs((double) psf0[i] - (double) psf1[i]);
            if (d > max_d)
            {
                max_d = d;
            }
        }
        snprintf(buf, sizeof(buf), "max |CPU - cuBLAS_Batched| = %.3e", max_d);
        check_cond(poly_gpu.use_cuda && max_d < 1e-5,
                   "FPcam 5-lambda MFT CPU vs CUDA parity", buf);
        cacaosim_fpcam_free(&poly_gpu);
    }

    cacaosim_fpcam_free(&poly_cpu);
    cacaosim_fpcam_free(&mono_ctx);
    cacaosim_fpcam_free(&fft_ctx);
    cacaosim_fpcam_free(&mft_ctx);
    free(psf1);
    free(psf0);
    free(wf);
    free(pup);
}


/**
 * @brief Compute mean subaperture Center-of-Gravity (CoG) spot offset on a Shack-Hartmann frame.
 *
 * Role:
 *   Iterates over an `n_sub x n_sub` grid of `pps x pps`-pixel subapertures, selects well-lit
 *   lenslets exceeding `65%` of the brightest subaperture's integrated flux, and averages their
 *   intensity-weighted `(x, y)` centroids relative to geometric subaperture center `(pps - 1) / 2`.
 *
 * Rationale:
 *   Obstructed annular pupils with spiders partially vignette perimeter, central, and vane-crossing
 *   lenslets, skewing their diffraction spots radially/azimuthally even on a flat wavefront. Flux-
 *   gating at `0.65 * max_sf` isolates unobstructed full-flux lenslets so optical centering and
 *   tilt linearity can be verified to `< 1e-4` pixel precision.
 *
 * @param[in]  img     Full Shack-Hartmann detector image of size `(n_sub * pps)^2`.
 * @param[in]  n_sub   Number of subapertures along each pupil axis.
 * @param[in]  pps     Detector pixels per subaperture axis.
 * @param[out] out_cx  Mean X spot centroid offset [pixels] across illuminated subapertures.
 * @param[out] out_cy  Mean Y spot centroid offset [pixels] across illuminated subapertures.
 */
static void shwfs_mean_cog(
    const float *img,
    uint32_t     n_sub,
    uint32_t     pps,
    double      *out_cx,
    double      *out_cy)
{
    uint32_t ncam   = n_sub * pps;
    double   max_sf = 0.0;
    for (uint32_t sy = 0; sy < n_sub; sy++)
    {
        for (uint32_t sx = 0; sx < n_sub; sx++)
        {
            double sf = 0.0;
            for (uint32_t py = 0; py < pps; py++)
            {
                for (uint32_t px = 0; px < pps; px++)
                {
                    sf += img[(sy * pps + py) * ncam + (sx * pps + px)];
                }
            }
            if (sf > max_sf)
            {
                max_sf = sf;
            }
        }
    }

    double sum_cx = 0.0;
    double sum_cy = 0.0;
    int    n_val  = 0;
    double c0     = 0.5 * (double) (pps - 1);
    for (uint32_t sy = 0; sy < n_sub; sy++)
    {
        for (uint32_t sx = 0; sx < n_sub; sx++)
        {
            double sf = 0.0;
            double mx = 0.0;
            double my = 0.0;
            for (uint32_t py = 0; py < pps; py++)
            {
                for (uint32_t px = 0; px < pps; px++)
                {
                    double v = img[(sy * pps + py) * ncam + (sx * pps + px)];
                    sf += v;
                    mx += v * ((double) px - c0);
                    my += v * ((double) py - c0);
                }
            }
            if (sf > 0.65 * max_sf)
            {
                sum_cx += mx / sf;
                sum_cy += my / sf;
                n_val++;
            }
        }
    }
    *out_cx = (n_val > 0) ? (sum_cx / (double) n_val) : 0.0;
    *out_cy = (n_val > 0) ? (sum_cy / (double) n_val) : 0.0;
}


/**
 * @brief Section 8: Validate diffractive Shack-Hartmann WFS centering, tilt linearity & GPU parity.
 *
 * Role:
 *   Validates `cacaosim_shwfs_*` (`16x16` lenslets, `8x8` px/subap, `2x` FFT padding) across:
 *     1. Flat-wavefront total photon conservation (`100,000 ph`) and sub-pixel spot centering
 *        symmetry (`|<cx>|, |<cy>| < 1e-4 px`).
 *     2. Pure X-tilt spot displacement `2:1` linearity (`cx(2x) / cx(1x) = 2.0 +/- 0.02`) with
 *        zero orthogonal Y cross-talk (`|<cy>| < 1e-4 px`).
 *     3. Numerical parity (`rel_L2 < 1e-5`) between OpenMP `FFTW3f` and batched `cufftPlanMany`.
 *
 * Rationale:
 *   Diffractive lenslet propagation onto an even-sized (`8x8`) pixel grid requires an exact half-
 *   pixel focal-plane shift so un-tilted spots straddle the central `2x2` quad-cell symmetrically;
 *   any sign or phase-ramp error breaks CoG nulling and introduces static centroid bias.
 */
void test_shwfs_physics(void)
{
    printf("\n=== 8. Diffractive Shack-Hartmann WFS Simulator ===\n");
    const uint32_t nwf   = 128;
    const uint32_t n_sub = 16;
    const uint32_t pps   = 8;
    const uint32_t ncam  = n_sub * pps;
    char           buf[128];

    float *pup  = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *wf   = (float *) cacaosim_aligned_calloc((size_t) nwf * nwf, sizeof(float));
    float *cam0 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
    float *cam1 = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = {
        .nwf = nwf, .pup_diam = 0.9375f, .cobs = 0.25f, .nspider = 4, .spider_w = 0.01f,
        .spider_deg = 45.0f
    };
    cacaosim_make_pupil(&pcfg, pup);

    cacaosim_shwfs_cfg_t scfg = {
        .nwf         = nwf,
        .n_sub       = n_sub,
        .pix_per_sub = pps,
        .pad_factor  = 2,
        .pup_diam    = 0.9375f,
        .lambda_um   = 0.75f,
        .wf_unit     = CACAOSIM_WFUNIT_OPD_UM,
        .ref_lambda  = 0.75f,
        .rng_seed    = 202ULL,
        .backend     = CACAOSIM_BACKEND_CPU,
        .det         = {
            .flux_ph = 100000.0f, .dark_e = 0.0f, .ron_e = 0.0f, .gain_eadu = 1.0f,
            .bias_adu = 0.0f, .sat_adu = 1e9f, .shutter = 1, .photon_noise = 0, .out_dtype = 1
        },
    };

    cacaosim_shwfs_ctx_t sh_cpu;
    cacaosim_shwfs_init(&sh_cpu, &scfg, pup, NULL, NULL);
    cacaosim_shwfs_step(&sh_cpu, pup, NULL, NULL, NULL, NULL, NULL, 0.0f, &scfg.det, NULL, cam0);

    double tot_flux = 0.0;
    for (uint32_t i = 0; i < ncam * ncam; i++)
    {
        tot_flux += cam0[i];
    }
    double cx0 = 0.0, cy0 = 0.0;
    shwfs_mean_cog(cam0, n_sub, pps, &cx0, &cy0);
    snprintf(buf, sizeof(buf), "flux=%.1f ph, <cx>=%.2e, <cy>=%.2e px", tot_flux, cx0, cy0);
    check_cond(fabs(tot_flux - 100000.0) < 100.0 && fabs(cx0) < 1e-4 && fabs(cy0) < 1e-4,
               "SHWFS flat wavefront symmetry & flux norm", buf);

    /* X-tilt spot centroid linearity */
    float r_pup = 0.5f * 0.9375f * (float) nwf;
    float c_wf  = 0.5f * (float) (nwf - 1);
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            wf[y * nwf + x] = 0.25f * ((float) x - c_wf) / r_pup;
        }
    }
    double cx1 = 0.0, cy1 = 0.0, cx2 = 0.0, cy2 = 0.0;
    cacaosim_shwfs_step(&sh_cpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &scfg.det, NULL, cam0);
    shwfs_mean_cog(cam0, n_sub, pps, &cx1, &cy1);
    cacaosim_shwfs_step(&sh_cpu, pup, NULL, wf, NULL, NULL, NULL, 2.0f, &scfg.det, NULL, cam1);
    shwfs_mean_cog(cam1, n_sub, pps, &cx2, &cy2);

    double lin_ratio = cx2 / cx1;
    snprintf(buf, sizeof(buf), "cx(1x)=%.4f, cx(2x)=%.4f (ratio=%.4f), cy=%.2e", cx1, cx2,
             lin_ratio, cy1);
    check_cond(fabs(cx1) > 0.05 && fabs(lin_ratio - 2.0) < 0.02 && fabs(cy1) < 1e-4,
               "SHWFS spot displacement linearity vs tilt", buf);

    if (cacaosim_cuda_available())
    {
        cacaosim_make_ncpa(nwf, 0.9375f, pup, 0.14f, 303ULL, wf);
        cacaosim_shwfs_step(&sh_cpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &scfg.det, NULL, cam0);

        cacaosim_shwfs_cfg_t gcfg = scfg;
        gcfg.backend              = CACAOSIM_BACKEND_CUDA;
        cacaosim_shwfs_ctx_t sh_gpu;
        cacaosim_shwfs_init(&sh_gpu, &gcfg, pup, NULL, NULL);
        cacaosim_shwfs_step(&sh_gpu, pup, NULL, wf, NULL, NULL, NULL, 1.0f, &gcfg.det, NULL, cam1);

        double err = rel_l2_f32(cam0, cam1, (uint64_t) ncam * ncam);
        snprintf(buf, sizeof(buf), "rel_L2(CPU, CUDA) = %.3e", err);
        check_cond(sh_gpu.use_cuda && err < 1e-5, "SHWFS batched cuFFT vs CPU parity", buf);
        cacaosim_shwfs_free(&sh_gpu);
    }

    cacaosim_shwfs_free(&sh_cpu);
    free(cam1);
    free(cam0);
    free(wf);
    free(pup);
}


