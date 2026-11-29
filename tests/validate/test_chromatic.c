// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_chromatic.c
 * @brief   Chromaticity and polychromatic WFS/science propagation validation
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
 * @brief Section 16: Validate polychromatic WFS/camera bandwidths, lambda/D scaling & CUDA parity.
 *
 * Role:
 *   Verifies end-to-end chromatic physics across photometry, all four diffractive sensors
 *   (`pyrwfs`, `shwfs`, `zwfs`, `fpcam` MFT & FFT), polychromatic upstream beam linear phasor
 *   interpolation, broadband coronagraph + LOWFS pickoff, and CPU vs CUDA parity:
 *     - 16a: `cacaosim_resolve_nlambda()` (`0 -> 2` default when `bw_frac > 0`, `1` at `0`),
 *       strict narrowband flux linearity (`bw_frac = 1e-4` vs `0.20`, no `0.15` clamp), and exact
 *       bolometric sub-band photon conservation + dichroic centroid shift in
 *       `cacaosim_spec_sample_band()`.
 *     - 16b: `fpcam` broadband (`bw_frac = 0.30, N = 5`) unaberrated Strehl `== 1.0` in both
 *       `PROP_MFT` and `PROP_FFT`, `PROP_FFT` 2D bilinear `lambda/D` PSF width scaling (`1.50x`),
 *       and achromatic geometric tilt pixel landing.
 *     - 16c: `shwfs` subaperture 2D bilinear `lambda/D` spot width scaling (`1.50x` for
 *       `0.90 / 0.60 um`) alongside achromatic geometric mirror-tilt spot centroids (`< 0.03 px`).
 *     - 16d: `pyrwfs` polychromatic default (`eff_nlam == 2`), `nlambda = 1` override with
 *       identical bandpass photometry, achromatic double-pyramid sub-pupil registration
 *       (`chrom_sep = 0`), and single-prism chromatic sub-pupil shift (`chrom_sep = 0.20`).
 *     - 16e: `zwfs` dispersive (`achrom_dimple = 0`) vs achromatic (`achrom_dimple = 1`) dimple
 *       phase response, and 1D wavelength linear complex-phasor interpolation (`accum_beam_poly`)
 *       at midpoint `alpha = 0.5` between upstream polychromatic beam channels.
 *     - 16f: CPU vs CUDA parity (`rel_L2 < 3e-5`) across polychromatic `pyrwfs`, `shwfs`, `zwfs`,
 *       `fpcam` (MFT & FFT), and a full broadband `coro + out_lowfs + 4-sensor` `.bench` DAG.
 */
void test_chromaticity_and_poly_wfs(void)
{
    printf("\n=== 16. Polychromatic Bandwidths, Focal lambda/D Scaling & Interp ===\n");
    char det[192];

    /* 16a. Channel resolution, narrowband flux linearity & sub-band conservation */
    {
        int ok_res = (cacaosim_resolve_nlambda(0, 1u, 0.20f) == 2) &&
                     (cacaosim_resolve_nlambda(0, 1u, 0.0f) == 1) &&
                     (cacaosim_resolve_nlambda(0, 5u, 0.20f) == 5) &&
                     (cacaosim_resolve_nlambda(1, 5u, 0.20f) == 1) &&
                     (cacaosim_resolve_nlambda(3, 5u, 0.20f) == 3);

        cacaosim_spec_t star_sp;
        cacaosim_spec_star(&star_sp, 8.2f, 0.30f, 8.0f, 5778.0f, 0.75f);

        float f_zero   = cacaosim_spec_band_flux(&star_sp, 0.75f, 0.0f, 1.0e-3f, 0.80f, NULL);
        float f_narrow = cacaosim_spec_band_flux(&star_sp, 0.75f, 1.0e-4f, 1.0e-3f, 0.80f, NULL);
        float f_broad  = cacaosim_spec_band_flux(&star_sp, 0.75f, 0.20f, 1.0e-3f, 0.80f, NULL);
        double bw_ratio = (f_narrow > 0.0f) ? ((double) f_broad / (double) f_narrow) : 0.0;

        float flat_lam[2] = { 0.0f, 0.0f };
        float flat_w[2]   = { 0.0f, 0.0f };
        (void) cacaosim_spec_sample_band(NULL, 0.80f, 0.25f, 2, 1.0e-3f, 1.0f, flat_lam, flat_w,
                                         NULL);
        int ok_flat = (fabsf(flat_lam[0] - 0.75f) < 1e-6f) &&
                      (fabsf(flat_lam[1] - 0.85f) < 1e-6f) &&
                      (fabsf(flat_w[0] - 0.5f) < 1e-6f) &&
                      (fabsf(flat_w[1] - 0.5f) < 1e-6f);

        /* Dichroic short-pass reflection (< 0.80 um) sampled across [0.70, 0.90] um */
        cacaosim_split_cfg_t sp_cfg = {
            .mode       = CACAOSIM_SPLIT_DICHROIC_LP,
            .lambda_cut = 0.80f,
            .roll_um    = 0.01f,
            .eff_refl   = 0.95f,
            .eff_trans  = 0.95f,
        };
        cacaosim_spec_t vis_sp, nir_sp;
        cacaosim_spec_split(&star_sp, &sp_cfg, &vis_sp, &nir_sp);

        float    dich_lam[2] = { 0.0f, 0.0f };
        float    dich_w[2]   = { 0.0f, 0.0f };
        float    eff_lam     = 0.0f;
        float    f_tot_ref   = cacaosim_spec_band_flux(&vis_sp, 0.80f, 0.25f, 1.0e-3f, 0.80f, NULL);
        double   max_part_err = 0.0;
        const int n_list[4]   = { 1, 2, 5, 9 };
        for (int k = 0; k < 4; k++)
        {
            float lk[9], wk[9];
            float fk = cacaosim_spec_sample_band(&vis_sp, 0.80f, 0.25f, n_list[k], 1.0e-3f, 0.80f,
                                                 lk, wk, (n_list[k] == 2) ? &eff_lam : NULL);
            double wsum = 0.0;
            for (int c = 0; c < n_list[k]; c++)
            {
                wsum += (double) wk[c];
            }
            double rel_f = fabs((double) fk - (double) f_tot_ref) / (double) f_tot_ref;
            max_part_err = fmax(max_part_err, fmax(rel_f, fabs(wsum - 1.0)));
            if (n_list[k] == 2)
            {
                dich_lam[0] = lk[0];
                dich_lam[1] = lk[1];
                dich_w[0]   = wk[0];
                dich_w[1]   = wk[1];
            }
        }
        (void) dich_lam;

        snprintf(det, sizeof(det),
                 "f0=%.1e, f(0.20)/f(1e-4)=%.1f, part_err=%.2e, dich_w=(%.3f,%.3f), lam_eff=%.3fum",
                 f_zero, bw_ratio, max_part_err, dich_w[0], dich_w[1], eff_lam);
        check_cond(ok_res && ok_flat && f_zero == 0.0f && fabs(bw_ratio - 2000.0) < 25.0 &&
                       max_part_err < 1e-6 && dich_w[0] > 0.90f && eff_lam < 0.765f,
                   "Sub-band photometry, narrowband & dichroic", det);
    }

    /* Shared pupil & achromatic linear tilt OPD screen */
    const uint32_t nwf  = 64u;
    const uint64_t npix = (uint64_t) nwf * nwf;
    const float    pdia = 0.875f;
    float         *pup  = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float         *tilt = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
    float         *ab   = (float *) cacaosim_aligned_calloc(npix, sizeof(float));

    cacaosim_pupil_cfg_t pcfg = { .nwf = nwf, .pup_diam = pdia, .cobs = 0.0f, .nspider = 0 };
    cacaosim_make_pupil(&pcfg, pup);
    cacaosim_make_ncpa(nwf, pdia, pup, 0.09f, 9091ULL, ab);

    const float dpix = pdia * (float) nwf;
    const float c_wf = 0.5f * (float) (nwf - 1u);
    /* 1.5 lambda0/D peak-to-valley tilt at lambda0 = 1.65 um -> OPD(x) = 1.5 * 1.65 * (x/D) */
    for (uint32_t y = 0; y < nwf; y++)
    {
        for (uint32_t x = 0; x < nwf; x++)
        {
            tilt[(size_t) y * nwf + x] = 1.5f * 1.65f * (((float) x - c_wf) / dpix);
        }
    }

    /* 16b. FPCAM (MFT & FFT) broadband Strehl == 1.0, lambda/D scaling & achromatic tilt */
    {
        const uint32_t ncam = 96u;
        float         *psf_b = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam,
                                                                 sizeof(float));
        float         *psf_r = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam,
                                                                 sizeof(float));
        cacaosim_det_cfg_t clean_det = {
            .flux_ph      = 1.0e6f,
            .gain_eadu    = 1.0f,
            .shutter      = 1,
            .photon_noise = 0,
            .sat_adu      = 1.0e12f,
            .out_dtype    = CACAOSIM_DTYPE_F32,
        };
        cacaosim_fpcam_cfg_t fcfg_mft = {
            .nwf         = nwf,
            .ncam        = ncam,
            .prop_mode   = CACAOSIM_FPCAM_PROP_MFT,
            .pad_factor  = 4u,
            .pup_diam    = pdia,
            .lambda_um   = 1.65f,
            .bw_frac     = 0.30f,
            .nlambda     = 5,
            .pixscale_ld = 4.0f,
            .wf_unit     = CACAOSIM_WFUNIT_OPD_UM,
            .det         = clean_det,
            .backend     = CACAOSIM_BACKEND_CPU,
        };
        cacaosim_fpcam_cfg_t fcfg_fft = fcfg_mft;
        fcfg_fft.prop_mode            = CACAOSIM_FPCAM_PROP_FFT;

        cacaosim_fpcam_ctx_t fctx_m, fctx_f;
        cacaosim_fpcam_init(&fctx_m, &fcfg_mft, pup, NULL, NULL);
        cacaosim_fpcam_init(&fctx_f, &fcfg_fft, pup, NULL, NULL);
        cacaosim_fpcam_accum_beam(&fctx_m, NULL, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&fctx_m, &clean_det, NULL, psf_b, NULL);
        cacaosim_fpcam_accum_beam(&fctx_f, NULL, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&fctx_f, &clean_det, NULL, psf_r, NULL);
        float sr_mft = fctx_m.last_strehl_peak;
        float sr_fft = fctx_f.last_strehl_peak;
        cacaosim_fpcam_free(&fctx_m);
        cacaosim_fpcam_free(&fctx_f);

        /* Compare blue (1.32 um) vs red (1.98 um) inside PROP_FFT camera defined at lam0=1.65 */
        cacaosim_fpcam_cfg_t fblue = fcfg_fft;
        fblue.nlambda              = 1;
        fblue.has_ext_lam          = 1;
        fblue.ext_lam_um[0]        = 1.32f;
        cacaosim_fpcam_cfg_t fred  = fblue;
        fred.ext_lam_um[0]         = 1.98f;

        cacaosim_fpcam_ctx_t xb, xr;
        cacaosim_fpcam_init(&xb, &fblue, pup, NULL, NULL);
        cacaosim_fpcam_init(&xr, &fred, pup, NULL, NULL);

        /* Flat-wavefront main-lobe width scaling (I >= 10% peak): w(1.98)/w(1.32) == 1.50 */
        cacaosim_fpcam_accum_beam(&xb, NULL, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&xb, &clean_det, NULL, psf_b, NULL);
        cacaosim_fpcam_accum_beam(&xr, NULL, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&xr, &clean_det, NULL, psf_r, NULL);

        float pk_b = 0.0f, pk_r = 0.0f;
        for (size_t k = 0; k < (size_t) ncam * ncam; k++)
        {
            if (psf_b[k] > pk_b)
            {
                pk_b = psf_b[k];
            }
            if (psf_r[k] > pk_r)
            {
                pk_r = psf_r[k];
            }
        }
        double       sb = 0.0, sr = 0.0, r2b = 0.0, r2r = 0.0;
        const double c0 = 0.5 * (double) ncam;
        for (uint32_t y = 0; y < ncam; y++)
        {
            for (uint32_t x = 0; x < ncam; x++)
            {
                double dx = (double) x - c0;
                double dy = (double) y - c0;
                double r2 = dx * dx + dy * dy;
                float  vb = psf_b[(size_t) y * ncam + x];
                float  vr = psf_r[(size_t) y * ncam + x];
                if (vb >= 0.10f * pk_b)
                {
                    sb += (double) vb;
                    r2b += (double) vb * r2;
                }
                if (vr >= 0.10f * pk_r)
                {
                    sr += (double) vr;
                    r2r += (double) vr * r2;
                }
            }
        }
        double w_ratio = sqrt((r2r / sr) / (r2b / sb));

        /* Achromatic mirror tilt: identical focal centroid pixel across 1.32 um and 1.98 um */
        cacaosim_fpcam_accum_beam(&xb, tilt, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&xb, &clean_det, NULL, psf_b, NULL);
        cacaosim_fpcam_accum_beam(&xr, tilt, pup, NULL, NULL, NULL);
        cacaosim_fpcam_readout(&xr, &clean_det, NULL, psf_r, NULL);

        pk_b = 0.0f;
        pk_r = 0.0f;
        for (size_t k = 0; k < (size_t) ncam * ncam; k++)
        {
            if (psf_b[k] > pk_b)
            {
                pk_b = psf_b[k];
            }
            if (psf_r[k] > pk_r)
            {
                pk_r = psf_r[k];
            }
        }
        double fb = 0.0, fr = 0.0, wtb = 0.0, wtr = 0.0, cxb = 0.0, cxr = 0.0;
        for (uint32_t y = 0; y < ncam; y++)
        {
            for (uint32_t x = 0; x < ncam; x++)
            {
                float vb = psf_b[(size_t) y * ncam + x];
                float vr = psf_r[(size_t) y * ncam + x];
                fb += (double) vb;
                fr += (double) vr;
                if (vb >= 0.05f * pk_b)
                {
                    wtb += (double) vb;
                    cxb += (double) vb * (double) x;
                }
                if (vr >= 0.05f * pk_r)
                {
                    wtr += (double) vr;
                    cxr += (double) vr * (double) x;
                }
            }
        }
        cxb /= wtb;
        cxr /= wtr;
        double tilt_drift = fabs(cxb - cxr);
        double flux_diff  = fabs(fb - fr) / (0.5 * (fb + fr));

        cacaosim_fpcam_free(&xr);
        cacaosim_fpcam_free(&xb);
        free(psf_r);
        free(psf_b);

        snprintf(det, sizeof(det),
                 "SR=(%.5f,%.5f), w_red/w_blue=%.3f (ref 1.50), |dx|=%.3fpx, dFlux=%.3f",
                 sr_mft, sr_fft, w_ratio, tilt_drift, flux_diff);
        check_cond(fabsf(sr_mft - 1.0f) < 1e-5f && fabsf(sr_fft - 1.0f) < 1e-5f &&
                       fabs(w_ratio - 1.50) < 0.08 && tilt_drift < 0.03 && flux_diff < 0.02,
                   "FPCAM MFT/FFT Strehl=1, l/D scale & tilt", det);
    }

    /* 16c. SHWFS subaperture 2D bilinear lambda/D spot scaling & achromatic geometric slope */
    {
        const uint32_t nsub = 4u;
        const uint32_t psub = 16u;
        const uint32_t ncam = nsub * psub;
        float         *im_b = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam,
                                                                sizeof(float));
        float         *im_r = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam,
                                                                sizeof(float));
        cacaosim_det_cfg_t clean_det = {
            .flux_ph      = 1.0e5f,
            .gain_eadu    = 1.0f,
            .shutter      = 1,
            .photon_noise = 0,
            .sat_adu      = 1.0e12f,
            .out_dtype    = CACAOSIM_DTYPE_F32,
        };
        cacaosim_shwfs_cfg_t scfg_b = {
            .nwf          = nwf,
            .n_sub        = nsub,
            .pix_per_sub  = psub,
            .pad_factor   = 4u,
            .pup_diam     = pdia,
            .lambda_um    = 0.75f,
            .bw_frac      = 0.0f,
            .nlambda      = 1,
            .has_ext_chan = 1,
            .wf_unit      = CACAOSIM_WFUNIT_OPD_UM,
            .det          = clean_det,
            .backend      = CACAOSIM_BACKEND_CPU,
        };
        scfg_b.ext_lam_um[0]        = 0.60f;
        scfg_b.ext_weight[0]        = 1.0f;
        cacaosim_shwfs_cfg_t scfg_r = scfg_b;
        scfg_r.ext_lam_um[0]        = 0.90f;

        cacaosim_shwfs_ctx_t sb_ctx, sr_ctx;
        cacaosim_shwfs_init(&sb_ctx, &scfg_b, pup, NULL, NULL);
        cacaosim_shwfs_init(&sr_ctx, &scfg_r, pup, NULL, NULL);

        /* Measure main-lobe spot width (I >= 10% peak) on interior subaperture (sx=1, sy=1) */
        cacaosim_shwfs_accum_beam(&sb_ctx, NULL, pup, NULL, NULL, NULL);
        cacaosim_shwfs_readout(&sb_ctx, &clean_det, NULL, im_b);
        cacaosim_shwfs_accum_beam(&sr_ctx, NULL, pup, NULL, NULL, NULL);
        cacaosim_shwfs_readout(&sr_ctx, &clean_det, NULL, im_r);

        float spk_b = 0.0f, spk_r = 0.0f;
        for (uint32_t ly = 0; ly < psub; ly++)
        {
            for (uint32_t lx = 0; lx < psub; lx++)
            {
                float vb = im_b[(size_t) (psub + ly) * ncam + (psub + lx)];
                float vr = im_r[(size_t) (psub + ly) * ncam + (psub + lx)];
                if (vb > spk_b)
                {
                    spk_b = vb;
                }
                if (vr > spk_r)
                {
                    spk_r = vr;
                }
            }
        }
        double       sum_b = 0.0, sum_r = 0.0, m2_b = 0.0, m2_r = 0.0;
        const double sc0   = 0.5 * (double) (psub - 1u);
        for (uint32_t ly = 0; ly < psub; ly++)
        {
            for (uint32_t lx = 0; lx < psub; lx++)
            {
                double dx = (double) lx - sc0;
                double dy = (double) ly - sc0;
                double r2 = dx * dx + dy * dy;
                float  vb = im_b[(size_t) (psub + ly) * ncam + (psub + lx)];
                float  vr = im_r[(size_t) (psub + ly) * ncam + (psub + lx)];
                if (vb >= 0.10f * spk_b)
                {
                    sum_b += (double) vb;
                    m2_b += (double) vb * r2;
                }
                if (vr >= 0.10f * spk_r)
                {
                    sum_r += (double) vr;
                    m2_r += (double) vr * r2;
                }
            }
        }
        double sh_w_ratio = sqrt((m2_r / sum_r) / (m2_b / sum_b));

        /* Measure subaperture spot centroid shift under achromatic mirror tilt */
        cacaosim_shwfs_accum_beam(&sb_ctx, tilt, pup, NULL, NULL, NULL);
        cacaosim_shwfs_readout(&sb_ctx, &clean_det, NULL, im_b);
        cacaosim_shwfs_accum_beam(&sr_ctx, tilt, pup, NULL, NULL, NULL);
        cacaosim_shwfs_readout(&sr_ctx, &clean_det, NULL, im_r);

        double tb = 0.0, tr = 0.0, cxb = 0.0, cxr = 0.0;
        for (uint32_t ly = 0; ly < psub; ly++)
        {
            for (uint32_t lx = 0; lx < psub; lx++)
            {
                double vb = (double) im_b[(size_t) (psub + ly) * ncam + (psub + lx)];
                double vr = (double) im_r[(size_t) (psub + ly) * ncam + (psub + lx)];
                tb += vb;
                tr += vr;
                cxb += vb * ((double) lx - sc0);
                cxr += vr * ((double) lx - sc0);
            }
        }
        cxb /= tb;
        cxr /= tr;
        double sh_drift = fabs(cxb - cxr);

        cacaosim_shwfs_free(&sr_ctx);
        cacaosim_shwfs_free(&sb_ctx);
        free(im_r);
        free(im_b);

        snprintf(det, sizeof(det), "w_red/w_blue=%.3f (ref 1.50), cx=(%.3f,%.3f) |dcx|=%.3fpx",
                 sh_w_ratio, cxb, cxr, sh_drift);
        check_cond(fabs(sh_w_ratio - 1.50) < 0.12 && fabs(cxb) > 0.4 && sh_drift < 0.03,
                   "SHWFS 2D bilinear l/D spot scale & tilt", det);
    }

    /* 16d. Pyramid WFS default N=2, focal modulation/roof l/D scaling & prism chrom_sep */
    {
        const uint32_t ncam = 64u;
        float *p_ach_b = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
        float *p_ach_r = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
        float *p_chr_b = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
        float *p_chr_r = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

        cacaosim_det_cfg_t clean_det = {
            .flux_ph      = 1.0e5f,
            .gain_eadu    = 1.0f,
            .shutter      = 1,
            .photon_noise = 0,
            .sat_adu      = 1.0e12f,
            .out_dtype    = CACAOSIM_DTYPE_F32,
        };
        cacaosim_pyrwfs_cfg_t pcfg_def = {
            .nwf        = nwf,
            .pad_factor = 2u,
            .ncam       = ncam,
            .pup_diam   = pdia,
            .lambda_um  = 0.75f,
            .bw_frac    = 0.25f,
            .nlambda    = 0,
            .mod_rad_ld = 2.0f,
            .mod_npts   = 12,
            .pup_sep    = 0.50f,
            .roof_ld    = 0.60f,
            .fstop_frac = 0.45f,
            .chrom_sep  = 0.0f,
            .wf_unit    = CACAOSIM_WFUNIT_OPD_UM,
            .det        = clean_det,
            .backend    = CACAOSIM_BACKEND_CPU,
        };
        cacaosim_pyrwfs_cfg_t pcfg_m1 = pcfg_def;
        pcfg_m1.nlambda               = 1;

        cacaosim_pyrwfs_ctx_t pctx_2, pctx_1;
        cacaosim_pyrwfs_init(&pctx_2, &pcfg_def, pup, NULL, NULL);
        cacaosim_pyrwfs_init(&pctx_1, &pcfg_m1, pup, NULL, NULL);
        int ok_pyr_n = (pctx_2.eff_nlam == 2 && pctx_1.eff_nlam == 1);
        cacaosim_pyrwfs_accum_beam(&pctx_2, ab, pup, NULL, NULL, NULL, 2.0f);
        cacaosim_pyrwfs_readout(&pctx_2, &clean_det, NULL, p_ach_b);
        cacaosim_pyrwfs_accum_beam(&pctx_1, ab, pup, NULL, NULL, NULL, 2.0f);
        cacaosim_pyrwfs_readout(&pctx_1, &clean_det, NULL, p_ach_r);
        double pyr_poly_diff = rel_l2_f32(p_ach_b, p_ach_r, (size_t) ncam * ncam);
        cacaosim_pyrwfs_free(&pctx_1);
        cacaosim_pyrwfs_free(&pctx_2);

        /* Compare radial sub-pupil offset between 0.60 um and 0.90 um for chrom_sep = 0 vs 0.20 */
        cacaosim_pyrwfs_cfg_t pb_ach = pcfg_def;
        pb_ach.nlambda               = 1;
        pb_ach.roof_ld               = 0.0f;
        pb_ach.has_ext_chan          = 1;
        pb_ach.ext_lam_um[0]         = 0.60f;
        pb_ach.ext_weight[0]         = 1.0f;
        cacaosim_pyrwfs_cfg_t pr_ach = pb_ach;
        pr_ach.ext_lam_um[0]         = 0.90f;

        cacaosim_pyrwfs_cfg_t pb_chr = pb_ach;
        pb_chr.chrom_sep             = 0.20f;
        cacaosim_pyrwfs_cfg_t pr_chr = pr_ach;
        pr_chr.chrom_sep             = 0.20f;

        cacaosim_pyrwfs_ctx_t xba, xra, xbc, xrc;
        cacaosim_pyrwfs_init(&xba, &pb_ach, pup, NULL, NULL);
        cacaosim_pyrwfs_init(&xra, &pr_ach, pup, NULL, NULL);
        cacaosim_pyrwfs_init(&xbc, &pb_chr, pup, NULL, NULL);
        cacaosim_pyrwfs_init(&xrc, &pr_chr, pup, NULL, NULL);

        cacaosim_pyrwfs_accum_beam(&xba, NULL, pup, NULL, NULL, NULL, 3.0f);
        cacaosim_pyrwfs_readout(&xba, &clean_det, NULL, p_ach_b);
        cacaosim_pyrwfs_accum_beam(&xra, NULL, pup, NULL, NULL, NULL, 3.0f);
        cacaosim_pyrwfs_readout(&xra, &clean_det, NULL, p_ach_r);
        cacaosim_pyrwfs_accum_beam(&xbc, NULL, pup, NULL, NULL, NULL, 3.0f);
        cacaosim_pyrwfs_readout(&xbc, &clean_det, NULL, p_chr_b);
        cacaosim_pyrwfs_accum_beam(&xrc, NULL, pup, NULL, NULL, NULL, 3.0f);
        cacaosim_pyrwfs_readout(&xrc, &clean_det, NULL, p_chr_r);

        float pk_ab = 0.0f, pk_ar = 0.0f, pk_cb = 0.0f, pk_cr = 0.0f;
        for (size_t k = 0; k < (size_t) ncam * ncam; k++)
        {
            if (p_ach_b[k] > pk_ab)
            {
                pk_ab = p_ach_b[k];
            }
            if (p_ach_r[k] > pk_ar)
            {
                pk_ar = p_ach_r[k];
            }
            if (p_chr_b[k] > pk_cb)
            {
                pk_cb = p_chr_b[k];
            }
            if (p_chr_r[k] > pk_cr)
            {
                pk_cr = p_chr_r[k];
            }
        }
        const double pc = 0.5 * (double) (ncam - 1u);
        double       sab = 0.0, sar = 0.0, scb = 0.0, scr = 0.0;
        double       rab = 0.0, rar = 0.0, rcb = 0.0, rcr = 0.0;
        for (uint32_t y = 0; y < ncam; y++)
        {
            for (uint32_t x = 0; x < ncam; x++)
            {
                double r = hypot((double) x - pc, (double) y - pc);
                size_t k = (size_t) y * ncam + x;
                if (p_ach_b[k] >= 0.25f * pk_ab)
                {
                    sab += 1.0;
                    rab += r;
                }
                if (p_ach_r[k] >= 0.25f * pk_ar)
                {
                    sar += 1.0;
                    rar += r;
                }
                if (p_chr_b[k] >= 0.25f * pk_cb)
                {
                    scb += 1.0;
                    rcb += r;
                }
                if (p_chr_r[k] >= 0.25f * pk_cr)
                {
                    scr += 1.0;
                    rcr += r;
                }
            }
        }
        double dr_ach = fabs((rar / sar) - (rab / sab));
        double dr_chr = (rcr / scr) - (rcb / scb);

        cacaosim_pyrwfs_free(&xrc);
        cacaosim_pyrwfs_free(&xbc);
        cacaosim_pyrwfs_free(&xra);
        cacaosim_pyrwfs_free(&xba);
        free(p_chr_r);
        free(p_chr_b);
        free(p_ach_r);
        free(p_ach_b);

        snprintf(det, sizeof(det),
                 "eff_nlam=%d, poly_vs_mono=%.2e, |dr_achrom|=%.3fpx, dr_chrom=%.2fpx",
                 ok_pyr_n ? 2 : 0, pyr_poly_diff, dr_ach, dr_chr);
        check_cond(ok_pyr_n && pyr_poly_diff > 1e-3 && dr_ach < 0.06 && dr_chr > 0.80,
                   "PyrWFS N=2 default, focal l/D & chrom_sep", det);
    }

    /* 16e. ZWFS dispersive vs achromatic dimple & 1D lambda linear phasor interpolation */
    {
        const uint32_t ncam = 64u;
        float *z_disp = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
        float *z_achr = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));
        float *z_ref  = (float *) cacaosim_aligned_calloc((size_t) ncam * ncam, sizeof(float));

        cacaosim_det_cfg_t clean_det = {
            .flux_ph      = 1.0e5f,
            .gain_eadu    = 1.0f,
            .shutter      = 1,
            .photon_noise = 0,
            .sat_adu      = 1.0e12f,
            .out_dtype    = CACAOSIM_DTYPE_F32,
        };
        cacaosim_zwfs_cfg_t zcfg_d = {
            .nwf           = nwf,
            .ncam          = ncam,
            .n_mft         = 32u,
            .pup_diam      = pdia,
            .lambda_um     = 0.75f,
            .bw_frac       = 0.40f,
            .nlambda       = 5,
            .dimple_ld     = 1.06f,
            .dimple_rad    = 0.5f * CACAOSIM_PI_F,
            .dimple_amp    = 1.0f,
            .achrom_dimple = 0,
            .wf_unit       = CACAOSIM_WFUNIT_OPD_UM,
            .det           = clean_det,
            .backend       = CACAOSIM_BACKEND_CPU,
        };
        cacaosim_zwfs_cfg_t zcfg_a = zcfg_d;
        zcfg_a.achrom_dimple       = 1;

        cacaosim_zwfs_ctx_t zctx_d, zctx_a;
        cacaosim_zwfs_init(&zctx_d, &zcfg_d, pup, NULL, NULL);
        cacaosim_zwfs_init(&zctx_a, &zcfg_a, pup, NULL, NULL);
        cacaosim_zwfs_accum_beam(&zctx_d, ab, pup, NULL, NULL, NULL);
        cacaosim_zwfs_readout(&zctx_d, &clean_det, NULL, z_disp);
        cacaosim_zwfs_accum_beam(&zctx_a, ab, pup, NULL, NULL, NULL);
        cacaosim_zwfs_readout(&zctx_a, &clean_det, NULL, z_achr);
        double zw_disp_diff = rel_l2_f32(z_disp, z_achr, (size_t) ncam * ncam);
        cacaosim_zwfs_free(&zctx_a);
        cacaosim_zwfs_free(&zctx_d);

        /* 3-channel upstream polychromatic beam at {1.50, 1.65, 1.80} um interpolated at 1.575 */
        const float beam_lam[3] = { 1.50f, 1.65f, 1.80f };
        const float amp_s[3]    = { 0.60f, 1.00f, 1.40f };
        float      *b_opd       = (float *) cacaosim_aligned_calloc(npix * 3u, sizeof(float));
        float      *b_amp       = (float *) cacaosim_aligned_calloc(npix * 3u, sizeof(float));
        float      *m_amp       = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        for (uint32_t c = 0; c < 3u; c++)
        {
            for (uint64_t p = 0; p < npix; p++)
            {
                b_opd[(size_t) c * npix + p] = ab[p];
                b_amp[(size_t) c * npix + p] = pup[p] * amp_s[c];
            }
        }
        /* Exact midpoint alpha = 0.5 between 1.50 (0.60) and 1.65 (1.00) -> 0.80 * pup */
        for (uint64_t p = 0; p < npix; p++)
        {
            m_amp[p] = pup[p] * 0.80f;
        }

        cacaosim_zwfs_cfg_t zcfg_i = zcfg_d;
        zcfg_i.lambda_um           = 1.575f;
        zcfg_i.bw_frac             = 0.0f;
        zcfg_i.nlambda             = 1;
        cacaosim_zwfs_ctx_t zctx_i;
        cacaosim_zwfs_init(&zctx_i, &zcfg_i, pup, NULL, NULL);

        cacaosim_zwfs_accum_beam_poly(&zctx_i, b_opd, b_amp, beam_lam, 3u, npix, NULL, NULL, NULL);
        cacaosim_zwfs_readout(&zctx_i, &clean_det, NULL, z_disp);
        cacaosim_zwfs_accum_beam(&zctx_i, ab, m_amp, NULL, NULL, NULL);
        cacaosim_zwfs_readout(&zctx_i, &clean_det, NULL, z_ref);
        double interp_err = rel_l2_f32(z_disp, z_ref, (size_t) ncam * ncam);

        cacaosim_zwfs_free(&zctx_i);
        free(m_amp);
        free(b_amp);
        free(b_opd);
        free(z_ref);
        free(z_achr);
        free(z_disp);

        snprintf(det, sizeof(det), "disp_vs_achrom rel_L2=%.3e, poly_lerp_err=%.2e",
                 zw_disp_diff, interp_err);
        check_cond(zw_disp_diff > 1e-2 && interp_err < 1e-6,
                   "ZWFS dispersive dimple & 1D lambda phasor lerp", det);
    }

    /* 16f. Polychromatic CPU vs CUDA parity across all 4 sensors + broadband .bench DAG */
    {
        const char *bench_txt =
            "[bench]\n"
            "name = \"chrom_dag\"\n"
            "nwf = 64\n"
            "pup_diam = 0.875\n"
            "cobs = 0.28\n"
            "nspider = 4\n"
            "tel_diam_m = 8.2\n"
            "star_mag = 7.0\n"
            "master_hz = 1000\n"
            "out_beam = \"b_in\"\n"
            "[splitter.sp0]\n"
            "in = \"b_in\"\n"
            "out_refl = \"b_vis\"\n"
            "out_trans = \"b_nir\"\n"
            "mode = \"dichroic_lp\"\n"
            "lambda_cut = 1.00\n"
            "[pyrwfs.ho]\n"
            "in = \"b_vis\"\n"
            "out_cam = \"pyr_cam\"\n"
            "ncam = 64\n"
            "lambda_um = 0.75\n"
            "bw_frac = 0.22\n"
            "mod_rad = 2.5\n"
            "mod_npts = 12\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n"
            "[coro.c0]\n"
            "in = \"b_nir\"\n"
            "out = \"b_sci\"\n"
            "out_lowfs = \"b_lo\"\n"
            "mode = \"lyot_spot\"\n"
            "lambda_um = 1.65\n"
            "dlambda_um = 0.33\n"
            "fpm_rad_ld = 2.8\n"
            "fpm_amp = 0.10\n"
            "lowfs_mode = \"fpm_refl\"\n"
            "lowfs_refl = 0.95\n"
            "[zwfs.lo]\n"
            "in = \"b_lo\"\n"
            "out_cam = \"lo_cam\"\n"
            "ncam = 64\n"
            "lambda_um = 1.65\n"
            "bw_frac = 0.20\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n"
            "[shwfs.aux]\n"
            "in = \"b_vis\"\n"
            "out_cam = \"sh_cam\"\n"
            "n_sub = 8\n"
            "pix_per_sub = 8\n"
            "lambda_um = 0.80\n"
            "dlambda_um = 0.16\n"
            "nlambda = 3\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n"
            "[fpcam.sci]\n"
            "in = \"b_sci\"\n"
            "out_cam = \"sci_cam\"\n"
            "ncam = 64\n"
            "prop_mode = \"fft\"\n"
            "pad_factor = 2\n"
            "lambda_um = 1.65\n"
            "bw_frac = 0.20\n"
            "nlambda = 3\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n";

        char                 err[256];
        cacaosim_bench_cfg_t cfg_c, cfg_rt;
        int ok_p = (cacaosim_bench_parse_str(bench_txt, &cfg_c, err, sizeof(err)) == 0);
        cfg_c.backend = CACAOSIM_BACKEND_CPU;

        char fmt_buf[8192];
        cacaosim_bench_format_str(&cfg_c, fmt_buf, sizeof(fmt_buf));
        int ok_rt = (cacaosim_bench_parse_str(fmt_buf, &cfg_rt, err, sizeof(err)) == 0);

        cacaosim_bench_ctx_t ctx_c;
        int ok_ic = ok_p && (cacaosim_bench_init(&ctx_c, &cfg_c, pup, 0, err, sizeof(err)) == 0);
        int ok_ch = 0;
        if (ok_ic)
        {
            /* Verify auto N=2 on pyrwfs, coro, zwfs and explicit N=3 on shwfs, fpcam */
            ok_ch = 1;
            for (uint32_t i = 0; i < ctx_c.n_nodes; i++)
            {
                const cacaosim_bench_node_t *nd = &ctx_c.nodes[i];
                if (strcmp(nd->cfg.id, "ho") == 0 && nd->eff_nlam != 2)
                {
                    ok_ch = 0;
                }
                else if (strcmp(nd->cfg.id, "c0") == 0 &&
                         (nd->coro_ctx.eff_nlam != 2 ||
                          ctx_c.beams[nd->lowfs_idx].nlam != 2u))
                {
                    ok_ch = 0;
                }
                else if (strcmp(nd->cfg.id, "lo") == 0 && nd->eff_nlam != 2)
                {
                    ok_ch = 0;
                }
                else if (strcmp(nd->cfg.id, "aux") == 0 && nd->eff_nlam != 3)
                {
                    ok_ch = 0;
                }
                else if (strcmp(nd->cfg.id, "sci") == 0 && nd->eff_nlam != 3)
                {
                    ok_ch = 0;
                }
            }
            cacaosim_bench_step(&ctx_c, ab, NULL, 1.0f, NULL);
        }

        double max_gpu_err = 0.0;
        double mft_gpu_err = 0.0;
        if (cacaosim_cuda_available() && ok_ic)
        {
            cacaosim_bench_cfg_t cfg_g = cfg_rt;
            cfg_g.backend              = CACAOSIM_BACKEND_CUDA;
            cacaosim_bench_ctx_t ctx_g;
            if (cacaosim_bench_init(&ctx_g, &cfg_g, pup, 0, err, sizeof(err)) == 0)
            {
                cacaosim_bench_step(&ctx_g, ab, NULL, 1.0f, NULL);
                for (uint32_t s = 0; s < ctx_c.n_sensors; s++)
                {
                    double e = rel_l2_f32(cacaosim_bench_sensor_f32(&ctx_c, s),
                                          cacaosim_bench_sensor_f32(&ctx_g, s), 64u * 64u);
                    max_gpu_err = fmax(max_gpu_err, e);
                }
                cacaosim_bench_free(&ctx_g);
            }
            else
            {
                max_gpu_err = 1.0;
            }

            /* Also check FPCAM PROP_MFT 3-channel broadband CPU vs CUDA parity */
            cfg_c.nodes[5].fpcam.prop_mode = CACAOSIM_FPCAM_PROP_MFT;
            cfg_g                          = cfg_c;
            cfg_g.backend                  = CACAOSIM_BACKEND_CUDA;
            cacaosim_bench_ctx_t mc, mg;
            if (cacaosim_bench_init(&mc, &cfg_c, pup, 0, err, sizeof(err)) == 0 &&
                cacaosim_bench_init(&mg, &cfg_g, pup, 0, err, sizeof(err)) == 0)
            {
                cacaosim_bench_step(&mc, ab, NULL, 1.0f, NULL);
                cacaosim_bench_step(&mg, ab, NULL, 1.0f, NULL);
                mft_gpu_err = rel_l2_f32(cacaosim_bench_sensor_f32(&mc, 3),
                                         cacaosim_bench_sensor_f32(&mg, 3), 64u * 64u);
                cacaosim_bench_free(&mg);
                cacaosim_bench_free(&mc);
            }
            else
            {
                mft_gpu_err = 1.0;
            }
        }

        if (ok_ic)
        {
            cacaosim_bench_free(&ctx_c);
        }

        snprintf(det, sizeof(det),
                 "ok_ch=%d, ok_rt=%d, max_4sens_GPU_L2=%.2e, fpcam_MFT_L2=%.2e",
                 ok_ch, ok_rt, max_gpu_err, mft_gpu_err);
        check_cond(ok_ic && ok_rt && ok_ch && max_gpu_err < 3e-5 && mft_gpu_err < 3e-5,
                   "Polychromatic 4-sensor DAG & CPU/CUDA parity", det);
    }

    /* 6. 5-anchor multi-lambda 3D OPD + 3D Amp pipeline, interpolation, turb_gain/calib_fast & lerp */
    {
        const char *bench_5wl =
            "[bench]\n"
            "name = \"chrom_5wl_amp_test\"\n"
            "nwf = 64\n"
            "pup_diam = 0.90\n"
            "cobs = 0.30\n"
            "master_hz = 1000.0\n"
            "wf_unit = \"um\"\n"
            "chrom_turb = 1\n"
            "chrom_lambdas = \"0.65,0.75,1.22,1.65,1.85\"\n"
            "atmturb_fresnel = 2\n"
            "in_amp = \"outarrayamp\"\n"
            "\n"
            "[splitter.d0]\n"
            "in = \"b_pup\"\n"
            "out_refl = \"b_vis\"\n"
            "out_trans = \"b_nir\"\n"
            "mode = \"dichroic_lp\"\n"
            "lambda_cut = 0.95\n"
            "\n"
            "[splitter.d1]\n"
            "in = \"b_nir\"\n"
            "out_refl = \"b_j\"\n"
            "out_trans = \"b_h\"\n"
            "mode = \"dichroic_lp\"\n"
            "lambda_cut = 1.40\n"
            "\n"
            "[pyrwfs.vis]\n"
            "in = \"b_vis\"\n"
            "ncam = 64\n"
            "pad_factor = 2\n"
            "lambda_um = 0.75\n"
            "bw_frac = 0.20\n"
            "nlambda = 3\n"
            "mod_rad_ld = 0.0\n"
            "mod_npts = 1\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n"
            "\n"
            "[pyrwfs.nir]\n"
            "in = \"b_j\"\n"
            "ncam = 64\n"
            "pad_factor = 2\n"
            "lambda_um = 1.22\n"
            "bw_frac = 0.0\n"
            "nlambda = 1\n"
            "use_beam_flux = 0\n"
            "flux_ph = 100000.0\n"
            "mod_rad_ld = 0.0\n"
            "mod_npts = 1\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n"
            "\n"
            "[fpcam.sci]\n"
            "in = \"b_h\"\n"
            "ncam = 64\n"
            "prop_mode = \"mft\"\n"
            "pixscale_ld = 3.0\n"
            "lambda_um = 1.65\n"
            "bw_frac = 0.18\n"
            "nlambda = 3\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = \"float32\"\n";

        const uint32_t nwl5 = 5u;
        float         *wf5  = (float *) calloc((size_t) nwl5 * npix, sizeof(float));
        float         *amp5 = (float *) calloc((size_t) nwl5 * npix, sizeof(float));
        float         *amp5_b = (float *) calloc((size_t) nwl5 * npix, sizeof(float));
        for (uint32_t m = 0u; m < nwl5; m++)
        {
            float amp_depth = 0.30f - 0.05f * (float) m; /* 0.30 at 0.65um -> 0.10 at 1.85um */
            for (uint32_t y = 0u; y < nwf; y++)
            {
                float fy = ((float) y - 31.5f) / 28.8f;
                for (uint32_t x = 0u; x < nwf; x++)
                {
                    float    fx = ((float) x - 31.5f) / 28.8f;
                    uint64_t p  = (uint64_t) m * npix + (uint64_t) y * nwf + x;
                    wf5[p]      = 0.08f * (1.0f - 0.05f * (float) m) * sinf(3.0f * fx + 2.0f * fy);
                    amp5[p]     = 1.0f + amp_depth * cosf(4.0f * fx - 2.0f * fy);
                    amp5_b[p]   = 1.0f + amp_depth * sinf(4.0f * fx + 2.0f * fy);
                }
            }
        }

        char                 err[256];
        cacaosim_bench_cfg_t cfg5, cfg5_rt;
        int ok5 = (cacaosim_bench_parse_str(bench_5wl, &cfg5, err, sizeof(err)) == 0);
        cfg5.backend = CACAOSIM_BACKEND_CPU;
        char fmt5[8192];
        cacaosim_bench_format_str(&cfg5, fmt5, sizeof(fmt5));
        int ok5_rt = (cacaosim_bench_parse_str(fmt5, &cfg5_rt, err, sizeof(err)) == 0 &&
                      cfg5_rt.atmturb_fresnel == 2 &&
                      strcmp(cfg5_rt.chrom_lambdas, "0.65,0.75,1.22,1.65,1.85") == 0);

        cacaosim_bench_ctx_t ctx5_c;
        int ok5_ic = ok5 && (cacaosim_bench_init(&ctx5_c, &cfg5, pup, 0, err, sizeof(err)) == 0);
        int ok_distinct = 0;
        int ok_gain0    = 0;
        int ok_calib    = 0;
        int ok_gain05   = 0;
        double gpu5_err = 0.0;
        double lerp_err = 0.0;

        double diff_s0_s4   = 0.0;
        double nir_3d_vs_2d = 0.0;
        double vis_3d_vs_2d = 0.0;

        if (ok5_ic)
        {
            /* Step with full 5-wl amp5 and verify per-slice amp landed cleanly on root beam */
            cacaosim_bench_step(&ctx5_c, wf5, amp5, 1.0f, NULL);
            diff_s0_s4 =
                rel_l2_f32(ctx5_c.beams[0].amp, ctx5_c.beams[0].amp + 4u * npix, npix);

            /* Save Vis and NIR frames with 3D amp5 */
            float *vis_a = (float *) malloc(64u * 64u * sizeof(float));
            float *nir_a = (float *) malloc(64u * 64u * sizeof(float));
            float *sci_a = (float *) malloc(64u * 64u * sizeof(float));
            memcpy(vis_a, cacaosim_bench_sensor_f32(&ctx5_c, 0), 64u * 64u * sizeof(float));
            memcpy(nir_a, cacaosim_bench_sensor_f32(&ctx5_c, 1), 64u * 64u * sizeof(float));
            memcpy(sci_a, cacaosim_bench_sensor_f32(&ctx5_c, 2), 64u * 64u * sizeof(float));

            /* Compare against amp5 with only slice 0 replicated across all 5 slices: NIR MUST change */
            float *amp_rep = (float *) malloc((size_t) nwl5 * npix * sizeof(float));
            for (uint32_t m = 0u; m < nwl5; m++)
            {
                memcpy(amp_rep + (size_t) m * npix, amp5, npix * sizeof(float));
            }
            cacaosim_bench_step(&ctx5_c, wf5, amp_rep, 1.0f, NULL);
            nir_3d_vs_2d =
                rel_l2_f32(nir_a, cacaosim_bench_sensor_f32(&ctx5_c, 1), 64u * 64u);
            vis_3d_vs_2d =
                rel_l2_f32(vis_a, cacaosim_bench_sensor_f32(&ctx5_c, 0), 64u * 64u);
            ok_distinct = (ctx5_c.wf_chrom_nwl == 5u && diff_s0_s4 > 0.05 &&
                           nir_3d_vs_2d > 0.05 && vis_3d_vs_2d > 0.01);
            free(amp_rep);

            /* Verify turb_gain = 0.0 suppresses amp5 completely */
            cacaosim_bench_step(&ctx5_c, wf5, NULL, 0.0f, NULL);
            float *vis_flat = (float *) malloc(64u * 64u * sizeof(float));
            memcpy(vis_flat, cacaosim_bench_sensor_f32(&ctx5_c, 0), 64u * 64u * sizeof(float));
            cacaosim_bench_step(&ctx5_c, wf5, amp5, 0.0f, NULL);
            double e_g0 = rel_l2_f32(vis_flat, cacaosim_bench_sensor_f32(&ctx5_c, 0), 64u * 64u);
            ok_gain0    = (e_g0 < 1e-7);

            /* Verify calib_fast = 1 suppresses amp5 even with turb_gain = 1.0 */
            ctx5_c.calib_fast = 1;
            cacaosim_bench_step(&ctx5_c, NULL, amp5, 1.0f, NULL);
            double e_cf = rel_l2_f32(vis_flat, cacaosim_bench_sensor_f32(&ctx5_c, 0), 64u * 64u);
            ctx5_c.calib_fast = 0;
            ok_calib          = (e_cf < 1e-7);

            /* Verify turb_gain = 0.5 scales amplitude halfway to unity on root beam */
            cacaosim_bench_step(&ctx5_c, wf5, amp5, 0.5f, NULL);
            double max_g05 = 0.0;
            for (uint32_t p = 0u; p < npix; p++)
            {
                double expect = (double) pup[p] * (1.0 + 0.5 * ((double) amp5[p] - 1.0));
                double errp   = fabs((double) ctx5_c.beams[0].amp[p] - expect);
                if (errp > max_g05)
                {
                    max_g05 = errp;
                }
            }
            ok_gain05 = (max_g05 < 1e-6);

            /* CPU vs CUDA parity across all 3 sensors with 5-wl 3D OPD + 3D Amp */
            if (cacaosim_cuda_available())
            {
                cacaosim_bench_cfg_t cfg5_g = cfg5_rt;
                cfg5_g.backend              = CACAOSIM_BACKEND_CUDA;
                cacaosim_bench_ctx_t ctx5_g;
                if (cacaosim_bench_init(&ctx5_g, &cfg5_g, pup, 0, err, sizeof(err)) == 0)
                {
                    cacaosim_bench_step(&ctx5_g, wf5, amp5, 1.0f, NULL);
                    gpu5_err = fmax(gpu5_err,
                                    rel_l2_f32(vis_a, cacaosim_bench_sensor_f32(&ctx5_g, 0), 64u * 64u));
                    gpu5_err = fmax(gpu5_err,
                                    rel_l2_f32(nir_a, cacaosim_bench_sensor_f32(&ctx5_g, 1), 64u * 64u));
                    gpu5_err = fmax(gpu5_err,
                                    rel_l2_f32(sci_a, cacaosim_bench_sensor_f32(&ctx5_g, 2), 64u * 64u));
                    cacaosim_bench_free(&ctx5_g);
                }
                else
                {
                    gpu5_err = 1.0;
                }

                /* Also verify coupled WF+Amp lerp_ex CPU vs CUDA parity */
                float *h_oo  = (float *) malloc(npix * sizeof(float));
                float *h_oa  = (float *) malloc(npix * sizeof(float));
                float *h_go  = (float *) malloc(npix * sizeof(float));
                float *h_ga  = (float *) malloc(npix * sizeof(float));
                float *d_pup = cacaosim_cuda_alloc_f32(npix);
                float *d_ap0 = cacaosim_cuda_alloc_f32(npix);
                float *d_ap1 = cacaosim_cuda_alloc_f32(npix);
                float *d_wp0 = cacaosim_cuda_alloc_f32(npix);
                float *d_wp1 = cacaosim_cuda_alloc_f32(npix);
                float *d_oo  = cacaosim_cuda_alloc_f32(npix);
                float *d_oa  = cacaosim_cuda_alloc_f32(npix);
                cacaosim_cuda_h2d_f32(d_pup, pup, npix, NULL);
                cacaosim_cuda_h2d_f32(d_ap0, amp5, npix, NULL);
                cacaosim_cuda_h2d_f32(d_ap1, amp5_b, npix, NULL);
                cacaosim_cuda_h2d_f32(d_wp0, wf5, npix, NULL);
                cacaosim_cuda_h2d_f32(d_wp1, wf5 + npix, npix, NULL);
                cacaosim_beam_init_lerp_ex_cpu(pup, amp5, amp5_b, 0.75f, wf5, wf5 + npix, 0.25f,
                                               NULL, 1.0f, nwf, h_oo, h_oa);
                cacaosim_cuda_beam_init_lerp_ex(d_pup, d_ap0, d_ap1, 0.75f, d_wp0, d_wp1, 0.25f,
                                                NULL, 1.0f, nwf, d_oo, d_oa, NULL);
                cacaosim_cuda_d2h_f32(h_go, d_oo, npix, NULL);
                cacaosim_cuda_d2h_f32(h_ga, d_oa, npix, NULL);
                cacaosim_cuda_stream_sync(NULL);
                lerp_err = fmax(rel_l2_f32(h_oo, h_go, npix), rel_l2_f32(h_oa, h_ga, npix));
                cacaosim_cuda_free_f32(d_pup);
                cacaosim_cuda_free_f32(d_ap0);
                cacaosim_cuda_free_f32(d_ap1);
                cacaosim_cuda_free_f32(d_wp0);
                cacaosim_cuda_free_f32(d_wp1);
                cacaosim_cuda_free_f32(d_oo);
                cacaosim_cuda_free_f32(d_oa);
                free(h_oo);
                free(h_oa);
                free(h_go);
                free(h_ga);
            }

            free(vis_flat);
            free(vis_a);
            free(nir_a);
            free(sci_a);
            cacaosim_bench_free(&ctx5_c);
        }

        free(wf5);
        free(amp5);
        free(amp5_b);

        snprintf(det, sizeof(det),
                 "rt=%d dist=%d(s04=%.3f nir=%.3f vis=%.3f) g0=%d cf=%d g05=%d gpu=%.2e lerp=%.2e",
                 ok5_rt, ok_distinct, diff_s0_s4, nir_3d_vs_2d, vis_3d_vs_2d, ok_gain0, ok_calib,
                 ok_gain05, gpu5_err, lerp_err);
        check_cond(ok5_ic && ok5_rt && ok_distinct && ok_gain0 && ok_calib && ok_gain05 &&
                       gpu5_err < 3e-5 && lerp_err < 1e-6,
                   "5-anchor 3D OPD+Amp interpolation, turb_gain/calib_fast & CUDA parity", det);
    }

    free(ab);
    free(tilt);
    free(pup);
}


