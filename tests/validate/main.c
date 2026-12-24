// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    main.c
 * @brief   Entry point and shared assertion/linear-algebra helpers for `cacaosim-validate`
 */

#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "milkcacaosim.h"
#include "validate/test_harness.h"

static int g_pass = 0;
static int g_fail = 0;

/**
 * @brief Record and print the outcome of a single quantitative validation assertion.
 *
 * Role:
 *   Formats a standardized `[PASS]` or `[FAIL]` line displaying both the invariant description
 *   (`label`) and measured vs theoretical telemetry (`detail`), updating `g_pass` or `g_fail`.
 *
 * Rationale:
 *   Accumulating failures rather than calling `abort()` on the first mismatch allows the entire
 *   15-section suite to run in one shot so engineers can immediately see whether a regression is
 *   isolated to one optical mode or systemic across CPU/CUDA backends, while `main()` still returns
 *   exit code `1` to CTest if `g_fail > 0`.
 *
 * @param[in] ok      Non-zero if the physical/numerical invariant passed; `0` on failure.
 * @param[in] label   Short description of the tested invariant (`<= 46` chars for alignment).
 * @param[in] detail  Formatted quantitative telemetry string (measured vs reference values).
 */
void check_cond(int ok, const char *label, const char *detail)
{
    if (ok)
    {
        printf("  [PASS] %-46s (%s)\n", label, detail);
        g_pass++;
    }
    else
    {
        printf("  [FAIL] %-46s (%s)\n", label, detail);
        g_fail++;
    }
}


/**
 * @brief Compute scale-invariant relative Euclidean (`L_2`) error between two float32 buffers.
 *
 * Role:
 *   Evaluates `||a - b||_2 / ||a||_2` (or `||a - b||_2` when `||a||_2 == 0`) over `n` elements
 *   using `double` accumulators.
 *
 * Rationale:
 *   Single-precision CPU (`FFTW3f` / `cblas_cgemm`) and GPU (`cuFFT` / `cublasCgemm`) reductions
 *   differ slightly in summation order (`~1e-7..1e-5` relative error). Normalizing by `||a||_2` in
 *   `double` provides a flux-invariant parity metric across unit-amplitude pupil masks and `10^5`-
 *   photon WFS detector frames alike without accumulator rounding drift.
 *
 * @param[in] a  Reference `float` array (typically CPU golden output) of length `n`.
 * @param[in] b  Candidate `float` array (typically CUDA output) of length `n`.
 * @param[in] n  Number of elements to compare.
 * @return Relative `L_2` difference `sqrt(sum((a - b)^2) / sum(a^2))`.
 */
double rel_l2_f32(const float *a, const float *b, uint64_t n)
{
    double num = 0.0;
    double den = 0.0;
    for (uint64_t i = 0; i < n; i++)
    {
        double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}


/**
 * @brief Compute a Tikhonov-regularized linear AO control matrix via Gauss-Jordan inversion.
 *
 * Role:
 *   Forms the normal matrix `A = I * I^T + reg * Id` (for actuator-major `imat` of shape
 *   `[nacts x npix]` where `reg = reg_frac * max_diag(I * I^T)`), inverts `A` in-place via
 *   row-normalized Gauss-Jordan elimination, and computes `cmat_out = A^(-1) * I`
 *   (`[nacts x npix]`) using single-precision BLAS (`cblas_sgemm`).
 *
 * Rationale:
 *   Provides a self-contained, LAPACK-free regularized pseudo-inverse suitable for calibrating
 *   arbitrary actuator counts (`12x12 = 144` Woofer and `24x24 = 576` Tweeter) while damping
 *   weakly illuminated edge/obscured actuators and null-space piston/waffle modes.
 *
 * @param[in]  imat      Actuator-major interaction matrix `[nacts x npix]`.
 * @param[in]  nacts     Number of DM actuators (rows of `imat` and `cmat_out`).
 * @param[in]  npix      Number of WFS detector pixels (columns of `imat` and `cmat_out`).
 * @param[in]  reg_frac  Dimensionless Tikhonov ridge fraction relative to `max_diag(I * I^T)`.
 * @param[out] cmat_out  Output regularized reconstructor matrix `[nacts x npix]`.
 */
void build_tikhonov_cmat(
    const float *imat,
    uint32_t     nacts,
    uint32_t     npix,
    float        reg_frac,
    float       *cmat_out)
{
    float *ata = (float *) cacaosim_aligned_calloc((size_t) nacts * nacts, sizeof(float));
    float *inv = (float *) cacaosim_aligned_calloc((size_t) nacts * nacts, sizeof(float));

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) nacts, (int) nacts, (int) npix,
                1.0f, imat, (int) npix, imat, (int) npix, 0.0f, ata, (int) nacts);

    float max_d = 0.0f;
    for (uint32_t a = 0; a < nacts; a++)
    {
        if (ata[a * nacts + a] > max_d)
        {
            max_d = ata[a * nacts + a];
        }
    }
    for (uint32_t a = 0; a < nacts; a++)
    {
        ata[a * nacts + a] += reg_frac * max_d;
        inv[a * nacts + a] = 1.0f;
    }

    for (uint32_t k = 0; k < nacts; k++)
    {
        float inv_piv = 1.0f / ata[k * nacts + k];
        for (uint32_t j = 0; j < nacts; j++)
        {
            ata[k * nacts + j] *= inv_piv;
            inv[k * nacts + j] *= inv_piv;
        }
        for (uint32_t i = 0; i < nacts; i++)
        {
            if (i == k)
            {
                continue;
            }
            float f = ata[i * nacts + k];
            if (fabsf(f) < 1e-12f)
            {
                continue;
            }
            for (uint32_t j = 0; j < nacts; j++)
            {
                ata[i * nacts + j] -= f * ata[k * nacts + j];
                inv[i * nacts + j] -= f * inv[k * nacts + j];
            }
        }
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) nacts, (int) npix, (int) nacts,
                1.0f, inv, (int) nacts, imat, (int) npix, 0.0f, cmat_out, (int) npix);

    free(inv);
    free(ata);
}


int main(void)
{
    printf("======================================================================\n");
    printf("  cacaosim Physical, Statistical & Closed-Loop Validation Suite\n");
    printf("  CUDA GPU available: %s\n", cacaosim_cuda_available() ? "YES" : "NO");
    printf("======================================================================\n");

    test_pupil_and_ncpa();
    test_detector_stats();
    test_dm_physics();
    test_pyrwfs_physics();
    test_fpcam_physics();
    test_closed_loop_ao();
    test_beam_photometry_and_ttm();
    test_shwfs_physics();
    test_zwfs_and_coro_physics();
    test_multistage_bench_dag();
    test_bench_configurator_and_tui();
    test_custom_coro_masks_and_poly_cube();
    test_coro_lowfs_wfe_and_scales();
    test_wfstat_cpu_gpu_parity();
    test_temporal_oversampling_physics();
    test_chromaticity_and_poly_wfs();
    test_subaru_lyot_coro_and_llowfs();
    test_scexao_ips_cone_pedestal_coro();
    test_options_schema_and_tui_coverage();
    test_entrance_perturbations();
    test_atm_disp_and_ao188_adc();
    test_transmissive_optics_and_ao188_train();

    printf("\n======================================================================\n");
    printf("  Summary: %d passed, %d failed\n", g_pass, g_fail);
    printf("======================================================================\n");
    return (g_fail == 0) ? 0 : 1;
}

