// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_harness.h
 * @brief   Shared test harness, numerical comparison helpers, and suite declarations
 */

#ifndef CACAOSIM_VALIDATE_HARNESS_H
#define CACAOSIM_VALIDATE_HARNESS_H

#include <stdint.h>

/** Record one validation assertion outcome and update global pass/fail counters. */
void check_cond(int ok, const char *label, const char *detail);

/** Compute relative L2 difference ||a - b||_2 / ||b||_2 across @n float elements. */
double rel_l2_f32(const float *a, const float *b, uint64_t n);

/** Compute Tikhonov-regularized control matrix C = (A^T A + alpha I)^-1 A^T. */
void build_tikhonov_cmat(
    const float *imat,
    uint32_t     n_meas,
    uint32_t     n_act,
    float        alpha,
    float       *cmat);

/* Suite entry points (grouped by physics & tooling domain) */
void test_pupil_and_ncpa(void);
void test_detector_stats(void);
void test_beam_photometry_and_ttm(void);
void test_entrance_perturbations(void);
void test_atm_disp_and_ao188_adc(void);
void test_transmissive_optics_and_ao188_train(void);
void test_dm_physics(void);
void test_temporal_oversampling_physics(void);
void test_pyrwfs_physics(void);
void test_fpcam_physics(void);
void test_shwfs_physics(void);
void test_chromaticity_and_poly_wfs(void);
void test_zwfs_and_coro_physics(void);
void test_custom_coro_masks_and_poly_cube(void);
void test_coro_lowfs_wfe_and_scales(void);
void test_subaru_lyot_coro_and_llowfs(void);
void test_scexao_ips_cone_pedestal_coro(void);
void test_multistage_bench_dag(void);
void test_bench_configurator_and_tui(void);
void test_options_schema_and_tui_coverage(void);
void test_closed_loop_ao(void);
void test_wfstat_cpu_gpu_parity(void);

#endif /* CACAOSIM_VALIDATE_HARNESS_H */
