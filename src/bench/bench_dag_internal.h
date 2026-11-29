// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_dag_internal.h
 * @brief   Private DAG analysis/initialization helpers shared across `bench_dag_*.c`
 */

#ifndef CACAOSIM_BENCH_DAG_INTERNAL_H
#define CACAOSIM_BENCH_DAG_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "bench/cacaosim_bench.h"

void bench_dag_dag_err(char *buf, size_t cap, const char *fmt, ...);

int bench_dag_find_beam_name(const cacaosim_bench_ctx_t *ctx, const char *name);

int bench_dag_register_beam_name(
    cacaosim_bench_ctx_t *ctx,
    const char           *name,
    char                 *err_buf,
    size_t                err_cap);

void bench_dag_init_node_imgids(cacaosim_bench_node_t *nd);

void bench_dag_bench_prop_disp(
    const cacaosim_disp_t *in,
    const cacaosim_reg_t  *reg,
    cacaosim_disp_t       *out);

void bench_dag_bench_update_atm_disp(cacaosim_bench_ctx_t *ctx);

void bench_dag_bench_warn_chromatic_sampling(const cacaosim_bench_ctx_t *ctx);

void bench_dag_free_imgid_if_valid(IMGID *img);

int bench_dag_load_opt_coro_mask(
    const char           *spec,
    int                   connect_shm,
    cacaosim_mask_cube_t *out,
    char                 *err_buf,
    size_t                err_cap);

int bench_dag_upgrade_beam_poly(
    cacaosim_bench_ctx_t *ctx,
    cacaosim_beam_slot_t *b,
    uint32_t              nlam,
    const float          *lam_um,
    char                 *err_buf,
    size_t                err_cap);

int bench_dag_topo_sort_and_wire_beams(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
    char                       *err_buf,
    size_t                      err_cap);

void bench_dag_propagate_spectra(cacaosim_bench_ctx_t *ctx);

void bench_dag_resolve_bench_timing(cacaosim_bench_ctx_t *ctx);

const float *bench_dag_connect_opt_2df32(const char *name, uint32_t nwf, IMGID *out_img);

uint32_t bench_dag_parse_chrom_lambdas_csv(const char *csv, float *out_um, uint32_t max_n);

#endif /* CACAOSIM_BENCH_DAG_INTERNAL_H */
