// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_plan_internal.h
 * @brief   Private fpspipe plan-compiler helpers shared across `bench_plan_{helpers,emit}.c`
 */

#ifndef CACAOSIM_BENCH_PLAN_INTERNAL_H
#define CACAOSIM_BENCH_PLAN_INTERNAL_H

#include <stddef.h>
#include <stdio.h>

#include "bench/cacaosim_bench.h"

#include <limits.h>
#include <stdint.h>

#define PLAN_MAX_FITS    128
#define PLAN_MAX_UNITS   64
#define PLAN_MAX_STREAMS 256

typedef struct
{
    char shm_stem[CACAOSIM_BENCH_NAME_LEN];
    char abs_path[PATH_MAX];
} fits_stage_t;

uint64_t bench_plan_fnv1a_update(uint64_t h, const void *data, size_t len);
uint64_t bench_plan_fnv1a_str(uint64_t h, const char *s);
FILE    *bench_plan_open_plan_file(const char *plan_dir, const char *fname,
                                   char *err_buf, size_t err_cap);

void bench_plan_err(char *err_buf, size_t err_cap, const char *fmt, ...);

int bench_plan_has_exe_in_path(const char *exe_name);

void bench_plan_sanitize_stem(const char *raw, char *out, size_t out_cap, size_t max_chars);

void bench_plan_add_item(
    char        arr[][CACAOSIM_BENCH_NAME_LEN],
    int        *cnt,
    int         max_cnt,
    const char *name);

int bench_plan_stage_fits(
    char         *field,
    size_t        field_cap,
    const char   *bench_dir,
    const char   *node_tag,
    const char   *role_tag,
    fits_stage_t *stages,
    int          *n_stages,
    char          streams[][CACAOSIM_BENCH_NAME_LEN],
    int          *n_streams,
    uint64_t     *sig_hash,
    char         *err_buf,
    size_t        err_cap);

void bench_plan_emit_str_if_set(FILE *fp, const char *fps, const char *key, const char *val);

void bench_plan_emit_det_params(FILE *fp, const char *fps, const cacaosim_det_cfg_t *det);

void bench_plan_emit_reg_params(FILE *fp, const char *fps, const cacaosim_reg_t *reg);

void bench_plan_emit_atmturb_plan(
    FILE       *f_man,
    FILE       *f_bat,
    FILE       *f_wav,
    uint32_t    nwf,
    float       eff_rate,
    float       pup_diam,
    float       tel_diam,
    float       ref_lam,
    float       seeing,
    uint32_t    master_sz,
    const char *out_pha,
    const char *out_amp,
    int         fresnel_mode,
    float       zenith_deg,
    float       disp_pa_deg,
    float       site_alt_m,
    int         chrom_turb,
    const char *chrom_lambdas,
    char        units[][CACAOSIM_BENCH_NAME_LEN],
    int        *n_units,
    char        streams[][CACAOSIM_BENCH_NAME_LEN],
    int        *n_streams);

int bench_plan_write_list_file(
    const char *plan_dir,
    const char *rel_name,
    char        items[][CACAOSIM_BENCH_NAME_LEN],
    int         n_items,
    char       *err_buf,
    size_t      err_cap);

#endif /* CACAOSIM_BENCH_PLAN_INTERNAL_H */
