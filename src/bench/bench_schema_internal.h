// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_schema_internal.h
 * @brief   Shared table flags and helpers across `bench_schema_{data,export}.c`
 */

#ifndef CACAOSIM_BENCH_SCHEMA_INTERNAL_H
#define CACAOSIM_BENCH_SCHEMA_INTERNAL_H

#include "bench/cacaosim_bench_schema.h"

#define M_BOTH CACAOSIM_OPT_MODE_BOTH
#define M_FUSD CACAOSIM_OPT_MODE_FUSED
#define T_BAS  CACAOSIM_OPT_TIER_BASIC
#define T_ADV  CACAOSIM_OPT_TIER_ADVANCED

extern const cacaosim_bench_opt_t cacaosim_schema_bench_table[];
extern const cacaosim_cli_opt_t   cacaosim_schema_cli_table[];

int bench_schema_csv_has_token_ci(const char *csv, const char *tok);

#endif /* CACAOSIM_BENCH_SCHEMA_INTERNAL_H */
