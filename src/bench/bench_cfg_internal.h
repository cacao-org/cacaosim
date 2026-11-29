// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_cfg_internal.h
 * @brief   Private parser/defaults helpers shared across `bench_cfg_{defaults,parse,format}.c`
 */

#ifndef CACAOSIM_BENCH_CFG_INTERNAL_H
#define CACAOSIM_BENCH_CFG_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "bench/cacaosim_bench.h"

void  bench_cfg_set_err(char *buf, size_t cap, const char *fmt, ...);
void  bench_cfg_copy_str(char *dst, size_t cap, const char *src);
char *bench_cfg_trim_inplace(char *s);
void  bench_cfg_strip_comment(char *line);
int   bench_cfg_parse_bool(const char *v);
int   bench_cfg_parse_backend(const char *v);
int   bench_cfg_parse_dtype(const char *v);
int   bench_cfg_parse_split_mode(const char *v);
int   bench_cfg_parse_coro_mode(const char *v);
int   bench_cfg_parse_lowfs_mode(const char *v);
int   bench_cfg_parse_pyrmod_mode(const char *v);
void  bench_cfg_init_det_defaults(cacaosim_det_cfg_t *det, float flux, float ron);
void  bench_cfg_init_node_defaults(cacaosim_node_cfg_t *nd, cacaosim_node_kind_t kind,
                                   const char *id, int is_ttm, uint32_t idx);

#endif /* CACAOSIM_BENCH_CFG_INTERNAL_H */
