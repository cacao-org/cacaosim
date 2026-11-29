// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    report_plots_internal.h
 * @brief   Internal JSON DOM, NPY/FITS loader & slot-renderer declarations for `src/report/`
 */

#ifndef CACAOSIM_REPORT_PLOTS_INTERNAL_H
#define CACAOSIM_REPORT_PLOTS_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "common/cacaosim_plot.h"

#define RP_PATH_MAX 1024

/* -- Minimal Recursive-Descent JSON DOM ------------------------------------- */

typedef enum
{
    RP_JSON_NULL   = 0,
    RP_JSON_BOOL   = 1,
    RP_JSON_NUM    = 2,
    RP_JSON_STR    = 3,
    RP_JSON_ARRAY  = 4,
    RP_JSON_OBJECT = 5
} rp_json_type_t;

typedef struct rp_json rp_json_t;

struct rp_json
{
    rp_json_type_t type;
    double         num;
    int            boolean;
    char          *str;
    char         **keys;
    rp_json_t    **items;
    int            len;
    int            cap;
};

rp_json_t       *rp_json_parse_file(const char *path);
void             rp_json_free(rp_json_t *v);
const rp_json_t *rp_jget(const rp_json_t *obj, const char *key);
const rp_json_t *rp_jidx(const rp_json_t *arr, int idx);
double           rp_jnum(const rp_json_t *v, double def);
const char      *rp_jstr(const rp_json_t *v, const char *def);
int              rp_jbool(const rp_json_t *v, int def);
int              rp_jlen(const rp_json_t *v);

/* -- 2D/3D Float32 NPY + FITS Array Loader ---------------------------------- */

typedef struct
{
    float *data;
    int    ndim;
    int    shape[4]; /**< Row-major `(n, ny, nx)` or `(ny, nx)` */
    size_t nelem;
} rp_arr_t;

int    rp_load_npy_or_fits(const char *out_dir, const char *stem, rp_arr_t *out);
void   rp_arr_free(rp_arr_t *a);
double rp_percentile_f32(const float *arr, size_t n, double pct, int nz_only, int use_abs);
double rp_percentile_masked(
    const float   *cube,
    int            n_frames,
    size_t         npix,
    const uint8_t *mask,
    double         pct,
    int            use_abs);
void rp_fmt_sci(double val, char *out, size_t cap);
void rp_append_sup_int(int val, char *out, size_t cap);

/* -- Report Header Context Shared Across Slots ------------------------------ */

typedef struct
{
    const char      *out_dir;
    const rp_json_t *root;
    double           tel_d;
    double           tput_pct;
    double           phys_t;
    double           seeing;
    double           r0_cm;
    char             l0_lbl[64];
} rp_ctx_t;

/* -- Native C Plot Slot Renderers ------------------------------------------- */

int rp_plot_slot0_psf_comparison(const rp_ctx_t *ctx);
int rp_plot_slot1_psf_radial(const rp_ctx_t *ctx);
int rp_plot_slot2_wf_samples(const rp_ctx_t *ctx);
int rp_plot_slot3_wf_stats(const rp_ctx_t *ctx);
int rp_plot_slot4_wfs_samples(const rp_ctx_t *ctx);
int rp_plot_slot5_dm_samples(const rp_ctx_t *ctx);
int rp_plot_slot6_7_psf_inst(const rp_ctx_t *ctx, int band_idx);
int rp_plot_slot18_eof_3d(const rp_ctx_t *ctx);
int rp_plot_slot19_eof_slices(const rp_ctx_t *ctx);

#endif /* CACAOSIM_REPORT_PLOTS_INTERNAL_H */
