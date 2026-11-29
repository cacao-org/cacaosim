// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_wfstat_ctrl.c
 * @brief   DM actuator modal orthonormalization and control-space basis loading for `wfstat`
 */

#include <cblas.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_mask.h"
#include "common/cacaosim_wfstat_core.h"
#define WFSTAT_EXTRA_WFS2_IDX    2
#define WFSTAT_EXTRA_DM1_OPD_IDX 5
#define WFSTAT_EXTRA_DM2_OPD_IDX 7


/* Sequential rank-revealing Cholesky-QR with 2-pass re-orthogonalization (col-major FP64) */
static int orthonormalize_cols_d(
    double   *M,
    uint64_t  nrows,
    uint32_t  ncols,
    double    rel_tol,
    uint32_t *out_rank)
{
    *out_rank = 0;
    if (M == NULL || nrows == 0 || ncols == 0)
    {
        return 0;
    }
    double   *G     = (double *) calloc((size_t) ncols * ncols, sizeof(double));
    double   *R     = (double *) calloc((size_t) ncols * ncols, sizeof(double));
    double   *col_r = (double *) calloc(ncols, sizeof(double));
    uint32_t *keep  = (uint32_t *) calloc(ncols, sizeof(uint32_t));
    if (!G || !R || !col_r || !keep)
    {
        free(G);
        free(R);
        free(col_r);
        free(keep);
        return -1;
    }

    cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, (int) ncols, (int) nrows, 1.0, M,
                (int) nrows, 0.0, G, (int) ncols);

    uint32_t r = 0;
    for (uint32_t j = 0; j < ncols; j++)
    {
        double diag0 = G[(size_t) j * ncols + j];
        if (diag0 <= 1.0e-24)
        {
            continue;
        }
        double rem = diag0;
        for (uint32_t i = 0; i < r; i++)
        {
            double s = G[(size_t) j * ncols + keep[i]];
            for (uint32_t p = 0; p < i; p++)
            {
                s -= R[(size_t) i * ncols + p] * col_r[p];
            }
            double rij = s / R[(size_t) i * ncols + i];
            col_r[i]   = rij;
            rem -= rij * rij;
        }
        if (rem > rel_tol * diag0)
        {
            keep[r] = j;
            for (uint32_t i = 0; i < r; i++)
            {
                R[(size_t) r * ncols + i] = col_r[i];
            }
            R[(size_t) r * ncols + r] = sqrt(rem);
            r++;
        }
    }

    if (r > 0)
    {
        for (uint32_t i = 0; i < r; i++)
        {
            if (keep[i] != i)
            {
                memcpy(M + (size_t) i * nrows, M + (size_t) keep[i] * nrows,
                       nrows * sizeof(double));
            }
        }
        double *R_sub = (double *) calloc((size_t) r * r, sizeof(double));
        if (!R_sub)
        {
            free(G);
            free(R);
            free(col_r);
            free(keep);
            return -1;
        }
        for (uint32_t j = 0; j < r; j++)
        {
            for (uint32_t i = 0; i <= j; i++)
            {
                R_sub[(size_t) j * r + i] = R[(size_t) j * ncols + i];
            }
        }
        cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit, (int) nrows,
                    (int) r, 1.0, R_sub, (int) r, M, (int) nrows);

        /* Second pass: re-orthogonalize Q to machine precision */
        cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, (int) r, (int) nrows, 1.0, M,
                    (int) nrows, 0.0, G, (int) r);
        int ok2 = 1;
        for (uint32_t j = 0; j < r && ok2; j++)
        {
            double rem = G[(size_t) j * r + j];
            for (uint32_t i = 0; i < j; i++)
            {
                double s = G[(size_t) j * r + i];
                for (uint32_t p = 0; p < i; p++)
                {
                    s -= R_sub[(size_t) i * r + p] * R_sub[(size_t) j * r + p];
                }
                double rij                = s / R_sub[(size_t) i * r + i];
                R_sub[(size_t) j * r + i] = rij;
                rem -= rij * rij;
            }
            if (rem <= 1.0e-12)
            {
                ok2 = 0;
            }
            else
            {
                R_sub[(size_t) j * r + j] = sqrt(rem);
            }
        }
        if (ok2)
        {
            cblas_dtrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                        (int) nrows, (int) r, 1.0, R_sub, (int) r, M, (int) nrows);
        }
        free(R_sub);
    }

    free(G);
    free(R);
    free(col_r);
    free(keep);
    *out_rank = r;
    return 0;
}

/* Load a 3D float32 CMmodesDM SHM stream and propagate onto active pupil pixels via 16-tap
 * stencil */
static double *gather_dm_modes_d(
    const cacaosim_wfstat_t *ws,
    const char              *cm_stream,
    const int32_t           *stencil_idx,
    const float             *stencil_w,
    uint32_t                 dm_nact,
    uint32_t                *out_nmodes)
{
    *out_nmodes = 0;
    if (ws == NULL || cm_stream == NULL || cm_stream[0] == '\0' || stencil_idx == NULL ||
        stencil_w == NULL || dm_nact == 0 || ws->act_pix == 0)
    {
        return NULL;
    }
    IMGID img = stream_connect(cm_stream);
    if (img.ID == -1 || img.md == NULL || img.im == NULL)
    {
        return NULL;
    }
    if (img.md->datatype != _DATATYPE_FLOAT)
    {
        imgid_free(&img);
        return NULL;
    }
    uint32_t nx     = img.md->size[0];
    uint32_t ny     = (img.md->naxis >= 2) ? img.md->size[1] : 1u;
    uint32_t nmodes = (img.md->naxis >= 3) ? img.md->size[2] : 1u;
    if ((uint64_t) nx * ny != (uint64_t) dm_nact || nmodes == 0)
    {
        imgid_free(&img);
        return NULL;
    }
    uint64_t act_pix = ws->act_pix;
    double  *M       = (double *) malloc(act_pix * (size_t) nmodes * sizeof(double));
    if (M == NULL)
    {
        imgid_free(&img);
        return NULL;
    }
    const float *src_all = img.im->array.F;
#pragma omp parallel for schedule(static)
    for (int64_t mi = 0; mi < (int64_t) nmodes; mi++)
    {
        const float *cmd  = src_all + (size_t) mi * dm_nact;
        double      *col  = M + (size_t) mi * act_pix;
        double       mean = 0.0;
        for (uint64_t p = 0; p < act_pix; p++)
        {
            uint32_t       pix  = ws->act_idx[p];
            const int32_t *sidx = stencil_idx + (size_t) pix * 16u;
            const float   *sw   = stencil_w + (size_t) pix * 16u;
            double         val  = 0.0;
            for (int t = 0; t < 16; t++)
            {
                val += (double) sw[t] * (double) cmd[sidx[t]];
            }
            col[p] = val;
            mean += ws->weights[pix] * val;
        }
        for (uint64_t p = 0; p < act_pix; p++)
        {
            col[p] = (col[p] - mean) * (double) ws->act_sw[p];
        }
    }
    imgid_free(&img);
    *out_nmodes = nmodes;
    return M;
}

int cacaosim_wfstat_set_ctrl_basis(
    cacaosim_wfstat_t *ws,
    const float       *q_act,
    uint32_t           n_stg1,
    uint32_t           n_tot,
    uint32_t           raw_n_stg1,
    uint32_t           raw_n_stg2)
{
    if (ws == NULL || q_act == NULL || ws->act_pix == 0 || n_tot == 0 || n_stg1 > n_tot)
    {
        return -1;
    }
    free(ws->ctrl_q);
    free(ws->ctrl_v_tmp);
    free(ws->ctrl_c_tmp);
    ws->ctrl_q     = NULL;
    ws->ctrl_v_tmp = NULL;
    ws->ctrl_c_tmp = NULL;
    for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
    {
        free(ws->ts_in[k]);
        free(ws->ts_out[k]);
        ws->ts_in[k]      = (float *) calloc(ws->ts_cap, sizeof(float));
        ws->ts_out[k]     = (float *) calloc(ws->ts_cap, sizeof(float));
        ws->sum_in_rms[k] = 0.0;
        ws->sum_in_var[k] = 0.0;
        ws->sum_out_rms[k] = 0.0;
        ws->sum_out_var[k] = 0.0;
        if (!ws->ts_in[k] || !ws->ts_out[k])
        {
            return -1;
        }
    }
    ws->ctrl_n_stg1     = n_stg1;
    ws->ctrl_n_tot      = n_tot;
    ws->ctrl_raw_n_stg1 = raw_n_stg1;
    ws->ctrl_raw_n_stg2 = raw_n_stg2;

    if (ws->use_cuda && ws->gpu != NULL)
    {
        if (cacaosim_wfstat_gpu_set_ctrl_basis(ws->gpu, ws->act_idx, ws->act_sw, ws->act_pix, q_act,
                                               n_stg1, n_tot) != 0)
        {
            return -1;
        }
    }
    else
    {
        size_t q_cnt   = (size_t) ws->act_pix * n_tot;
        ws->ctrl_q     = (float *) malloc(q_cnt * sizeof(float));
        ws->ctrl_v_tmp = (float *) malloc((size_t) ws->act_pix * CACAOSIM_WFSTAT_NB_LOC *
                                          sizeof(float));
        ws->ctrl_c_tmp = (float *) malloc((size_t) n_tot * CACAOSIM_WFSTAT_NB_LOC * sizeof(float));
        if (!ws->ctrl_q || !ws->ctrl_v_tmp || !ws->ctrl_c_tmp)
        {
            return -1;
        }
        memcpy(ws->ctrl_q, q_act, q_cnt * sizeof(float));
    }
    ws->ctrl_active = 1;
    return 0;
}

int cacaosim_wfstat_load_ctrl_modes(
    cacaosim_wfstat_t *ws,
    const char        *cm1_stream,
    const int32_t     *dm1_stencil_idx,
    const float       *dm1_stencil_w,
    uint32_t           dm1_nact,
    const char        *cm2_stream,
    const int32_t     *dm2_stencil_idx,
    const float       *dm2_stencil_w,
    uint32_t           dm2_nact)
{
    if (ws == NULL || ws->act_pix == 0)
    {
        return -1;
    }
    uint64_t act_pix = ws->act_pix;
    uint32_t raw_n1 = 0, raw_n2 = 0;
    double  *M1 = gather_dm_modes_d(ws, cm1_stream, dm1_stencil_idx, dm1_stencil_w, dm1_nact,
                                    &raw_n1);
    double  *M2 = gather_dm_modes_d(ws, cm2_stream, dm2_stencil_idx, dm2_stencil_w, dm2_nact,
                                    &raw_n2);
    if (M1 == NULL && M2 == NULL)
    {
        return 0;
    }

    uint32_t r1 = 0, r2 = 0;
    if (M1 != NULL && orthonormalize_cols_d(M1, act_pix, raw_n1, 1.0e-4, &r1) != 0)
    {
        free(M1);
        free(M2);
        return -1;
    }

    if (M2 != NULL)
    {
        double *orig_n2 = (double *) calloc(raw_n2, sizeof(double));
        if (!orig_n2)
        {
            free(M1);
            free(M2);
            return -1;
        }
        for (uint32_t j = 0; j < raw_n2; j++)
        {
            const double *col = M2 + (size_t) j * act_pix;
            double        s   = 0.0;
            for (uint64_t p = 0; p < act_pix; p++)
            {
                s += col[p] * col[p];
            }
            orig_n2[j] = s;
        }
        if (r1 > 0)
        {
            double *C = (double *) malloc((size_t) r1 * raw_n2 * sizeof(double));
            if (!C)
            {
                free(orig_n2);
                free(M1);
                free(M2);
                return -1;
            }
            /* Two-pass orthogonal projection of M2 out of span(Q1) */
            for (int pass = 0; pass < 2; pass++)
            {
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, (int) r1, (int) raw_n2,
                            (int) act_pix, 1.0, M1, (int) act_pix, M2, (int) act_pix, 0.0, C,
                            (int) r1);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, (int) act_pix, (int) raw_n2,
                            (int) r1, -1.0, M1, (int) act_pix, C, (int) r1, 1.0, M2, (int) act_pix);
            }
            free(C);
        }
        /* Keep Stage-2 columns with >=25% energy orthogonal to Stage 1 (skip DM grid mismatch) */
        uint32_t kept2 = 0;
        for (uint32_t j = 0; j < raw_n2; j++)
        {
            const double *col = M2 + (size_t) j * act_pix;
            double        s   = 0.0;
            for (uint64_t p = 0; p < act_pix; p++)
            {
                s += col[p] * col[p];
            }
            if (orig_n2[j] > 1.0e-24 && s > 0.25 * orig_n2[j])
            {
                if (kept2 != j)
                {
                    memcpy(M2 + (size_t) kept2 * act_pix, col, act_pix * sizeof(double));
                }
                kept2++;
            }
        }
        free(orig_n2);
        if (kept2 > 0 && orthonormalize_cols_d(M2, act_pix, kept2, 1.0e-4, &r2) != 0)
        {
            free(M1);
            free(M2);
            return -1;
        }
        /* Final re-projection of Q2_perp against Q1 to eliminate any round-off drift */
        if (r1 > 0 && r2 > 0)
        {
            double *C = (double *) malloc((size_t) r1 * r2 * sizeof(double));
            if (C != NULL)
            {
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, (int) r1, (int) r2,
                            (int) act_pix, 1.0, M1, (int) act_pix, M2, (int) act_pix, 0.0, C,
                            (int) r1);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, (int) act_pix, (int) r2,
                            (int) r1, -1.0, M1, (int) act_pix, C, (int) r1, 1.0, M2, (int) act_pix);
                free(C);
                uint32_t r2_final = 0;
                if (orthonormalize_cols_d(M2, act_pix, r2, 1.0e-4, &r2_final) == 0)
                {
                    r2 = r2_final;
                }
            }
        }
    }

    uint32_t n_tot = r1 + r2;
    int      rc    = 0;
    if (n_tot > 0)
    {
        float *Q_f32 = (float *) malloc(act_pix * (size_t) n_tot * sizeof(float));
        if (!Q_f32)
        {
            free(M1);
            free(M2);
            return -1;
        }
        for (uint32_t j = 0; j < r1; j++)
        {
            const double *src = M1 + (size_t) j * act_pix;
            float        *dst = Q_f32 + (size_t) j * act_pix;
            for (uint64_t p = 0; p < act_pix; p++)
            {
                dst[p] = (float) src[p];
            }
        }
        for (uint32_t j = 0; j < r2; j++)
        {
            const double *src = M2 + (size_t) j * act_pix;
            float        *dst = Q_f32 + (size_t) (r1 + j) * act_pix;
            for (uint64_t p = 0; p < act_pix; p++)
            {
                dst[p] = (float) src[p];
            }
        }
        rc = cacaosim_wfstat_set_ctrl_basis(ws, Q_f32, r1, n_tot, raw_n1, raw_n2);
        free(Q_f32);
    }
    free(M1);
    free(M2);
    return rc;
}

