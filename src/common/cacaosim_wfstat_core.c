// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_wfstat_core.c
 * @brief   Shared pupil wavefront statistics engine: CPU accumulation, extras, and file writer
 *
 * See cacaosim_wfstat_core.h. The CUDA accumulation kernels live in cacaosim_wfstat_cuda.cu.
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
#include "common/cacaosim_wfstat_internal.h"

const wfstat_extra_def_t cacaosim_wfstat_extra_defs[CACAOSIM_WFSTAT_NB_EXTRA] = {
    { "wfs_raw_stg1", "csim_wfs_nir", 2 },        { "wfs_sig_stg1", "aol1_imWFS2", 3 },
    { "wfs_raw_stg2", "csim_wfs_vis", 2 },        { "wfs_sig_stg2", "aol2_imWFS2", 3 },
    { "dm_cmd_stg1", "dm01disp", 1 },             { "dm_opd_stg1", "csim_dm01_opd", 0 },
    { "dm_cmd_stg2", "dm02disp", 1 },             { "dm_opd_stg2", "csim_dm02_opd", 0 },
    { "psf_inst_vis_raw", "psf_vis_raw", 4 },     { "psf_inst_vis_stg1", "psf_vis_stg1", 4 },
    { "psf_inst_vis_final", "psf_vis_final", 4 }, { "psf_inst_nir_raw", "psf_nir_raw", 4 },
    { "psf_inst_nir_stg1", "psf_nir_stg1", 4 },   { "psf_inst_nir_final", "psf_nir_final", 4 },
    { "wfs_raw_stg3", "csim_wfs_lowfs", 2 },      { "wfs_sig_stg3", "aol3_imWFS2", 3 },
    { "dm_cmd_stg3", "aol3_dmC", 1 },             { "psf_inst_nir_coro", "psf_nir_coro", 4 },
    { "coro_pre_lyot", "coro_pre_lyot", 5 },
};

const wfstat_strehl_def_t cacaosim_wfstat_strehl_defs[CACAOSIM_WFSTAT_NB_STREHL] = {
    { "vis_raw", "psf_vis_raw_long" },     { "vis_stg1", "psf_vis_stg1_long" },
    { "vis_final", "psf_vis_final_long" }, { "nir_raw", "psf_nir_raw_long" },
    { "nir_stg1", "psf_nir_stg1_long" },   { "nir_final", "psf_nir_final_long" },
    { "sci", "csim_fplong" },              { "nir_coro", "psf_nir_coro_long" },
};

int cacaosim_wfstat_init(
    cacaosim_wfstat_t *ws,
    uint32_t           nwf,
    const float       *amp,
    uint64_t           target_ticks,
    int                snap_extra,
    int                use_cuda,
    void              *cuda_stream)
{
    memset(ws, 0, sizeof(*ws));
    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        ws->extras[e].img.ID = -1;
    }
    for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
    {
        ws->strehl[c].img.ID = -1;
    }
    ws->coro_ts.img.ID = -1;
    ws->nwf        = nwf;
    ws->npix       = (uint64_t) nwf * nwf;
    ws->snap_extra = snap_extra;
    ws->ts_cap     = (target_ticks > 10) ? (target_ticks + 4096ULL) : 262144ULL;
    uint64_t npix  = ws->npix;

    ws->mask    = (uint8_t *) calloc(npix, sizeof(uint8_t));
    ws->weights = (double *) calloc(npix, sizeof(double));
    ws->pup_amp = (float *) calloc(npix, sizeof(float));
    ws->wf_tmp  = (float *) calloc(npix, sizeof(float));
    ws->sortbuf = (double *) calloc(npix, sizeof(double));
    if (!ws->mask || !ws->weights || !ws->pup_amp || !ws->wf_tmp || !ws->sortbuf)
    {
        cacaosim_wfstat_free(ws);
        return -1;
    }
    for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
    {
        ws->sum_wf[k]  = (double *) calloc(npix, sizeof(double));
        ws->sum2_wf[k] = (double *) calloc(npix, sizeof(double));
        ws->samp_wf[k] = (float *) calloc(CACAOSIM_WFSTAT_NB_SAMP * npix, sizeof(float));
        ws->ts_rms[k]  = (float *) calloc(ws->ts_cap, sizeof(float));
        if (!ws->sum_wf[k] || !ws->sum2_wf[k] || !ws->samp_wf[k] || !ws->ts_rms[k])
        {
            cacaosim_wfstat_free(ws);
            return -1;
        }
    }

    double w_sum = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        float a        = amp ? amp[i] : 1.0f;
        ws->pup_amp[i] = a;
        if (a > 0.5f)
        {
            ws->mask[i]    = 1;
            ws->weights[i] = (double) a * (double) a;
            w_sum += ws->weights[i];
            ws->act_pix++;
        }
    }
    if (w_sum <= 0.0)
    {
        ws->act_pix = npix;
        for (uint64_t i = 0; i < npix; i++)
        {
            ws->mask[i]    = 1;
            ws->pup_amp[i] = 1.0f;
            ws->weights[i] = 1.0 / (double) npix;
        }
    }
    else
    {
        for (uint64_t i = 0; i < npix; i++)
        {
            ws->weights[i] /= w_sum;
        }
    }

    ws->act_idx = (uint32_t *) calloc(ws->act_pix, sizeof(uint32_t));
    ws->act_sw  = (float *) calloc(ws->act_pix, sizeof(float));
    if (!ws->act_idx || !ws->act_sw)
    {
        cacaosim_wfstat_free(ws);
        return -1;
    }
    uint64_t ap = 0;
    for (uint64_t i = 0; i < npix; i++)
    {
        if (ws->mask[i])
        {
            ws->act_idx[ap] = (uint32_t) i;
            ws->act_sw[ap]  = (float) sqrt(ws->weights[i]);
            ap++;
        }
    }

    const double fracs[CACAOSIM_WFSTAT_NB_SAMP] = { 0.10, 0.30, 0.50, 0.70, 0.95 };
    uint64_t     tgt = (target_ticks > 10) ? target_ticks : 20000ULL;
    for (int s = 0; s < CACAOSIM_WFSTAT_NB_SAMP; s++)
    {
        uint64_t v        = (uint64_t) llround(fracs[s] * (double) tgt);
        ws->samp_ticks[s] = (v < 1) ? 1 : v;
    }

    if (snap_extra)
    {
        for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
        {
            cacaosim_wfstat_extra_t *es = &ws->extras[e];
            es->img                     = stream_connect(cacaosim_wfstat_extra_defs[e].stream_name);
            if (es->img.ID != -1)
            {
                es->nx        = es->img.md->size[0];
                es->ny        = es->img.md->size[1];
                uint64_t epix = (uint64_t) es->nx * es->ny;
                es->cube   = (float *) calloc(CACAOSIM_WFSTAT_NB_SAMP * epix, sizeof(float));
                es->active = (es->cube != NULL);
            }
        }
        for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
        {
            cacaosim_wfstat_strehl_t *st = &ws->strehl[c];
            st->img                      = stream_connect(cacaosim_wfstat_strehl_defs[c].stream_name);
            if (st->img.ID != -1 && st->img.md != NULL)
            {
                st->cap     = ws->ts_cap;
                st->frame   = (uint64_t *) calloc(st->cap, sizeof(uint64_t));
                st->sr_inst = (float *) calloc(st->cap, sizeof(float));
                st->sr_long = (float *) calloc(st->cap, sizeof(float));
                st->sr_axis = (float *) calloc(st->cap, sizeof(float));
                if (!st->frame || !st->sr_inst || !st->sr_long || !st->sr_axis)
                {
                    cacaosim_wfstat_free(ws);
                    return -1;
                }
                st->last_cnt0 = st->img.md->cnt0;
                st->active    = 1;
            }
        }
        ws->coro_ts.img = stream_connect("coro_pre_lyot_long");
        if (ws->coro_ts.img.ID != -1 && ws->coro_ts.img.md != NULL)
        {
            ws->coro_ts.cap          = ws->ts_cap;
            ws->coro_ts.frame        = (uint64_t *) calloc(ws->ts_cap, sizeof(uint64_t));
            ws->coro_ts.f_lowfs_inst = (float *) calloc(ws->ts_cap, sizeof(float));
            ws->coro_ts.f_lowfs_long = (float *) calloc(ws->ts_cap, sizeof(float));
            ws->coro_ts.f_pre_inst   = (float *) calloc(ws->ts_cap, sizeof(float));
            ws->coro_ts.f_trans_inst = (float *) calloc(ws->ts_cap, sizeof(float));
            if (!ws->coro_ts.frame || !ws->coro_ts.f_lowfs_inst || !ws->coro_ts.f_lowfs_long ||
                !ws->coro_ts.f_pre_inst || !ws->coro_ts.f_trans_inst)
            {
                cacaosim_wfstat_free(ws);
                return -1;
            }
            ws->coro_ts.last_cnt0 = ws->coro_ts.img.md->cnt0;
            ws->coro_ts.active    = 1;
        }
        ws->pert_ts = (cacaosim_wfstat_perturb_sample_t *) calloc(
            ws->ts_cap, sizeof(cacaosim_wfstat_perturb_sample_t));
    }

    if (use_cuda)
    {
        ws->gpu = cacaosim_wfstat_gpu_create(ws->weights, npix, CACAOSIM_WFSTAT_NB_LOC,
                                             ws->ts_cap, cuda_stream);
        if (ws->gpu == NULL)
        {
            cacaosim_wfstat_free(ws);
            return -1;
        }
        ws->use_cuda = 1;
    }
    return 0;
}

int cacaosim_wfstat_enable_clip(
    cacaosim_wfstat_t *ws,
    uint64_t           clip_start,
    uint32_t           clip_len)
{
    if (ws == NULL)
    {
        return -1;
    }
    free(ws->clip_wf_raw);
    free(ws->clip_wf_final);
    free(ws->clip_dm1_opd);
    free(ws->clip_dm2_opd);
    free(ws->clip_frame);
    free(ws->clip_wfs2_cnt0);
    ws->clip_wf_raw    = NULL;
    ws->clip_wf_final  = NULL;
    ws->clip_dm1_opd   = NULL;
    ws->clip_dm2_opd   = NULL;
    ws->clip_frame     = NULL;
    ws->clip_wfs2_cnt0 = NULL;
    ws->clip_start     = 0ULL;
    ws->clip_len       = 0u;
    ws->clip_n         = 0u;
    ws->clip_has_dm1   = 0;
    ws->clip_has_dm2   = 0;

    if (clip_len == 0u)
    {
        return 0;
    }
    if (clip_start < 1ULL)
    {
        clip_start = 1ULL;
    }

    size_t nfloats = (size_t) clip_len * (size_t) ws->npix;
    ws->clip_wf_raw    = (float *) calloc(nfloats, sizeof(float));
    ws->clip_wf_final  = (float *) calloc(nfloats, sizeof(float));
    ws->clip_frame     = (uint64_t *) calloc(clip_len, sizeof(uint64_t));
    ws->clip_wfs2_cnt0 = (uint64_t *) calloc(clip_len, sizeof(uint64_t));
    if (!ws->clip_wf_raw || !ws->clip_wf_final || !ws->clip_frame || !ws->clip_wfs2_cnt0)
    {
        free(ws->clip_wf_raw);
        free(ws->clip_wf_final);
        free(ws->clip_frame);
        free(ws->clip_wfs2_cnt0);
        ws->clip_wf_raw    = NULL;
        ws->clip_wf_final  = NULL;
        ws->clip_frame     = NULL;
        ws->clip_wfs2_cnt0 = NULL;
        return -1;
    }

    /* Lazily attach WFS2 counter and DM OPD SHM streams even if snap_extra == 0 */
    const int needed_idx[3] = {
        WFSTAT_EXTRA_WFS2_IDX,
        WFSTAT_EXTRA_DM1_OPD_IDX,
        WFSTAT_EXTRA_DM2_OPD_IDX,
    };
    for (int j = 0; j < 3; j++)
    {
        cacaosim_wfstat_extra_t *es = &ws->extras[needed_idx[j]];
        if (es->img.ID == -1)
        {
            es->img = stream_connect(cacaosim_wfstat_extra_defs[needed_idx[j]].stream_name);
            if (es->img.ID != -1 && es->img.md != NULL)
            {
                es->nx = es->img.md->size[0];
                es->ny = es->img.md->size[1];
            }
        }
    }

    cacaosim_wfstat_extra_t *d1 = &ws->extras[WFSTAT_EXTRA_DM1_OPD_IDX];
    if (d1->img.ID != -1 && (uint64_t) d1->nx * d1->ny == ws->npix)
    {
        ws->clip_dm1_opd = (float *) calloc(nfloats, sizeof(float));
        ws->clip_has_dm1 = (ws->clip_dm1_opd != NULL) ? 1 : 0;
    }
    cacaosim_wfstat_extra_t *d2 = &ws->extras[WFSTAT_EXTRA_DM2_OPD_IDX];
    if (d2->img.ID != -1 && (uint64_t) d2->nx * d2->ny == ws->npix)
    {
        ws->clip_dm2_opd = (float *) calloc(nfloats, sizeof(float));
        ws->clip_has_dm2 = (ws->clip_dm2_opd != NULL) ? 1 : 0;
    }

    ws->clip_start = clip_start;
    ws->clip_len   = clip_len;
    ws->clip_n     = 0u;
    return 0;
}

int cacaosim_wfstat_enable_full(
    cacaosim_wfstat_t *ws,
    double             step_frames,
    uint32_t           max_frames)
{
    if (ws == NULL)
    {
        return -1;
    }
    free(ws->full_wf_raw);
    free(ws->full_wf_final);
    free(ws->full_dm1_opd);
    free(ws->full_dm2_opd);
    free(ws->full_frame);
    free(ws->full_wfs2_cnt0);
    ws->full_wf_raw     = NULL;
    ws->full_wf_final   = NULL;
    ws->full_dm1_opd    = NULL;
    ws->full_dm2_opd    = NULL;
    ws->full_frame      = NULL;
    ws->full_wfs2_cnt0  = NULL;
    ws->full_step       = 0.0;
    ws->full_next_frame = 0ULL;
    ws->full_cap        = 0u;
    ws->full_n          = 0u;
    ws->full_has_dm1    = 0;
    ws->full_has_dm2    = 0;

    if (max_frames == 0u || step_frames <= 0.0)
    {
        return 0;
    }
    if (step_frames < 1.0)
    {
        step_frames = 1.0;
    }

    size_t nfloats     = (size_t) max_frames * (size_t) ws->npix;
    ws->full_wf_raw    = (float *) calloc(nfloats, sizeof(float));
    ws->full_wf_final  = (float *) calloc(nfloats, sizeof(float));
    ws->full_frame     = (uint64_t *) calloc(max_frames, sizeof(uint64_t));
    ws->full_wfs2_cnt0 = (uint64_t *) calloc(max_frames, sizeof(uint64_t));
    if (!ws->full_wf_raw || !ws->full_wf_final || !ws->full_frame || !ws->full_wfs2_cnt0)
    {
        free(ws->full_wf_raw);
        free(ws->full_wf_final);
        free(ws->full_frame);
        free(ws->full_wfs2_cnt0);
        ws->full_wf_raw    = NULL;
        ws->full_wf_final  = NULL;
        ws->full_frame     = NULL;
        ws->full_wfs2_cnt0 = NULL;
        return -1;
    }

    /* Lazily attach WFS2 counter and DM OPD SHM streams even if snap_extra == 0 */
    const int needed_idx[3] = {
        WFSTAT_EXTRA_WFS2_IDX,
        WFSTAT_EXTRA_DM1_OPD_IDX,
        WFSTAT_EXTRA_DM2_OPD_IDX,
    };
    for (int j = 0; j < 3; j++)
    {
        cacaosim_wfstat_extra_t *es = &ws->extras[needed_idx[j]];
        if (es->img.ID == -1)
        {
            es->img = stream_connect(cacaosim_wfstat_extra_defs[needed_idx[j]].stream_name);
            if (es->img.ID != -1 && es->img.md != NULL)
            {
                es->nx = es->img.md->size[0];
                es->ny = es->img.md->size[1];
            }
        }
    }

    cacaosim_wfstat_extra_t *d1 = &ws->extras[WFSTAT_EXTRA_DM1_OPD_IDX];
    if (d1->img.ID != -1 && (uint64_t) d1->nx * d1->ny == ws->npix)
    {
        ws->full_dm1_opd = (float *) calloc(nfloats, sizeof(float));
        ws->full_has_dm1 = (ws->full_dm1_opd != NULL) ? 1 : 0;
    }
    cacaosim_wfstat_extra_t *d2 = &ws->extras[WFSTAT_EXTRA_DM2_OPD_IDX];
    if (d2->img.ID != -1 && (uint64_t) d2->nx * d2->ny == ws->npix)
    {
        ws->full_dm2_opd = (float *) calloc(nfloats, sizeof(float));
        ws->full_has_dm2 = (ws->full_dm2_opd != NULL) ? 1 : 0;
    }

    ws->full_step       = step_frames;
    ws->full_next_frame = 1ULL;
    ws->full_cap        = max_frames;
    ws->full_n          = 0u;
    return 0;
}


/* Piston-remove one host plane, accumulate sums, and optionally capture the sample map */
static void accum_host_plane(
    cacaosim_wfstat_t *ws,
    int                k,
    const float       *opd,
    int                is_samp,
    double            *out_svar)
{
    uint64_t npix = ws->npix;
    double   pist = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        if (ws->mask[i])
        {
            pist += ws->weights[i] * ((double) opd[i] * 1000.0);
        }
    }
    double svar = 0.0;
    double vmin = 1.0e30;
    double vmax = -1.0e30;
    for (uint64_t i = 0; i < npix; i++)
    {
        if (ws->mask[i])
        {
            double w = (double) opd[i] * 1000.0 - pist;
            ws->sum_wf[k][i] += w;
            ws->sum2_wf[k][i] += w * w;
            svar += ws->weights[i] * w * w;
            ws->wf_tmp[i] = (float) w;
            vmin          = (w < vmin) ? w : vmin;
            vmax          = (w > vmax) ? w : vmax;
        }
        else
        {
            ws->wf_tmp[i] = 0.0f;
        }
    }
    if (out_svar != NULL)
    {
        *out_svar = svar;
    }
    if (ws->ctrl_active && ws->ctrl_v_tmp != NULL)
    {
        float *vk = ws->ctrl_v_tmp + (size_t) k * ws->act_pix;
        for (uint64_t p = 0; p < ws->act_pix; p++)
        {
            vk[p] = ws->act_sw[p] * ws->wf_tmp[ws->act_idx[p]];
        }
    }
    double srms = sqrt((svar > 0.0) ? svar : 0.0);
    ws->sum_svar[k] += svar;
    ws->sum_srms[k] += srms;
    uint64_t slot = ws->n_frames - 1ULL;
    if (slot < ws->ts_cap && ws->ts_rms[k] != NULL)
    {
        ws->ts_rms[k][slot] = (float) srms;
    }
    if (is_samp)
    {
        memcpy(ws->samp_wf[k] + (uint64_t) ws->nsamp * npix, ws->wf_tmp, npix * sizeof(float));
        ws->samp_srms[ws->nsamp][k] = srms;
        ws->samp_sptv[ws->nsamp][k] = (ws->act_pix > 0) ? (vmax - vmin) : 0.0;
    }
}

/* Snapshot the 14 optional diagnostic streams into sample slot ws->nsamp */
static void snapshot_extras(cacaosim_wfstat_t *ws)
{
    int s = ws->nsamp;
    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        cacaosim_wfstat_extra_t *es = &ws->extras[e];
        if (!es->active)
        {
            continue;
        }
        uint64_t     epix = (uint64_t) es->nx * es->ny;
        const float *src  = es->img.im->array.F;
        float       *dst  = es->cube + (uint64_t) s * epix;
        int          kind = cacaosim_wfstat_extra_defs[e].kind;
        if (kind == 0 && epix == ws->npix)
        {
            double pist = 0.0;
            for (uint64_t i = 0; i < epix; i++)
            {
                if (ws->mask[i])
                {
                    pist += ws->weights[i] * ((double) src[i] * 1000.0);
                }
            }
            double sv = 0.0, mn = 1.0e30, mx = -1.0e30;
            for (uint64_t i = 0; i < epix; i++)
            {
                if (ws->mask[i])
                {
                    double w = (double) src[i] * 1000.0 - pist;
                    dst[i]   = (float) w;
                    sv += ws->weights[i] * w * w;
                    mn = (w < mn) ? w : mn;
                    mx = (w > mx) ? w : mx;
                }
                else
                {
                    dst[i] = 0.0f;
                }
            }
            es->m1[s] = sqrt((sv > 0.0) ? sv : 0.0);
            es->m2[s] = mx - mn;
        }
        else if (kind == 1 || kind == 3)
        {
            double s2 = 0.0, mn = 1.0e30, mx = -1.0e30;
            for (uint64_t i = 0; i < epix; i++)
            {
                float v = src[i];
                dst[i]  = v;
                s2 += (double) v * (double) v;
                mn = (v < mn) ? v : mn;
                mx = (v > mx) ? v : mx;
            }
            es->m1[s] = sqrt(s2 / (double) (epix ? epix : 1));
            es->m2[s] = mx - mn;
        }
        else if (kind == 2)
        {
            double sm = 0.0, mx = -1.0e30;
            for (uint64_t i = 0; i < epix; i++)
            {
                float v = src[i];
                dst[i]  = v;
                sm += (double) v;
                mx = (v > mx) ? v : mx;
            }
            es->m1[s] = sm;
            es->m2[s] = mx;
        }
        else if (kind == 5)
        {
            double sm = 0.0, mx = 0.0;
            for (uint64_t i = 0; i < epix; i++)
            {
                float v = src[i];
                dst[i]  = v;
                sm += (double) v;
                if ((double) v > mx)
                {
                    mx = (double) v;
                }
            }
            es->m1[s] = mx;
            es->m2[s] = sm;
        }
        else
        {
            double sm = 0.0, mx = 0.0;
            for (uint64_t i = 0; i < epix; i++)
            {
                float  v = src[i];
                double d = ((double) v - 100.0 > 0.0) ? ((double) v - 100.0) : 0.0;
                dst[i]   = v;
                sm += d;
                mx = (d > mx) ? d : mx;
            }
            es->m1[s] = mx;
            es->m2[s] = sm;
        }
    }
}

/* Piston-remove a pupil OPD map [um] across active pupil mask -> dst_nm [nm] */
static void piston_remove_opd_nm(
    const cacaosim_wfstat_t *ws,
    const float             *src_um,
    float                   *dst_nm)
{
    uint64_t npix = ws->npix;
    double   pist = 0.0;
    for (uint64_t i = 0; i < npix; i++)
    {
        if (ws->mask[i])
        {
            pist += ws->weights[i] * ((double) src_um[i] * 1000.0);
        }
    }
    for (uint64_t i = 0; i < npix; i++)
    {
        dst_nm[i] = ws->mask[i] ? (float) ((double) src_um[i] * 1000.0 - pist) : 0.0f;
    }
}

void cacaosim_wfstat_frame(cacaosim_wfstat_t *ws, const float *const opd_um[])
{
    ws->n_frames++;
    int is_samp = (ws->nsamp < CACAOSIM_WFSTAT_NB_SAMP &&
                   ws->n_frames >= ws->samp_ticks[ws->nsamp]);
    int is_clip = (ws->clip_len > 0u && ws->n_frames >= ws->clip_start &&
                   ws->clip_n < ws->clip_len);
    int is_full = (ws->full_cap > 0u && ws->full_n < ws->full_cap &&
                   ws->n_frames >= ws->full_next_frame);
    if (is_samp)
    {
        ws->samp_frame[ws->nsamp] = ws->n_frames;
    }

    if (ws->use_cuda)
    {
        cacaosim_wfstat_gpu_accum(ws->gpu, opd_um);
        if (is_samp)
        {
            float *maps[CACAOSIM_WFSTAT_NB_LOC];
            double frame[4 * CACAOSIM_WFSTAT_NB_LOC];
            for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
            {
                maps[k] = ws->samp_wf[k] + (uint64_t) ws->nsamp * ws->npix;
            }
            if (cacaosim_wfstat_gpu_fetch_sample(ws->gpu, maps, frame) == 0)
            {
                for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
                {
                    double svar                 = frame[4 * k + 1];
                    ws->samp_srms[ws->nsamp][k] = sqrt((svar > 0.0) ? svar : 0.0);
                    ws->samp_sptv[ws->nsamp][k] =
                        (ws->act_pix > 0) ? (frame[4 * k + 3] - frame[4 * k + 2]) : 0.0;
                }
                if (is_clip)
                {
                    uint64_t coff = (uint64_t) ws->clip_n * ws->npix;
                    memcpy(ws->clip_wf_raw + coff, maps[0], ws->npix * sizeof(float));
                    memcpy(ws->clip_wf_final + coff, maps[2], ws->npix * sizeof(float));
                }
                if (is_full)
                {
                    uint64_t foff = (uint64_t) ws->full_n * ws->npix;
                    memcpy(ws->full_wf_raw + foff, maps[0], ws->npix * sizeof(float));
                    memcpy(ws->full_wf_final + foff, maps[2], ws->npix * sizeof(float));
                }
            }
        }
        else if (is_clip)
        {
            uint64_t coff                          = (uint64_t) ws->clip_n * ws->npix;
            float   *cmaps[CACAOSIM_WFSTAT_NB_LOC] = {
                ws->clip_wf_raw + coff,
                NULL,
                ws->clip_wf_final + coff,
            };
            if (cacaosim_wfstat_gpu_fetch_sample(ws->gpu, cmaps, NULL) == 0 && is_full)
            {
                uint64_t foff = (uint64_t) ws->full_n * ws->npix;
                memcpy(ws->full_wf_raw + foff, ws->clip_wf_raw + coff, ws->npix * sizeof(float));
                memcpy(ws->full_wf_final + foff, ws->clip_wf_final + coff,
                       ws->npix * sizeof(float));
            }
        }
        else if (is_full)
        {
            uint64_t foff                          = (uint64_t) ws->full_n * ws->npix;
            float   *fmaps[CACAOSIM_WFSTAT_NB_LOC] = {
                ws->full_wf_raw + foff,
                NULL,
                ws->full_wf_final + foff,
            };
            cacaosim_wfstat_gpu_fetch_sample(ws->gpu, fmaps, NULL);
        }
    }
    else
    {
        double host_svar[CACAOSIM_WFSTAT_NB_LOC] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
        {
            accum_host_plane(ws, k, opd_um[k], is_samp, &host_svar[k]);
            if (is_clip && k == 0 && ws->clip_wf_raw != NULL)
            {
                memcpy(ws->clip_wf_raw + (uint64_t) ws->clip_n * ws->npix, ws->wf_tmp,
                       ws->npix * sizeof(float));
            }
            else if (is_clip && k == 2 && ws->clip_wf_final != NULL)
            {
                memcpy(ws->clip_wf_final + (uint64_t) ws->clip_n * ws->npix, ws->wf_tmp,
                       ws->npix * sizeof(float));
            }
            if (is_full && k == 0 && ws->full_wf_raw != NULL)
            {
                memcpy(ws->full_wf_raw + (uint64_t) ws->full_n * ws->npix, ws->wf_tmp,
                       ws->npix * sizeof(float));
            }
            else if (is_full && k == 2 && ws->full_wf_final != NULL)
            {
                memcpy(ws->full_wf_final + (uint64_t) ws->full_n * ws->npix, ws->wf_tmp,
                       ws->npix * sizeof(float));
            }
        }
        if (ws->ctrl_active && ws->ctrl_q != NULL && ws->ctrl_v_tmp != NULL &&
            ws->ctrl_c_tmp != NULL)
        {
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, (int) ws->ctrl_n_tot,
                        CACAOSIM_WFSTAT_NB_LOC, (int) ws->act_pix, 1.0f, ws->ctrl_q,
                        (int) ws->act_pix, ws->ctrl_v_tmp, (int) ws->act_pix, 0.0f, ws->ctrl_c_tmp,
                        (int) ws->ctrl_n_tot);
            uint64_t slot = ws->n_frames - 1ULL;
            for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
            {
                uint32_t     m_lim = (k == 1 && ws->ctrl_n_stg1 > 0) ? ws->ctrl_n_stg1
                                                                     : ws->ctrl_n_tot;
                const float *ck    = ws->ctrl_c_tmp + (size_t) k * ws->ctrl_n_tot;
                double       in_v  = 0.0;
                for (uint32_t m = 0; m < m_lim; m++)
                {
                    double c = (double) ck[m];
                    in_v += c * c;
                }
                double tot_v = (host_svar[k] > 0.0) ? host_svar[k] : 0.0;
                if (in_v > tot_v)
                {
                    in_v = tot_v;
                }
                double out_v = tot_v - in_v;
                double in_r  = sqrt(in_v > 0.0 ? in_v : 0.0);
                double out_r = sqrt(out_v > 0.0 ? out_v : 0.0);
                ws->sum_in_rms[k] += in_r;
                ws->sum_in_var[k] += in_v;
                ws->sum_out_rms[k] += out_r;
                ws->sum_out_var[k] += out_v;
                if (slot < ws->ts_cap)
                {
                    if (ws->ts_in[k] != NULL)
                    {
                        ws->ts_in[k][slot] = (float) in_r;
                    }
                    if (ws->ts_out[k] != NULL)
                    {
                        ws->ts_out[k][slot] = (float) out_r;
                    }
                }
            }
        }
        ws->ts_len = (ws->n_frames <= ws->ts_cap) ? ws->n_frames : ws->ts_cap;
    }

    if (is_samp)
    {
        snapshot_extras(ws);
        ws->nsamp++;
    }

    if (is_clip)
    {
        uint32_t ci   = ws->clip_n;
        uint64_t coff = (uint64_t) ci * ws->npix;
        ws->clip_frame[ci] = ws->n_frames;
        const cacaosim_wfstat_extra_t *w2 = &ws->extras[WFSTAT_EXTRA_WFS2_IDX];
        ws->clip_wfs2_cnt0[ci]            = (w2->img.ID != -1 && w2->img.md != NULL)
                                                ? w2->img.md->cnt0
                                                : 0ULL;
        const cacaosim_wfstat_extra_t *d1 = &ws->extras[WFSTAT_EXTRA_DM1_OPD_IDX];
        if (ws->clip_has_dm1 && ws->clip_dm1_opd != NULL && d1->img.ID != -1 &&
            d1->img.im != NULL && (uint64_t) d1->nx * d1->ny == ws->npix)
        {
            piston_remove_opd_nm(ws, d1->img.im->array.F, ws->clip_dm1_opd + coff);
        }
        const cacaosim_wfstat_extra_t *d2 = &ws->extras[WFSTAT_EXTRA_DM2_OPD_IDX];
        if (ws->clip_has_dm2 && ws->clip_dm2_opd != NULL && d2->img.ID != -1 &&
            d2->img.im != NULL && (uint64_t) d2->nx * d2->ny == ws->npix)
        {
            piston_remove_opd_nm(ws, d2->img.im->array.F, ws->clip_dm2_opd + coff);
        }
        ws->clip_n++;
    }

    if (is_full)
    {
        uint32_t fi   = ws->full_n;
        uint64_t foff = (uint64_t) fi * ws->npix;
        ws->full_frame[fi] = ws->n_frames;
        const cacaosim_wfstat_extra_t *w2 = &ws->extras[WFSTAT_EXTRA_WFS2_IDX];
        ws->full_wfs2_cnt0[fi]            = (w2->img.ID != -1 && w2->img.md != NULL)
                                                ? w2->img.md->cnt0
                                                : 0ULL;
        const cacaosim_wfstat_extra_t *d1 = &ws->extras[WFSTAT_EXTRA_DM1_OPD_IDX];
        if (ws->full_has_dm1 && ws->full_dm1_opd != NULL && d1->img.ID != -1 &&
            d1->img.im != NULL && (uint64_t) d1->nx * d1->ny == ws->npix)
        {
            if (is_clip && ws->clip_has_dm1 && ws->clip_dm1_opd != NULL)
            {
                uint64_t coff = (uint64_t) (ws->clip_n - 1u) * ws->npix;
                memcpy(ws->full_dm1_opd + foff, ws->clip_dm1_opd + coff,
                       ws->npix * sizeof(float));
            }
            else
            {
                piston_remove_opd_nm(ws, d1->img.im->array.F, ws->full_dm1_opd + foff);
            }
        }
        const cacaosim_wfstat_extra_t *d2 = &ws->extras[WFSTAT_EXTRA_DM2_OPD_IDX];
        if (ws->full_has_dm2 && ws->full_dm2_opd != NULL && d2->img.ID != -1 &&
            d2->img.im != NULL && (uint64_t) d2->nx * d2->ny == ws->npix)
        {
            if (is_clip && ws->clip_has_dm2 && ws->clip_dm2_opd != NULL)
            {
                uint64_t coff = (uint64_t) (ws->clip_n - 1u) * ws->npix;
                memcpy(ws->full_dm2_opd + foff, ws->clip_dm2_opd + coff,
                       ws->npix * sizeof(float));
            }
            else
            {
                piston_remove_opd_nm(ws, d2->img.im->array.F, ws->full_dm2_opd + foff);
            }
        }
        ws->full_n++;
        ws->full_next_frame = 1ULL + (uint64_t) ((double) ws->full_n * ws->full_step + 0.5);
    }

    if (ws->snap_extra)
    {
        for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
        {
            cacaosim_wfstat_strehl_t *st = &ws->strehl[c];
            if (!st->active || st->img.md == NULL)
            {
                continue;
            }
            uint64_t cnt0 = st->img.md->cnt0;
            if (cnt0 != st->last_cnt0)
            {
                st->last_cnt0 = cnt0;
                double srl = 0.0, sri = 0.0, sra = 0.0;
                if (cacaosim_fpcam_shm_read_kw(st->img.im, &srl, &sri, &sra) &&
                    st->len < st->cap)
                {
                    st->frame[st->len]   = ws->n_frames;
                    st->sr_inst[st->len] = (float) sri;
                    st->sr_long[st->len] = (float) srl;
                    st->sr_axis[st->len] = (float) sra;
                    st->len++;
                }
            }
        }
        if (ws->coro_ts.active && ws->coro_ts.img.md != NULL)
        {
            uint64_t cnt0 = ws->coro_ts.img.md->cnt0;
            if (cnt0 != ws->coro_ts.last_cnt0)
            {
                ws->coro_ts.last_cnt0 = cnt0;
                double fl_l = 0.0, fl_i = 0.0, fp_l = 0.0, fp_i = 0.0, ft_l = 0.0, ft_i = 0.0;
                if (cacaosim_coro_shm_read_kw(ws->coro_ts.img.im, &fl_l, &fl_i, &fp_l, &fp_i,
                                              &ft_l, &ft_i) &&
                    ws->coro_ts.len < ws->coro_ts.cap)
                {
                    uint64_t idx                  = ws->coro_ts.len++;
                    ws->coro_ts.frame[idx]        = ws->n_frames;
                    ws->coro_ts.f_lowfs_inst[idx] = (float) fl_i;
                    ws->coro_ts.f_lowfs_long[idx] = (float) fl_l;
                    ws->coro_ts.f_pre_inst[idx]   = (float) fp_i;
                    ws->coro_ts.f_trans_inst[idx] = (float) ft_i;
                }
            }
        }
    }
}


void cacaosim_wfstat_sync_gpu(cacaosim_wfstat_t *ws)
{
    if (ws == NULL)
    {
        return;
    }
    if (ws->use_cuda && ws->gpu != NULL)
    {
        double   acc[2 * CACAOSIM_WFSTAT_NB_LOC];
        uint64_t gpu_ts_len = 0;
        if (cacaosim_wfstat_gpu_fetch_sums(ws->gpu, ws->sum_wf, ws->sum2_wf, acc, ws->ts_rms,
                                           &gpu_ts_len) == 0)
        {
            for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
            {
                ws->sum_srms[k] = acc[2 * k + 0];
                ws->sum_svar[k] = acc[2 * k + 1];
            }
            ws->ts_len = gpu_ts_len;
        }
        if (ws->ctrl_active)
        {
            double acc_ctrl[4 * CACAOSIM_WFSTAT_NB_LOC];
            memset(acc_ctrl, 0, sizeof(acc_ctrl));
            if (cacaosim_wfstat_gpu_fetch_ctrl(ws->gpu, acc_ctrl, ws->ts_in, ws->ts_out) == 0)
            {
                for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
                {
                    ws->sum_in_rms[k]  = acc_ctrl[4 * k + 0];
                    ws->sum_in_var[k]  = acc_ctrl[4 * k + 1];
                    ws->sum_out_rms[k] = acc_ctrl[4 * k + 2];
                    ws->sum_out_var[k] = acc_ctrl[4 * k + 3];
                }
            }
        }
        cacaosim_wfstat_gpu_free(ws->gpu);
        ws->gpu      = NULL;
        ws->use_cuda = 0;
    }
    /* Release process-global MILK SHM handles on caller thread so background disk write is pure */
    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        if (ws->extras[e].img.ID != -1)
        {
            imgid_free(&ws->extras[e].img);
            ws->extras[e].img.ID = -1;
        }
    }
    for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
    {
        if (ws->strehl[c].img.ID != -1)
        {
            imgid_free(&ws->strehl[c].img);
            ws->strehl[c].img.ID = -1;
        }
    }
    if (ws->coro_ts.img.ID != -1)
    {
        imgid_free(&ws->coro_ts.img);
        ws->coro_ts.img.ID = -1;
    }
}

void cacaosim_wfstat_record_perturb(
    cacaosim_wfstat_t                      *ws,
    const cacaosim_wfstat_perturb_sample_t *samp)
{
    if (ws == NULL || samp == NULL || ws->pert_ts == NULL || ws->pert_len >= ws->ts_cap)
    {
        return;
    }
    ws->pert_ts[ws->pert_len++] = *samp;
    if (fabsf(samp->wind_scale - 1.0f) > 1.0e-4f || fabsf(samp->wind_deg) > 1.0e-3f ||
        samp->burst_env > 1.0e-4f || fabsf(samp->cn2_scale - 1.0f) > 1.0e-4f ||
        samp->vib_rms_nm > 1.0e-3f || samp->petal_rms_nm > 1.0e-3f)
    {
        ws->pert_any_active = 1;
    }
}



void cacaosim_wfstat_free(cacaosim_wfstat_t *ws)
{
    if (ws == NULL)
    {
        return;
    }
    if (ws->gpu != NULL)
    {
        cacaosim_wfstat_gpu_free(ws->gpu);
        ws->gpu = NULL;
    }
    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        free(ws->extras[e].cube);
        if (ws->extras[e].img.ID != -1)
        {
            imgid_free(&ws->extras[e].img);
            ws->extras[e].img.ID = -1;
        }
    }
    for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
    {
        free(ws->strehl[c].frame);
        free(ws->strehl[c].sr_inst);
        free(ws->strehl[c].sr_long);
        free(ws->strehl[c].sr_axis);
        if (ws->strehl[c].img.ID != -1)
        {
            imgid_free(&ws->strehl[c].img);
            ws->strehl[c].img.ID = -1;
        }
    }
    free(ws->coro_ts.frame);
    free(ws->coro_ts.f_lowfs_inst);
    free(ws->coro_ts.f_lowfs_long);
    free(ws->coro_ts.f_pre_inst);
    free(ws->coro_ts.f_trans_inst);
    free(ws->pert_ts);
    if (ws->coro_ts.img.ID != -1)
    {
        imgid_free(&ws->coro_ts.img);
        ws->coro_ts.img.ID = -1;
    }
    for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
    {
        free(ws->sum_wf[k]);
        free(ws->sum2_wf[k]);
        free(ws->samp_wf[k]);
        free(ws->ts_rms[k]);
        free(ws->ts_in[k]);
        free(ws->ts_out[k]);
    }
    free(ws->clip_wf_raw);
    free(ws->clip_wf_final);
    free(ws->clip_dm1_opd);
    free(ws->clip_dm2_opd);
    free(ws->clip_frame);
    free(ws->clip_wfs2_cnt0);
    free(ws->full_wf_raw);
    free(ws->full_wf_final);
    free(ws->full_dm1_opd);
    free(ws->full_dm2_opd);
    free(ws->full_frame);
    free(ws->full_wfs2_cnt0);
    free(ws->act_idx);
    free(ws->act_sw);
    free(ws->ctrl_q);
    free(ws->ctrl_v_tmp);
    free(ws->ctrl_c_tmp);
    free(ws->mask);
    free(ws->weights);
    free(ws->pup_amp);
    free(ws->wf_tmp);
    free(ws->sortbuf);
    memset(ws, 0, sizeof(*ws));
    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        ws->extras[e].img.ID = -1;
    }
    for (int c = 0; c < CACAOSIM_WFSTAT_NB_STREHL; c++)
    {
        ws->strehl[c].img.ID = -1;
    }
    ws->coro_ts.img.ID = -1;
}
