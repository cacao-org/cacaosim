// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_wfstat_io.c
 * @brief   JSON, CSV, and FITS telemetry exporters for `cacaosim_wfstat`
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

static const char *s_loc_keys[CACAOSIM_WFSTAT_NB_LOC] = { "raw", "stg1", "final" };
static const char *s_loc_desc[CACAOSIM_WFSTAT_NB_LOC] = {
    "Before Stage 1 (Entrance Pupil)",
    "Between Stages 1 & 2 (Post-AO3k)",
    "After Stage 2 (Post-SCExAO)",
};


#define WFSTAT_EXTRA_WFS2_IDX    2
#define WFSTAT_EXTRA_DM1_OPD_IDX 5
#define WFSTAT_EXTRA_DM2_OPD_IDX 7


static int cmp_dbl(const void *a, const void *b)
{
    double da = *(const double *) a;
    double db = *(const double *) b;
    return (da > db) - (da < db);
}

static void mkdir_p(const char *path)
{
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; p++)
    {
        if (*p == '/')
        {
            *p = '\0';
            mkdir(tmp, 0775);
            *p = '/';
        }
    }
    mkdir(tmp, 0775);
}


static void write_loc_json(FILE *jfp, int k, const cacaosim_wfstat_t *ws, double denom,
                           double mean_rms, double quad_rms, double mm_rms, double mm_ptv,
                           double sm_rms, double sd_med, double sd_p95, double sd_max)
{
    double pv_vis = 2.0 * M_PI * (quad_rms * 1.0e-3) / 0.75;
    double pv_nir = 2.0 * M_PI * (quad_rms * 1.0e-3) / 1.65;
    fprintf(jfp, "    \"%s\": {\n", s_loc_keys[k]);
    fprintf(jfp, "      \"label\": \"%s\",\n", s_loc_desc[k]);
    fprintf(jfp, "      \"mean_spatial_rms_nm\": %.4f,\n", mean_rms);
    fprintf(jfp, "      \"quad_total_rms_nm\": %.4f,\n", quad_rms);
    fprintf(jfp, "      \"mean_map_rms_nm\": %.4f,\n", mm_rms);
    fprintf(jfp, "      \"mean_map_ptv_nm\": %.4f,\n", (ws->act_pix > 0) ? mm_ptv : 0.0);
    fprintf(jfp, "      \"std_map_rms_nm\": %.4f,\n", sm_rms);
    fprintf(jfp, "      \"std_map_median_nm\": %.4f,\n", sd_med);
    fprintf(jfp, "      \"std_map_p95_nm\": %.4f,\n", sd_p95);
    fprintf(jfp, "      \"std_map_max_nm\": %.4f,\n", sd_max);
    if (ws->ctrl_active)
    {
        uint32_t m_lim = (k == 1 && ws->ctrl_n_stg1 > 0) ? ws->ctrl_n_stg1 : ws->ctrl_n_tot;
        fprintf(jfp, "      \"ctrl_basis_rank\": %u,\n", m_lim);
        fprintf(jfp, "      \"in_ctrl_mean_rms_nm\": %.4f,\n", ws->sum_in_rms[k] / denom);
        fprintf(jfp, "      \"in_ctrl_quad_rms_nm\": %.4f,\n", sqrt(ws->sum_in_var[k] / denom));
        fprintf(jfp, "      \"out_ctrl_mean_rms_nm\": %.4f,\n", ws->sum_out_rms[k] / denom);
        fprintf(jfp, "      \"out_ctrl_quad_rms_nm\": %.4f,\n", sqrt(ws->sum_out_var[k] / denom));
    }
    fprintf(jfp, "      \"marechal_sr_vis_750nm\": %.6f,\n", exp(-(pv_vis * pv_vis)));
    fprintf(jfp, "      \"marechal_sr_nir_1650nm\": %.6f\n", exp(-(pv_nir * pv_nir)));
    fprintf(jfp, "    }%s\n", (k + 1 < CACAOSIM_WFSTAT_NB_LOC) ? "," : "");
}

static void write_samples_json(FILE *jfp, const cacaosim_wfstat_t *ws, double dt_phys)
{
    fprintf(jfp, "  \"samples\": [\n");
    for (int s = 0; s < ws->nsamp; s++)
    {
        fprintf(jfp, "    {\n");
        fprintf(jfp, "      \"sample_index\": %d,\n", s);
        fprintf(jfp, "      \"frame\": %" PRIu64 ",\n", ws->samp_frame[s]);
        fprintf(jfp, "      \"t_phys_s\": %.6f,\n", (double) ws->samp_frame[s] * dt_phys);
        for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
        {
            fprintf(jfp, "      \"%s\": {\"rms_nm\": %.3f, \"ptv_nm\": %.3f},\n", s_loc_keys[k],
                    ws->samp_srms[s][k], ws->samp_sptv[s][k]);
        }
        fprintf(jfp, "      \"extra\": {\n");
        int first_ex = 1;
        for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
        {
            if (!ws->extras[e].active)
            {
                continue;
            }
            const char *k1 = "rms", *k2 = "ptv";
            switch (cacaosim_wfstat_extra_defs[e].kind)
            {
            case 0:
                k1 = "rms_nm";
                k2 = "ptv_nm";
                break;
            case 1:
                k1 = "rms_um";
                k2 = "ptv_um";
                break;
            case 2:
                k1 = "sum_adu";
                k2 = "max_adu";
                break;
            case 4:
                k1 = "peak_adu";
                k2 = "sum_adu";
                break;
            case 5:
                k1 = "peak_int";
                k2 = "sum_int";
                break;
            default:
                break;
            }
            fprintf(jfp, "%s        \"%s\": {\"%s\": %.4f, \"%s\": %.4f}", first_ex ? "" : ",\n",
                    cacaosim_wfstat_extra_defs[e].key, k1, ws->extras[e].m1[s], k2,
                    ws->extras[e].m2[s]);
            first_ex = 0;
        }
        fprintf(jfp, "\n      }\n");
        fprintf(jfp, "    }%s\n", (s + 1 < ws->nsamp) ? "," : "");
    }
    fprintf(jfp, "  ]\n");
}

static uint64_t write_wf_timeseries_csv(
    const cacaosim_wfstat_t *ws,
    const char              *out_dir,
    double                   dt_phys)
{
    if (ws->ts_len == 0)
    {
        return 0;
    }
    char tmp[1280], dst[1280];
    snprintf(tmp, sizeof(tmp), "%s/.wf_timeseries.csv.tmp", out_dir);
    snprintf(dst, sizeof(dst), "%s/wf_timeseries.csv", out_dir);
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL)
    {
        return 0;
    }
    if (ws->ctrl_active && ws->ts_in[0] != NULL && ws->ts_out[0] != NULL)
    {
        fprintf(fp,
                "frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm,"
                "rms_raw_in_nm,rms_raw_out_nm,rms_stg1_in_nm,rms_stg1_out_nm,"
                "rms_final_in_nm,rms_final_out_nm\n");
        for (uint64_t i = 0; i < ws->ts_len; i++)
        {
            uint64_t fr = i + 1ULL;
            fprintf(fp,
                    "%" PRIu64 ",%.6f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", fr,
                    (double) fr * dt_phys, (double) ws->ts_rms[0][i], (double) ws->ts_rms[1][i],
                    (double) ws->ts_rms[2][i], (double) ws->ts_in[0][i], (double) ws->ts_out[0][i],
                    (double) ws->ts_in[1][i], (double) ws->ts_out[1][i], (double) ws->ts_in[2][i],
                    (double) ws->ts_out[2][i]);
        }
    }
    else
    {
        fprintf(fp, "frame,t_phys_s,rms_raw_nm,rms_stg1_nm,rms_final_nm\n");
        for (uint64_t i = 0; i < ws->ts_len; i++)
        {
            uint64_t fr = i + 1ULL;
            fprintf(fp, "%" PRIu64 ",%.6f,%.4f,%.4f,%.4f\n", fr, (double) fr * dt_phys,
                    (double) ws->ts_rms[0][i], (double) ws->ts_rms[1][i],
                    (double) ws->ts_rms[2][i]);
        }
    }
    fclose(fp);
    return (rename(tmp, dst) == 0) ? ws->ts_len : 0;
}

static uint64_t write_strehl_timeseries_csv(
    const cacaosim_wfstat_t *ws,
    const char              *out_dir,
    double                   dt_phys)
{
    uint64_t ao3k_max_len = 0;
    for (int c = 0; c < 6; c++)
    {
        if (ws->strehl[c].active && ws->strehl[c].len > ao3k_max_len)
        {
            ao3k_max_len = ws->strehl[c].len;
        }
    }
    if (ao3k_max_len > 0)
    {
        static const int pref[6] = { 2, 5, 1, 4, 0, 3 };
        int              ref_c   = 0;
        for (int p = 0; p < 6; p++)
        {
            int c = pref[p];
            if (ws->strehl[c].active && ws->strehl[c].len == ao3k_max_len)
            {
                ref_c = c;
                break;
            }
        }
        char tmp[1280], dst[1280];
        snprintf(tmp, sizeof(tmp), "%s/.strehl_timeseries.csv.tmp", out_dir);
        snprintf(dst, sizeof(dst), "%s/strehl_timeseries.csv", out_dir);
        FILE *fp = fopen(tmp, "w");
        if (fp == NULL)
        {
            return 0;
        }
        int has_coro = (ws->strehl[7].active && ws->strehl[7].len > 0) ? 1 : 0;
        fprintf(fp, "exposure,frame,t_phys_s");
        for (int c = 0; c < 6; c++)
        {
            fprintf(fp, ",%s_inst,%s_long", cacaosim_wfstat_strehl_defs[c].key,
                    cacaosim_wfstat_strehl_defs[c].key);
        }
        if (has_coro)
        {
            fprintf(fp, ",nir_coro_inst,nir_coro_long,nir_coro_axis");
        }
        fprintf(fp, "\n");
        uint64_t cur[6]   = { 0, 0, 0, 0, 0, 0 };
        uint64_t cur_coro = 0;
        for (uint64_t r = 0; r < ao3k_max_len; r++)
        {
            uint64_t exp_id = r + 1U;
            uint64_t fr     = ws->strehl[ref_c].frame[r];
            fprintf(fp, "%" PRIu64 ",%" PRIu64 ",%.6f", exp_id, fr, (double) fr * dt_phys);
            for (int c = 0; c < 6; c++)
            {
                const cacaosim_wfstat_strehl_t *st = &ws->strehl[c];
                if (!st->active)
                {
                    fprintf(fp, ",nan,nan");
                    continue;
                }
                while (cur[c] + 1U < st->len && st->frame[cur[c]] < fr)
                {
                    cur[c]++;
                }
                if (cur[c] < st->len && st->frame[cur[c]] == fr)
                {
                    fprintf(fp, ",%.6f,%.6f", (double) st->sr_inst[cur[c]],
                            (double) st->sr_long[cur[c]]);
                    cur[c]++;
                }
                else
                {
                    fprintf(fp, ",nan,nan");
                }
            }
            if (has_coro)
            {
                const cacaosim_wfstat_strehl_t *sc = &ws->strehl[7];
                while (cur_coro + 1U < sc->len && sc->frame[cur_coro] < fr)
                {
                    cur_coro++;
                }
                if (cur_coro < sc->len && sc->frame[cur_coro] == fr)
                {
                    fprintf(fp, ",%.6e,%.6e,%.6e", (double) sc->sr_inst[cur_coro],
                            (double) sc->sr_long[cur_coro], (double) sc->sr_axis[cur_coro]);
                    cur_coro++;
                }
                else
                {
                    fprintf(fp, ",nan,nan,nan");
                }
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
        return (rename(tmp, dst) == 0) ? ao3k_max_len : 0;
    }

    const cacaosim_wfstat_strehl_t *sci = &ws->strehl[6];
    if (sci->active && sci->len > 0)
    {
        char tmp[1280], dst[1280];
        snprintf(tmp, sizeof(tmp), "%s/.strehl_timeseries.csv.tmp", out_dir);
        snprintf(dst, sizeof(dst), "%s/strehl_timeseries.csv", out_dir);
        FILE *fp = fopen(tmp, "w");
        if (fp == NULL)
        {
            return 0;
        }
        fprintf(fp, "exposure,frame,t_phys_s,sci_inst,sci_long\n");
        for (uint64_t r = 0; r < sci->len; r++)
        {
            uint64_t exp_id = r + 1U;
            uint64_t fr     = sci->frame[r];
            fprintf(fp, "%" PRIu64 ",%" PRIu64 ",%.6f,%.6f,%.6f\n", exp_id, fr,
                    (double) fr * dt_phys, (double) sci->sr_inst[r], (double) sci->sr_long[r]);
        }
        fclose(fp);
        return (rename(tmp, dst) == 0) ? sci->len : 0;
    }
    return 0;
}


static uint64_t write_perturb_timeseries_csv(
    const cacaosim_wfstat_t *ws,
    const char              *out_dir,
    double                   dt_phys)
{
    if (ws->pert_ts == NULL || ws->pert_len == 0 || !ws->pert_any_active)
    {
        return 0;
    }
    char tmp[1280], dst[1280];
    snprintf(tmp, sizeof(tmp), "%s/.perturb_timeseries.csv.tmp", out_dir);
    snprintf(dst, sizeof(dst), "%s/perturb_timeseries.csv", out_dir);
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL)
    {
        return 0;
    }
    fprintf(fp, "frame,t_phys_s,wind_scale,wind_deg,burst_env,cn2_scale,"
                "vib_rms_nm,vib_tip_nm,vib_tilt_nm,vib_foc_nm,"
                "petal_rms_nm,petal_ptv_nm,petal_p0_nm,petal_p1_nm,petal_p2_nm,petal_p3_nm\n");
    for (uint64_t r = 0; r < ws->pert_len; r++)
    {
        const cacaosim_wfstat_perturb_sample_t *p = &ws->pert_ts[r];
        fprintf(fp,
                "%" PRIu64 ",%.6f,%.4f,%.3f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,"
                "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                r + 1U, (double) (r + 1U) * dt_phys, (double) p->wind_scale, (double) p->wind_deg,
                (double) p->burst_env, (double) p->cn2_scale, (double) p->vib_rms_nm,
                (double) p->vib_tip_nm, (double) p->vib_tilt_nm, (double) p->vib_foc_nm,
                (double) p->petal_rms_nm, (double) p->petal_ptv_nm, (double) p->petal_p_nm[0],
                (double) p->petal_p_nm[1], (double) p->petal_p_nm[2], (double) p->petal_p_nm[3]);
    }
    fclose(fp);
    return (rename(tmp, dst) == 0) ? ws->pert_len : 0;
}

static uint64_t write_coro_light_timeseries_csv(
    const cacaosim_wfstat_t *ws,
    const char              *out_dir,
    double                   dt_phys)
{
    if (!ws->coro_ts.active || ws->coro_ts.len == 0)
    {
        return 0;
    }
    char tmp[1280], dst[1280];
    snprintf(tmp, sizeof(tmp), "%s/.lowfs_light_timeseries.csv.tmp", out_dir);
    snprintf(dst, sizeof(dst), "%s/lowfs_light_timeseries.csv", out_dir);
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL)
    {
        return 0;
    }
    fprintf(fp, "sample,frame,t_phys_s,frac_lowfs_inst,frac_lowfs_long,"
                "frac_pre_lyot_inst,frac_lyot_trans_inst,frac_fpm_abs_inst\n");
    for (uint64_t r = 0; r < ws->coro_ts.len; r++)
    {
        uint64_t fr    = ws->coro_ts.frame[r];
        double   f_pre = (double) ws->coro_ts.f_pre_inst[r];
        double   f_abs = (1.0 - f_pre > 0.0) ? (1.0 - f_pre) : 0.0;
        fprintf(fp, "%" PRIu64 ",%" PRIu64 ",%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", r + 1U, fr,
                (double) fr * dt_phys, (double) ws->coro_ts.f_lowfs_inst[r],
                (double) ws->coro_ts.f_lowfs_long[r], f_pre,
                (double) ws->coro_ts.f_trans_inst[r], f_abs);
    }
    fclose(fp);
    return (rename(tmp, dst) == 0) ? ws->coro_ts.len : 0;
}

int cacaosim_wfstat_write(cacaosim_wfstat_t *ws, const char *out_dir, double dt_phys)
{
    uint64_t npix = ws->npix;
    if (ws->use_cuda)
    {
        cacaosim_wfstat_sync_gpu(ws);
    }

    mkdir_p(out_dir);
    double denom = (ws->n_frames > 0) ? (double) ws->n_frames : 1.0;
    char   fpath[1280];

    snprintf(fpath, sizeof(fpath), "%s/wf_pupil_mask.fits", out_dir);
    cacaosim_mask_save_fits(fpath, ws->pup_amp, ws->nwf, ws->nwf, 1, NULL);

    float *mean_f = (float *) calloc(npix, sizeof(float));
    float *std_f  = (float *) calloc(npix, sizeof(float));

    /* Write to a temp file and rename so pollers never read a partial wf_stats.json */
    char jtmp[1280];
    snprintf(jtmp, sizeof(jtmp), "%s/.wf_stats.json.tmp", out_dir);
    FILE *jfp = fopen(jtmp, "w");
    if (jfp)
    {
        fprintf(jfp, "{\n");
        fprintf(jfp, "  \"n_frames\": %" PRIu64 ",\n", ws->n_frames);
        fprintf(jfp, "  \"phys_time_recorded_s\": %.6f,\n", (double) ws->n_frames * dt_phys);
        fprintf(jfp, "  \"active_pupil_pixels\": %" PRIu64 ",\n", ws->act_pix);
        fprintf(jfp, "  \"units\": \"nm\",\n");
        fprintf(jfp, "  \"locations\": {\n");
    }

    for (int k = 0; k < CACAOSIM_WFSTAT_NB_LOC; k++)
    {
        double   w_mean2 = 0.0, w_std2 = 0.0;
        double   m_min = 1e30, m_max = -1e30;
        uint64_t nsort = 0;
        for (uint64_t i = 0; i < npix; i++)
        {
            if (ws->mask[i] && mean_f && std_f)
            {
                double mn = ws->sum_wf[k][i] / denom;
                double vr = ws->sum2_wf[k][i] / denom - mn * mn;
                double sd = sqrt((vr > 0.0) ? vr : 0.0);
                mean_f[i] = (float) mn;
                std_f[i]  = (float) sd;
                w_mean2 += ws->weights[i] * mn * mn;
                w_std2 += ws->weights[i] * sd * sd;
                m_min               = (mn < m_min) ? mn : m_min;
                m_max               = (mn > m_max) ? mn : m_max;
                ws->sortbuf[nsort++] = sd;
            }
            else if (mean_f && std_f)
            {
                mean_f[i] = 0.0f;
                std_f[i]  = 0.0f;
            }
        }
        snprintf(fpath, sizeof(fpath), "%s/wf_mean_%s.fits", out_dir, s_loc_keys[k]);
        cacaosim_mask_save_fits(fpath, mean_f, ws->nwf, ws->nwf, 1, NULL);
        snprintf(fpath, sizeof(fpath), "%s/wf_std_%s.fits", out_dir, s_loc_keys[k]);
        cacaosim_mask_save_fits(fpath, std_f, ws->nwf, ws->nwf, 1, NULL);
        if (ws->nsamp > 0)
        {
            snprintf(fpath, sizeof(fpath), "%s/wf_samples_%s.fits", out_dir, s_loc_keys[k]);
            cacaosim_mask_save_fits(fpath, ws->samp_wf[k], ws->nwf, ws->nwf,
                                    (uint32_t) ws->nsamp, NULL);
        }

        double sd_med = 0.0, sd_p95 = 0.0, sd_max = 0.0;
        if (nsort > 0)
        {
            qsort(ws->sortbuf, nsort, sizeof(double), cmp_dbl);
            sd_med = ws->sortbuf[nsort / 2];
            sd_p95 = ws->sortbuf[(nsort * 95) / 100];
            sd_max = ws->sortbuf[nsort - 1];
        }
        if (jfp)
        {
            write_loc_json(jfp, k, ws, denom, ws->sum_srms[k] / denom,
                           sqrt(ws->sum_svar[k] / denom), sqrt(w_mean2), m_max - m_min,
                           sqrt(w_std2), sd_med, sd_p95, sd_max);
        }
    }

    for (int e = 0; e < CACAOSIM_WFSTAT_NB_EXTRA; e++)
    {
        cacaosim_wfstat_extra_t *es = &ws->extras[e];
        if (es->active && ws->nsamp > 0)
        {
            snprintf(fpath, sizeof(fpath), "%s/%s_samples.fits", out_dir,
                     cacaosim_wfstat_extra_defs[e].key);
            cacaosim_mask_save_fits(fpath, es->cube, es->nx, es->ny, (uint32_t) ws->nsamp, NULL);
        }
    }

    /* Flush CSV time series before publishing wf_stats.json so pollers see complete artifacts */
    uint64_t wf_rows   = write_wf_timeseries_csv(ws, out_dir, dt_phys);
    uint64_t sr_rows   = write_strehl_timeseries_csv(ws, out_dir, dt_phys);
    uint64_t coro_rows = write_coro_light_timeseries_csv(ws, out_dir, dt_phys);
    uint64_t pert_rows = write_perturb_timeseries_csv(ws, out_dir, dt_phys);

    if (ws->clip_n > 0u)
    {
        if (ws->clip_wf_raw != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/wf_clip_raw.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->clip_wf_raw, ws->nwf, ws->nwf, ws->clip_n, NULL);
        }
        if (ws->clip_wf_final != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/wf_clip_final.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->clip_wf_final, ws->nwf, ws->nwf, ws->clip_n, NULL);
        }
        if (ws->clip_has_dm1 && ws->clip_dm1_opd != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/dm_clip_opd_stg1.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->clip_dm1_opd, ws->nwf, ws->nwf, ws->clip_n, NULL);
        }
        if (ws->clip_has_dm2 && ws->clip_dm2_opd != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/dm_clip_opd_stg2.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->clip_dm2_opd, ws->nwf, ws->nwf, ws->clip_n, NULL);
        }
        char ctmp[1280];
        snprintf(ctmp, sizeof(ctmp), "%s/.wf_clip_meta.json.tmp", out_dir);
        FILE *cfp = fopen(ctmp, "w");
        if (cfp != NULL)
        {
            fprintf(cfp, "{\n");
            fprintf(cfp, "  \"n_frames\": %u,\n", ws->clip_n);
            fprintf(cfp, "  \"nwf\": %u,\n", ws->nwf);
            fprintf(cfp, "  \"dt_phys_s\": %.8f,\n", dt_phys);
            fprintf(cfp, "  \"clip_start_frame\": %" PRIu64 ",\n", ws->clip_start);
            fprintf(cfp, "  \"has_dm1_opd\": %s,\n", ws->clip_has_dm1 ? "true" : "false");
            fprintf(cfp, "  \"has_dm2_opd\": %s,\n", ws->clip_has_dm2 ? "true" : "false");
            fprintf(cfp, "  \"frames\": [");
            for (uint32_t ci = 0; ci < ws->clip_n; ci++)
            {
                fprintf(cfp, "%s%" PRIu64, (ci > 0u) ? "," : "", ws->clip_frame[ci]);
            }
            fprintf(cfp, "],\n");
            fprintf(cfp, "  \"wfs2_cnt0\": [");
            for (uint32_t ci = 0; ci < ws->clip_n; ci++)
            {
                fprintf(cfp, "%s%" PRIu64, (ci > 0u) ? "," : "", ws->clip_wfs2_cnt0[ci]);
            }
            fprintf(cfp, "]\n}\n");
            fclose(cfp);
            snprintf(fpath, sizeof(fpath), "%s/wf_clip_meta.json", out_dir);
            (void) rename(ctmp, fpath);
        }
    }

    if (ws->full_n > 0u)
    {
        if (ws->full_wf_raw != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/wf_full_raw.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->full_wf_raw, ws->nwf, ws->nwf, ws->full_n, NULL);
        }
        if (ws->full_wf_final != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/wf_full_final.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->full_wf_final, ws->nwf, ws->nwf, ws->full_n, NULL);
        }
        if (ws->full_has_dm1 && ws->full_dm1_opd != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/dm_full_opd_stg1.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->full_dm1_opd, ws->nwf, ws->nwf, ws->full_n, NULL);
        }
        if (ws->full_has_dm2 && ws->full_dm2_opd != NULL)
        {
            snprintf(fpath, sizeof(fpath), "%s/dm_full_opd_stg2.fits", out_dir);
            cacaosim_mask_save_fits(fpath, ws->full_dm2_opd, ws->nwf, ws->nwf, ws->full_n, NULL);
        }
        char ftmp[1280];
        snprintf(ftmp, sizeof(ftmp), "%s/.wf_full_meta.json.tmp", out_dir);
        FILE *ffp = fopen(ftmp, "w");
        if (ffp != NULL)
        {
            fprintf(ffp, "{\n");
            fprintf(ffp, "  \"n_frames\": %u,\n", ws->full_n);
            fprintf(ffp, "  \"nwf\": %u,\n", ws->nwf);
            fprintf(ffp, "  \"dt_phys_s\": %.8f,\n", dt_phys);
            fprintf(ffp, "  \"full_step_frames\": %.6f,\n", ws->full_step);
            fprintf(ffp, "  \"has_dm1_opd\": %s,\n", ws->full_has_dm1 ? "true" : "false");
            fprintf(ffp, "  \"has_dm2_opd\": %s,\n", ws->full_has_dm2 ? "true" : "false");
            fprintf(ffp, "  \"frames\": [");
            for (uint32_t fi = 0; fi < ws->full_n; fi++)
            {
                fprintf(ffp, "%s%" PRIu64, (fi > 0u) ? "," : "", ws->full_frame[fi]);
            }
            fprintf(ffp, "],\n");
            fprintf(ffp, "  \"wfs2_cnt0\": [");
            for (uint32_t fi = 0; fi < ws->full_n; fi++)
            {
                fprintf(ffp, "%s%" PRIu64, (fi > 0u) ? "," : "", ws->full_wfs2_cnt0[fi]);
            }
            fprintf(ffp, "]\n}\n");
            fclose(ffp);
            snprintf(fpath, sizeof(fpath), "%s/wf_full_meta.json", out_dir);
            (void) rename(ftmp, fpath);
        }
    }

    int rc = -1;
    if (jfp)
    {
        fprintf(jfp, "  },\n");
        fprintf(jfp, "  \"timeseries_files\": {\n");
        fprintf(jfp, "    \"wf_rms_csv\": %s,\n",
                (wf_rows > 0) ? "\"wf_timeseries.csv\"" : "null");
        fprintf(jfp, "    \"wf_rms_rows\": %" PRIu64 ",\n", wf_rows);
        fprintf(jfp, "    \"strehl_csv\": %s,\n",
                (sr_rows > 0) ? "\"strehl_timeseries.csv\"" : "null");
        fprintf(jfp, "    \"strehl_rows\": %" PRIu64 ",\n", sr_rows);
        fprintf(jfp, "    \"lowfs_light_csv\": %s,\n",
                (coro_rows > 0) ? "\"lowfs_light_timeseries.csv\"" : "null");
        fprintf(jfp, "    \"lowfs_light_rows\": %" PRIu64 ",\n", coro_rows);
        fprintf(jfp, "    \"perturb_csv\": %s,\n",
                (pert_rows > 0) ? "\"perturb_timeseries.csv\"" : "null");
        fprintf(jfp, "    \"perturb_rows\": %" PRIu64 "\n", pert_rows);
        fprintf(jfp, "  },\n");
        if (ws->ctrl_active)
        {
            fprintf(jfp, "  \"control_modes\": {\n");
            fprintf(jfp, "    \"stg1_cm_modes\": %u,\n", ws->ctrl_raw_n_stg1);
            fprintf(jfp, "    \"stg2_cm_modes\": %u,\n", ws->ctrl_raw_n_stg2);
            fprintf(jfp, "    \"stg1_basis_rank\": %u,\n", ws->ctrl_n_stg1);
            fprintf(jfp, "    \"final_basis_rank\": %u\n", ws->ctrl_n_tot);
            fprintf(jfp, "  },\n");
        }
        write_samples_json(jfp, ws, dt_phys);
        fprintf(jfp, "}\n");
        fclose(jfp);
        snprintf(fpath, sizeof(fpath), "%s/wf_stats.json", out_dir);
        rc = (rename(jtmp, fpath) == 0) ? 0 : -1;
    }
    free(mean_f);
    free(std_f);
    return rc;
}

