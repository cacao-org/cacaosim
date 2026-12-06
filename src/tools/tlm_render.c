// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_render.c
 * @brief   Static background layout, OpenMP batch frame compositor & H.264 video pipeline
 */

#include "tools/tlm_internal.h"
#include "common/cacaosim_time.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define RAD2MAS 206264806.247

typedef struct
{
    const char *key;
    double      lam_um;
    double      pixscale_ld;
    double      fov_arcsec;
} tlm_band_t;

static const tlm_band_t k_bands[2] = {
    { "vis", 0.75, 2.20, 0.65 },
    { "nir", 1.65, 2.50, 1.35 },
};

static int tlm_search_left_d(const double *arr, int n, double val)
{
    int lo = 0, hi = n;
    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] < val)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

static int tlm_search_right_d(const double *arr, int n, double val)
{
    int lo = 0, hi = n;
    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] <= val)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

static int tlm_nearest_i64(const int64_t *arr, int n, int64_t val)
{
    int lo = 0, hi = n;
    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] < val)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    if (lo >= n)
    {
        lo = n - 1;
    }
    if (lo > 0 && llabs(arr[lo - 1] - val) < llabs(arr[lo] - val))
    {
        return lo - 1;
    }
    return lo;
}

static void tlm_fmt_sci(double val, char *out, size_t cap)
{
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%.2e", val);
    char *e = strstr(tmp, "e-0");
    if (e != NULL)
    {
        memmove(e + 2, e + 3, strlen(e + 3) + 1u);
    }
    e = strstr(tmp, "e+0");
    if (e != NULL)
    {
        memmove(e + 2, e + 3, strlen(e + 3) + 1u);
    }
    snprintf(out, cap, "%s", tmp);
}

static const char *tlm_basename_ptr(const char *path)
{
    const char *sl = strrchr(path, '/');
    return (sl != NULL && sl[1] != '\0') ? (sl + 1) : path;
}

static void tlm_compute_stats_d(const double *a, int n, double *mean, double *mn, double *mx)
{
    double s = 0.0, lo = a[0], hi = a[0];
    for (int i = 0; i < n; i++)
    {
        s += a[i];
        if (a[i] < lo)
        {
            lo = a[i];
        }
        if (a[i] > hi)
        {
            hi = a[i];
        }
    }
    *mean = s / (double) (n > 0 ? n : 1);
    *mn   = lo;
    *mx   = hi;
}

static void tlm_autoscale_raw_wfs(
    const float *data,
    size_t       n,
    double      *out_vmin,
    double      *out_vmax)
{
    double vmin = tlm_percentile_f32(data, n, 1.0, 0, 0);
    double vmax = tlm_percentile_f32(data, n, 99.5, 0, 0);
    if (!isfinite(vmin))
    {
        vmin = 0.0;
    }
    if (!isfinite(vmax) || vmax <= vmin + 1e-6)
    {
        double hi = tlm_percentile_f32(data, n, 100.0, 0, 0);
        vmax      = (isfinite(hi) && hi > vmin + 1e-6) ? hi : (vmin + 1.0);
    }
    *out_vmin = vmin;
    *out_vmax = vmax;
}

int tlm_render_video(const tlm_job_t *job, tlm_result_t *res)
{
    memset(res, 0, sizeof(*res));
    double t_wall0 = (double) cacaosim_now_ns() * 1e-9;

    char ff_path[1024];
    if (cs_video_find_ffmpeg(ff_path, sizeof(ff_path)) != 0)
    {
        fprintf(stderr, "[telemetry-video] ffmpeg binary not found\n");
        return -1;
    }

    /* 1. Read optional telemetry_manifest.json + optical .bench via libmilkcacaosim */
    double phys_time_s   = 10.0;
    double seeing_arcsec = 0.60;
    double fs_stg1       = 1000.0;
    double fs_stg2       = 2000.0;
    double psf_navg_d    = 20.0;
    double man_diam      = -1.0;
    double wfs_dark_adu  = -1.0;
    char   telem_mode[64] = "custom";

    char man_p[TLM_PATH_MAX + 64];
    snprintf(man_p, sizeof(man_p), "%s/telemetry_manifest.json", job->telem_dir);
    char *man_txt = tlm_read_text_file(man_p);
    if (man_txt != NULL)
    {
        (void) tlm_json_get_double(man_txt, "phys_time_s", &phys_time_s);
        (void) tlm_json_get_double(man_txt, "seeing_arcsec", &seeing_arcsec);
        (void) tlm_json_get_double(man_txt, "fs_stg1_hz", &fs_stg1);
        (void) tlm_json_get_double(man_txt, "fs_stg2_hz", &fs_stg2);
        (void) tlm_json_get_double(man_txt, "psf_navg", &psf_navg_d);
        (void) tlm_json_get_double(man_txt, "tel_diam_m", &man_diam);
        (void) tlm_json_get_double(man_txt, "wfs_dark_adu", &wfs_dark_adu);
        (void) tlm_json_get_str(man_txt, "mode", telem_mode, sizeof(telem_mode));
        free(man_txt);
    }
    if (wfs_dark_adu < 0.0)
    {
        char ro_p[TLM_PATH_MAX + 64];
        snprintf(ro_p, sizeof(ro_p), "%s/run_options.json", job->report_dir);
        char *ro_txt = tlm_read_text_file(ro_p);
        if (ro_txt != NULL)
        {
            (void) tlm_json_get_double(ro_txt, "wfs_dark_adu", &wfs_dark_adu);
            free(ro_txt);
        }
    }
    int    psf_navg   = (psf_navg_d >= 1.0) ? (int) llround(psf_navg_d) : 1;
    double nom_psf_hz = fs_stg2 / (double) psf_navg;

    cacaosim_bench_cfg_t bcfg;
    cacaosim_bench_cfg_defaults(&bcfg);
    bcfg.tel_diam_m = 8.2f;
    bcfg.master_hz  = (float) fs_stg2;
    bcfg.oversample = 4u;
    bcfg.nwf        = 256u;
    bcfg.pup_diam   = 0.9375f;
    bcfg.cobs       = 0.307f;
    bcfg.star_mag   = 8.0f;
    bcfg.wf_unit    = 1;
    bcfg.ref_lambda = 0.50f;

    char bench_p[TLM_PATH_MAX + 64];
    snprintf(bench_p, sizeof(bench_p), "%s/ao3k_scexao.bench", job->report_dir);
    char ebuf[256] = { 0 };
    if (access(bench_p, R_OK) == 0)
    {
        (void) cacaosim_bench_load_file(bench_p, &bcfg, ebuf, sizeof(ebuf));
    }
    else
    {
        snprintf(bench_p, sizeof(bench_p), "%s/../ao3k_scexao.bench", job->report_dir);
        if (access(bench_p, R_OK) == 0)
        {
            (void) cacaosim_bench_load_file(bench_p, &bcfg, ebuf, sizeof(ebuf));
        }
    }

    double tel_diam_m = (man_diam > 0.1) ? man_diam : (double) bcfg.tel_diam_m;
    double star_mag   = (double) bcfg.star_mag;
    double outer_hz   = (bcfg.master_hz > 1.0f) ? (double) bcfg.master_hz : fs_stg2;
    int    oversample = (bcfg.oversample >= 1u) ? (int) bcfg.oversample : 4;
    double internal_hz    = outer_hz * (double) oversample;
    double internal_dt_us = 1.0e6 / (internal_hz > 1.0 ? internal_hz : 1.0);

    /* 2. Open the 6 required streams */
    static const char *const k_req_names[6] = {
        "csim_wfs_nir", "csim_wfs_vis", "psf_vis_stg1",
        "psf_vis_final", "psf_nir_stg1", "psf_nir_final",
    };
    const double req_noms[6] = {
        fs_stg1, fs_stg2, nom_psf_hz, nom_psf_hz, nom_psf_hz, nom_psf_hz,
    };
    tlm_stream_t streams[6];
    memset(streams, 0, sizeof(streams));
    for (int i = 0; i < 6; i++)
    {
        if (tlm_stream_open(job->telem_dir, k_req_names[i], phys_time_s, req_noms[i],
                            &streams[i]) != 0)
        {
            fprintf(stderr, "[telemetry-video] Missing telemetry cube '%s' in %s\n", k_req_names[i],
                    job->telem_dir);
            for (int j = 0; j < i; j++)
            {
                tlm_stream_free(&streams[j]);
            }
            return -1;
        }
    }

    double t_min_avail = streams[0].t_phys_s[0];
    double t_max_avail = streams[0].t_phys_s[streams[0].n_frames - 1];
    for (int i = 1; i < 6; i++)
    {
        double a = streams[i].t_phys_s[0];
        double b = streams[i].t_phys_s[streams[i].n_frames - 1];
        if (a > t_min_avail)
        {
            t_min_avail = a;
        }
        if (b < t_max_avail)
        {
            t_max_avail = b;
        }
    }

    /* 3. Build synchronized physical clip time grid `t_grid[n_clip]` */
    const tlm_stream_t *w2         = &streams[1];
    double             *t_grid     = NULL;
    int64_t            *wfs2_c0    = NULL;
    int                 n_clip     = 0;
    double              t0_actual  = 0.0;
    double              t1_actual  = 0.0;
    double              actual_ms  = 0.0;
    double              dt_step_ms = 0.5;
    double              slowdown   = 1.0;
    const int           fps        = (job->fps > 0) ? job->fps : 30;

    if (job->realtime)
    {
        double span  = fmax(t_max_avail - t_min_avail, 1.0 / fmax(w2->rate_hz, 1.0));
        int    n_vid = (int) llround(span * (double) fps);
        if (n_vid < 2)
        {
            n_vid = 2;
        }
        int *sel = (int *) malloc((size_t) n_vid * sizeof(int));
        int  ns  = 0;
        /* Check wf_full_meta.json wfs2_cnt0 first */
        char fmp[TLM_PATH_MAX + 64];
        snprintf(fmp, sizeof(fmp), "%s/wf_full_meta.json", job->telem_dir);
        char *ftxt = tlm_read_text_file(fmp);
        if (ftxt == NULL)
        {
            snprintf(fmp, sizeof(fmp), "%s/wf_full_meta.json", job->report_dir);
            ftxt = tlm_read_text_file(fmp);
        }
        if (ftxt != NULL)
        {
            int64_t *fc0 = NULL;
            int      nf  = 0;
            if (tlm_json_get_i64_array(ftxt, "wfs2_cnt0", &fc0, &nf) == 0 && nf >= 2 &&
                fc0[0] > 0 && abs(nf - n_vid) <= (int) fmax(3.0, round(0.10 * (double) n_vid)))
            {
                free(sel);
                sel = (int *) malloc((size_t) nf * sizeof(int));
                for (int i = 0; i < nf; i++)
                {
                    int p = tlm_nearest_i64(w2->cnt0, w2->n_frames, fc0[i]);
                    if (w2->t_phys_s[p] >= t_min_avail - 1e-5 &&
                        w2->t_phys_s[p] <= t_max_avail + 1e-5)
                    {
                        sel[ns++] = p;
                    }
                }
            }
            free(fc0);
            free(ftxt);
        }
        if (ns < 2)
        {
            ns = n_vid;
            free(sel);
            sel = (int *) malloc((size_t) n_vid * sizeof(int));
            for (int i = 0; i < n_vid; i++)
            {
                double tt = t_min_avail +
                            (t_max_avail - t_min_avail) * ((double) i / (double) (n_vid - 1));
                int p = tlm_search_left_d(w2->t_phys_s, w2->n_frames, tt);
                if (p >= w2->n_frames)
                {
                    p = w2->n_frames - 1;
                }
                if (p > 0 && fabs(w2->t_phys_s[p - 1] - tt) < fabs(w2->t_phys_s[p] - tt))
                {
                    p--;
                }
                sel[i] = p;
            }
        }
        n_clip  = ns;
        t_grid  = (double *) malloc((size_t) n_clip * sizeof(double));
        wfs2_c0 = (int64_t *) malloc((size_t) n_clip * sizeof(int64_t));
        for (int i = 0; i < n_clip; i++)
        {
            t_grid[i]  = w2->t_phys_s[sel[i]];
            wfs2_c0[i] = w2->cnt0[sel[i]];
        }
        free(sel);
        t0_actual  = t_grid[0];
        t1_actual  = t_grid[n_clip - 1];
        actual_ms  = fmax((t1_actual - t0_actual) * 1000.0, 1000.0 / fmax(w2->rate_hz, 1.0));
        dt_step_ms = actual_ms / (double) (n_clip > 1 ? n_clip - 1 : 1);
        slowdown   = ((double) n_clip / (double) fps) / fmax(actual_ms * 1e-3, 1e-6);
    }
    else
    {
        double avail_span = fmax(t_max_avail - t_min_avail, 0.010);
        double dur_s      = fmin(fmax(job->duration_ms * 1e-3, 0.010), avail_span);
        double t_start    = job->t_start_req;
        /* Auto-anchor to recorded 2 kHz wf_clip window when --t-start was not explicitly passed,
         * so slow-mo videos always overlap wf_clip_raw.fits and keep the unified 5-panel Row 0. */
        if (!job->t_start_explicit)
        {
            char  cmp[TLM_PATH_MAX + 64];
            char *ctxt = NULL;
            snprintf(cmp, sizeof(cmp), "%s/wf_clip_meta.json", job->telem_dir);
            ctxt = tlm_read_text_file(cmp);
            if (ctxt == NULL)
            {
                snprintf(cmp, sizeof(cmp), "%s/wf_clip_meta.json", job->report_dir);
                ctxt = tlm_read_text_file(cmp);
            }
            if (ctxt != NULL)
            {
                double   dt_c  = 0.0005;
                int64_t *fr_c  = NULL;
                int      nf_c  = 0;
                (void) tlm_json_get_double(ctxt, "dt_phys_s", &dt_c);
                if (tlm_json_get_i64_array(ctxt, "frames", &fr_c, &nf_c) == 0 && nf_c >= 2 &&
                    dt_c > 1e-6)
                {
                    double tc0 = (double) fr_c[0] * dt_c;
                    double tc1 = (double) fr_c[nf_c - 1] * dt_c;
                    if (tc1 > tc0 + 1e-4 && tc0 <= t_max_avail - 1e-4 && tc1 >= t_min_avail + 1e-4)
                    {
                        t_start = fmax(tc0, t_min_avail);
                        if (t_start + dur_s > tc1 + 1e-4 && (tc1 - tc0) >= dur_s)
                        {
                            t_start = tc1 - dur_s;
                        }
                    }
                }
                free(fr_c);
                free(ctxt);
            }
        }
        if (t_start + dur_s > t_max_avail - 1e-6)
        {
            t_start = fmax(t_min_avail, 0.5 * (t_min_avail + t_max_avail - dur_s));
        }
        t_start      = fmax(t_start, t_min_avail);
        double t_end = fmin(t_max_avail, t_start + dur_s);
        int    i0    = tlm_search_left_d(w2->t_phys_s, w2->n_frames, t_start - 1e-7);
        int    i1    = tlm_search_right_d(w2->t_phys_s, w2->n_frames, t_end + 1e-7);
        if (i0 >= w2->n_frames - 1)
        {
            i0 = (w2->n_frames >= 2) ? (w2->n_frames - 2) : 0;
        }
        if (i1 < i0 + 2)
        {
            i1 = i0 + 2;
        }
        if (i1 > w2->n_frames)
        {
            i1 = w2->n_frames;
        }
        n_clip  = i1 - i0;
        t_grid  = (double *) malloc((size_t) n_clip * sizeof(double));
        wfs2_c0 = (int64_t *) malloc((size_t) n_clip * sizeof(int64_t));
        for (int i = 0; i < n_clip; i++)
        {
            t_grid[i]  = w2->t_phys_s[i0 + i];
            wfs2_c0[i] = w2->cnt0[i0 + i];
        }
        t0_actual  = t_grid[0];
        t1_actual  = t_grid[n_clip - 1];
        dt_step_ms = 1000.0 / fmax(w2->rate_hz, 1.0);
        actual_ms  = fmax((t1_actual - t0_actual) * 1000.0, dt_step_ms);
        slowdown   = (1000.0 / dt_step_ms) / (double) fps;
    }

    /* 4. Slice all 6 required streams at `t_grid` */
    tlm_cube_t cubes[6];
    int       *map_idx[6] = { 0 };
    int       *abs_idx[6] = { 0 };
    double     rates[6];
    for (int i = 0; i < 6; i++)
    {
        rates[i] = streams[i].rate_hz;
        if (tlm_stream_slice_at_times(&streams[i], t_grid, n_clip, &cubes[i], &map_idx[i],
                                      &abs_idx[i]) != 0)
        {
            fprintf(stderr, "[telemetry-video] Failed slicing stream '%s'\n", k_req_names[i]);
            return -1;
        }
        tlm_stream_free(&streams[i]);
    }

    /* 5. Load optional Row-0 WF & DM panels */
    tlm_wf_suite_t wf_suite;
    tlm_load_wf_and_dm_panels(job->telem_dir, job->report_dir, &bcfg, tel_diam_m, phys_time_s,
                              fs_stg1, fs_stg2, t_grid, wfs2_c0, n_clip, job->realtime, &wf_suite);

    /* 6. WFS Ref-Sub & stats (prefer recorded aolN_imWFS2 if logged, else dark-sub ref-sub) */
    char calib1[TLM_PATH_MAX + 64], calib2[TLM_PATH_MAX + 64];
    snprintf(calib1, sizeof(calib1), "%s/calib_stg1", job->telem_dir);
    snprintf(calib2, sizeof(calib2), "%s/calib_stg2", job->telem_dir);
    tlm_cube_t wfs1_sig = { 0 }, wfs2_sig = { 0 }, s1_disp = { 0 }, s2_disp = { 0 };
    int       *map_s1 = NULL;
    int       *map_s2 = NULL;
    if (tlm_discover_and_slice(job->telem_dir, "aol1_imWFS2", phys_time_s, fs_stg1, t_grid, n_clip,
                               &wfs1_sig, &map_s1, NULL) != 0 ||
        wfs1_sig.nx != cubes[0].nx || wfs1_sig.ny != cubes[0].ny)
    {
        tlm_cube_free(&wfs1_sig);
        free(map_s1);
        map_s1 = NULL;
        tlm_compute_wfs_refsub(&cubes[0], calib1, wfs_dark_adu, &wfs1_sig);
    }
    if (tlm_discover_and_slice(job->telem_dir, "aol2_imWFS2", phys_time_s, fs_stg2, t_grid, n_clip,
                               &wfs2_sig, &map_s2, NULL) != 0 ||
        wfs2_sig.nx != cubes[1].nx || wfs2_sig.ny != cubes[1].ny)
    {
        tlm_cube_free(&wfs2_sig);
        free(map_s2);
        map_s2 = NULL;
        tlm_compute_wfs_refsub(&cubes[1], calib2, wfs_dark_adu, &wfs2_sig);
    }
    double s1_lim = 1.0, s2_lim = 1.0;
    char   s1_exp[32], s2_exp[32];
    tlm_scale_wfs_refsub(&wfs1_sig, 99.0, &s1_disp, &s1_lim, s1_exp, sizeof(s1_exp));
    tlm_scale_wfs_refsub(&wfs2_sig, 99.0, &s2_disp, &s2_lim, s2_exp, sizeof(s2_exp));

    double w1_vmin = 0.0, w1_vmax = 1.0;
    double w2_vmin = 0.0, w2_vmax = 1.0;
    tlm_autoscale_raw_wfs(cubes[0].data,
                          (size_t) cubes[0].n * (size_t) cubes[0].nx * (size_t) cubes[0].ny,
                          &w1_vmin, &w1_vmax);
    tlm_autoscale_raw_wfs(cubes[1].data,
                          (size_t) cubes[1].n * (size_t) cubes[1].nx * (size_t) cubes[1].ny,
                          &w2_vmin, &w2_vmax);

    double *w1_sum = (double *) calloc((size_t) cubes[0].n, sizeof(double));
    double *w1_max = (double *) calloc((size_t) cubes[0].n, sizeof(double));
    double *s1_rms = (double *) calloc((size_t) wfs1_sig.n, sizeof(double));
    size_t  w1_px  = (size_t) cubes[0].nx * (size_t) cubes[0].ny;
    for (int f = 0; f < cubes[0].n; f++)
    {
        const float *r0 = cubes[0].data + (size_t) f * w1_px;
        double       sm = 0.0, mx = 0.0;
        for (size_t p = 0; p < w1_px; p++)
        {
            sm += r0[p];
            if (r0[p] > mx)
            {
                mx = r0[p];
            }
        }
        w1_sum[f] = sm * 1e-3;
        w1_max[f] = mx;
    }
    for (int f = 0; f < wfs1_sig.n; f++)
    {
        const float *sg = wfs1_sig.data + (size_t) f * w1_px;
        double       s2 = 0.0;
        for (size_t p = 0; p < w1_px; p++)
        {
            s2 += (double) sg[p] * (double) sg[p];
        }
        s1_rms[f] = sqrt(s2 / (double) w1_px);
    }

    double *w2_sum = (double *) calloc((size_t) cubes[1].n, sizeof(double));
    double *w2_max = (double *) calloc((size_t) cubes[1].n, sizeof(double));
    double *s2_rms = (double *) calloc((size_t) wfs2_sig.n, sizeof(double));
    size_t  w2_px  = (size_t) cubes[1].nx * (size_t) cubes[1].ny;
    for (int f = 0; f < cubes[1].n; f++)
    {
        const float *r0 = cubes[1].data + (size_t) f * w2_px;
        double       sm = 0.0, mx = 0.0;
        for (size_t p = 0; p < w2_px; p++)
        {
            sm += r0[p];
            if (r0[p] > mx)
            {
                mx = r0[p];
            }
        }
        w2_sum[f] = sm * 1e-3;
        w2_max[f] = mx;
    }
    for (int f = 0; f < wfs2_sig.n; f++)
    {
        const float *sg = wfs2_sig.data + (size_t) f * w2_px;
        double       s2 = 0.0;
        for (size_t p = 0; p < w2_px; p++)
        {
            s2 += (double) sg[p] * (double) sg[p];
        }
        s2_rms[f] = sqrt(s2 / (double) w2_px);
    }
    tlm_cube_free(&wfs1_sig);
    tlm_cube_free(&wfs2_sig);

    /* 7. PSF Strehl normalization, core Strehl & log10 ROI crops */
    tlm_cube_t psf_log[4];
    double     psf_half_as[4];
    double     psf_ld_as[4];
    double    *psf_sr_t[4];
    for (int pi = 0; pi < 4; pi++)
    {
        int         bi   = pi / 2;
        const char *skey = (pi % 2 == 0) ? "stg1" : "final";
        tlm_cube_t  sr_full;
        tlm_normalize_psf_to_strehl(&cubes[2 + pi], job->report_dir, k_bands[bi].key, skey, 100.0,
                                    &sr_full);
        double ld_mas     = (k_bands[bi].lam_um * 1e-6 / tel_diam_m) * RAD2MAS;
        double pix_arcsec = (ld_mas / k_bands[bi].pixscale_ld) / 1000.0;
        psf_ld_as[pi]     = ld_mas / 1000.0;

        int c0 = sr_full.nx / 2;
        int hw = (int) llround(k_bands[bi].fov_arcsec / pix_arcsec);
        if (hw > c0)
        {
            hw = c0;
        }
        if (hw < 4)
        {
            hw = 4;
        }
        psf_half_as[pi] = (double) hw * pix_arcsec;
        int    cw       = 2 * hw;
        size_t cpix     = (size_t) cw * (size_t) cw;
        float *crop     = (float *) malloc((size_t) sr_full.n * cpix * sizeof(float));
        double *pk_u    = (double *) calloc((size_t) sr_full.n, sizeof(double));
        size_t  fpix    = (size_t) sr_full.nx * (size_t) sr_full.ny;

#pragma omp parallel for schedule(static)
        for (int f = 0; f < sr_full.n; f++)
        {
            const float *src = sr_full.data + (size_t) f * fpix;
            float       *dst = crop + (size_t) f * cpix;
            double       pk  = 0.0;
            for (int y = 0; y < sr_full.ny; y++)
            {
                for (int x = 0; x < sr_full.nx; x++)
                {
                    if (hypot((double) (x - c0), (double) (y - c0)) <= 16.0)
                    {
                        double v = (double) src[(size_t) y * (size_t) sr_full.nx + (size_t) x];
                        if (v > pk)
                        {
                            pk = v;
                        }
                    }
                }
            }
            pk_u[f] = pk * 100.0;
            for (int cy = 0; cy < cw; cy++)
            {
                for (int cx = 0; cx < cw; cx++)
                {
                    float v = src[(size_t) (c0 - hw + cy) * (size_t) sr_full.nx +
                                  (size_t) (c0 - hw + cx)];
                    if (v < 1e-6f)
                    {
                        v = 1e-6f;
                    }
                    if (v > 1e-1f)
                    {
                        v = 1e-1f;
                    }
                    dst[(size_t) cy * (size_t) cw + (size_t) cx] = log10f(v);
                }
            }
        }
        psf_sr_t[pi] = (double *) malloc((size_t) n_clip * sizeof(double));
        for (int k = 0; k < n_clip; k++)
        {
            psf_sr_t[pi][k] = pk_u[map_idx[2 + pi][k]];
        }
        free(pk_u);
        tlm_cube_free(&sr_full);
        psf_log[pi].data = crop;
        psf_log[pi].n    = cubes[2 + pi].n;
        psf_log[pi].nx   = cw;
        psf_log[pi].ny   = cw;
    }

    /* 8. WFE time-series (wf_timeseries.csv or modal fallback) */
    double *wfe_stg1  = (double *) calloc((size_t) n_clip, sizeof(double));
    double *wfe_final = (double *) calloc((size_t) n_clip, sizeof(double));
    char    csv_p[TLM_PATH_MAX + 64];
    snprintf(csv_p, sizeof(csv_p), "%s/wf_timeseries.csv", job->report_dir);
    int wfe_is_pupil =
        (tlm_load_wf_timeseries_csv(csv_p, t_grid, n_clip, wfe_stg1, wfe_final) == 0);
    if (!wfe_is_pupil)
    {
        const char  *mnames[2] = { "aol1_modevalWFS", "aol2_modevalWFS" };
        const double mfs[2]    = { fs_stg1, fs_stg2 };
        double      *mdst[2]   = { wfe_stg1, wfe_final };
        for (int m = 0; m < 2; m++)
        {
            tlm_cube_t mc;
            int       *mm = NULL;
            if (tlm_discover_and_slice(job->telem_dir, mnames[m], phys_time_s, mfs[m], t_grid,
                                       n_clip, &mc, &mm, NULL) == 0)
            {
                size_t nm = (size_t) mc.nx * (size_t) mc.ny;
                double *r = (double *) calloc((size_t) mc.n, sizeof(double));
                for (int f = 0; f < mc.n; f++)
                {
                    const float *v  = mc.data + (size_t) f * nm;
                    double       s2 = 0.0;
                    for (size_t j = 0; j < nm; j++)
                    {
                        s2 += (double) v[j] * (double) v[j];
                    }
                    r[f] = sqrt(s2) * 1000.0;
                }
                for (int k = 0; k < n_clip; k++)
                {
                    mdst[m][k] = r[mm[k]];
                }
                free(r);
                free(mm);
                tlm_cube_free(&mc);
            }
        }
    }

    /* 8b. Load live atmospheric wind-layer, gust, regime & Non-Atm (petaling + vib) telemetry */
    tlm_wind_ctx_t wctx;
    tlm_wind_load(job->telem_dir, job->report_dir, seeing_arcsec, t0_actual, t1_actual, &wctx);

    /* 9. Pre-render static background canvas ONCE — unified 5-column Template 1A grid */
    int has_r0 = (wf_suite.n_panels > 0);
    int W      = 1760;
    int H      = has_r0 ? 1240 : 940;

    cs_raster_t bg;
    if (cs_ras_init(&bg, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        tlm_wind_free(&wctx);
        return -1;
    }

    /* Sleek compact top header bar (y = 0 .. 46) */
    cs_ras_fill_rect(&bg, 0, 0, W, 46, cs_rgb(248u, 250u, 252u));
    cs_ras_fill_rect(&bg, 0, 45, W, 1, cs_rgb(203u, 213u, 225u));
    char fig_title[256];
    if (job->realtime)
    {
        snprintf(fig_title, sizeof(fig_title),
                 "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Full-Duration Real-Time Telemetry "
                 "(Seeing %.2f\", m = %.1f)",
                 tel_diam_m, seeing_arcsec, star_mag);
    }
    else
    {
        snprintf(fig_title, sizeof(fig_title),
                 "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Short-Timescale %.1fx Slow-Mo "
                 "(Seeing %.2f\", m = %.1f)",
                 tel_diam_m, slowdown, seeing_arcsec, star_mag);
    }
    cs_ras_draw_text(&bg, 18, 15, CS_FONT_SANS_BOLD, 15, cs_rgb(15u, 23u, 42u), CS_ALIGN_LEFT,
                     fig_title);

    /* Unified 5-column geometry (sq = 256 px, col_pitch = 340 px, Col 4 = Wind & Non-Atm) */
    const int x0        = 58;
    const int col_pitch = 340;
    const int sq_size   = 256;
    const int row_pitch = 302;
    const int col4_x    = 1412;
    const int col4_w    = 332;
    int       row_top   = 70;

    cs_axes_t ax_r0[TLM_MAX_WF_PANELS];
    if (has_r0)
    {
        int np    = wf_suite.n_panels;
        int r0_x0 = (np == 5) ? x0 : (x0 + ((5 - np) * col_pitch) / 2);
        for (int i = 0; i < np; i++)
        {
            const tlm_wf_panel_t *pn   = &wf_suite.panels[i];
            int                   ax_x = r0_x0 + i * col_pitch;
            cs_ax_init(&ax_r0[i], ax_x, row_top, sq_size, sq_size, -wf_suite.half_m,
                       wf_suite.half_m, -wf_suite.half_m, wf_suite.half_m);
            ax_r0[i].show_grid   = 0;
            ax_r0[i].show_yticks = (i == 0) ? 1 : 0;
            ax_r0[i].n_xticks    = 3;
            ax_r0[i].xticks[0]   = -wf_suite.half_m;
            ax_r0[i].xticks[1]   = 0.0;
            ax_r0[i].xticks[2]   = wf_suite.half_m;
            ax_r0[i].n_yticks    = 3;
            ax_r0[i].yticks[0]   = -wf_suite.half_m;
            ax_r0[i].yticks[1]   = 0.0;
            ax_r0[i].yticks[2]   = wf_suite.half_m;
            ax_r0[i].title_px    = 12;
            ax_r0[i].tick_px     = 10;
            ax_r0[i].label_px    = 11;

            int  use_um = (pn->vlim >= 1000.0);
            char short_t[128];
            const char *base_t = pn->title;
            if (strcmp(pn->key, "wf_in") == 0)        { base_t = "Incoming Pupil WF"; }
            else if (strcmp(pn->key, "wf_psol") == 0) { base_t = "PSOL Recon. WF"; }
            else if (strcmp(pn->key, "wf_diff") == 0) { base_t = "Diff: In \xE2\x88\x92 PSOL"; }
            else if (strcmp(pn->key, "dm1") == 0)     { base_t = "Stg 1 DM1 Shape"; }
            else if (strcmp(pn->key, "dm2") == 0)     { base_t = "Stg 2 DM2 Shape"; }
            else if (strcmp(pn->key, "wf_res") == 0)  { base_t = "Final Residual WF"; }
            snprintf(short_t, sizeof(short_t), "%s [%s]", base_t, use_um ? "\xC2\xB5m" : "nm");

            cs_ax_draw_frame(&bg, &ax_r0[i], short_t, NULL, (i == 0) ? "y [m]" : NULL);

            double      cbt[3] = { -pn->vlim, 0.0, pn->vlim };
            char        cl0[16], cl2[16];
            if (use_um)
            {
                snprintf(cl0, sizeof(cl0), "-%.1f", pn->vlim * 1e-3);
                snprintf(cl2, sizeof(cl2), "+%.1f", pn->vlim * 1e-3);
            }
            else
            {
                snprintf(cl0, sizeof(cl0), "-%.0f", pn->vlim);
                snprintf(cl2, sizeof(cl2), "+%.0f", pn->vlim);
            }
            const char *cbl[3] = { cl0, "0", cl2 };
            cs_ax_draw_colorbar(&bg, &ax_r0[i], 4, 9, (float) -pn->vlim, (float) pn->vlim,
                                CS_CMAP_RDBU_R, NULL, cbt, cbl, 3);
        }
        row_top += row_pitch;
    }

    /* Row WFS (Cols 0..3) + Col 4 Wind Velocity Radar */
    const int row1_y = row_top;
    cs_axes_t ax_wfs[4];
    char      wfs_titles[4][128];
    snprintf(wfs_titles[0], sizeof(wfs_titles[0]), "Stg 1 Raw PyWFS [ADU]");
    snprintf(wfs_titles[1], sizeof(wfs_titles[1]), "Stg 1 Ref-Sub [%s]", s1_exp);
    snprintf(wfs_titles[2], sizeof(wfs_titles[2]), "Stg 2 Raw PyWFS [ADU]");
    snprintf(wfs_titles[3], sizeof(wfs_titles[3]), "Stg 2 Ref-Sub [%s]", s2_exp);

    const cs_cmap_t wfs_cmaps[4] = { CS_CMAP_MAGMA, CS_CMAP_RDBU_R, CS_CMAP_MAGMA, CS_CMAP_RDBU_R };
    const float     wfs_vmin[4]  = { (float) w1_vmin, (float) -s1_lim, (float) w2_vmin,
                                     (float) -s2_lim };
    const float     wfs_vmax[4]  = { (float) w1_vmax, (float) s1_lim, (float) w2_vmax,
                                     (float) s2_lim };
    const int       wfs_nx[4]    = { cubes[0].nx, cubes[0].nx, cubes[1].nx, cubes[1].nx };

    for (int c = 0; c < 4; c++)
    {
        cs_ax_init(&ax_wfs[c], x0 + c * col_pitch, row_top, sq_size, sq_size, 0.0,
                   (double) wfs_nx[c], 0.0, (double) wfs_nx[c]);
        ax_wfs[c].show_grid   = 0;
        ax_wfs[c].show_yticks = (c == 0) ? 1 : 0;
        ax_wfs[c].n_xticks    = 3;
        ax_wfs[c].xticks[0]   = 0.0;
        ax_wfs[c].xticks[1]   = 0.5 * (double) wfs_nx[c];
        ax_wfs[c].xticks[2]   = (double) wfs_nx[c];
        ax_wfs[c].n_yticks    = 3;
        ax_wfs[c].yticks[0]   = 0.0;
        ax_wfs[c].yticks[1]   = 0.5 * (double) wfs_nx[c];
        ax_wfs[c].yticks[2]   = (double) wfs_nx[c];
        ax_wfs[c].title_px    = 12;
        ax_wfs[c].tick_px     = 10;
        ax_wfs[c].label_px    = 11;
        cs_ax_draw_frame(&bg, &ax_wfs[c], wfs_titles[c], NULL, (c == 0) ? "y [pix]" : NULL);

        double      cbt[3] = { (double) wfs_vmin[c], 0.5 * ((double) wfs_vmin[c] + (double) wfs_vmax[c]),
                               (double) wfs_vmax[c] };
        char        cl0[16], cl1[16], cl2[16];
        if (c == 0 || c == 2)
        {
            snprintf(cl0, sizeof(cl0), "%.0f", cbt[0]);
            snprintf(cl1, sizeof(cl1), "%.0f", cbt[1]);
            snprintf(cl2, sizeof(cl2), "%.0f", cbt[2]);
        }
        else
        {
            double lim = fabs((double) wfs_vmax[c]);
            if (lim >= 10.0)
            {
                snprintf(cl0, sizeof(cl0), "-%.0f", lim);
                snprintf(cl2, sizeof(cl2), "+%.0f", lim);
            }
            else
            {
                snprintf(cl0, sizeof(cl0), "-%.1f", lim);
                snprintf(cl2, sizeof(cl2), "+%.1f", lim);
            }
            snprintf(cl1, sizeof(cl1), "0");
        }
        const char *cbl[3] = { cl0, cl1, cl2 };
        cs_ax_draw_colorbar(&bg, &ax_wfs[c], 4, 9, wfs_vmin[c], wfs_vmax[c], wfs_cmaps[c], NULL,
                            cbt, cbl, 3);
    }
    /* Title for Row 1, Col 4: Live Wind Velocity Radar */
    cs_ras_draw_text(&bg, col4_x + col4_w / 2, row1_y - 18, CS_FONT_SANS_BOLD, 12,
                     cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER, "Live Wind Velocity (vx, vy) [m/s]");
    row_top += row_pitch;

    /* Row PSF (Cols 0..3) + Col 4 Layer Profile & Non-Atm WF (Template 1A) */
    const int row2_y = row_top;
    cs_axes_t ax_psf[4];
    char      psf_titles[4][128];
    snprintf(psf_titles[0], sizeof(psf_titles[0]), "Vis 0.75\xC2\xB5m Post-AO3k [log10]");
    snprintf(psf_titles[1], sizeof(psf_titles[1]), "Vis 0.75\xC2\xB5m Final [log10]");
    snprintf(psf_titles[2], sizeof(psf_titles[2]), "H 1.65\xC2\xB5m Post-AO3k [log10]");
    snprintf(psf_titles[3], sizeof(psf_titles[3]), "H 1.65\xC2\xB5m Final [log10]");

    static const double      k_psf_ticks[3] = { -6.0, -3.0, -1.0 };
    static const char *const k_psf_lbls[3]  = {
        "10\xE2\x81\xBB\xE2\x81\xB6",
        "10\xE2\x81\xBB\xC2\xB3",
        "10\xE2\x81\xBB\xC2\xB9",
    };

    for (int c = 0; c < 4; c++)
    {
        cs_ax_init(&ax_psf[c], x0 + c * col_pitch, row_top, sq_size, sq_size, -psf_half_as[c],
                   psf_half_as[c], -psf_half_as[c], psf_half_as[c]);
        ax_psf[c].show_grid   = 0;
        ax_psf[c].show_yticks = (c == 0) ? 1 : 0;
        ax_psf[c].n_xticks    = 3;
        ax_psf[c].xticks[0]   = -psf_half_as[c];
        ax_psf[c].xticks[1]   = 0.0;
        ax_psf[c].xticks[2]   = psf_half_as[c];
        ax_psf[c].n_yticks    = 3;
        ax_psf[c].yticks[0]   = -psf_half_as[c];
        ax_psf[c].yticks[1]   = 0.0;
        ax_psf[c].yticks[2]   = psf_half_as[c];
        ax_psf[c].title_px    = 12;
        ax_psf[c].tick_px     = 10;
        ax_psf[c].label_px    = 11;
        cs_ax_draw_frame(&bg, &ax_psf[c], psf_titles[c], NULL, (c == 0) ? "\xCE\x94" "Dec [\"]" : NULL);
        cs_ax_draw_colorbar(&bg, &ax_psf[c], 4, 9, -6.0f, -1.0f, CS_CMAP_INFERNO, NULL, k_psf_ticks,
                            k_psf_lbls, 3);
    }
    /* Title for Row 2, Col 4: Layer Profile + Non-Atm WF (Petal + Vib) */
    cs_ras_draw_text(&bg, col4_x + col4_w / 2, row2_y - 18, CS_FONT_SANS_BOLD, 12,
                     cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER,
                     "Layer Profile + Non-Atm WF");
    row_top += row_pitch;

    /* Row Strip Charts (WFE left, Strehl right — full 5-column width w/ amber gust bands!) */
    int     x_is_sec = (job->realtime || actual_ms > 1000.0);
    double *x_ts     = (double *) malloc((size_t) n_clip * sizeof(double));
    for (int k = 0; k < n_clip; k++)
    {
        x_ts[k] = x_is_sec ? t_grid[k] : ((t_grid[k] - t0_actual) * 1000.0);
    }
    double x_lim0 = x_is_sec ? x_ts[0] : 0.0;
    double x_lim1 = fmax(x_ts[n_clip - 1], x_lim0 + (x_is_sec ? 0.01 : 1.0));
    char   x_lbl[128];
    if (x_is_sec)
    {
        snprintf(x_lbl, sizeof(x_lbl),
                 wctx.has_perturb
                     ? "Physical Simulation Time t [s]   (amber bands = wind gusts)"
                     : "Physical Simulation Time t [s]");
    }
    else
    {
        snprintf(x_lbl, sizeof(x_lbl), "Window Time Offset \xCE\x94t [ms] (t0 = %.3f s)", t0_actual);
    }

    int ts_h     = H - row_top - 46;
    if (ts_h < 120)
    {
        ts_h = 120;
    }
    int ts_gap   = 66;
    int ts_left  = x0;
    int ts_right = col4_x + col4_w;
    int ts_w     = (ts_right - ts_left - ts_gap) / 2;

    double wfe_max = 145.0;
    for (int k = 0; k < n_clip; k++)
    {
        if (wfe_stg1[k] * 1.25 > wfe_max)
        {
            wfe_max = wfe_stg1[k] * 1.25;
        }
        if (wfe_final[k] * 1.25 > wfe_max)
        {
            wfe_max = wfe_final[k] * 1.25;
        }
    }
    if (wfe_max > 250.0)
    {
        wfe_max = 250.0;
    }
    cs_axes_t ax_wfe;
    cs_ax_init(&ax_wfe, ts_left, row_top, ts_w, ts_h, x_lim0, x_lim1, 0.0, wfe_max);
    ax_wfe.title_px = 12;
    char wfe_t[128];
    snprintf(wfe_t, sizeof(wfe_t), "%s (%.3f .. %.3f s)",
             wfe_is_pupil ? "Closed-Loop Residual Pupil RMS WFE" : "Sensed Modal Residual Norm",
             t0_actual, t1_actual);
    cs_ax_draw_frame(&bg, &ax_wfe, wfe_t, x_lbl,
                     wfe_is_pupil ? "Residual WFE [nm]" : "Modal Residual [nm]");
    tlm_wind_draw_strip_decor(&bg, &ax_wfe, &wctx, t0_actual, t1_actual, x_is_sec);
    cs_ax_plot_line(&bg, &ax_wfe, x_ts, wfe_stg1, n_clip, 1.7f, cs_rgb(249u, 115u, 22u), 0);
    cs_ax_plot_line(&bg, &ax_wfe, x_ts, wfe_final, n_clip, 1.9f, cs_rgb(29u, 78u, 216u), 0);
    if (wfe_is_pupil)
    {
        cs_ax_hline(&bg, &ax_wfe, 119.37, 1.1f, cs_rgba(100u, 116u, 139u, 190u), 1);
    }
    cs_ax_draw_spines(&bg, &ax_wfe);
    cs_leg_item_t leg_wfe[3] = {
        { "Post-AO3k (Stg 1)", cs_rgb(249u, 115u, 22u), 0, 0 },
        { "Post-SCExAO (Final)", cs_rgb(29u, 78u, 216u), 0, 0 },
        { "1 rad @ 0.75 \xC2\xB5m", cs_rgb(100u, 116u, 139u), 1, 0 },
    };

    double sr_max = 50.0, sr_min = 100.0;
    for (int pi = 0; pi < 4; pi++)
    {
        for (int k = 0; k < n_clip; k++)
        {
            if (psf_sr_t[pi][k] * 1.18 > sr_max)
            {
                sr_max = psf_sr_t[pi][k] * 1.18;
            }
            if (psf_sr_t[pi][k] < sr_min)
            {
                sr_min = psf_sr_t[pi][k];
            }
        }
    }
    if (sr_max > 112.0)
    {
        sr_max = 112.0;
    }
    cs_axes_t ax_sr;
    cs_ax_init(&ax_sr, ts_left + ts_w + ts_gap, row_top, ts_w, ts_h, x_lim0, x_lim1, 0.0, sr_max);
    ax_sr.title_px = 12;
    if (sr_max > 95.0)
    {
        ax_sr.n_yticks = 6;
        for (int i = 0; i < 6; i++)
        {
            ax_sr.yticks[i] = (double) (i * 20);
        }
    }
    cs_ax_draw_frame(&bg, &ax_sr,
                     "Instantaneous Peak Strehl Ratio (Vis 0.75 \xC2\xB5m & H-Band 1.65 \xC2\xB5m)",
                     x_lbl, "Short-Exp Strehl [%]");
    tlm_wind_draw_strip_decor(&bg, &ax_sr, &wctx, t0_actual, t1_actual, x_is_sec);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[0], n_clip, 1.3f, cs_rgba(2u, 132u, 199u, 210u), 1);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[1], n_clip, 1.9f, cs_rgb(29u, 78u, 216u), 0);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[2], n_clip, 1.3f,
                    cs_rgba(245u, 158u, 11u, 210u), 1);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[3], n_clip, 1.9f, cs_rgb(220u, 38u, 38u), 0);
    cs_ax_draw_spines(&bg, &ax_sr);
    cs_leg_item_t leg_sr[4] = {
        { "Vis Stg 1", cs_rgb(2u, 132u, 199u), 1, 0 },
        { "Vis Final", cs_rgb(29u, 78u, 216u), 0, 0 },
        { "H Stg 1", cs_rgb(245u, 158u, 11u), 1, 0 },
        { "H Final", cs_rgb(220u, 38u, 38u), 0, 0 },
    };
    cs_leg_loc_t sr_leg_loc = CS_LEG_LOWER_RIGHT;
    (void) sr_min;

    static const cs_leg_item_t k_psf_leg[2] = {
        { "30 \xCE\xBB/D", { 0u, 255u, 255u, 255u }, 1, 0 },
        { "23 \xCE\xBB/D", { 50u, 255u, 50u, 255u }, 1, 0 },
    };

    /* 10. Parallel OpenMP batch frame rendering -> ordered planar YUV420p pipe */
    char tmp_mp4[TLM_PATH_MAX + 16];
    snprintf(tmp_mp4, sizeof(tmp_mp4), "%s.tmp.mp4", job->out_mp4);
    cs_video_writer_t *vw = cs_video_open(tmp_mp4, W, H, (double) fps, 24, "superfast", 16);
    if (vw == NULL)
    {
        fprintf(stderr, "[telemetry-video] Failed to launch ffmpeg\n");
        cs_ras_free(&bg);
        tlm_wind_free(&wctx);
        return -1;
    }

    const int    poster_k = n_clip / 2;
    const int    batch    = 32;
    const size_t yuv_sz   = (size_t) W * (size_t) H * 3u / 2u;
    uint8_t     *yuv_blk  = (uint8_t *) malloc((size_t) batch * yuv_sz);
    int          werr     = 0;
    const double trail_s  = job->realtime ? 1.50 : fmax(0.05, actual_ms * 1e-3 * 0.75);

    const cs_rgba_t bad_opd = cs_rgb(20u, 24u, 32u);
    const cs_rgba_t bad_blk = cs_rgb(0u, 0u, 0u);

    for (int base = 0; base < n_clip && !werr; base += batch)
    {
        int cnt = (base + batch <= n_clip) ? batch : (n_clip - base);
#pragma omp parallel for schedule(static)
        for (int bi = 0; bi < cnt; bi++)
        {
            int         k = base + bi;
            cs_raster_t fr = { 0 };
            if (cs_ras_copy(&fr, &bg) != 0)
            {
                continue;
            }

            /* Evaluate live wind, gust, regime & Non-Atm (petaling + vibration) state */
            double           t_cur = t_grid[k];
            double           x_cur = x_ts[k];
            double           dt_ms = (t_cur - t0_actual) * 1000.0;
            tlm_wind_state_t wst;
            tlm_wind_eval(&wctx, t_cur, &wst);

            /* Top-right dynamic header status pills (right-aligned from x = 1744) */
            int rx = W - 16;
            /* 1. Wind / Gust pill */
            char wpill[32];
            int  is_g = (wst.burst_env > 0.15);
            if (is_g)
            {
                snprintf(wpill, sizeof(wpill), "GUST x%.2f", wst.wind_scale);
            }
            else
            {
                snprintf(wpill, sizeof(wpill), "Wind x%.2f", wst.wind_scale);
            }
            int wpw = cs_font_measure_text(CS_FONT_SANS_BOLD, 12, wpill, NULL, NULL, NULL) + 18;
            rx -= wpw;
            cs_ras_fill_round_rect(&fr, rx, 9, wpw, 28, 5,
                                   is_g ? cs_rgb(234u, 88u, 12u) : cs_rgb(226u, 232u, 240u),
                                   is_g ? cs_rgb(253u, 186u, 116u) : cs_rgb(203u, 213u, 225u), 1);
            cs_ras_draw_text(&fr, rx + wpw / 2, 17, CS_FONT_SANS_BOLD, 12,
                             is_g ? cs_rgb(255u, 255u, 255u) : cs_rgb(51u, 65u, 85u),
                             CS_ALIGN_CENTER, wpill);
            rx -= 10;

            /* 2. Regime pill (when regime_schedule.json loaded) */
            if (wctx.n_regimes > 0)
            {
                int rpw = cs_font_measure_text(CS_FONT_SANS_BOLD, 12, wst.reg_short, NULL, NULL,
                                               NULL) + 16;
                rx -= rpw;
                cs_ras_fill_round_rect(&fr, rx, 9, rpw, 28, 5, cs_rgb(219u, 234u, 254u),
                                       cs_rgb(147u, 197u, 253u), 1);
                cs_ras_draw_text(&fr, rx + rpw / 2, 17, CS_FONT_SANS_BOLD, 12,
                                 cs_rgb(30u, 58u, 138u), CS_ALIGN_CENTER, wst.reg_short);
                rx -= 10;
            }

            /* 3. Time / Frame / Tick pill */
            char tpill[128];
            if (job->realtime)
            {
                snprintf(tpill, sizeof(tpill), "t = %6.3f / %.2f s  |  Fr %d/%d", t_cur, t1_actual,
                         k + 1, n_clip);
            }
            else
            {
                snprintf(tpill, sizeof(tpill), "t = %7.4f s (+%5.1f ms)  |  Fr %d/%d", t_cur, dt_ms,
                         k + 1, n_clip);
            }
            int tpw = cs_font_measure_text(CS_FONT_MONO_BOLD, 12, tpill, NULL, NULL, NULL) + 20;
            rx -= tpw;
            cs_ras_fill_round_rect(&fr, rx, 9, tpw, 28, 5, cs_rgb(255u, 255u, 255u),
                                   cs_rgb(203u, 213u, 225u), 1);
            cs_ras_draw_text(&fr, rx + tpw / 2, 17, CS_FONT_MONO_BOLD, 12, cs_rgb(15u, 23u, 42u),
                             CS_ALIGN_CENTER, tpill);

            /* Row 0 WF / DM panels */
            for (int di = 0; di < wf_suite.n_panels; di++)
            {
                const tlm_wf_panel_t *pn = &wf_suite.panels[di];
                int                   jd = pn->map_idx[k];
                size_t       ppx = (size_t) pn->cube.nx * (size_t) pn->cube.ny;
                const float *im  = pn->cube.data + (size_t) jd * ppx;
                cs_ax_imshow(&fr, &ax_r0[di], im, pn->cube.nx, pn->cube.ny, (float) -pn->vlim,
                             (float) pn->vlim, CS_CMAP_RDBU_R, CS_SCALE_LINEAR, 1, bad_opd);
                cs_ax_draw_spines(&fr, &ax_r0[di]);
                char bd[96];
                if (pn->is_open)
                {
                    snprintf(bd, sizeof(bd), "RMS =   0.0 nm\nPTV =   0 nm (Open)");
                }
                else
                {
                    snprintf(bd, sizeof(bd), "RMS = %6.1f nm\nPTV = %6.0f nm", pn->rms[jd],
                             pn->ptv[jd]);
                }
                cs_ax_draw_badge(&fr, &ax_r0[di], 1, bd, 10, cs_rgb(255u, 255u, 255u),
                                 cs_rgba(0u, 0u, 0u, 185u));
            }

            /* Row 1 WFS panels */
            int i1  = map_idx[0][k];
            int i2  = map_idx[1][k];
            int is1 = (map_s1 != NULL) ? map_s1[k] : i1;
            int is2 = (map_s2 != NULL) ? map_s2[k] : i2;
            const tlm_cube_t *wc[4] = { &cubes[0], &s1_disp, &cubes[1], &s2_disp };
            const int         wi[4] = { i1, is1, i2, is2 };
            char              wb[4][96];
            char              sc1[32], sc2[32];
            tlm_fmt_sci(s1_rms[is1], sc1, sizeof(sc1));
            tlm_fmt_sci(s2_rms[is2], sc2, sizeof(sc2));
            snprintf(wb[0], sizeof(wb[0]), "Max = %5.0f ADU\nSum = %4.0f kADU (#%d)", w1_max[i1],
                     w1_sum[i1], abs_idx[0][k]);
            snprintf(wb[1], sizeof(wb[1]), "RMS = %s", sc1);
            snprintf(wb[2], sizeof(wb[2]), "Max = %5.0f ADU\nSum = %4.0f kADU (#%d)", w2_max[i2],
                     w2_sum[i2], abs_idx[1][k]);
            snprintf(wb[3], sizeof(wb[3]), "RMS = %s", sc2);

            for (int c = 0; c < 4; c++)
            {
                size_t       fp  = (size_t) wc[c]->nx * (size_t) wc[c]->ny;
                const float *img = wc[c]->data + (size_t) wi[c] * fp;
                cs_ax_imshow(&fr, &ax_wfs[c], img, wc[c]->nx, wc[c]->ny, wfs_vmin[c], wfs_vmax[c],
                             wfs_cmaps[c], CS_SCALE_LINEAR, 1, bad_blk);
                cs_ax_draw_spines(&fr, &ax_wfs[c]);
                int is_raw = (c == 0 || c == 2);
                cs_rgba_t bbg = is_raw ? cs_rgba(0u, 0u, 0u, 185u)
                                       : cs_rgba(255u, 255u, 255u, 210u);
                cs_ax_draw_badge(&fr, &ax_wfs[c], 1, wb[c], 10,
                                 is_raw ? cs_rgb(255u, 255u, 255u) : cs_rgb(15u, 23u, 42u), bbg);
            }

            /* Row 2 PSF panels + 30 l/D & 23 l/D Airy rings */
            for (int c = 0; c < 4; c++)
            {
                int          jp  = map_idx[2 + c][k];
                size_t       fp  = (size_t) psf_log[c].nx * (size_t) psf_log[c].ny;
                const float *img = psf_log[c].data + (size_t) jp * fp;
                cs_ax_imshow(&fr, &ax_psf[c], img, psf_log[c].nx, psf_log[c].ny, -6.0f, -1.0f,
                             CS_CMAP_INFERNO, CS_SCALE_LINEAR, 1, bad_blk);
                cs_ax_circle_dashed(&fr, &ax_psf[c], 0.0, 0.0, 30.0 * psf_ld_as[c], 1.1f, 5.0f,
                                    cs_rgba(0u, 255u, 255u, 195u));
                cs_ax_circle_dashed(&fr, &ax_psf[c], 0.0, 0.0, 23.0 * psf_ld_as[c], 1.1f, 2.5f,
                                    cs_rgba(50u, 255u, 50u, 215u));
                cs_ax_draw_spines(&fr, &ax_psf[c]);
                if (c == 1 || c == 3)
                {
                    cs_ax_draw_legend(&fr, &ax_psf[c], k_psf_leg, 2, CS_LEG_UPPER_RIGHT, 1, 1);
                }
                char pb[64];
                snprintf(pb, sizeof(pb), "Inst SR = %5.1f%%\nExp #%d", psf_sr_t[c][k],
                         abs_idx[2 + c][k]);
                cs_ax_draw_badge(&fr, &ax_psf[c], 1, pb, 10, cs_rgb(255u, 255u, 255u),
                                 cs_rgba(0u, 0u, 0u, 185u));
            }

            /* Column 4 (Rows 1 & 2): Live 2D Wind Velocity Radar + Altitude Profile +
             * Non-Atm WF (Petaling + Vibrations) Insert + Stacked KPIs (Template 1A) */
            tlm_wind_draw_col5_panels(&fr, &wctx, t_cur, trail_s, col4_x, col4_w, row1_y, row2_y,
                                      sq_size, &wst);

            /* Row 3 strip-chart playhead cursors & legends */
            cs_ax_vline(&fr, &ax_wfe, x_cur, 1.8f, cs_rgb(220u, 38u, 38u), 0);
            cs_ax_plot_scatter(&fr, &ax_wfe, &x_cur, &wfe_stg1[k], 1, 4.2f,
                               cs_rgb(249u, 115u, 22u), cs_rgb(15u, 23u, 42u));
            cs_ax_plot_scatter(&fr, &ax_wfe, &x_cur, &wfe_final[k], 1, 4.2f,
                               cs_rgb(29u, 78u, 216u), cs_rgb(15u, 23u, 42u));
            cs_ax_draw_legend(&fr, &ax_wfe, leg_wfe, wfe_is_pupil ? 3 : 2, CS_LEG_LOWER_RIGHT,
                              wfe_is_pupil ? 3 : 2, 0);

            cs_ax_vline(&fr, &ax_sr, x_cur, 1.8f, cs_rgb(220u, 38u, 38u), 0);
            cs_ax_plot_scatter(&fr, &ax_sr, &x_cur, &psf_sr_t[1][k], 1, 4.2f,
                               cs_rgb(29u, 78u, 216u), cs_rgb(15u, 23u, 42u));
            cs_ax_plot_scatter(&fr, &ax_sr, &x_cur, &psf_sr_t[3][k], 1, 4.2f,
                               cs_rgb(220u, 38u, 38u), cs_rgb(15u, 23u, 42u));
            cs_ax_draw_legend(&fr, &ax_sr, leg_sr, 4, sr_leg_loc, 4, 0);

            if (k == poster_k && job->poster_png[0] != '\0')
            {
                (void) cs_ras_write_png(&fr, job->poster_png);
            }
            cs_ras_to_yuv420p(&fr, yuv_blk + (size_t) bi * yuv_sz);
            cs_ras_free(&fr);
        }
        for (int bi = 0; bi < cnt; bi++)
        {
            if (cs_video_write_yuv420p(vw, yuv_blk + (size_t) bi * yuv_sz, yuv_sz) != 0)
            {
                werr = 1;
                break;
            }
        }
    }
    free(yuv_blk);
    int ff_rc = cs_video_close(vw);
    cs_ras_free(&bg);

    if (ff_rc != 0 || werr)
    {
        remove(tmp_mp4);
        fprintf(stderr, "[telemetry-video] ffmpeg encoding failed\n");
        return -1;
    }
    if (rename(tmp_mp4, job->out_mp4) != 0)
    {
        remove(tmp_mp4);
        return -1;
    }

    struct stat sb;
    long        sz_bytes = (stat(job->out_mp4, &sb) == 0) ? (long) sb.st_size : 0L;
    double      wall_s   = (double) cacaosim_now_ns() * 1e-9 - t_wall0;

    res->t_start_s     = t0_actual;
    res->t_end_s       = t1_actual;
    res->duration_ms   = actual_ms;
    res->n_frames      = n_clip;
    res->dt_step_ms    = dt_step_ms;
    res->fps           = fps;
    res->slowdown      = slowdown;
    res->width_px      = W;
    res->height_px     = H;
    res->size_bytes    = sz_bytes;
    res->render_wall_s = wall_s;

    if (job->meta_json[0] != '\0')
    {
        double v_m = 0, v_lo = 0, v_hi = 0, n_m = 0, n_lo = 0, n_hi = 0;
        double w_m = 0, w_lo = 0, w_hi = 0;
        tlm_compute_stats_d(psf_sr_t[1], n_clip, &v_m, &v_lo, &v_hi);
        tlm_compute_stats_d(psf_sr_t[3], n_clip, &n_m, &n_lo, &n_hi);
        tlm_compute_stats_d(wfe_final, n_clip, &w_m, &w_lo, &w_hi);

        int has_psol = 0, has_diff = 0, has_res = 0;
        for (int i = 0; i < wf_suite.n_panels; i++)
        {
            if (strcmp(wf_suite.panels[i].key, "wf_psol") == 0)
            {
                has_psol = 1;
            }
            if (strcmp(wf_suite.panels[i].key, "wf_diff") == 0)
            {
                has_diff = 1;
            }
            if (strcmp(wf_suite.panels[i].key, "wf_res") == 0)
            {
                has_res = 1;
            }
        }

        FILE *jfp = fopen(job->meta_json, "w");
        if (jfp != NULL)
        {
            fprintf(jfp,
                    "{\n"
                    "  \"video_file\": \"%s\",\n"
                    "  \"poster_file\": %s%s%s,\n"
                    "  \"playback_mode\": \"%s\",\n"
                    "  \"telemetry_mode\": \"%s\",\n"
                    "  \"t_start_s\": %.6f,\n"
                    "  \"t_end_s\": %.6f,\n"
                    "  \"duration_ms\": %.3f,\n"
                    "  \"n_frames\": %d,\n"
                    "  \"dt_step_ms\": %.4f,\n"
                    "  \"fps\": %d,\n"
                    "  \"playback_duration_s\": %.2f,\n"
                    "  \"slowdown_factor\": %.2f,\n"
                    "  \"width_px\": %d,\n"
                    "  \"height_px\": %d,\n"
                    "  \"size_bytes\": %ld,\n"
                    "  \"wfs_stg1_rate_hz\": %.3f,\n"
                    "  \"wfs_stg2_rate_hz\": %.3f,\n"
                    "  \"psf_stg1_rate_hz\": %.3f,\n"
                    "  \"psf_final_rate_hz\": %.3f,\n"
                    "  \"internal_bench_hz\": %.3f,\n"
                    "  \"internal_dt_us\": %.3f,\n"
                    "  \"oversample\": %d,\n"
                    "  \"vis_final_sr_mean_pct\": %.2f,\n"
                    "  \"vis_final_sr_min_pct\": %.2f,\n"
                    "  \"vis_final_sr_max_pct\": %.2f,\n"
                    "  \"nir_final_sr_mean_pct\": %.2f,\n"
                    "  \"nir_final_sr_min_pct\": %.2f,\n"
                    "  \"nir_final_sr_max_pct\": %.2f,\n"
                    "  \"wfe_final_mean_nm\": %.2f,\n"
                    "  \"wf_in_source\": \"%s\",\n"
                    "  \"psol_source\": \"%s\",\n"
                    "  \"dm1_source\": \"%s\",\n"
                    "  \"dm2_source\": \"%s\",\n"
                    "  \"wf_res_source\": \"%s\",\n"
                    "  \"has_wf_dm_row\": %s,\n"
                    "  \"wf_dm_panel_count\": %d,\n"
                    "  \"has_psol_wf\": %s,\n"
                    "  \"has_wf_psol_diff\": %s,\n"
                    "  \"has_residual_wf\": %s,\n"
                    "  \"wfs1_raw_vmin\": %.3f,\n"
                    "  \"wfs1_raw_vmax\": %.3f,\n"
                    "  \"wfs2_raw_vmin\": %.3f,\n"
                    "  \"wfs2_raw_vmax\": %.3f,\n"
                    "  \"render_wall_s\": %.2f",
                    tlm_basename_ptr(job->out_mp4),
                    (job->poster_png[0] && access(job->poster_png, F_OK) == 0) ? "\"" : "",
                    (job->poster_png[0] && access(job->poster_png, F_OK) == 0)
                        ? tlm_basename_ptr(job->poster_png)
                        : "null",
                    (job->poster_png[0] && access(job->poster_png, F_OK) == 0) ? "\"" : "",
                    job->realtime ? "realtime" : "short_slowmo", telem_mode, t0_actual, t1_actual,
                    actual_ms, n_clip, dt_step_ms, fps, (double) n_clip / (double) fps, slowdown, W,
                    H, sz_bytes, rates[0], rates[1], rates[2], rates[3], internal_hz,
                    internal_dt_us, oversample, v_m, v_lo, v_hi, n_m, n_lo, n_hi, w_m,
                    wf_suite.wf_in_src, wf_suite.psol_src, wf_suite.dm1_src, wf_suite.dm2_src,
                    wf_suite.wf_res_src, has_r0 ? "true" : "false", wf_suite.n_panels,
                    has_psol ? "true" : "false", has_diff ? "true" : "false",
                    has_res ? "true" : "false", w1_vmin, w1_vmax, w2_vmin, w2_vmax, wall_s);
            for (int i = 0; i < wf_suite.n_panels; i++)
            {
                const tlm_wf_panel_t *pn = &wf_suite.panels[i];
                double                sm = 0.0;
                for (int k = 0; k < n_clip; k++)
                {
                    sm += pn->rms[pn->map_idx[k]];
                }
                double      rm   = sm / (double) n_clip;
                const char *jkey = NULL;
                if (strcmp(pn->key, "wf_in") == 0)
                {
                    jkey = "wf_in_rms_mean_nm";
                }
                else if (strcmp(pn->key, "wf_psol") == 0)
                {
                    jkey = "psol_rms_mean_nm";
                }
                else if (strcmp(pn->key, "wf_diff") == 0)
                {
                    jkey = "wf_psol_diff_rms_mean_nm";
                }
                else if (strcmp(pn->key, "dm1") == 0)
                {
                    jkey = "dm1_opd_rms_mean_nm";
                }
                else if (strcmp(pn->key, "dm2") == 0)
                {
                    jkey = "dm2_opd_rms_mean_nm";
                }
                if (jkey != NULL)
                {
                    fprintf(jfp, ",\n  \"%s\": %.1f", jkey, rm);
                }
            }
            double gust_max = 0.0, ptv_sum = 0.0, vib_sum = 0.0;
            for (int k = 0; k < n_clip; k++)
            {
                tlm_wind_state_t wst;
                tlm_wind_eval(&wctx, t_grid[k], &wst);
                if (wst.burst_env > gust_max)
                {
                    gust_max = wst.burst_env;
                }
                ptv_sum += wst.petal_ptv_nm;
                vib_sum += wst.vib_rms_nm;
            }
            fprintf(jfp,
                    ",\n  \"has_wind_panel\": true"
                    ",\n  \"has_nonatm_panel\": %s"
                    ",\n  \"wind_gust_max\": %.3f"
                    ",\n  \"petal_ptv_mean_nm\": %.1f"
                    ",\n  \"vib_rms_mean_nm\": %.1f\n}\n",
                    wctx.has_nonatm_pupil ? "true" : "false", gust_max,
                    ptv_sum / (double) (n_clip > 0 ? n_clip : 1),
                    vib_sum / (double) (n_clip > 0 ? n_clip : 1));
            fclose(jfp);
        }
    }

    /* Cleanup */
    tlm_wind_free(&wctx);
    tlm_wf_suite_free(&wf_suite);
    for (int i = 0; i < 6; i++)
    {
        tlm_cube_free(&cubes[i]);
        free(map_idx[i]);
        free(abs_idx[i]);
    }
    tlm_cube_free(&s1_disp);
    tlm_cube_free(&s2_disp);
    free(map_s1);
    free(map_s2);
    for (int i = 0; i < 4; i++)
    {
        tlm_cube_free(&psf_log[i]);
        free(psf_sr_t[i]);
    }
    free(w1_sum);
    free(w1_max);
    free(s1_rms);
    free(w2_sum);
    free(w2_max);
    free(s2_rms);
    free(wfe_stg1);
    free(wfe_final);
    free(x_ts);
    free(t_grid);
    free(wfs2_c0);
    return 0;
}
