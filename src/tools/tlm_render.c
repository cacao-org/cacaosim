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
    bcfg.star_mag   = 6.0f;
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

    double w1_vmax = fmax(
        150.0, tlm_percentile_f32(cubes[0].data, (size_t) cubes[0].n * cubes[0].nx * cubes[0].ny,
                                  99.7, 0, 0));
    double w2_vmax = fmax(
        150.0, tlm_percentile_f32(cubes[1].data, (size_t) cubes[1].n * cubes[1].nx * cubes[1].ny,
                                  99.7, 0, 0));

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

    /* 9. Pre-render static background canvas ONCE */
    int has_r0 = (wf_suite.n_panels > 0);
    int W      = (has_r0 && wf_suite.n_panels == 5) ? 1760 : 1480;
    int H      = has_r0 ? ((wf_suite.n_panels == 5) ? 1240 : 1280) : 1000;

    cs_raster_t bg;
    if (cs_ras_init(&bg, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        return -1;
    }

    char fig_title[256];
    const char *ttag = job->realtime ? "Full-Duration Real-Time" : "Short-Timescale";
    snprintf(fig_title, sizeof(fig_title),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 %s %sWFS & PSF Evolution "
             "(Seeing = %.2f\", mV = mH = %.1f)",
             tel_diam_m, ttag, has_r0 ? "WF, DM, " : "", seeing_arcsec, star_mag);
    cs_ras_draw_text(&bg, W / 2, 12, CS_FONT_SANS_BOLD, 16, cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER,
                     fig_title);

    /* Layout geometry for 3 or 4 rows */
    int hud_y     = 40;
    int hud_h     = 32;
    int row_top   = hud_y + hud_h + 46;
    int sq_size   = has_r0 ? 204 : 216;
    int row_pitch = sq_size + 78;

    cs_axes_t ax_r0[TLM_MAX_WF_PANELS];
    if (has_r0)
    {
        int np     = wf_suite.n_panels;
        int cell_w = sq_size + 92;
        int gap    = (np == 5) ? 34 : 52;
        int tot_w  = np * cell_w + (np - 1) * gap;
        int x0     = (W - tot_w) / 2 + 28;
        for (int i = 0; i < np; i++)
        {
            int ax_x = x0 + i * (cell_w + gap);
            cs_ax_init(&ax_r0[i], ax_x, row_top, sq_size, sq_size, -wf_suite.half_m,
                       wf_suite.half_m, -wf_suite.half_m, wf_suite.half_m);
            ax_r0[i].show_grid  = 0;
            ax_r0[i].max_xticks = 4;
            ax_r0[i].max_yticks = 4;
            ax_r0[i].title_px   = (np == 5) ? 11 : 12;
            ax_r0[i].tick_px    = 10;
            ax_r0[i].label_px   = 11;
            cs_ax_draw_frame(&bg, &ax_r0[i], wf_suite.panels[i].title, "x [m]",
                             (i == 0) ? "y [m]" : NULL);
            cs_ax_draw_colorbar(&bg, &ax_r0[i], 6, 12, (float) -wf_suite.panels[i].vlim,
                                (float) wf_suite.panels[i].vlim, CS_CMAP_RDBU_R, "OPD [nm]", NULL,
                                NULL, 0);
        }
        row_top += row_pitch;
    }

    /* Row WFS (4 panels) */
    cs_axes_t ax_wfs[4];
    char      wfs_titles[4][128];
    char      r1_s[32], r2_s[32];
    tlm_fmt_rate_hz(rates[0], r1_s, sizeof(r1_s));
    tlm_fmt_rate_hz(rates[1], r2_s, sizeof(r2_s));
    snprintf(wfs_titles[0], sizeof(wfs_titles[0]),
             "Stg 1 AO3k Raw PyWFS\n(1.22 \xC2\xB5m, %s, %dx%d)", r1_s, cubes[0].nx, cubes[0].ny);
    snprintf(wfs_titles[1], sizeof(wfs_titles[1]),
             "Stg 1 AO3k Ref-Sub Signal\n(aol1_imWFS2, %dx%d)", cubes[0].nx, cubes[0].ny);
    snprintf(wfs_titles[2], sizeof(wfs_titles[2]),
             "Stg 2 SCExAO Raw PyWFS\n(0.75 \xC2\xB5m, %s, %dx%d)", r2_s, cubes[1].nx, cubes[1].ny);
    snprintf(wfs_titles[3], sizeof(wfs_titles[3]),
             "Stg 2 SCExAO Ref-Sub Signal\n(aol2_imWFS2, %dx%d)", cubes[1].nx, cubes[1].ny);

    char cb_s1[64], cb_s2[64];
    snprintf(cb_s1, sizeof(cb_s1), "Signal [%s norm]", s1_exp);
    snprintf(cb_s2, sizeof(cb_s2), "Signal [%s norm]", s2_exp);
    const char     *wfs_cbl[4]   = { "Detector [ADU]", cb_s1, "Detector [ADU]", cb_s2 };
    const cs_cmap_t wfs_cmaps[4] = { CS_CMAP_MAGMA, CS_CMAP_RDBU_R, CS_CMAP_MAGMA, CS_CMAP_RDBU_R };
    const float     wfs_vmin[4]  = { 95.0f, (float) -s1_lim, 95.0f, (float) -s2_lim };
    const float     wfs_vmax[4]  = { (float) w1_vmax, (float) s1_lim, (float) w2_vmax,
                                     (float) s2_lim };
    const int       wfs_nx[4]    = { cubes[0].nx, cubes[0].nx, cubes[1].nx, cubes[1].nx };

    int cell4_w = sq_size + 96;
    int gap4    = (W > 1600) ? 56 : 36;
    int x0_4    = (W - (4 * cell4_w + 3 * gap4)) / 2 + 26;

    for (int c = 0; c < 4; c++)
    {
        cs_ax_init(&ax_wfs[c], x0_4 + c * (cell4_w + gap4), row_top, sq_size, sq_size, 0.0,
                   (double) wfs_nx[c], 0.0, (double) wfs_nx[c]);
        ax_wfs[c].show_grid  = 0;
        ax_wfs[c].max_xticks = 4;
        ax_wfs[c].max_yticks = 4;
        ax_wfs[c].title_px   = 12;
        ax_wfs[c].tick_px    = 10;
        ax_wfs[c].label_px   = 11;
        cs_ax_draw_frame(&bg, &ax_wfs[c], wfs_titles[c], "x [pix]", (c == 0) ? "y [pix]" : NULL);
        cs_ax_draw_colorbar(&bg, &ax_wfs[c], 6, 12, wfs_vmin[c], wfs_vmax[c], wfs_cmaps[c],
                            wfs_cbl[c], NULL, NULL, 0);
    }
    row_top += row_pitch;

    /* Row PSF (4 panels) */
    cs_axes_t ax_psf[4];
    char      psf_titles[4][128];
    for (int c = 0; c < 4; c++)
    {
        char pr[32];
        tlm_fmt_rate_hz(rates[2 + c], pr, sizeof(pr));
        const char *bl = (c < 2) ? "Vis 0.75 \xC2\xB5m" : "H-Band 1.65 \xC2\xB5m";
        const char *sl = (c % 2 == 0) ? "Post-AO3k (Stg 1)" : "Final AO3k + SCExAO";
        snprintf(psf_titles[c], sizeof(psf_titles[c]), "%s \xE2\x80\x94 %s\n(%s Short-Exp Speckle)",
                 bl, sl, pr);
    }
    static const double      k_psf_ticks[6] = { -6.0, -5.0, -4.0, -3.0, -2.0, -1.0 };
    static const char *const k_psf_lbls[6]  = {
        "10\xE2\x81\xBB\xE2\x81\xB6", "10\xE2\x81\xBB\xE2\x81\xB5",
        "10\xE2\x81\xBB\xE2\x81\xB4", "10\xE2\x81\xBB\xC2\xB3",
        "10\xE2\x81\xBB\xC2\xB2",     "10\xE2\x81\xBB\xC2\xB9",
    };

    for (int c = 0; c < 4; c++)
    {
        cs_ax_init(&ax_psf[c], x0_4 + c * (cell4_w + gap4), row_top, sq_size, sq_size,
                   -psf_half_as[c], psf_half_as[c], -psf_half_as[c], psf_half_as[c]);
        ax_psf[c].show_grid  = 0;
        ax_psf[c].max_xticks = 4;
        ax_psf[c].max_yticks = 4;
        ax_psf[c].title_px   = 12;
        ax_psf[c].tick_px    = 10;
        ax_psf[c].label_px   = 11;
        cs_ax_draw_frame(&bg, &ax_psf[c], psf_titles[c], "\xCE\x94RA [\"]",
                         (c == 0) ? "\xCE\x94" "Dec [\"]" : NULL);
        cs_ax_draw_colorbar(&bg, &ax_psf[c], 6, 12, -6.0f, -1.0f, CS_CMAP_INFERNO,
                            "Strehl Intensity", k_psf_ticks, k_psf_lbls, 6);
    }
    row_top += row_pitch;

    /* Row Strip Charts (WFE left, Strehl right) */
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
        snprintf(x_lbl, sizeof(x_lbl), "Physical Simulation Time t [s]");
    }
    else
    {
        snprintf(x_lbl, sizeof(x_lbl), "Window Time Offset \xCE\x94t [ms] (t0 = %.3f s)",
                 t0_actual);
    }

    int ts_h     = H - row_top - 48;
    if (ts_h < 120)
    {
        ts_h = 120;
    }
    int ts_gap   = 80;
    int ts_left  = x0_4;
    int ts_right = x0_4 + 3 * (cell4_w + gap4) + sq_size + 40;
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
    cs_axes_t ax_wfe;
    cs_ax_init(&ax_wfe, ts_left, row_top, ts_w, ts_h, x_lim0, x_lim1, 0.0, wfe_max);
    ax_wfe.title_px = 12;
    char wfe_t[128];
    snprintf(wfe_t, sizeof(wfe_t), "%s (%.3f .. %.3f s)",
             wfe_is_pupil ? "Closed-Loop Residual Pupil RMS WFE" : "Sensed Modal Residual Norm",
             t0_actual, t1_actual);
    cs_ax_draw_frame(&bg, &ax_wfe, wfe_t, x_lbl,
                     wfe_is_pupil ? "Residual WFE [nm]" : "Modal Residual [nm]");
    cs_ax_plot_line(&bg, &ax_wfe, x_ts, wfe_stg1, n_clip, 1.8f, cs_rgb(255u, 127u, 14u), 0);
    cs_ax_plot_line(&bg, &ax_wfe, x_ts, wfe_final, n_clip, 2.0f, cs_rgb(31u, 119u, 180u), 0);
    if (wfe_is_pupil)
    {
        cs_ax_hline(&bg, &ax_wfe, 119.37, 1.1f, cs_rgba(100u, 116u, 139u, 190u), 1);
    }
    cs_leg_item_t leg_wfe[3] = {
        { "Post-AO3k (Stg 1)", cs_rgb(255u, 127u, 14u), 0, 0 },
        { "Post-SCExAO (Final)", cs_rgb(31u, 119u, 180u), 0, 0 },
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
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[0], n_clip, 1.4f, cs_rgba(2u, 132u, 199u, 220u), 1);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[1], n_clip, 2.0f, cs_rgb(29u, 78u, 216u), 0);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[2], n_clip, 1.4f,
                    cs_rgba(245u, 158u, 11u, 220u), 1);
    cs_ax_plot_line(&bg, &ax_sr, x_ts, psf_sr_t[3], n_clip, 2.0f, cs_rgb(220u, 38u, 38u), 0);
    cs_leg_item_t leg_sr[4] = {
        { "Vis Stg 1", cs_rgb(2u, 132u, 199u), 1, 0 },
        { "Vis Final", cs_rgb(29u, 78u, 216u), 0, 0 },
        { "H Stg 1", cs_rgb(245u, 158u, 11u), 1, 0 },
        { "H Final", cs_rgb(220u, 38u, 38u), 0, 0 },
    };
    cs_leg_loc_t sr_leg_loc = (sr_min > 35.0) ? CS_LEG_LOWER_RIGHT : CS_LEG_UPPER_RIGHT;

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
        return -1;
    }

    const int    poster_k = n_clip / 2;
    const int    batch    = 32;
    const size_t yuv_sz   = (size_t) W * (size_t) H * 3u / 2u;
    uint8_t     *yuv_blk  = (uint8_t *) malloc((size_t) batch * yuv_sz);
    int          werr     = 0;

    const cs_rgba_t bad_opd = cs_rgb(20u, 24u, 32u);
    const cs_rgba_t bad_blk = cs_rgb(0u, 0u, 0u);
    const cs_rgba_t hud_bg  = cs_rgb(241u, 245u, 249u);
    const cs_rgba_t hud_ec  = cs_rgb(203u, 213u, 225u);
    const cs_rgba_t hud_fg  = cs_rgb(30u, 41u, 59u);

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

            /* Top HUD bar */
            double t_cur  = t_grid[k];
            double x_cur  = x_ts[k];
            double dt_ms  = (t_cur - t0_actual) * 1000.0;
            long   otick  = (long) llround(t_cur * outer_hz);
            long   stick  = otick * (long) oversample;
            char   hud[256];
            if (job->realtime)
            {
                snprintf(hud, sizeof(hud),
                         "t = %6.3f / %6.3f s  |  Outer %.1f kHz Tick: %6ld  |  "
                         "Internal %.1f kHz Sub-Tick (%.0f \xC2\xB5s): %7ld  |  "
                         "1.0x Real-Time (%d fps)",
                         t_cur, t1_actual, outer_hz * 1e-3, otick, internal_hz * 1e-3,
                         internal_dt_us, stick, fps);
            }
            else
            {
                snprintf(hud, sizeof(hud),
                         "t = %7.4f s (+%5.1f / %5.1f ms)  |  Outer %.1f kHz Tick: %6ld  |  "
                         "Internal %.1f kHz Sub-Tick (%.0f \xC2\xB5s): %7ld  |  "
                         "%.1fx Slow-Motion (%d fps)",
                         t_cur, dt_ms, actual_ms, outer_hz * 1e-3, otick, internal_hz * 1e-3,
                         internal_dt_us, stick, slowdown, fps);
            }
            int htw = cs_font_measure_text(CS_FONT_MONO_BOLD, 12, hud, NULL, NULL, NULL);
            int hbw = htw + 28;
            cs_ras_fill_round_rect(&fr, (W - hbw) / 2, hud_y, hbw, hud_h, 6, hud_bg, hud_ec, 1);
            cs_ras_draw_text(&fr, W / 2, hud_y + 9, CS_FONT_MONO_BOLD, 12, hud_fg, CS_ALIGN_CENTER,
                             hud);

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

            /* Row 3 strip-chart cursors & legends */
            cs_ax_vline(&fr, &ax_wfe, x_cur, 2.0f, cs_rgb(124u, 58u, 237u), 0);
            cs_ax_plot_scatter(&fr, &ax_wfe, &x_cur, &wfe_stg1[k], 1, 4.5f,
                               cs_rgb(255u, 127u, 14u), cs_rgb(15u, 23u, 42u));
            cs_ax_plot_scatter(&fr, &ax_wfe, &x_cur, &wfe_final[k], 1, 4.5f,
                               cs_rgb(31u, 119u, 180u), cs_rgb(15u, 23u, 42u));
            cs_ax_draw_legend(&fr, &ax_wfe, leg_wfe, wfe_is_pupil ? 3 : 2, CS_LEG_UPPER_RIGHT,
                              wfe_is_pupil ? 3 : 2, 0);

            cs_ax_vline(&fr, &ax_sr, x_cur, 2.0f, cs_rgb(124u, 58u, 237u), 0);
            cs_ax_plot_scatter(&fr, &ax_sr, &x_cur, &psf_sr_t[1][k], 1, 4.5f,
                               cs_rgb(29u, 78u, 216u), cs_rgb(15u, 23u, 42u));
            cs_ax_plot_scatter(&fr, &ax_sr, &x_cur, &psf_sr_t[3][k], 1, 4.5f,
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
                    has_res ? "true" : "false", wall_s);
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
            fprintf(jfp, "\n}\n");
            fclose(jfp);
        }
    }

    /* Cleanup */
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
