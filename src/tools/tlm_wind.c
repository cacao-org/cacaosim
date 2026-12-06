// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_wind.c
 * @brief   Live atmospheric wind-layer velocity radar, altitude profile, gust bands,
 *          and Non-Atmospheric WF (Petaling + Vibrations) insert for `cacaosim-telemetry-video`
 */

#include "tools/tlm_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Perceptual altitude colors: cool cyan/teal/lime for BL (<= 2 km), warm gold/orange/rose for FA */
static const cs_rgba_t k_layer_cols[7] = {
    { 56u, 189u, 248u, 255u }, /* L0: 10 m   (sky cyan) */
    { 34u, 211u, 238u, 255u }, /* L1: 25 m   (cyan) */
    { 52u, 211u, 153u, 255u }, /* L2: 144 m  (emerald-teal) */
    { 163u, 230u, 53u, 255u }, /* L3: 802 m  (lime BL top) */
    { 251u, 191u, 36u, 255u }, /* L4: 7.8 km (amber-gold jet) */
    { 251u, 146u, 60u, 255u }, /* L5: 12 km  (orange) */
    { 244u, 114u, 182u, 255u }, /* L6: 19.5 km (rose-pink) */
};

static cs_rgba_t layer_color(int k)
{
    return k_layer_cols[k % 7];
}

static void fmt_alt_label(double alt_agl_m, char *out, size_t cap)
{
    if (alt_agl_m >= 9950.0)
    {
        snprintf(out, cap, "%.0fk", alt_agl_m * 1e-3);
    }
    else if (alt_agl_m >= 950.0)
    {
        snprintf(out, cap, "%.1fk", alt_agl_m * 1e-3);
    }
    else if (alt_agl_m >= 500.0)
    {
        snprintf(out, cap, "%.1fk", alt_agl_m * 1e-3);
    }
    else
    {
        snprintf(out, cap, "%.0fm", alt_agl_m);
    }
}

static void set_default_maunakea_layers(tlm_wind_ctx_t *wctx)
{
    static const double k_alt[7] = { 10.0, 25.0, 144.0, 802.0, 7795.0, 11995.0, 19496.0 };
    static const double k_cn2[7] = { 0.3804, 0.1051, 0.0772, 0.1509, 0.1308, 0.1058, 0.0498 };
    static const double k_vx[7]  = { -0.654, -0.005, 0.654, 1.326, 21.981, 9.484, 5.530 };
    static const double k_vy[7]  = { -5.601, -5.672, -5.688, -5.688, -0.792, 0.480, 0.765 };

    wctx->n_layers = 7;
    for (int k = 0; k < 7; k++)
    {
        tlm_wind_layer_t *L = &wctx->layers[k];
        L->alt_agl_m        = k_alt[k];
        L->cn2_frac         = k_cn2[k];
        L->vx_mps           = k_vx[k];
        L->vy_mps           = k_vy[k];
        L->speed_mps        = hypot(k_vx[k], k_vy[k]);
        L->is_bl            = (k_alt[k] <= 2000.0) ? 1 : 0;
        fmt_alt_label(L->alt_agl_m, L->label, sizeof(L->label));
    }
}

/* Extract a JSON array of flat objects starting after `"<key>"` and iterate each `{...}` slice. */
static const char *find_json_array(const char *json, const char *key)
{
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL)
    {
        return NULL;
    }
    p += strlen(pat);
    while (*p != '\0' && *p != '[')
    {
        p++;
    }
    return (*p == '[') ? (p + 1) : NULL;
}

static const char *next_json_object(const char *p, char *buf, size_t cap)
{
    while (*p != '\0' && *p != '{' && *p != ']')
    {
        p++;
    }
    if (*p != '{')
    {
        return NULL;
    }
    const char *start = p;
    int         depth = 0;
    int         in_q  = 0;
    while (*p != '\0')
    {
        if (*p == '"' && (p == start || p[-1] != '\\'))
        {
            in_q = !in_q;
        }
        else if (!in_q)
        {
            if (*p == '{')
            {
                depth++;
            }
            else if (*p == '}')
            {
                depth--;
                if (depth == 0)
                {
                    size_t len = (size_t) (p - start + 1);
                    if (len >= cap)
                    {
                        len = cap - 1u;
                    }
                    memcpy(buf, start, len);
                    buf[len] = '\0';
                    return p + 1;
                }
            }
        }
        p++;
    }
    return NULL;
}

static void load_windlayers_json(const char *report_dir, const char *telem_dir, tlm_wind_ctx_t *wctx)
{
    char  path[TLM_PATH_MAX + 64];
    char *txt = NULL;
    snprintf(path, sizeof(path), "%s/windlayers_summary.json", report_dir);
    txt = tlm_read_text_file(path);
    if (txt == NULL)
    {
        snprintf(path, sizeof(path), "%s/windlayers_summary.json", telem_dir);
        txt = tlm_read_text_file(path);
    }
    if (txt == NULL)
    {
        set_default_maunakea_layers(wctx);
        return;
    }

    /* Prefer unrotated/unscaled nominal base layers so perturb_timeseries.csv is never double-applied */
    const char *arr = find_json_array(txt, "ground_truth_nominal_layers");
    if (arr == NULL)
    {
        arr = find_json_array(txt, "ground_truth_layers");
    }
    int         nl  = 0;
    if (arr != NULL)
    {
        char        obj[1024];
        const char *cur = arr;
        while (nl < TLM_MAX_LAYERS && (cur = next_json_object(cur, obj, sizeof(obj))) != NULL)
        {
            double alt = 0.0, cn2 = 0.0, vx = 0.0, vy = 0.0, spd = 0.0;
            if (tlm_json_get_double(obj, "alt_agl_m", &alt) == 0 &&
                tlm_json_get_double(obj, "cn2_frac", &cn2) == 0 &&
                tlm_json_get_double(obj, "vx_mps", &vx) == 0 &&
                tlm_json_get_double(obj, "vy_mps", &vy) == 0)
            {
                tlm_wind_layer_t *L = &wctx->layers[nl++];
                L->alt_agl_m        = alt;
                L->cn2_frac         = cn2;
                L->vx_mps           = vx;
                L->vy_mps           = vy;
                L->speed_mps        = (tlm_json_get_double(obj, "speed_mps", &spd) == 0 && spd > 0.0)
                                          ? spd
                                          : hypot(vx, vy);
                L->is_bl            = (alt <= 2000.0) ? 1 : 0;
                fmt_alt_label(alt, L->label, sizeof(L->label));
            }
        }
    }
    free(txt);

    if (nl < 1)
    {
        set_default_maunakea_layers(wctx);
        return;
    }
    double sum_cn2 = 0.0;
    for (int k = 0; k < nl; k++)
    {
        sum_cn2 += wctx->layers[k].cn2_frac;
    }
    if (sum_cn2 > 1e-12)
    {
        for (int k = 0; k < nl; k++)
        {
            wctx->layers[k].cn2_frac /= sum_cn2;
        }
    }
    wctx->n_layers = nl;
}

static void load_regime_schedule(const char *report_dir, const char *telem_dir, tlm_wind_ctx_t *wctx)
{
    char  path[TLM_PATH_MAX + 64];
    char *txt = NULL;
    snprintf(path, sizeof(path), "%s/regime_schedule.json", report_dir);
    txt = tlm_read_text_file(path);
    if (txt == NULL)
    {
        snprintf(path, sizeof(path), "%s/regime_schedule.json", telem_dir);
        txt = tlm_read_text_file(path);
    }
    if (txt == NULL)
    {
        return;
    }

    double ramp = 0.5, bsee = wctx->base_seeing_arcsec;
    if (tlm_json_get_double(txt, "ramp_s", &ramp) == 0 && ramp >= 0.0)
    {
        wctx->regime_ramp_s = ramp;
    }
    if (tlm_json_get_double(txt, "base_seeing_arcsec", &bsee) == 0 && bsee > 0.05)
    {
        wctx->base_seeing_arcsec = bsee;
    }

    const char *arr = find_json_array(txt, "science_segments");
    int         nr  = 0;
    if (arr != NULL)
    {
        char        obj[1024];
        const char *cur = arr;
        while (nr < TLM_MAX_REGIMES && (cur = next_json_object(cur, obj, sizeof(obj))) != NULL)
        {
            tlm_regime_seg_t *S = &wctx->regimes[nr];
            memset(S, 0, sizeof(*S));
            S->wind_spd_scale = 1.0;
            S->wind_rot_deg   = 0.0;
            S->seeing_scale   = 1.0;
            if (tlm_json_get_str(obj, "id", S->id, sizeof(S->id)) == 0 &&
                tlm_json_get_double(obj, "t_start_s", &S->t_start_s) == 0 &&
                tlm_json_get_double(obj, "t_end_s", &S->t_end_s) == 0)
            {
                (void) tlm_json_get_str(obj, "prev_id", S->prev_id, sizeof(S->prev_id));
                (void) tlm_json_get_str(obj, "label", S->label, sizeof(S->label));
                (void) tlm_json_get_double(obj, "wind_spd_scale", &S->wind_spd_scale);
                (void) tlm_json_get_double(obj, "wind_rot_deg", &S->wind_rot_deg);
                (void) tlm_json_get_double(obj, "seeing_scale", &S->seeing_scale);
                nr++;
            }
        }
    }
    wctx->n_regimes = nr;
    free(txt);
}

static int load_perturb_csv(const char *report_dir, const char *telem_dir, tlm_wind_ctx_t *wctx)
{
    char  path[TLM_PATH_MAX + 64];
    FILE *fp = NULL;
    snprintf(path, sizeof(path), "%s/perturb_timeseries.csv", report_dir);
    fp = fopen(path, "r");
    if (fp == NULL)
    {
        snprintf(path, sizeof(path), "%s/perturb_timeseries.csv", telem_dir);
        fp = fopen(path, "r");
    }
    if (fp == NULL)
    {
        return -1;
    }

    char line[1024];
    if (fgets(line, sizeof(line), fp) == NULL)
    {
        fclose(fp);
        return -1;
    }

    /* Map column names */
    int c_t = -1, c_ws = -1, c_wd = -1, c_be = -1, c_cn2 = -1;
    int c_vr = -1, c_vt = -1, c_vl = -1, c_vf = -1;
    int c_pr = -1, c_pp = -1, c_p[4] = { -1, -1, -1, -1 };

    int   ci = 0;
    char *s  = line;
    while (s != NULL && *s != '\0')
    {
        char *comma = strchr(s, ',');
        if (comma != NULL)
        {
            *comma = '\0';
        }
        /* Strip trailing whitespace/newline */
        size_t len = strlen(s);
        while (len > 0u && (s[len - 1u] == '\n' || s[len - 1u] == '\r' || s[len - 1u] == ' '))
        {
            s[--len] = '\0';
        }
        while (*s == ' ')
        {
            s++;
        }
        if (strcmp(s, "t_phys_s") == 0)      { c_t = ci; }
        else if (strcmp(s, "wind_scale") == 0) { c_ws = ci; }
        else if (strcmp(s, "wind_deg") == 0)   { c_wd = ci; }
        else if (strcmp(s, "burst_env") == 0)  { c_be = ci; }
        else if (strcmp(s, "cn2_scale") == 0)  { c_cn2 = ci; }
        else if (strcmp(s, "vib_rms_nm") == 0) { c_vr = ci; }
        else if (strcmp(s, "vib_tip_nm") == 0) { c_vt = ci; }
        else if (strcmp(s, "vib_tilt_nm") == 0){ c_vl = ci; }
        else if (strcmp(s, "vib_foc_nm") == 0) { c_vf = ci; }
        else if (strcmp(s, "petal_rms_nm") == 0){ c_pr = ci; }
        else if (strcmp(s, "petal_ptv_nm") == 0){ c_pp = ci; }
        else if (strcmp(s, "petal_p0_nm") == 0){ c_p[0] = ci; }
        else if (strcmp(s, "petal_p1_nm") == 0){ c_p[1] = ci; }
        else if (strcmp(s, "petal_p2_nm") == 0){ c_p[2] = ci; }
        else if (strcmp(s, "petal_p3_nm") == 0){ c_p[3] = ci; }

        ci++;
        s = (comma != NULL) ? (comma + 1) : NULL;
    }

    if (c_t < 0 || c_ws < 0)
    {
        fclose(fp);
        return -1;
    }

    int     cap = 4096;
    int     n   = 0;
    double *t_s = (double *) malloc((size_t) cap * sizeof(double));
    float  *ws  = (float *) malloc((size_t) cap * sizeof(float));
    float  *wd  = (float *) malloc((size_t) cap * sizeof(float));
    float  *be  = (float *) malloc((size_t) cap * sizeof(float));
    float  *cn2 = (float *) malloc((size_t) cap * sizeof(float));
    float  *vr  = (float *) malloc((size_t) cap * sizeof(float));
    float  *vt  = (float *) malloc((size_t) cap * sizeof(float));
    float  *vl  = (float *) malloc((size_t) cap * sizeof(float));
    float  *vf  = (float *) malloc((size_t) cap * sizeof(float));
    float  *pr  = (float *) malloc((size_t) cap * sizeof(float));
    float  *pp  = (float *) malloc((size_t) cap * sizeof(float));
    float  *p0  = (float *) malloc((size_t) cap * sizeof(float));
    float  *p1  = (float *) malloc((size_t) cap * sizeof(float));
    float  *p2  = (float *) malloc((size_t) cap * sizeof(float));
    float  *p3  = (float *) malloc((size_t) cap * sizeof(float));

    while (fgets(line, sizeof(line), fp) != NULL)
    {
        if (line[0] == '\n' || line[0] == '\r' || line[0] == '#')
        {
            continue;
        }
        double vals[32];
        int    nv = 0;
        char  *q  = line;
        while (nv < 32 && *q != '\0')
        {
            char *endp = NULL;
            vals[nv++] = strtod(q, &endp);
            if (endp == q)
            {
                break;
            }
            q = endp;
            while (*q == ' ' || *q == ',')
            {
                q++;
            }
        }
        if (nv <= c_t || nv <= c_ws)
        {
            continue;
        }
        if (n >= cap)
        {
            cap *= 2;
            t_s = (double *) realloc(t_s, (size_t) cap * sizeof(double));
            ws  = (float *) realloc(ws, (size_t) cap * sizeof(float));
            wd  = (float *) realloc(wd, (size_t) cap * sizeof(float));
            be  = (float *) realloc(be, (size_t) cap * sizeof(float));
            cn2 = (float *) realloc(cn2, (size_t) cap * sizeof(float));
            vr  = (float *) realloc(vr, (size_t) cap * sizeof(float));
            vt  = (float *) realloc(vt, (size_t) cap * sizeof(float));
            vl  = (float *) realloc(vl, (size_t) cap * sizeof(float));
            vf  = (float *) realloc(vf, (size_t) cap * sizeof(float));
            pr  = (float *) realloc(pr, (size_t) cap * sizeof(float));
            pp  = (float *) realloc(pp, (size_t) cap * sizeof(float));
            p0  = (float *) realloc(p0, (size_t) cap * sizeof(float));
            p1  = (float *) realloc(p1, (size_t) cap * sizeof(float));
            p2  = (float *) realloc(p2, (size_t) cap * sizeof(float));
            p3  = (float *) realloc(p3, (size_t) cap * sizeof(float));
        }
        t_s[n] = vals[c_t];
        ws[n]  = (float) vals[c_ws];
        wd[n]  = (c_wd >= 0 && c_wd < nv) ? (float) vals[c_wd] : 0.0f;
        be[n]  = (c_be >= 0 && c_be < nv) ? (float) vals[c_be] : 0.0f;
        cn2[n] = (c_cn2 >= 0 && c_cn2 < nv) ? (float) vals[c_cn2] : 1.0f;
        vr[n]  = (c_vr >= 0 && c_vr < nv) ? (float) vals[c_vr] : 0.0f;
        vt[n]  = (c_vt >= 0 && c_vt < nv) ? (float) vals[c_vt] : 0.0f;
        vl[n]  = (c_vl >= 0 && c_vl < nv) ? (float) vals[c_vl] : 0.0f;
        vf[n]  = (c_vf >= 0 && c_vf < nv) ? (float) vals[c_vf] : 0.0f;
        pr[n]  = (c_pr >= 0 && c_pr < nv) ? (float) vals[c_pr] : 0.0f;
        pp[n]  = (c_pp >= 0 && c_pp < nv) ? (float) vals[c_pp] : 0.0f;
        p0[n]  = (c_p[0] >= 0 && c_p[0] < nv) ? (float) vals[c_p[0]] : 0.0f;
        p1[n]  = (c_p[1] >= 0 && c_p[1] < nv) ? (float) vals[c_p[1]] : 0.0f;
        p2[n]  = (c_p[2] >= 0 && c_p[2] < nv) ? (float) vals[c_p[2]] : 0.0f;
        p3[n]  = (c_p[3] >= 0 && c_p[3] < nv) ? (float) vals[c_p[3]] : 0.0f;
        n++;
    }
    fclose(fp);

    if (n < 2)
    {
        free(t_s); free(ws); free(wd); free(be); free(cn2);
        free(vr); free(vt); free(vl); free(vf); free(pr); free(pp);
        free(p0); free(p1); free(p2); free(p3);
        return -1;
    }

    wctx->has_perturb     = 1;
    wctx->n_pert          = n;
    wctx->t_s             = t_s;
    wctx->wind_scale      = ws;
    wctx->wind_deg        = wd;
    wctx->burst_env       = be;
    wctx->cn2_scale       = cn2;
    wctx->vib_rms_nm      = vr;
    wctx->vib_tip_nm      = vt;
    wctx->vib_tilt_nm     = vl;
    wctx->vib_foc_nm      = vf;
    wctx->petal_rms_nm    = pr;
    wctx->petal_ptv_nm    = pp;
    wctx->petal_p_nm[0]   = p0;
    wctx->petal_p_nm[1]   = p1;
    wctx->petal_p_nm[2]   = p2;
    wctx->petal_p_nm[3]   = p3;
    return 0;
}

/* Exact 4-connected BFS island segmentation + E/N/W/S sort matching cacaosim_perturb.c */
static void build_nonatm_pupil_basis(
    const char     *report_dir,
    const char     *telem_dir,
    tlm_wind_ctx_t *wctx)
{
    float *raw_pup = NULL;
    int    nx = 0, ny = 0;
    char   path[TLM_PATH_MAX + 64];

    const char *cands[3][2] = {
        { report_dir, "wf_pupil_mask.fits" },
        { telem_dir,  "csim_pup.fits" },
        { report_dir, "csim_pup.fits" },
    };
    for (int i = 0; i < 3; i++)
    {
        snprintf(path, sizeof(path), "%s/%s", cands[i][0], cands[i][1]);
        if (access(path, R_OK) == 0 && tlm_fits_read_2d(path, &raw_pup, &nx, &ny) == 0 &&
            nx == ny && nx >= 16)
        {
            break;
        }
        free(raw_pup);
        raw_pup = NULL;
    }

    int      N    = 128;
    uint8_t *mask = NULL;
    if (raw_pup != NULL)
    {
        /* Use stride-2 min pooling when nx >= 192 so thin V-spiders NEVER bridge across islands */
        if (nx >= 192 && (nx % 2 == 0))
        {
            int step = (nx >= 384) ? (nx / 128) : 2;
            N        = nx / step;
            mask     = (uint8_t *) calloc((size_t) N * (size_t) N, 1u);
            for (int y = 0; y < N; y++)
            {
                for (int x = 0; x < N; x++)
                {
                    int all_on = 1;
                    for (int dy = 0; dy < step && all_on; dy++)
                    {
                        for (int dx = 0; dx < step; dx++)
                        {
                            if (raw_pup[(y * step + dy) * nx + (x * step + dx)] <= 0.5f)
                            {
                                all_on = 0;
                                break;
                            }
                        }
                    }
                    mask[y * N + x] = (uint8_t) all_on;
                }
            }
        }
        else
        {
            N    = nx;
            mask = (uint8_t *) calloc((size_t) N * (size_t) N, 1u);
            for (int i = 0; i < N * N; i++)
            {
                mask[i] = (raw_pup[i] > 0.5f) ? 1u : 0u;
            }
        }
        free(raw_pup);
    }
    else
    {
        /* Fallback synthetic Subaru V-spider pupil (128x128) */
        N    = 128;
        mask = (uint8_t *) calloc((size_t) N * (size_t) N, 1u);
        double mid = 0.5 * (double) (N - 1);
        double r_o = 0.468 * (double) N;
        double r_i = 0.307 * r_o;
        for (int y = 0; y < N; y++)
        {
            for (int x = 0; x < N; x++)
            {
                double dx = (double) x - mid;
                double dy = (double) y - mid;
                double r  = hypot(dx, dy);
                if (r <= r_o && r >= r_i)
                {
                    /* 51.75 deg V-spider arms */
                    double d1 = fabs(dy - 1.268 * dx) / hypot(1.0, 1.268);
                    double d2 = fabs(dy + 1.268 * dx) / hypot(1.0, 1.268);
                    if (d1 > 2.2 && d2 > 2.2)
                    {
                        mask[y * N + x] = 1u;
                    }
                }
            }
        }
    }

    size_t   npix   = (size_t) N * (size_t) N;
    int8_t  *island = (int8_t *) malloc(npix);
    int32_t *raw    = (int32_t *) malloc(npix * sizeof(int32_t));
    int32_t *queue  = (int32_t *) malloc(npix * sizeof(int32_t));
    memset(island, -1, npix);
    for (size_t i = 0; i < npix; i++)
    {
        raw[i] = -1;
    }

    size_t act_tot = 0;
    for (size_t i = 0; i < npix; i++)
    {
        if (mask[i])
        {
            act_tot++;
        }
    }

    int    comp_id = 0;
    size_t comp_cnt[32];
    double comp_sx[32], comp_sy[32];
    memset(comp_cnt, 0, sizeof(comp_cnt));
    memset(comp_sx, 0, sizeof(comp_sx));
    memset(comp_sy, 0, sizeof(comp_sy));

    for (int y = 0; y < N; y++)
    {
        for (int x = 0; x < N; x++)
        {
            int idx = y * N + x;
            if (!mask[idx] || raw[idx] >= 0)
            {
                continue;
            }
            int cid = (comp_id < 32) ? comp_id : 31;
            int qh = 0, qt = 0;
            raw[idx]    = cid;
            queue[qt++] = idx;
            while (qh < qt)
            {
                int cur = queue[qh++];
                int cx  = cur % N;
                int cy  = cur / N;
                comp_cnt[cid]++;
                comp_sx[cid] += (double) cx;
                comp_sy[cid] += (double) cy;
                static const int kdx[4] = { -1, 1, 0, 0 };
                static const int kdy[4] = { 0, 0, -1, 1 };
                for (int d = 0; d < 4; d++)
                {
                    int nx2 = cx + kdx[d];
                    int ny2 = cy + kdy[d];
                    if (nx2 >= 0 && ny2 >= 0 && nx2 < N && ny2 < N)
                    {
                        int nidx = ny2 * N + nx2;
                        if (mask[nidx] && raw[nidx] < 0)
                        {
                            raw[nidx]   = cid;
                            queue[qt++] = nidx;
                        }
                    }
                }
            }
            if (comp_id < 32)
            {
                comp_id++;
            }
        }
    }

    int    kept[4];
    double ang[4], kmx[4], kmy[4];
    int    nk     = 0;
    double mid    = 0.5 * (double) (N - 1);
    size_t min_px = (act_tot > 100u) ? (act_tot / 100u) : 1u;

    for (int c = 0; c < comp_id && nk < 4; c++)
    {
        if (comp_cnt[c] >= min_px)
        {
            double mx = comp_sx[c] / (double) comp_cnt[c];
            double my = comp_sy[c] / (double) comp_cnt[c];
            double a  = atan2(my - mid, mx - mid);
            if (a < -0.25 * M_PI)
            {
                a += 2.0 * M_PI;
            }
            kept[nk] = c;
            ang[nk]  = a;
            kmx[nk]  = mx;
            kmy[nk]  = my;
            nk++;
        }
    }
    /* Sort by angle -> 0=East, 1=North, 2=West, 3=South */
    for (int i = 1; i < nk; i++)
    {
        int    kc = kept[i];
        double ka = ang[i], kx = kmx[i], ky = kmy[i];
        int    j = i - 1;
        while (j >= 0 && ang[j] > ka)
        {
            kept[j + 1] = kept[j];
            ang[j + 1]  = ang[j];
            kmx[j + 1]  = kmx[j];
            kmy[j + 1]  = kmy[j];
            j--;
        }
        kept[j + 1] = kc;
        ang[j + 1]  = ka;
        kmx[j + 1]  = kx;
        kmy[j + 1]  = ky;
    }
    if (nk >= 2)
    {
        for (size_t i = 0; i < npix; i++)
        {
            for (int k = 0; k < nk; k++)
            {
                if (raw[i] == kept[k])
                {
                    island[i] = (int8_t) k;
                    break;
                }
            }
        }
        for (int k = 0; k < nk; k++)
        {
            wctx->pn_cx[k] = (float) kmx[k];
            wctx->pn_cy[k] = (float) kmy[k];
        }
    }
    else
    {
        /* Quadrant fallback for unspidered pupils */
        nk = 4;
        double sx[4] = { 0 }, sy[4] = { 0 };
        size_t sc[4] = { 0 };
        for (int y = 0; y < N; y++)
        {
            for (int x = 0; x < N; x++)
            {
                int idx = y * N + x;
                if (!mask[idx])
                {
                    continue;
                }
                double a = atan2((double) y - mid, (double) x - mid);
                if (a < -0.25 * M_PI)
                {
                    a += 2.0 * M_PI;
                }
                int q = (int) floor((a + 0.25 * M_PI) / (0.5 * M_PI));
                if (q < 0) { q = 0; }
                if (q > 3) { q = 3; }
                island[idx] = (int8_t) q;
                sx[q] += (double) x;
                sy[q] += (double) y;
                sc[q]++;
            }
        }
        for (int k = 0; k < 4; k++)
        {
            wctx->pn_cx[k] = (sc[k] > 0u) ? (float) (sx[k] / (double) sc[k]) : (float) mid;
            wctx->pn_cy[k] = (sc[k] > 0u) ? (float) (sy[k] / (double) sc[k]) : (float) mid;
        }
    }
    free(raw);
    free(queue);

    /* Precompute pupil-orthonormalized Z2 (Tip), Z3 (Tilt), Z4 (Focus) */
    float *z2 = (float *) calloc(npix, sizeof(float));
    float *z3 = (float *) calloc(npix, sizeof(float));
    float *z4 = (float *) calloc(npix, sizeof(float));
    double rmax = 1.0;
    for (int y = 0; y < N; y++)
    {
        for (int x = 0; x < N; x++)
        {
            if (mask[y * N + x])
            {
                double r = hypot((double) x - mid, (double) y - mid);
                if (r > rmax)
                {
                    rmax = r;
                }
            }
        }
    }
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (int y = 0; y < N; y++)
    {
        for (int x = 0; x < N; x++)
        {
            int idx = y * N + x;
            if (!mask[idx])
            {
                continue;
            }
            double xn = ((double) x - mid) / rmax;
            double yn = ((double) y - mid) / rmax;
            double f2 = xn;
            double f3 = yn;
            double f4 = 2.0 * (xn * xn + yn * yn) - 1.0;
            z2[idx]   = (float) f2;
            z3[idx]   = (float) f3;
            z4[idx]   = (float) f4;
            m2 += f2;
            m3 += f3;
            m4 += f4;
        }
    }
    if (act_tot > 0u)
    {
        m2 /= (double) act_tot;
        m3 /= (double) act_tot;
        m4 /= (double) act_tot;
        double s2 = 0.0, s3 = 0.0, s4 = 0.0;
        for (size_t i = 0; i < npix; i++)
        {
            if (!mask[i])
            {
                continue;
            }
            z2[i] -= (float) m2;
            z3[i] -= (float) m3;
            z4[i] -= (float) m4;
            s2 += (double) z2[i] * (double) z2[i];
            s3 += (double) z3[i] * (double) z3[i];
            s4 += (double) z4[i] * (double) z4[i];
        }
        double inv2 = (s2 > 1e-12) ? (1.0 / sqrt(s2 / (double) act_tot)) : 1.0;
        double inv3 = (s3 > 1e-12) ? (1.0 / sqrt(s3 / (double) act_tot)) : 1.0;
        double inv4 = (s4 > 1e-12) ? (1.0 / sqrt(s4 / (double) act_tot)) : 1.0;
        for (size_t i = 0; i < npix; i++)
        {
            if (!mask[i])
            {
                continue;
            }
            z2[i] = (float) ((double) z2[i] * inv2);
            z3[i] = (float) ((double) z3[i] * inv3);
            z4[i] = (float) ((double) z4[i] * inv4);
        }
    }

    wctx->has_nonatm_pupil = 1;
    wctx->pn_n             = N;
    wctx->pn_mask          = mask;
    wctx->pn_island        = island;
    wctx->pn_z2            = z2;
    wctx->pn_z3            = z3;
    wctx->pn_z4            = z4;
    wctx->pn_n_islands     = nk;
}

void tlm_wind_load(
    const char     *telem_dir,
    const char     *report_dir,
    double          base_seeing_arcsec,
    double          t0_clip,
    double          t1_clip,
    tlm_wind_ctx_t *wctx)
{
    memset(wctx, 0, sizeof(*wctx));
    wctx->base_seeing_arcsec = (base_seeing_arcsec > 0.05) ? base_seeing_arcsec : 0.80;
    wctx->regime_ramp_s      = 0.5;
    wctx->radar_vmax         = 45.0;
    wctx->nonatm_vlim_nm     = 2500.0f;
    wctx->vib_arrow_scale_nm = 120.0f;

    load_windlayers_json(report_dir, telem_dir, wctx);
    load_regime_schedule(report_dir, telem_dir, wctx);
    (void) load_perturb_csv(report_dir, telem_dir, wctx);
    build_nonatm_pupil_basis(report_dir, telem_dir, wctx);

    /* Auto-size radar outer ring & Non-Atm display range across [t0_clip, t1_clip] */
    double max_spd = 30.0;
    double max_pet = 0.0;
    double max_vib = 0.0;
    int    n_samp  = 90;
    for (int i = 0; i < n_samp; i++)
    {
        double           tt = t0_clip + (t1_clip - t0_clip) * ((double) i / (double) (n_samp - 1));
        tlm_wind_state_t st;
        tlm_wind_eval(wctx, tt, &st);
        for (int k = 0; k < wctx->n_layers; k++)
        {
            if (st.spd[k] > max_spd)
            {
                max_spd = st.spd[k];
            }
        }
        for (int j = 0; j < 4; j++)
        {
            if (fabs(st.petal_p_nm[j]) > max_pet)
            {
                max_pet = fabs(st.petal_p_nm[j]);
            }
        }
        double vtt = hypot(st.vib_tip_nm, st.vib_tilt_nm);
        if (vtt > max_vib)
        {
            max_vib = vtt;
        }
        if (st.vib_rms_nm > max_vib)
        {
            max_vib = st.vib_rms_nm;
        }
    }

    double r_ceil;
    if (max_spd <= 28.5)      { r_ceil = 30.0; }
    else if (max_spd <= 43.5) { r_ceil = 45.0; }
    else if (max_spd <= 58.0) { r_ceil = 60.0; }
    else                      { r_ceil = fmin(90.0, ceil((max_spd * 1.08) / 15.0) * 15.0); }
    wctx->radar_vmax = r_ceil;

    wctx->nonatm_has_petal = (max_pet > 80.0) ? 1 : 0;
    if (wctx->nonatm_has_petal)
    {
        double vl = ceil((max_pet * 1.15) / 500.0) * 500.0;
        if (vl < 1500.0) { vl = 1500.0; }
        if (vl > 4500.0) { vl = 4500.0; }
        wctx->nonatm_vlim_nm = (float) vl;
    }
    else
    {
        double vl = ceil((fmax(max_vib * 2.5, 100.0)) / 50.0) * 50.0;
        if (vl < 100.0) { vl = 100.0; }
        if (vl > 1000.0) { vl = 1000.0; }
        wctx->nonatm_vlim_nm = (float) vl;
    }
    wctx->vib_arrow_scale_nm = (float) fmax(80.0, ceil((max_vib * 1.25) / 20.0) * 20.0);
}

void tlm_wind_free(tlm_wind_ctx_t *wctx)
{
    if (wctx == NULL)
    {
        return;
    }
    free(wctx->t_s);
    free(wctx->wind_scale);
    free(wctx->wind_deg);
    free(wctx->burst_env);
    free(wctx->cn2_scale);
    free(wctx->vib_rms_nm);
    free(wctx->vib_tip_nm);
    free(wctx->vib_tilt_nm);
    free(wctx->vib_foc_nm);
    free(wctx->petal_rms_nm);
    free(wctx->petal_ptv_nm);
    for (int j = 0; j < 4; j++)
    {
        free(wctx->petal_p_nm[j]);
    }
    free(wctx->pn_mask);
    free(wctx->pn_island);
    free(wctx->pn_z2);
    free(wctx->pn_z3);
    free(wctx->pn_z4);
    memset(wctx, 0, sizeof(*wctx));
}

static int find_nearest_t(const double *arr, int n, double t_s)
{
    int lo = 0, hi = n - 1;
    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] < t_s)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    if (lo > 0 && fabs(arr[lo - 1] - t_s) < fabs(arr[lo] - t_s))
    {
        return lo - 1;
    }
    return lo;
}

static void eval_regime_base(
    const tlm_wind_ctx_t *wctx,
    double                t_s,
    double               *out_spd,
    double               *out_rot,
    double               *out_see,
    char                 *out_id,
    size_t                id_cap,
    char                 *out_short,
    size_t                short_cap)
{
    *out_spd = 1.0;
    *out_rot = 0.0;
    *out_see = 1.0;
    snprintf(out_id, id_cap, "R0");
    snprintf(out_short, short_cap, "Nom");
    if (wctx->n_regimes <= 0)
    {
        return;
    }

    const tlm_regime_seg_t *cur = &wctx->regimes[0];
    for (int i = 0; i < wctx->n_regimes; i++)
    {
        if (t_s >= wctx->regimes[i].t_start_s - 1e-6)
        {
            cur = &wctx->regimes[i];
        }
    }
    const tlm_regime_seg_t *prev = cur;
    if (cur->prev_id[0] != '\0')
    {
        for (int i = 0; i < wctx->n_regimes; i++)
        {
            if (strcmp(wctx->regimes[i].id, cur->prev_id) == 0)
            {
                prev = &wctx->regimes[i];
                break;
            }
        }
    }

    double dt     = t_s - cur->t_start_s;
    double ramp_s = wctx->regime_ramp_s;
    double w      = 1.0;
    if (dt < 0.0)
    {
        w = 0.0;
    }
    else if (cur->t_start_s > 1e-6 && ramp_s > 1e-6 && dt < ramp_s)
    {
        w = 0.5 * (1.0 - cos(M_PI * dt / ramp_s));
    }

    *out_spd = prev->wind_spd_scale + w * (cur->wind_spd_scale - prev->wind_spd_scale);
    *out_rot = prev->wind_rot_deg + w * (cur->wind_rot_deg - prev->wind_rot_deg);
    *out_see = prev->seeing_scale + w * (cur->seeing_scale - prev->seeing_scale);
    snprintf(out_id, id_cap, "%s", cur->id);
    if (fabs(cur->wind_rot_deg) > 1.0)
    {
        snprintf(out_short, short_cap, "%s %+.0f\xC2\xB0", cur->id, cur->wind_rot_deg);
    }
    else
    {
        snprintf(out_short, short_cap, "%s Nom", cur->id);
    }
}

void tlm_wind_eval(const tlm_wind_ctx_t *wctx, double t_s, tlm_wind_state_t *out)
{
    memset(out, 0, sizeof(*out));
    double reg_spd = 1.0, reg_rot = 0.0, reg_see = 1.0;
    eval_regime_base(wctx, t_s, &reg_spd, &reg_rot, &reg_see, out->reg_id, sizeof(out->reg_id),
                     out->reg_short, sizeof(out->reg_short));

    double w_scl = reg_spd;
    double w_deg = reg_rot;
    double benv  = 0.0;
    double cn2_s = pow(fmax(reg_see, 0.1), 5.0 / 6.0);

    if (wctx->has_perturb && wctx->n_pert > 0)
    {
        int idx           = find_nearest_t(wctx->t_s, wctx->n_pert, t_s);
        w_scl             = (double) wctx->wind_scale[idx];
        w_deg             = (double) wctx->wind_deg[idx];
        benv              = (double) wctx->burst_env[idx];
        cn2_s             = (double) wctx->cn2_scale[idx];
        out->vib_rms_nm   = (double) wctx->vib_rms_nm[idx];
        out->vib_tip_nm   = (double) wctx->vib_tip_nm[idx];
        out->vib_tilt_nm  = (double) wctx->vib_tilt_nm[idx];
        out->vib_foc_nm   = (double) wctx->vib_foc_nm[idx];
        out->petal_rms_nm = (double) wctx->petal_rms_nm[idx];
        out->petal_ptv_nm = (double) wctx->petal_ptv_nm[idx];
        for (int j = 0; j < 4; j++)
        {
            out->petal_p_nm[j] = (double) wctx->petal_p_nm[j][idx];
        }
    }

    out->wind_scale = w_scl;
    out->wind_deg   = w_deg;
    out->burst_env  = benv;
    out->cn2_scale  = cn2_s;

    /* Exact BL vs FA gust partition matching atmturb_dynwind.c (b_wt = 1.0 BL vs 0.35/0.20 FA) */
    double w_b_spd = 0.0, w_b_cn2 = 0.0;
    for (int k = 0; k < wctx->n_layers; k++)
    {
        double ck = wctx->layers[k].cn2_frac;
        w_b_spd += ck * (wctx->layers[k].is_bl ? 1.0 : 0.35);
        w_b_cn2 += ck * (wctx->layers[k].is_bl ? 1.0 : 0.20);
    }
    if (w_b_spd < 1e-6) { w_b_spd = 1.0; }
    if (w_b_cn2 < 1e-6) { w_b_cn2 = 1.0; }

    double see_amp    = pow(fmax(reg_see, 0.1), 5.0 / 6.0);
    double g_frac     = fmin(1.0, fmax(0.0, benv * 1.5));
    double excess_spd = fmax(0.0, w_scl - reg_spd) * g_frac;
    double excess_deg = (w_deg - reg_rot) * g_frac;
    double excess_amp = fmax(0.0, cn2_s - see_amp) * g_frac;

    double cn2_tot = 0.0, v53_sum = 0.0, vx_sum = 0.0, vy_sum = 0.0;
    for (int k = 0; k < wctx->n_layers; k++)
    {
        const tlm_wind_layer_t *L    = &wctx->layers[k];
        double                  bws  = L->is_bl ? 1.0 : 0.35;
        double                  bwc  = L->is_bl ? 1.0 : 0.20;
        double                  spdk = (w_scl - excess_spd) + (excess_spd / w_b_spd) * bws;
        if (spdk < 0.25) { spdk = 0.25; }
        if (spdk > 4.00) { spdk = 4.00; }
        double degk = (w_deg - excess_deg) + (excess_deg / w_b_spd) * bws;
        double ampk = (cn2_s - excess_amp) + (excess_amp / w_b_cn2) * bwc;
        if (ampk < 0.20) { ampk = 0.20; }
        if (ampk > 3.50) { ampk = 3.50; }

        double rad = degk * (M_PI / 180.0);
        double cs  = cos(rad);
        double sn  = sin(rad);
        double vx  = spdk * (cs * L->vx_mps - sn * L->vy_mps);
        double vy  = spdk * (sn * L->vx_mps + cs * L->vy_mps);
        double spd = hypot(vx, vy);
        double cl  = L->cn2_frac * ampk * ampk;

        out->vx[k]       = vx;
        out->vy[k]       = vy;
        out->spd[k]      = spd;
        out->cn2_live[k] = cl;

        cn2_tot += cl;
        v53_sum += cl * pow(fmax(spd, 0.05), 5.0 / 3.0);
        vx_sum += cl * vx;
        vy_sum += cl * vy;
    }

    if (cn2_tot < 1e-9)
    {
        cn2_tot = 1.0;
    }
    out->v_eff         = pow(v53_sum / cn2_tot, 3.0 / 5.0);
    out->vx_mean       = vx_sum / cn2_tot;
    out->vy_mean       = vy_sum / cn2_tot;
    out->seeing_arcsec = wctx->base_seeing_arcsec * pow(cn2_tot, 3.0 / 5.0);
    double r0_500 = 0.98 * 0.5e-6 / (fmax(out->seeing_arcsec, 0.05) * (M_PI / (180.0 * 3600.0)));
    out->tau0_ms  = 0.314 * r0_500 / fmax(out->v_eff, 0.5) * 1000.0;
}

void tlm_wind_draw_strip_decor(
    cs_raster_t          *r,
    const cs_axes_t      *ax,
    const tlm_wind_ctx_t *wctx,
    double                t0_actual,
    double                t1_actual,
    int                   x_is_sec)
{
    if (r == NULL || ax == NULL || wctx == NULL)
    {
        return;
    }

    /* 1. Amber vertical bands wherever burst_env > 0.15 */
    if (wctx->has_perturb && wctx->n_pert > 1)
    {
        int i0 = find_nearest_t(wctx->t_s, wctx->n_pert, t0_actual);
        int i1 = find_nearest_t(wctx->t_s, wctx->n_pert, t1_actual);
        if (i0 > 0) { i0--; }
        if (i1 < wctx->n_pert - 1) { i1++; }

        int    in_g = 0;
        double g0   = t0_actual;
        for (int i = i0; i <= i1; i++)
        {
            int flag = (wctx->burst_env[i] > 0.15f);
            if (flag && !in_g)
            {
                in_g = 1;
                g0   = fmax(wctx->t_s[i], t0_actual);
            }
            else if ((!flag || i == i1) && in_g)
            {
                in_g      = 0;
                double g1 = fmin(wctx->t_s[i], t1_actual);
                double x0 = x_is_sec ? g0 : ((g0 - t0_actual) * 1000.0);
                double x1 = x_is_sec ? g1 : ((g1 - t0_actual) * 1000.0);
                int    p0 = (int) lroundf(cs_ax_x2px(ax, x0));
                int    p1 = (int) lroundf(cs_ax_x2px(ax, x1));
                if (p0 < ax->x + 1) { p0 = ax->x + 1; }
                if (p1 > ax->x + ax->w - 1) { p1 = ax->x + ax->w - 1; }
                if (p1 > p0)
                {
                    cs_ras_fill_rect(r, p0, ax->y + 1, p1 - p0, ax->h - 2,
                                     cs_rgba(251u, 146u, 60u, 48u));
                }
            }
        }
    }

    /* 2. Regime dividers & compact top labels */
    for (int i = 0; i < wctx->n_regimes; i++)
    {
        const tlm_regime_seg_t *S = &wctx->regimes[i];
        if (S->t_end_s <= t0_actual + 1e-6 || S->t_start_s >= t1_actual - 1e-6)
        {
            continue;
        }
        double ts_vis = fmax(S->t_start_s, t0_actual);
        double x_vis  = x_is_sec ? ts_vis : ((ts_vis - t0_actual) * 1000.0);
        if (S->t_start_s > t0_actual + 1e-4 && S->t_start_s < t1_actual - 1e-4)
        {
            cs_ax_vline(r, ax, x_vis, 1.1f, cs_rgba(100u, 116u, 139u, 195u), 1);
        }
        int  px = (int) lroundf(cs_ax_x2px(ax, x_vis)) + 5;
        char rlbl[48];
        if (fabs(S->wind_rot_deg) > 1.0)
        {
            snprintf(rlbl, sizeof(rlbl), "%s: %+.0f\xC2\xB0", S->id, S->wind_rot_deg);
        }
        else
        {
            snprintf(rlbl, sizeof(rlbl), "%s: Nom", S->id);
        }
        if (px < ax->x + ax->w - 58)
        {
            cs_ras_draw_text(r, px, ax->y + 4, CS_FONT_SANS_BOLD, 10, cs_rgb(71u, 85u, 105u),
                             CS_ALIGN_LEFT, rlbl);
        }
    }
}

/* Draw tiny rotated diamond marker for Cn2-weighted mean wind */
static void draw_diamond(cs_raster_t *r, float cx, float cy, float rad, cs_rgba_t fill, cs_rgba_t ec)
{
    float xs[4] = { cx, cx + rad, cx, cx - rad };
    float ys[4] = { cy - rad, cy, cy + rad, cy };
    cs_ras_fill_poly(r, xs, ys, 4, fill);
    for (int i = 0; i < 4; i++)
    {
        int j = (i + 1) & 3;
        cs_ras_line_aa(r, xs[i], ys[i], xs[j], ys[j], 1.1f, ec);
    }
}

void tlm_wind_draw_col5_panels(
    cs_raster_t            *r,
    const tlm_wind_ctx_t   *wctx,
    double                  t_s,
    double                  trail_s,
    int                     col_x,
    int                     col_w,
    int                     row1_y,
    int                     row2_y,
    int                     sq,
    const tlm_wind_state_t *st)
{
    if (r == NULL || wctx == NULL || st == NULL)
    {
        return;
    }

    const int    nl      = wctx->n_layers;
    const double benv    = st->burst_env;
    const int    is_gust = (benv > 0.15);

    /* =========================================================================
     * PART A: Row 1, Col 5 — Dark-Navy 2D Polar Wind Velocity Radar (vx, vy)
     * ========================================================================= */
    cs_rgba_t card_ec = is_gust ? cs_rgb(249u, 115u, 22u) : cs_rgb(51u, 65u, 85u);
    cs_ras_fill_rect(r, col_x, row1_y, col_w, sq, cs_rgb(15u, 23u, 42u));
    cs_ras_stroke_rect(r, col_x, row1_y, col_w, sq, is_gust ? 2 : 1, card_ec);

    const int   rad_box = sq; /* 256 px square on left of 332 px card */
    const float cx0     = (float) (col_x + rad_box / 2);
    const float cy0     = (float) (row1_y + rad_box / 2);
    const float R_px    = (float) (rad_box / 2 - 14);
    const float vmax    = (float) wctx->radar_vmax;
    const float px_per  = R_px / (vmax > 1.0f ? vmax : 45.0f);

    /* Concentric speed rings (vmax/3, 2*vmax/3, vmax) */
    for (int ri = 1; ri <= 3; ri++)
    {
        float rv = vmax * ((float) ri / 3.0f);
        float rp = rv * px_per;
        if (ri < 3)
        {
            cs_ras_circle_dashed(r, cx0, cy0, rp, 0.9f, 4.0f, cs_rgb(51u, 65u, 85u));
        }
        else
        {
            cs_ras_circle_aa(r, cx0, cy0, rp, 1.0f, cs_rgb(71u, 85u, 105u));
        }
        char rlbl[16];
        snprintf(rlbl, sizeof(rlbl), "%.0f", rv);
        cs_ras_draw_text(r, (int) lroundf(cx0 + rp * 0.707f), (int) lroundf(cy0 + rp * 0.707f) + 2,
                         CS_FONT_MONO, 9, cs_rgb(100u, 116u, 139u), CS_ALIGN_CENTER, rlbl);
    }
    /* Crosshair axes */
    cs_ras_line_aa(r, cx0 - R_px, cy0, cx0 + R_px, cy0, 0.8f, cs_rgb(51u, 65u, 85u));
    cs_ras_line_aa(r, cx0, cy0 - R_px, cx0, cy0 + R_px, 0.8f, cs_rgb(51u, 65u, 85u));

    /* Compass labels */
    cs_ras_draw_text(r, (int) lroundf(cx0), row1_y + 5, CS_FONT_SANS_BOLD, 9,
                     cs_rgb(148u, 163u, 184u), CS_ALIGN_CENTER, "N (+vy)");
    cs_ras_draw_text(r, (int) lroundf(cx0), row1_y + sq - 13, CS_FONT_SANS, 9,
                     cs_rgb(100u, 116u, 139u), CS_ALIGN_CENTER, "S");
    cs_ras_draw_text(r, col_x + rad_box - 5, (int) lroundf(cy0) - 11, CS_FONT_SANS, 9,
                     cs_rgb(100u, 116u, 139u), CS_ALIGN_RIGHT, "E");
    cs_ras_draw_text(r, col_x + 5, (int) lroundf(cy0) - 11, CS_FONT_SANS, 9,
                     cs_rgb(100u, 116u, 139u), CS_ALIGN_LEFT, "W");
    cs_ras_draw_text(r, col_x + 6, row1_y + sq - 13, CS_FONT_MONO, 9,
                     cs_rgb(100u, 116u, 139u), CS_ALIGN_LEFT, "m/s");

    /* Nominal R0 ghost crosshairs (+) */
    for (int k = 0; k < nl; k++)
    {
        float nx = cx0 + (float) wctx->layers[k].vx_mps * px_per;
        float ny = cy0 - (float) wctx->layers[k].vy_mps * px_per;
        cs_ras_line_aa(r, nx - 2.5f, ny, nx + 2.5f, ny, 0.9f, cs_rgb(71u, 85u, 105u));
        cs_ras_line_aa(r, nx, ny - 2.5f, nx, ny + 2.5f, 0.9f, cs_rgb(71u, 85u, 105u));
    }

    /* Fading comet trails over `trail_s` */
    const int n_tr = 20;
    float     tx[20][TLM_MAX_LAYERS];
    float     ty[20][TLM_MAX_LAYERS];
    for (int j = 0; j < n_tr; j++)
    {
        double           tj = t_s - trail_s * (1.0 - (double) j / (double) (n_tr - 1));
        tlm_wind_state_t sj;
        tlm_wind_eval(wctx, tj, &sj);
        for (int k = 0; k < nl; k++)
        {
            tx[j][k] = cx0 + (float) sj.vx[k] * px_per;
            ty[j][k] = cy0 - (float) sj.vy[k] * px_per;
        }
    }
    for (int k = 0; k < nl; k++)
    {
        cs_rgba_t lc = layer_color(k);
        for (int j = 0; j < n_tr - 1; j++)
        {
            float frac = (float) (j + 1) / (float) (n_tr - 1);
            uint8_t a  = (uint8_t) lroundf(16.0f + 195.0f * frac * frac);
            float   lw = 0.8f + 1.8f * frac;
            cs_ras_line_aa(r, tx[j][k], ty[j][k], tx[j + 1][k], ty[j + 1][k], lw,
                           cs_rgba(lc.r, lc.g, lc.b, a));
        }
    }

    /* Pulsing orange gust halos around BL spots when burst_env > 0.15 */
    const float rad_scale = 23.0f;
    if (is_gust)
    {
        for (int k = 0; k < nl; k++)
        {
            if (!wctx->layers[k].is_bl)
            {
                continue;
            }
            float sx  = cx0 + (float) st->vx[k] * px_per;
            float sy  = cy0 - (float) st->vy[k] * px_per;
            float rad = fmaxf(4.5f, rad_scale * (float) sqrt(fmax(st->cn2_live[k], 0.01)));
            uint8_t a1 = (uint8_t) lround(115.0 * fmin(1.0, benv));
            uint8_t a2 = (uint8_t) lround(60.0 * fmin(1.0, benv));
            cs_ras_circle_aa(r, sx, sy, rad * 1.60f, 1.6f, cs_rgba(251u, 146u, 60u, a1));
            cs_ras_circle_aa(r, sx, sy, rad * 2.20f, 1.2f, cs_rgba(251u, 146u, 60u, a2));
        }
    }

    /* Sort layers largest Cn2 first so smaller overlapping BL layers stay visible on top */
    int order[TLM_MAX_LAYERS];
    for (int k = 0; k < nl; k++)
    {
        order[k] = k;
    }
    for (int i = 1; i < nl; i++)
    {
        int key = order[i];
        int j   = i - 1;
        while (j >= 0 && st->cn2_live[order[j]] < st->cn2_live[key])
        {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    for (int oi = 0; oi < nl; oi++)
    {
        int       k   = order[oi];
        float     sx  = cx0 + (float) st->vx[k] * px_per;
        float     sy  = cy0 - (float) st->vy[k] * px_per;
        float     rad = fmaxf(4.2f, rad_scale * (float) sqrt(fmax(st->cn2_live[k], 0.01)));
        cs_rgba_t lc  = layer_color(k);
        cs_ras_fill_circle(r, sx, sy, rad, cs_rgba(lc.r, lc.g, lc.b, 185u));
        cs_ras_circle_aa(r, sx, sy, rad, 1.3f, cs_rgb(255u, 255u, 255u));
    }

    /* Selective crisp layer labels (L0=10m BL, L4=7.8k Jet) */
    for (int k = 0; k < nl; k++)
    {
        if (k != 0 && k != 4)
        {
            continue;
        }
        float sx = cx0 + (float) st->vx[k] * px_per;
        float sy = cy0 - (float) st->vy[k] * px_per;
        float rad = fmaxf(4.2f, rad_scale * (float) sqrt(fmax(st->cn2_live[k], 0.01)));
        char  lbl[24];
        snprintf(lbl, sizeof(lbl), "%s", (k == 0) ? "10m BL" : "7.8k Jet");
        int lx = (int) lroundf(sx);
        int ly = (int) lroundf(sy + rad + 4.0f);
        if (ly > row1_y + sq - 24)
        {
            ly = (int) lroundf(sy - rad - 13.0f);
        }
        if (lx < col_x + 28) { lx = col_x + 28; }
        if (lx > col_x + rad_box - 30) { lx = col_x + rad_box - 30; }
        int tw = cs_font_measure_text(CS_FONT_SANS_BOLD, 9, lbl, NULL, NULL, NULL);
        cs_ras_fill_round_rect(r, lx - tw / 2 - 3, ly - 1, tw + 6, 12, 3,
                               cs_rgba(15u, 23u, 42u, 185u), cs_rgba(0u, 0u, 0u, 0u), 0);
        cs_ras_draw_text(r, lx, ly, CS_FONT_SANS_BOLD, 9, layer_color(k), CS_ALIGN_CENTER, lbl);
    }

    /* Cn2-weighted mean wind dotted vector + white diamond */
    float mx = cx0 + (float) st->vx_mean * px_per;
    float my = cy0 - (float) st->vy_mean * px_per;
    cs_ras_line_dashed(r, cx0, cy0, mx, my, 1.1f, 3.0f, 3.0f, cs_rgba(226u, 232u, 240u, 195u));
    draw_diamond(r, mx, my, 4.5f, cs_rgb(255u, 255u, 255u), cs_rgb(15u, 23u, 42u));

    /* Radar corner badges */
    char gbadge[32];
    if (is_gust)
    {
        snprintf(gbadge, sizeof(gbadge), "GUST %d%%", (int) llround(100.0 * benv));
        int gw = cs_font_measure_text(CS_FONT_SANS_BOLD, 10, gbadge, NULL, NULL, NULL);
        cs_ras_fill_round_rect(r, col_x + 5, row1_y + 5, gw + 10, 17, 4, cs_rgb(234u, 88u, 12u),
                               cs_rgb(253u, 186u, 116u), 1);
        cs_ras_draw_text(r, col_x + 10, row1_y + 8, CS_FONT_SANS_BOLD, 10,
                         cs_rgb(255u, 255u, 255u), CS_ALIGN_LEFT, gbadge);
    }
    else
    {
        cs_ras_fill_round_rect(r, col_x + 5, row1_y + 5, 40, 16, 4, cs_rgb(30u, 41u, 59u),
                               cs_rgb(71u, 85u, 105u), 1);
        cs_ras_draw_text(r, col_x + 25, row1_y + 8, CS_FONT_SANS_BOLD, 9,
                         cs_rgb(203u, 213u, 225u), CS_ALIGN_CENTER, "CALM");
    }
    cs_ras_draw_text(r, col_x + rad_box - 5, row1_y + 6, CS_FONT_SANS, 9,
                     cs_rgb(148u, 163u, 184u), CS_ALIGN_RIGHT, "D\xE2\x88\x9D\xE2\x88\x9A" "Cn\xC2\xB2");

    /* Bottom-right colored BL / FA dot hint inside radar */
    cs_ras_fill_circle(r, (float) (col_x + rad_box - 54), (float) (row1_y + sq - 9), 3.2f,
                       k_layer_cols[0]);
    cs_ras_draw_text(r, col_x + rad_box - 48, row1_y + sq - 13, CS_FONT_SANS, 9,
                     cs_rgb(203u, 213u, 225u), CS_ALIGN_LEFT, "BL");
    cs_ras_fill_circle(r, (float) (col_x + rad_box - 26), (float) (row1_y + sq - 9), 3.2f,
                       k_layer_cols[4]);
    cs_ras_draw_text(r, col_x + rad_box - 20, row1_y + sq - 13, CS_FONT_SANS, 9,
                     cs_rgb(203u, 213u, 225u), CS_ALIGN_LEFT, "FA");

    /* Right altitude color key column inside dark card (x = col_x + 258 .. col_x + 330) */
    int kx = col_x + rad_box + 2;
    int kw = col_w - rad_box - 4;
    cs_ras_line_aa(r, (float) (kx - 2), (float) (row1_y + 8), (float) (kx - 2),
                   (float) (row1_y + sq - 8), 0.9f, cs_rgb(30u, 41u, 59u));
    cs_ras_draw_text(r, kx + kw / 2, row1_y + 8, CS_FONT_SANS_BOLD, 9, cs_rgb(148u, 163u, 184u),
                     CS_ALIGN_CENTER, "Alt AGL");
    int n_show = (nl < 7) ? nl : 7;
    for (int k = 0; k < n_show; k++)
    {
        int       yy = row1_y + 28 + k * 27;
        cs_rgba_t lc = layer_color(k);
        cs_ras_fill_circle(r, (float) (kx + 11), (float) (yy + 5), 4.2f, lc);
        cs_ras_circle_aa(r, (float) (kx + 11), (float) (yy + 5), 4.2f, 0.8f,
                         cs_rgb(255u, 255u, 255u));
        cs_ras_draw_text(r, kx + 20, yy, CS_FONT_MONO, 10, cs_rgb(226u, 232u, 240u), CS_ALIGN_LEFT,
                         wctx->layers[k].label);
    }
    draw_diamond(r, (float) (kx + 11), (float) (row1_y + sq - 28), 3.6f, cs_rgb(255u, 255u, 255u),
                 cs_rgb(15u, 23u, 42u));
    cs_ras_draw_text(r, kx + 20, row1_y + sq - 33, CS_FONT_SANS, 9, cs_rgb(148u, 163u, 184u),
                     CS_ALIGN_LEFT, "Mean");
    cs_ras_draw_text(r, kx + 11, row1_y + sq - 18, CS_FONT_MONO_BOLD, 10, cs_rgb(100u, 116u, 139u),
                     CS_ALIGN_CENTER, "+");
    cs_ras_draw_text(r, kx + 20, row1_y + sq - 18, CS_FONT_SANS, 9, cs_rgb(148u, 163u, 184u),
                     CS_ALIGN_LEFT, "Nom");

    /* =========================================================================
     * PART B: Row 2, Col 5 (Top) — Layer Speed & Cn2 Horizontal Bar Profile
     * ========================================================================= */
    const int bx     = col_x + 36;
    const int by     = row2_y + 1;
    const int bw     = col_w - 42;
    const int bh     = 100;
    const double sp_max = wctx->radar_vmax + 4.0;

    cs_ras_fill_rect(r, bx, by, bw, bh, cs_rgb(248u, 250u, 252u));
    /* Vertical grid ticks at 0, vmax/3, 2*vmax/3, vmax */
    for (int ti = 0; ti <= 3; ti++)
    {
        double tv = wctx->radar_vmax * ((double) ti / 3.0);
        int    px = bx + (int) lround((tv / sp_max) * (double) bw);
        if (ti > 0 && px < bx + bw)
        {
            cs_ras_line_dashed(r, (float) px, (float) (by + 1), (float) px, (float) (by + bh - 1),
                               0.8f, 3.0f, 3.0f, cs_rgb(226u, 232u, 240u));
        }
        cs_ras_fill_rect(r, px, by + bh, 1, 3, cs_rgb(148u, 163u, 184u));
        char tlbl[16];
        snprintf(tlbl, sizeof(tlbl), "%.0f", tv);
        cs_ras_draw_text(r, px, by + bh + 4, CS_FONT_SANS, 9, cs_rgb(71u, 85u, 105u),
                         CS_ALIGN_CENTER, tlbl);
    }
    cs_ras_line_aa(r, (float) bx, (float) by, (float) bx, (float) (by + bh), 1.0f,
                   cs_rgb(148u, 163u, 184u));
    cs_ras_line_aa(r, (float) bx, (float) (by + bh), (float) (bx + bw), (float) (by + bh), 1.0f,
                   cs_rgb(148u, 163u, 184u));

    double cn2_tot = 0.0;
    for (int k = 0; k < nl; k++)
    {
        cn2_tot += st->cn2_live[k];
    }
    if (cn2_tot < 1e-9) { cn2_tot = 1.0; }

    int n_bar = (nl < 7) ? nl : 7;
    double step_y = (double) (bh - 4) / (double) n_bar;
    int    bar_h  = (int) fmax(7.0, step_y * 0.68);
    for (int k = 0; k < n_bar; k++)
    {
        /* Bottom = L0 (10m), Top = L6 (19.5k) */
        int       yc = by + bh - 3 - (int) lround(((double) k + 0.5) * step_y);
        int       y0 = yc - bar_h / 2;
        int       bl = (int) lround(fmin(st->spd[k], sp_max) / sp_max * (double) bw);
        int       nl_px = (int) lround(fmin(wctx->layers[k].speed_mps, sp_max) / sp_max * (double) bw);
        cs_rgba_t lc = layer_color(k);
        if (bl > 1)
        {
            cs_ras_fill_rect(r, bx + 1, y0, bl, bar_h, cs_rgba(lc.r, lc.g, lc.b, 230u));
            cs_ras_stroke_rect(r, bx + 1, y0, bl, bar_h, 1, cs_rgb(30u, 41u, 59u));
        }
        /* Gust surge inner orange bar on BL layers */
        if (is_gust && wctx->layers[k].is_bl && bl > nl_px + 4)
        {
            cs_ras_fill_rect(r, bx + 1 + nl_px, yc - 1, bl - nl_px - 1, 3,
                             cs_rgba(234u, 88u, 12u, 175u));
        }
        /* Nominal R0 baseline tick marker */
        cs_ras_fill_rect(r, bx + nl_px, y0 - 1, 2, bar_h + 2, cs_rgb(51u, 65u, 85u));

        /* Layer altitude label on left */
        cs_ras_draw_text(r, bx - 4, yc - 5, CS_FONT_SANS_BOLD, 9, cs_rgb(30u, 41u, 59u),
                         CS_ALIGN_RIGHT, wctx->layers[k].label);
        /* Cn2 % cleanly right of both live bar and nominal R0 baseline tick */
        char plbl[16];
        snprintf(plbl, sizeof(plbl), "%.0f%%", 100.0 * st->cn2_live[k] / cn2_tot);
        int end_x = (bl > nl_px) ? bl : nl_px;
        int tx_p  = bx + end_x + 5;
        if (tx_p > bx + bw - 22) { tx_p = bx + bw - 22; }
        cs_ras_draw_text(r, tx_p, yc - 5, CS_FONT_SANS_BOLD, 9, cs_rgb(51u, 65u, 85u),
                         CS_ALIGN_LEFT, plbl);
    }
    cs_ras_draw_text(r, bx + bw / 2, by + bh + 15, CS_FONT_SANS, 9, cs_rgb(71u, 85u, 105u),
                     CS_ALIGN_CENTER, "Speed [m/s] (ticks=R0, %=Cn\xC2\xB2)");

    /* =========================================================================
     * PART C: Row 2, Col 5 (Bottom Left) — Non-Atm WF (Petaling + Vibrations) Insert
     * ========================================================================= */
    const int bot_y = row2_y + 132;
    const int psz   = 118;
    const int px0   = col_x + 2;
    const int py0   = bot_y + 16;

    const int use_um = (wctx->nonatm_vlim_nm >= 1000.0f);
    cs_ras_draw_text(r, px0 + psz / 2 + 4, bot_y, CS_FONT_SANS_BOLD, 10,
                     cs_rgb(180u, 83u, 9u), CS_ALIGN_CENTER,
                     use_um ? "Non-Atm: Petal+Vib [\xC2\xB5m]" : "Non-Atm: Petal+Vib [nm]");

    if (wctx->has_nonatm_pupil && wctx->pn_n > 0)
    {
        const int    N    = wctx->pn_n;
        const size_t npix = (size_t) N * (size_t) N;
        float       *wf_m = (float *) malloc(npix * sizeof(float));
        if (wf_m != NULL)
        {
            double pmean = 0.0;
            size_t pcnt  = 0u;
            for (size_t i = 0; i < npix; i++)
            {
                if (!wctx->pn_mask[i])
                {
                    wf_m[i] = NAN;
                    continue;
                }
                int   isl = (int) wctx->pn_island[i];
                float v   = (float) (st->vib_tip_nm * (double) wctx->pn_z2[i] +
                                   st->vib_tilt_nm * (double) wctx->pn_z3[i] +
                                   st->vib_foc_nm * (double) wctx->pn_z4[i]);
                if (isl >= 0 && isl < 4)
                {
                    v += (float) st->petal_p_nm[isl];
                }
                wf_m[i] = v;
                pmean += (double) v;
                pcnt++;
            }
            if (pcnt > 0u)
            {
                float pm = (float) (pmean / (double) pcnt);
                for (size_t i = 0; i < npix; i++)
                {
                    if (wctx->pn_mask[i])
                    {
                        wf_m[i] -= pm;
                    }
                }
            }

            cs_ras_blit_f32(r, px0, py0, psz, psz, wf_m, N, N, -wctx->nonatm_vlim_nm,
                            wctx->nonatm_vlim_nm, CS_CMAP_RDBU_R, CS_SCALE_LINEAR, 1,
                            cs_rgb(11u, 17u, 32u));
            free(wf_m);

            /* Crisp amber border around Non-Atm WF pupil map */
            cs_ras_stroke_rect(r, px0, py0, psz, psz, 1, cs_rgb(217u, 119u, 6u));

            /* Numeric petal piston labels centered on the 4 islands (when petaling active) */
            if (wctx->nonatm_has_petal && wctx->pn_n_islands == 4)
            {
                for (int j = 0; j < 4; j++)
                {
                    float fx = wctx->pn_cx[j] / (float) (N - 1);
                    float fy = 1.0f - (wctx->pn_cy[j] / (float) (N - 1)); /* flip_y = 1 */
                    int   lx = px0 + (int) lroundf(fx * (float) (psz - 1));
                    int   ly = py0 + (int) lroundf(fy * (float) (psz - 1));
                    char  pl[16];
                    snprintf(pl, sizeof(pl), "%+.1f", st->petal_p_nm[j] * 1e-3);
                    int tw = cs_font_measure_text(CS_FONT_SANS_BOLD, 9, pl, NULL, NULL, NULL);
                    cs_ras_fill_round_rect(r, lx - tw / 2 - 2, ly - 6, tw + 4, 12, 3,
                                           cs_rgba(15u, 23u, 42u, 185u), cs_rgba(0u, 0u, 0u, 0u), 0);
                    cs_ras_draw_text(r, lx, ly - 5, CS_FONT_SANS_BOLD, 9, cs_rgb(255u, 255u, 255u),
                                     CS_ALIGN_CENTER, pl);
                }
            }

            /* Live Vibration Tip/Tilt vector reticle inside dark central obstruction! */
            float co_cx = (float) px0 + 0.5f * (float) (psz - 1);
            float co_cy = (float) py0 + 0.5f * (float) (psz - 1);
            float co_r  = 13.0f;
            cs_ras_circle_aa(r, co_cx, co_cy, co_r, 0.8f, cs_rgba(100u, 116u, 139u, 150u));
            cs_ras_line_aa(r, co_cx - co_r + 2.0f, co_cy, co_cx + co_r - 2.0f, co_cy, 0.7f,
                           cs_rgba(100u, 116u, 139u, 120u));
            cs_ras_line_aa(r, co_cx, co_cy - co_r + 2.0f, co_cx, co_cy + co_r - 2.0f, 0.7f,
                           cs_rgba(100u, 116u, 139u, 120u));
            float vsc = (wctx->vib_arrow_scale_nm > 1.0f) ? wctx->vib_arrow_scale_nm : 120.0f;
            float vx_px = (float) (st->vib_tip_nm / (double) vsc) * (co_r - 2.0f);
            float vy_px = -(float) (st->vib_tilt_nm / (double) vsc) * (co_r - 2.0f);
            float vm    = hypotf(vx_px, vy_px);
            if (vm > co_r - 2.0f)
            {
                vx_px *= (co_r - 2.0f) / vm;
                vy_px *= (co_r - 2.0f) / vm;
            }
            cs_ras_line_aa(r, co_cx, co_cy, co_cx + vx_px, co_cy + vy_px, 1.6f,
                           cs_rgb(250u, 204u, 21u));
            cs_ras_fill_circle(r, co_cx + vx_px, co_cy + vy_px, 2.6f, cs_rgb(250u, 204u, 21u));
        }

        /* Slim RdBu_r colorbar right next to Non-Atm pupil */
        int cbx = px0 + psz + 3;
        int cbw = 7;
        for (int row = 0; row < psz; row++)
        {
            float     t = 1.0f - ((float) row / (float) (psz - 1));
            cs_rgba_t c = cs_cmap_sample(CS_CMAP_RDBU_R, t);
            cs_ras_fill_rect(r, cbx, py0 + row, cbw, 1, c);
        }
        cs_ras_stroke_rect(r, cbx, py0, cbw, psz, 1, cs_rgb(100u, 116u, 139u));
        char top_l[16], bot_l[16];
        if (use_um)
        {
            snprintf(top_l, sizeof(top_l), "+%.1f", wctx->nonatm_vlim_nm * 1e-3f);
            snprintf(bot_l, sizeof(bot_l), "-%.1f", wctx->nonatm_vlim_nm * 1e-3f);
        }
        else
        {
            snprintf(top_l, sizeof(top_l), "+%.0f", wctx->nonatm_vlim_nm);
            snprintf(bot_l, sizeof(bot_l), "-%.0f", wctx->nonatm_vlim_nm);
        }
        cs_ras_draw_text(r, cbx + cbw + 3, py0 - 3, CS_FONT_SANS, 9, cs_rgb(71u, 85u, 105u),
                         CS_ALIGN_LEFT, top_l);
        cs_ras_draw_text(r, cbx + cbw + 3, py0 + psz / 2 - 4, CS_FONT_SANS, 9,
                         cs_rgb(71u, 85u, 105u), CS_ALIGN_LEFT, "0");
        cs_ras_draw_text(r, cbx + cbw + 3, py0 + psz - 8, CS_FONT_SANS, 9, cs_rgb(71u, 85u, 105u),
                         CS_ALIGN_LEFT, bot_l);
    }

    /* =========================================================================
     * PART D: Row 2, Col 5 (Bottom Right) — Compact Stacked Atmosphere/Non-Atm KPI Cards
     * ========================================================================= */
    const int kpi_x = col_x + 158;
    const int kpi_w = col_w - 158;
    const int kh    = 30;
    const int kgap  = 4;
    const int ky0   = bot_y + 2;

    char v1[24], s1[24], v2[24], s2[24], v3[24], s3[24], v4[24], s4[24];
    snprintf(v1, sizeof(v1), "%.1f m/s", st->v_eff);
    snprintf(s1, sizeof(s1), "x%.2f", st->wind_scale);
    snprintf(v2, sizeof(v2), "%.2f\"", st->seeing_arcsec);
    snprintf(s2, sizeof(s2), "%.1fms", st->tau0_ms);
    snprintf(v3, sizeof(v3), "%d%%", (int) llround(100.0 * benv));
    snprintf(s3, sizeof(s3), "%s", is_gust ? "BURST" : "Calm");
    if (wctx->nonatm_has_petal)
    {
        snprintf(v4, sizeof(v4), "%.2f\xC2\xB5m", st->petal_ptv_nm * 1e-3);
    }
    else
    {
        snprintf(v4, sizeof(v4), "%.0fnm", st->petal_ptv_nm);
    }
    snprintf(s4, sizeof(s4), "Vib %.0fnm", st->vib_rms_nm);

    struct
    {
        const char *lbl;
        const char *val;
        const char *sub;
        cs_rgba_t   vcol;
        cs_rgba_t   bg;
        cs_rgba_t   ec;
    } cards[4] = {
        { "v_eff", v1, s1, cs_rgb(2u, 132u, 199u), cs_rgb(248u, 250u, 252u),
          cs_rgb(203u, 213u, 225u) },
        { "See/\xCF\x84" "0", v2, s2, cs_rgb(124u, 58u, 237u), cs_rgb(248u, 250u, 252u),
          cs_rgb(203u, 213u, 225u) },
        { "Gust", v3, s3,
          is_gust ? cs_rgb(234u, 88u, 12u) : cs_rgb(100u, 116u, 139u),
          is_gust ? cs_rgb(255u, 247u, 237u) : cs_rgb(248u, 250u, 252u),
          is_gust ? cs_rgb(251u, 146u, 60u) : cs_rgb(203u, 213u, 225u) },
        { "LWE", v4, s4, cs_rgb(180u, 83u, 9u), cs_rgb(255u, 251u, 235u),
          cs_rgb(245u, 158u, 11u) },
    };

    for (int i = 0; i < 4; i++)
    {
        int cy = ky0 + i * (kh + kgap);
        cs_ras_fill_round_rect(r, kpi_x, cy, kpi_w, kh, 5, cards[i].bg, cards[i].ec, 1);
        cs_ras_draw_text(r, kpi_x + 6, cy + 10, CS_FONT_SANS_BOLD, 9, cs_rgb(100u, 116u, 139u),
                         CS_ALIGN_LEFT, cards[i].lbl);
        cs_ras_draw_text(r, kpi_x + 54, cy + 8, CS_FONT_SANS_BOLD, 12, cards[i].vcol,
                         CS_ALIGN_LEFT, cards[i].val);
        cs_ras_draw_text(r, kpi_x + kpi_w - 6, cy + 10, CS_FONT_SANS, 9, cs_rgb(71u, 85u, 105u),
                         CS_ALIGN_RIGHT, cards[i].sub);
    }
}
