// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_panels.c
 * @brief   WFS ref-sub, Strehl PSF normalization, DM stencil/plate solver & Row-0 WF/DM panels
 */

#include "tools/tlm_internal.h"
#include "pupil/cacaosim_pupil.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── WFS Reference Subtraction (`acquireWFSim` Formula) ───────────────────── */

static int tlm_flt_cmp(const void *a, const void *b)
{
    float fa = *(const float *) a;
    float fb = *(const float *) b;
    return (fa > fb) - (fa < fb);
}

int tlm_compute_wfs_refsub(
    const tlm_cube_t *raw,
    const char       *calib_dir,
    double            dark_adu_hint,
    tlm_cube_t       *out_sig)
{
    memset(out_sig, 0, sizeof(*out_sig));
    if (raw == NULL || raw->data == NULL || raw->n <= 0)
    {
        return -1;
    }
    const int    nfr  = raw->n;
    const int    ny   = raw->ny;
    const int    nx   = raw->nx;
    const size_t npix = (size_t) nx * (size_t) ny;

    float *wmsk = NULL;
    int    mx = 0, my = 0;
    char   path[TLM_PATH_MAX];
    snprintf(path, sizeof(path), "%s/wfsmask.fits", calib_dir);
    if (access(path, R_OK) == 0 && tlm_fits_read_2d(path, &wmsk, &mx, &my) == 0)
    {
        if (mx != nx || my != ny)
        {
            free(wmsk);
            wmsk = NULL;
        }
    }

    float *wref = NULL;
    int    rx = 0, ry = 0;
    snprintf(path, sizeof(path), "%s/wfsref.fits", calib_dir);
    if (access(path, R_OK) == 0 && tlm_fits_read_2d(path, &wref, &rx, &ry) == 0)
    {
        if (rx != nx || ry != ny)
        {
            free(wref);
            wref = NULL;
        }
    }

    float *wdark = NULL;
    int    dx = 0, dy = 0;
    snprintf(path, sizeof(path), "%s/wfsdark.fits", calib_dir);
    if (access(path, R_OK) == 0 && tlm_fits_read_2d(path, &wdark, &dx, &dy) == 0)
    {
        if (dx != nx || dy != ny)
        {
            free(wdark);
            wdark = NULL;
        }
    }

    /* Scalar dark pedestal fallback when wfsdark.fits is absent:
     * prefer explicit dark_adu_hint (>= 0), otherwise estimate median of unmasked pixels. */
    double scalar_dark = 0.0;
    if (wdark == NULL)
    {
        if (isfinite(dark_adu_hint) && dark_adu_hint >= 0.0)
        {
            scalar_dark = dark_adu_hint;
        }
        else if (wmsk != NULL)
        {
            float *bg  = (float *) malloc(npix * sizeof(float));
            size_t nbg = 0;
            if (bg != NULL)
            {
                const float *fr0 = raw->data;
                for (size_t p = 0; p < npix; p++)
                {
                    if (wmsk[p] < 0.5f && isfinite(fr0[p]))
                    {
                        bg[nbg++] = fr0[p];
                    }
                }
                if (nbg >= 16u)
                {
                    qsort(bg, nbg, sizeof(float), tlm_flt_cmp);
                    double med = (double) bg[nbg / 2u];
                    if (med > 0.0)
                    {
                        scalar_dark = med;
                    }
                }
                free(bg);
            }
        }
    }

    float *sig = (float *) malloc((size_t) nfr * npix * sizeof(float));
    if (sig == NULL)
    {
        free(wmsk);
        free(wref);
        free(wdark);
        return -1;
    }

    const double floor_term = 1.0 * (double) npix;
#pragma omp parallel for schedule(static)
    for (int f = 0; f < nfr; f++)
    {
        const float *src  = raw->data + (size_t) f * npix;
        float       *dst  = sig + (size_t) f * npix;
        double       flux = 0.0;
        for (size_t p = 0; p < npix; p++)
        {
            double m  = (wmsk != NULL) ? (double) wmsk[p] : 1.0;
            double dk = (wdark != NULL) ? (double) wdark[p] : scalar_dark;
            flux += ((double) src[p] - dk) * m;
        }
        double denom = flux + floor_term;
        if (denom < 1e-12)
        {
            denom = 1e-12;
        }
        double inv = 1.0 / denom;
        for (size_t p = 0; p < npix; p++)
        {
            double m   = (wmsk != NULL) ? (double) wmsk[p] : 1.0;
            double dk  = (wdark != NULL) ? (double) wdark[p] : scalar_dark;
            double im1 = ((double) src[p] - dk) * inv * m;
            dst[p]     = (wref != NULL) ? (float) (im1 - (double) wref[p]) : (float) im1;
        }
    }

    if (wref == NULL)
    {
        double *mean = (double *) calloc(npix, sizeof(double));
        if (mean != NULL)
        {
            for (int f = 0; f < nfr; f++)
            {
                const float *fr = sig + (size_t) f * npix;
                for (size_t p = 0; p < npix; p++)
                {
                    mean[p] += (double) fr[p];
                }
            }
            double inv_n = 1.0 / (double) nfr;
            for (size_t p = 0; p < npix; p++)
            {
                mean[p] *= inv_n;
            }
            for (int f = 0; f < nfr; f++)
            {
                float *fr = sig + (size_t) f * npix;
                for (size_t p = 0; p < npix; p++)
                {
                    fr[p] = (float) ((double) fr[p] - mean[p]);
                }
            }
            free(mean);
        }
    }

    free(wmsk);
    free(wref);
    free(wdark);
    out_sig->data = sig;
    out_sig->n    = nfr;
    out_sig->ny   = ny;
    out_sig->nx   = nx;
    return 0;
}

static void tlm_append_sup_int(int val, char *out, size_t cap)
{
    static const char *const k_sup[10] = {
        "\xE2\x81\xB0", "\xC2\xB9", "\xC2\xB2", "\xC2\xB3", "\xE2\x81\xB4",
        "\xE2\x81\xB5", "\xE2\x81\xB6", "\xE2\x81\xB7", "\xE2\x81\xB8", "\xE2\x81\xB9",
    };
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%d", val);
    size_t pos = strlen(out);
    for (const char *p = tmp; *p != '\0' && pos + 5u < cap; p++)
    {
        const char *g = (*p == '-') ? "\xE2\x81\xBB" : k_sup[*p - '0'];
        size_t      l = strlen(g);
        memcpy(out + pos, g, l);
        pos += l;
    }
    out[pos] = '\0';
}

void tlm_scale_wfs_refsub(
    const tlm_cube_t *sig,
    double            pct,
    tlm_cube_t       *out_disp,
    double           *out_lim,
    char             *out_exp_lbl,
    size_t            exp_cap)
{
    size_t nelem   = (size_t) sig->n * (size_t) sig->ny * (size_t) sig->nx;
    double raw_lim = tlm_percentile_f32(sig->data, nelem, pct, 1, 1);
    if (!isfinite(raw_lim) || raw_lim <= 1e-12)
    {
        raw_lim = tlm_percentile_f32(sig->data, nelem, pct, 0, 1);
    }
    if (!isfinite(raw_lim) || raw_lim <= 1e-12)
    {
        raw_lim = 1e-6;
    }
    int    exp10 = (int) floor(log10(raw_lim));
    double scale = pow(10.0, -(double) exp10);
    double lim   = raw_lim * scale;
    if (lim < 0.1)
    {
        lim = 0.1;
    }

    float *disp = (float *) malloc(nelem * sizeof(float));
    if (disp != NULL)
    {
        float sf = (float) scale;
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nelem; i++)
        {
            disp[i] = sig->data[i] * sf;
        }
    }
    out_disp->data = disp;
    out_disp->n    = sig->n;
    out_disp->ny   = sig->ny;
    out_disp->nx   = sig->nx;
    *out_lim       = lim;
    snprintf(out_exp_lbl, exp_cap, "\xC3\x97" "10");
    tlm_append_sup_int(exp10, out_exp_lbl, exp_cap);
}

/* ── Strehl-Normalized PSF Calibration ────────────────────────────────────── */

static int tlm_dbl_cmp(const void *a, const void *b)
{
    double da = *(const double *) a;
    double db = *(const double *) b;
    return (da > db) - (da < db);
}

int tlm_normalize_psf_to_strehl(
    const tlm_cube_t *raw,
    const char       *report_dir,
    const char       *bkey,
    const char       *skey,
    double            bias_adu,
    tlm_cube_t       *out_sr)
{
    memset(out_sr, 0, sizeof(*out_sr));
    const int    nfr  = raw->n;
    const int    ny   = raw->ny;
    const int    nx   = raw->nx;
    const size_t npix = (size_t) nx * (size_t) ny;
    const int    c0   = nx / 2;
    const double r_fov = 0.45 * (double) nx;

    double *frame_tot = (double *) calloc((size_t) nfr, sizeof(double));
    for (int f = 0; f < nfr; f++)
    {
        const float *fr = raw->data + (size_t) f * npix;
        double       s  = 0.0;
        for (int y = 0; y < ny; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                if (hypot((double) (x - c0), (double) (y - c0)) <= r_fov)
                {
                    double v = (double) fr[(size_t) y * (size_t) nx + (size_t) x] - bias_adu;
                    if (v > 0.0)
                    {
                        s += v;
                    }
                }
            }
        }
        frame_tot[f] = s;
    }
    qsort(frame_tot, (size_t) nfr, sizeof(double), tlm_dbl_cmp);
    double cube_tot = frame_tot[nfr / 2];
    free(frame_tot);

    char   dl_p[TLM_PATH_MAX], det_p[TLM_PATH_MAX];
    snprintf(dl_p, sizeof(dl_p), "%s/psf_%s_dl.fits", report_dir, bkey);
    snprintf(det_p, sizeof(det_p), "%s/det_%s_%s_dl.fits", report_dir, bkey, skey);

    double adu_per_sr = -1.0;
    float *dl_img     = NULL;
    float *det_dl     = NULL;
    int    dlx = 0, dly = 0, dtx = 0, dty = 0;
    if (access(dl_p, R_OK) == 0)
    {
        (void) tlm_fits_read_2d(dl_p, &dl_img, &dlx, &dly);
    }
    if (dl_img != NULL && dlx == nx && dly == ny && access(det_p, R_OK) == 0 &&
        tlm_fits_read_2d(det_p, &det_dl, &dtx, &dty) == 0 && dtx == nx && dty == ny)
    {
        double dl_core = 0.0, det_core = 0.0, det_tot = 0.0;
        for (int y = 0; y < ny; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                double r  = hypot((double) (x - c0), (double) (y - c0));
                size_t p  = (size_t) y * (size_t) nx + (size_t) x;
                double ds = (double) det_dl[p] - bias_adu;
                if (ds < 0.0)
                {
                    ds = 0.0;
                }
                if (r <= 20.0)
                {
                    dl_core += (double) dl_img[p];
                    det_core += ds;
                }
                if (r <= r_fov)
                {
                    det_tot += ds;
                }
            }
        }
        if (dl_core < 1e-9)
        {
            dl_core = 1e-9;
        }
        double base = det_core / dl_core;
        if (base < 1e-6)
        {
            base = 1e-6;
        }
        if (det_tot > 1.0 && cube_tot > 1.0)
        {
            double ratio = cube_tot / det_tot;
            if (ratio < 0.45 || ratio > 2.2)
            {
                base *= ratio;
            }
        }
        adu_per_sr = base;
    }
    else if (dl_img != NULL && dlx == nx && dly == ny)
    {
        double dl_tot = 0.0;
        for (int y = 0; y < ny; y++)
        {
            for (int x = 0; x < nx; x++)
            {
                if (hypot((double) (x - c0), (double) (y - c0)) <= r_fov)
                {
                    dl_tot += (double) dl_img[(size_t) y * (size_t) nx + (size_t) x];
                }
            }
        }
        if (dl_tot < 1e-9)
        {
            dl_tot = 1e-9;
        }
        adu_per_sr = (cube_tot > 1.0 ? cube_tot : 1.0) / dl_tot;
    }
    free(dl_img);
    free(det_dl);

    size_t nelem = (size_t) nfr * npix;
    float *sr    = (float *) malloc(nelem * sizeof(float));
    if (sr == NULL)
    {
        return -1;
    }
    if (adu_per_sr <= 0.0)
    {
        double p99 = tlm_percentile_f32(raw->data, nelem, 99.99, 0, 0) - bias_adu;
        adu_per_sr = (p99 > 1.0) ? p99 : 1.0;
    }
    const double inv = 1.0 / adu_per_sr;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nelem; i++)
    {
        double v = (double) raw->data[i] - bias_adu;
        sr[i]    = (v > 0.0) ? (float) (v * inv) : 0.0f;
    }

    out_sr->data = sr;
    out_sr->n    = nfr;
    out_sr->ny   = ny;
    out_sr->nx   = nx;
    return 0;
}

/* ── 16-Tap DM Stencil & Banded-Cholesky Static Coupled-Plate Solver ──────── */

typedef struct
{
    int    nwf;
    int    nact_x;
    int    nact_y;
    int   *idxs; /* [nwf*nwf * 16] */
    float *ws;   /* [nwf*nwf * 16] */
} tlm_dm_stencil_t;

static double tlm_catmull_rom_w(double d)
{
    double a = fabs(d);
    if (a < 1.0)
    {
        return (1.5 * a - 2.5) * a * a + 1.0;
    }
    if (a < 2.0)
    {
        return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    }
    return 0.0;
}

static int tlm_detect_dm1_has_sstat(const char *report_dir)
{
    if (report_dir == NULL || report_dir[0] == '\0')
    {
        return 0;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/multirate_preshaper_stats.json", report_dir);
    FILE *fp = fopen(path, "r");
    if (fp == NULL)
    {
        return 0;
    }
    char   buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    const char *p = strstr(buf, "\"has_sstat\"");
    if (p == NULL)
    {
        return 0;
    }
    p = strchr(p, ':');
    if (p == NULL)
    {
        return 0;
    }
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
    {
        p++;
    }
    return (strncmp(p, "true", 4) == 0 || *p == '1') ? 1 : 0;
}

static void tlm_build_dm_stencil(
    tlm_dm_stencil_t *st,
    int               nwf,
    int               nact_x,
    int               nact_y,
    double            dm_diam,
    double            if_coupling,
    double            refl_scale)
{
    memset(st, 0, sizeof(*st));
    st->nwf    = nwf;
    st->nact_x = nact_x;
    st->nact_y = nact_y;
    size_t npix = (size_t) nwf * (size_t) nwf;
    st->idxs    = (int *) calloc(npix * 16u, sizeof(int));
    st->ws      = (float *) calloc(npix * 16u, sizeof(float));

    double diam  = (dm_diam > 0.05 && dm_diam <= 1.2) ? dm_diam : 0.9375;
    double span  = diam * (double) nwf;
    double ctr   = 0.5 * (double) (nwf - 1);
    double px    = (nact_x > 1) ? (span / (double) (nact_x - 1)) : span;
    double py    = (nact_y > 1) ? (span / (double) (nact_y - 1)) : span;
    double x0    = ctr - 0.5 * (double) (nact_x - 1) * px;
    double y0    = ctr - 0.5 * (double) (nact_y - 1) * py;
    int    use_bicubic = (if_coupling <= 0.0) ? 1 : 0;
    double coupl = (if_coupling < 0.005) ? 0.005 : ((if_coupling > 0.45) ? 0.45 : if_coupling);
    double alpha = -log(coupl);

    for (int y = 0; y < nwf; y++)
    {
        double fy  = ((double) y - y0) / py;
        int    ay0 = (int) floor(fy) - 1;
        for (int x = 0; x < nwf; x++)
        {
            double fx  = ((double) x - x0) / px;
            int    ax0 = (int) floor(fx) - 1;
            double lsum = 0.0;
            if (!use_bicubic)
            {
                for (int dy = 0; dy < 4; dy++)
                {
                    double ry = fy - (double) (ay0 + dy);
                    for (int dx = 0; dx < 4; dx++)
                    {
                        double rx = fx - (double) (ax0 + dx);
                        lsum += exp(-alpha * (rx * rx + ry * ry));
                    }
                }
            }
            double wsc =
                use_bicubic ? refl_scale : ((lsum > 1e-8) ? (refl_scale / lsum) : refl_scale);
            size_t base = ((size_t) y * (size_t) nwf + (size_t) x) * 16u;
            int    t    = 0;
            for (int dy = 0; dy < 4; dy++)
            {
                int    ay = ay0 + dy;
                double ry = fy - (double) ay;
                double wy = use_bicubic ? tlm_catmull_rom_w(ry) : 1.0;
                for (int dx = 0; dx < 4; dx++)
                {
                    int    ax = ax0 + dx;
                    double rx = fx - (double) ax;
                    if (ax >= 0 && ax < nact_x && ay >= 0 && ay < nact_y)
                    {
                        st->idxs[base + (size_t) t] = ay * nact_x + ax;
                        double gval = use_bicubic
                                          ? (wsc * wy * tlm_catmull_rom_w(rx))
                                          : (wsc * exp(-alpha * (rx * rx + ry * ry)));
                        st->ws[base + (size_t) t] = (float) gval;
                    }
                    else
                    {
                        st->idxs[base + (size_t) t] = 0;
                        st->ws[base + (size_t) t]   = 0.0f;
                    }
                    t++;
                }
            }
        }
    }
}

static void tlm_dm_stencil_free(tlm_dm_stencil_t *st)
{
    free(st->idxs);
    free(st->ws);
    memset(st, 0, sizeof(*st));
}

static void tlm_apply_dm_stencil(
    const tlm_dm_stencil_t *st,
    const tlm_cube_t       *cmd,
    double                  scale,
    tlm_cube_t             *out_opd)
{
    const int    nfr  = cmd->n;
    const int    nwf  = st->nwf;
    const size_t npix = (size_t) nwf * (size_t) nwf;
    const size_t nact = (size_t) cmd->nx * (size_t) cmd->ny;
    float       *out  = (float *) malloc((size_t) nfr * npix * sizeof(float));
    if (out == NULL)
    {
        memset(out_opd, 0, sizeof(*out_opd));
        return;
    }
    const float sf = (float) scale;
#pragma omp parallel for schedule(static)
    for (int f = 0; f < nfr; f++)
    {
        const float *c = cmd->data + (size_t) f * nact;
        float       *o = out + (size_t) f * npix;
        for (size_t p = 0; p < npix; p++)
        {
            const int   *idx = st->idxs + p * 16u;
            const float *w   = st->ws + p * 16u;
            float        s   = 0.0f;
            for (int t = 0; t < 16; t++)
            {
                s += w[t] * c[idx[t]];
            }
            o[p] = s * sf;
        }
    }
    out_opd->data = out;
    out_opd->n    = nfr;
    out_opd->ny   = nwf;
    out_opd->nx   = nwf;
}

typedef struct
{
    int     nx;
    int     ny;
    int     n_act;
    int     bw;
    double  w0_sq;
    int    *act_idx;
    double *L_band; /* lower banded factor [n_act * (bw + 1)], col k: L(k+d, k) at [k*(bw+1)+d] */
} tlm_plate_solver_t;

static int tlm_plate_init(tlm_plate_solver_t *ps, const cacaosim_dm_cfg_t *dc, int nx, int ny)
{
    memset(ps, 0, sizeof(*ps));
    if (dc->dyn_mode != 3 || dc->plate_drive != 1 || nx < 4 || ny < 4)
    {
        return -1;
    }
    int    tot     = nx * ny;
    int   *idx_map = (int *) malloc((size_t) tot * sizeof(int));
    int   *act_idx = (int *) malloc((size_t) tot * sizeof(int));
    double cx      = 0.5 * (double) (nx - 1);
    double cy      = 0.5 * (double) (ny - 1);
    double r_rim   = 0.5 * (double) (nx < ny ? nx : ny) + 0.5;
    int    n_act   = 0;
    for (int y = 0; y < ny; y++)
    {
        for (int x = 0; x < nx; x++)
        {
            int flat = y * nx + x;
            if (((double) x - cx) * ((double) x - cx) + ((double) y - cy) * ((double) y - cy) <=
                r_rim * r_rim)
            {
                idx_map[flat]    = n_act;
                act_idx[n_act++] = flat;
            }
            else
            {
                idx_map[flat] = -1;
            }
        }
    }
    if (n_act <= 0)
    {
        free(idx_map);
        free(act_idx);
        return -1;
    }

    /* Compute max half-bandwidth of L^2 (2-hop neighbor distance in act_idx ordering) */
    int bw = 2 * nx + 2;
    if (bw >= n_act)
    {
        bw = n_act - 1;
    }
    size_t  ld   = (size_t) (bw + 1);
    double *band = (double *) calloc((size_t) n_act * ld, sizeof(double));
    if (band == NULL)
    {
        free(idx_map);
        free(act_idx);
        return -1;
    }

    double pitch_m = (dc->act_pitch_mm > 1e-4f ? (double) dc->act_pitch_mm : 1.5) * 1e-3;
    double f0_hz   = (dc->f0_hz > 1.0f ? (double) dc->f0_hz : 1000.0);
    double wave_c  = (dc->wave_c_ms >= 0.0f ? (double) dc->wave_c_ms : 14.0);
    double beta    = (dc->bend_beta_m2s >= 0.0f ? (double) dc->bend_beta_m2s : 0.0085);
    double w0      = 2.0 * M_PI * f0_hz;
    double w0_sq   = w0 * w0;
    double cm_sq   = (wave_c / pitch_m) * (wave_c / pitch_m);
    double bp_sq   = (beta / (pitch_m * pitch_m)) * (beta / (pitch_m * pitch_m));
    int    rim_free = (dc->rim_bc == 1);

    /* Assemble symmetric banded stiffness K = w0^2 I - cm^2 Lap + bp^2 Lap^2 directly */
    static const int d4[4][2] = { { 0, -1 }, { 0, 1 }, { -1, 0 }, { 1, 0 } };
    for (int k = 0; k < n_act; k++)
    {
        int    ay = act_idx[k] / nx;
        int    ax = act_idx[k] % nx;
        int    nb_idx[5];
        double nb_w[5];
        int    n_nb = 0;
        double diag = 0.0;
        for (int d = 0; d < 4; d++)
        {
            int ny_ = ay + d4[d][0];
            int nx_ = ax + d4[d][1];
            if (nx_ >= 0 && nx_ < nx && ny_ >= 0 && ny_ < ny && idx_map[ny_ * nx + nx_] >= 0)
            {
                nb_idx[n_nb] = idx_map[ny_ * nx + nx_];
                nb_w[n_nb++] = 1.0;
                diag -= 1.0;
            }
            else if (!rim_free)
            {
                diag -= 1.0;
            }
        }
        nb_idx[n_nb] = k;
        nb_w[n_nb++] = diag;

        /* Add w0^2 I and -cm^2 Lap to lower triangle */
        band[(size_t) k * ld + 0u] += w0_sq;
        for (int a = 0; a < n_nb; a++)
        {
            int j = nb_idx[a];
            if (j >= k && j - k <= bw)
            {
                band[(size_t) k * ld + (size_t) (j - k)] -= cm_sq * nb_w[a];
            }
        }
        /* Add bp^2 * (row_k(Lap)^T * row_k(Lap)) since Lap is symmetric */
        for (int a = 0; a < n_nb; a++)
        {
            for (int b = 0; b < n_nb; b++)
            {
                int r = nb_idx[a];
                int c = nb_idx[b];
                if (r >= c && r - c <= bw)
                {
                    band[(size_t) c * ld + (size_t) (r - c)] += bp_sq * nb_w[a] * nb_w[b];
                }
            }
        }
    }
    free(idx_map);

    /* Banded Cholesky factorization A = L L^T in-place (~3 ms for 64x64) */
    for (int k = 0; k < n_act; k++)
    {
        double diag = band[(size_t) k * ld];
        if (diag <= 1e-18)
        {
            diag = 1e-18;
        }
        double inv_d            = 1.0 / sqrt(diag);
        band[(size_t) k * ld] = sqrt(diag);
        int max_d             = (k + bw < n_act) ? bw : (n_act - 1 - k);
        for (int d = 1; d <= max_d; d++)
        {
            band[(size_t) k * ld + (size_t) d] *= inv_d;
        }
        for (int j = 1; j <= max_d; j++)
        {
            double ljk = band[(size_t) k * ld + (size_t) j];
            if (ljk == 0.0)
            {
                continue;
            }
            double *col_j = band + (size_t) (k + j) * ld;
            for (int i = j; i <= max_d; i++)
            {
                col_j[i - j] -= band[(size_t) k * ld + (size_t) i] * ljk;
            }
        }
    }

    ps->nx      = nx;
    ps->ny      = ny;
    ps->n_act   = n_act;
    ps->bw      = bw;
    ps->w0_sq   = w0_sq;
    ps->act_idx = act_idx;
    ps->L_band  = band;
    return 0;
}

static void tlm_plate_free(tlm_plate_solver_t *ps)
{
    free(ps->act_idx);
    free(ps->L_band);
    memset(ps, 0, sizeof(*ps));
}

static void tlm_plate_solve_cube(
    const tlm_plate_solver_t *ps,
    const tlm_cube_t         *cmd,
    tlm_cube_t               *out)
{
    const int    nfr  = cmd->n;
    const size_t tot  = (size_t) ps->nx * (size_t) ps->ny;
    const size_t ld   = (size_t) (ps->bw + 1);
    float       *res  = (float *) calloc((size_t) nfr * tot, sizeof(float));
    if (res == NULL)
    {
        memset(out, 0, sizeof(*out));
        return;
    }

#pragma omp parallel
    {
        double *x = (double *) malloc((size_t) ps->n_act * sizeof(double));
#pragma omp for schedule(static)
        for (int f = 0; f < nfr; f++)
        {
            const float *cf = cmd->data + (size_t) f * tot;
            for (int k = 0; k < ps->n_act; k++)
            {
                x[k] = ps->w0_sq * (double) cf[ps->act_idx[k]];
            }
            /* Forward solve L y = rhs */
            for (int k = 0; k < ps->n_act; k++)
            {
                const double *ck = ps->L_band + (size_t) k * ld;
                double        yk = x[k] / ck[0];
                x[k]             = yk;
                int max_d        = (k + ps->bw < ps->n_act) ? ps->bw : (ps->n_act - 1 - k);
                for (int d = 1; d <= max_d; d++)
                {
                    x[k + d] -= ck[d] * yk;
                }
            }
            /* Back solve L^T sol = y */
            for (int k = ps->n_act - 1; k >= 0; k--)
            {
                const double *ck    = ps->L_band + (size_t) k * ld;
                double        s     = x[k];
                int           max_d = (k + ps->bw < ps->n_act) ? ps->bw : (ps->n_act - 1 - k);
                for (int d = 1; d <= max_d; d++)
                {
                    s -= ck[d] * x[k + d];
                }
                x[k] = s / ck[0];
            }
            float *of = res + (size_t) f * tot;
            for (int k = 0; k < ps->n_act; k++)
            {
                of[ps->act_idx[k]] = (float) x[k];
            }
        }
        free(x);
    }

    out->data = res;
    out->n    = nfr;
    out->ny   = ps->ny;
    out->nx   = ps->nx;
}

/* ── Pupil Mask, OPD Piston Removal & Nice Limits ─────────────────────────── */

static void tlm_finalize_opd_cube(
    const tlm_cube_t *in_nm,
    const uint8_t    *pmask,
    const double     *weights,
    tlm_cube_t       *out_disp,
    double          **out_rms,
    double          **out_ptv)
{
    const int    nfr  = in_nm->n;
    const size_t npix = (size_t) in_nm->nx * (size_t) in_nm->ny;
    float       *disp = (float *) malloc((size_t) nfr * npix * sizeof(float));
    double      *rms  = (double *) calloc((size_t) nfr, sizeof(double));
    double      *ptv  = (double *) calloc((size_t) nfr, sizeof(double));

#pragma omp parallel for schedule(static)
    for (int f = 0; f < nfr; f++)
    {
        const float *src  = in_nm->data + (size_t) f * npix;
        float       *dst  = disp + (size_t) f * npix;
        double       pist = 0.0;
        for (size_t p = 0; p < npix; p++)
        {
            if (pmask[p])
            {
                pist += (double) src[p] * weights[p];
            }
        }
        double s2   = 0.0;
        double vmin = 1e30;
        double vmax = -1e30;
        for (size_t p = 0; p < npix; p++)
        {
            if (pmask[p])
            {
                double v = (double) src[p] - pist;
                dst[p]   = (float) v;
                s2 += v * v * weights[p];
                if (v < vmin)
                {
                    vmin = v;
                }
                if (v > vmax)
                {
                    vmax = v;
                }
            }
            else
            {
                dst[p] = NAN;
            }
        }
        rms[f] = (s2 > 0.0) ? sqrt(s2) : 0.0;
        ptv[f] = (vmax > vmin) ? (vmax - vmin) : 0.0;
    }

    out_disp->data = disp;
    out_disp->n    = nfr;
    out_disp->ny   = in_nm->ny;
    out_disp->nx   = in_nm->nx;
    *out_rms       = rms;
    *out_ptv       = ptv;
}

static double tlm_nice_opd_vlim(const tlm_cube_t *disp, double min_lim)
{
    size_t nelem = (size_t) disp->n * (size_t) disp->ny * (size_t) disp->nx;
    double lim   = tlm_percentile_f32(disp->data, nelem, 99.3, 0, 1);
    if (!isfinite(lim) || lim < min_lim)
    {
        lim = min_lim;
    }
    double step = (lim > 800.0) ? 100.0 : ((lim > 200.0) ? 25.0 : 10.0);
    double v    = ceil(lim / step) * step;
    if (v < step)
    {
        v = step;
    }
    return (v < min_lim) ? min_lim : v;
}

static int tlm_find_wfstat_meta(
    const char *telem_dir,
    const char *report_dir,
    const char *prefix,
    char       *out_dir,
    char       *out_meta)
{
    const char *dirs[2] = { telem_dir, report_dir };
    for (int i = 0; i < 2; i++)
    {
        char mp[TLM_PATH_MAX], rp[TLM_PATH_MAX];
        snprintf(mp, sizeof(mp), "%s/%s_meta.json", dirs[i], prefix);
        snprintf(rp, sizeof(rp), "%s/%s_raw.fits", dirs[i], prefix);
        if (access(mp, R_OK) == 0 && access(rp, R_OK) == 0)
        {
            snprintf(out_dir, TLM_PATH_MAX, "%s", dirs[i]);
            snprintf(out_meta, TLM_PATH_MAX, "%s", mp);
            return 0;
        }
    }
    return -1;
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

typedef struct
{
    int        valid;
    double     rate_hz;
    char       wf_src[32];
    char       dm_src[32];
    int       *map_idx;
    tlm_cube_t wf_raw;
    tlm_cube_t wf_final;
    tlm_cube_t dm1_opd;
    tlm_cube_t dm2_opd;
} tlm_wfstat_clip_t;

static void tlm_wfstat_clip_free(tlm_wfstat_clip_t *c)
{
    free(c->map_idx);
    tlm_cube_free(&c->wf_raw);
    tlm_cube_free(&c->wf_final);
    tlm_cube_free(&c->dm1_opd);
    tlm_cube_free(&c->dm2_opd);
    memset(c, 0, sizeof(*c));
}

static void tlm_load_wfstat_clip(
    const char        *telem_dir,
    const char        *report_dir,
    const double      *t_grid,
    const int64_t     *wfs2_cnt0_clip,
    int                n_clip,
    int                realtime,
    tlm_wfstat_clip_t *out)
{
    memset(out, 0, sizeof(*out));
    const char *wf_pfxs[2] = { realtime ? "wf_full" : "wf_clip",
                               realtime ? "wf_clip" : "wf_full" };
    const char *dm_pfxs[2] = { realtime ? "dm_full" : "dm_clip",
                               realtime ? "dm_clip" : "dm_full" };
    int         n_try      = 2;

    for (int t = 0; t < n_try; t++)
    {
        char cdir[TLM_PATH_MAX], mp[TLM_PATH_MAX];
        if (tlm_find_wfstat_meta(telem_dir, report_dir, wf_pfxs[t], cdir, mp) != 0)
        {
            continue;
        }
        char *jtxt = tlm_read_text_file(mp);
        if (jtxt == NULL)
        {
            continue;
        }
        double n_src_d = 0.0, dt_s = 0.0005, full_step = 67.0;
        (void) tlm_json_get_double(jtxt, "n_frames", &n_src_d);
        (void) tlm_json_get_double(jtxt, "dt_phys_s", &dt_s);
        (void) tlm_json_get_double(jtxt, "full_step_frames", &full_step);
        int n_src = (int) llround(n_src_d);
        if (n_src < 2)
        {
            free(jtxt);
            continue;
        }
        int64_t *c0_arr = NULL, *fr_arr = NULL;
        int      n_c0 = 0, n_fr = 0;
        (void) tlm_json_get_i64_array(jtxt, "wfs2_cnt0", &c0_arr, &n_c0);
        (void) tlm_json_get_i64_array(jtxt, "frames", &fr_arr, &n_fr);
        free(jtxt);

        int64_t step_tol = (strcmp(wf_pfxs[t], "wf_full") == 0)
                               ? (int64_t) fmax(4.0, ceil(full_step))
                               : 4;
        int *pos = NULL;

        if (c0_arr != NULL && n_c0 == n_src && wfs2_cnt0_clip != NULL && c0_arr[0] > 0 &&
            c0_arr[0] <= wfs2_cnt0_clip[0] + step_tol &&
            c0_arr[n_src - 1] >= wfs2_cnt0_clip[n_clip - 1] - step_tol)
        {
            pos = (int *) malloc((size_t) n_clip * sizeof(int));
            int64_t max_err = 0;
            for (int k = 0; k < n_clip; k++)
            {
                pos[k] = tlm_nearest_i64(c0_arr, n_src, wfs2_cnt0_clip[k]);
                int64_t e = llabs(c0_arr[pos[k]] - wfs2_cnt0_clip[k]);
                if (e > max_err)
                {
                    max_err = e;
                }
            }
            if (max_err > step_tol)
            {
                free(pos);
                pos = NULL;
            }
        }
        if (pos == NULL && fr_arr != NULL && n_fr == n_src)
        {
            double t0    = (double) fr_arr[0] * dt_s;
            double t1    = (double) fr_arr[n_src - 1] * dt_s;
            double t_tol = fmax(0.005, (double) step_tol * dt_s);
            if (t0 <= t_grid[0] + t_tol && t1 >= t_grid[n_clip - 1] - t_tol)
            {
                pos = (int *) malloc((size_t) n_clip * sizeof(int));
                for (int k = 0; k < n_clip; k++)
                {
                    int best = 0;
                    double bd = 1e30;
                    /* Binary search on monotonic fr_arr */
                    int lo = 0, hi = n_src - 1;
                    while (lo < hi)
                    {
                        int mid = lo + (hi - lo) / 2;
                        if ((double) fr_arr[mid] * dt_s < t_grid[k])
                        {
                            lo = mid + 1;
                        }
                        else
                        {
                            hi = mid;
                        }
                    }
                    best = lo;
                    bd   = fabs((double) fr_arr[lo] * dt_s - t_grid[k]);
                    if (lo > 0 && fabs((double) fr_arr[lo - 1] * dt_s - t_grid[k]) < bd)
                    {
                        best = lo - 1;
                    }
                    pos[k] = best;
                }
            }
        }
        free(c0_arr);
        free(fr_arr);
        if (pos == NULL)
        {
            continue;
        }

        /* Unique sorted slice indices */
        int *uniq = (int *) malloc((size_t) n_clip * sizeof(int));
        int  nu   = 0;
        for (int k = 0; k < n_clip; k++)
        {
            int found = 0;
            for (int u = 0; u < nu; u++)
            {
                if (uniq[u] == pos[k])
                {
                    found = 1;
                    break;
                }
            }
            if (!found)
            {
                uniq[nu++] = pos[k];
            }
        }
        /* Insertion sort small unique list */
        for (int i = 1; i < nu; i++)
        {
            int key = uniq[i];
            int j   = i - 1;
            while (j >= 0 && uniq[j] > key)
            {
                uniq[j + 1] = uniq[j];
                j--;
            }
            uniq[j + 1] = key;
        }
        int *midx = (int *) malloc((size_t) n_clip * sizeof(int));
        for (int k = 0; k < n_clip; k++)
        {
            int lo = 0, hi = nu - 1;
            while (lo < hi)
            {
                int mid = lo + (hi - lo) / 2;
                if (uniq[mid] < pos[k])
                {
                    lo = mid + 1;
                }
                else
                {
                    hi = mid;
                }
            }
            midx[k] = lo;
        }
        free(pos);

        char fp[TLM_PATH_MAX + 64];
        snprintf(fp, sizeof(fp), "%s/%s_raw.fits", cdir, wf_pfxs[t]);
        if (tlm_fits_read_slices(fp, uniq, nu, &out->wf_raw) != 0)
        {
            free(uniq);
            free(midx);
            continue;
        }
        snprintf(fp, sizeof(fp), "%s/%s_final.fits", cdir, wf_pfxs[t]);
        if (access(fp, R_OK) == 0)
        {
            (void) tlm_fits_read_slices(fp, uniq, nu, &out->wf_final);
        }
        snprintf(fp, sizeof(fp), "%s/%s_opd_stg1.fits", cdir, dm_pfxs[t]);
        if (access(fp, R_OK) == 0)
        {
            (void) tlm_fits_read_slices(fp, uniq, nu, &out->dm1_opd);
        }
        snprintf(fp, sizeof(fp), "%s/%s_opd_stg2.fits", cdir, dm_pfxs[t]);
        if (access(fp, R_OK) == 0)
        {
            (void) tlm_fits_read_slices(fp, uniq, nu, &out->dm2_opd);
        }
        free(uniq);

        out->valid   = 1;
        out->rate_hz = 1.0 / (dt_s > 1e-6 ? dt_s : 1e-6);
        snprintf(out->wf_src, sizeof(out->wf_src), "%s", wf_pfxs[t]);
        snprintf(out->dm_src, sizeof(out->dm_src), "%s", dm_pfxs[t]);
        out->map_idx = midx;
        return;
    }
}

static void tlm_panel_free(tlm_wf_panel_t *p)
{
    tlm_cube_free(&p->cube);
    free(p->rms);
    free(p->ptv);
    free(p->map_idx);
    memset(p, 0, sizeof(*p));
}

void tlm_wf_suite_free(tlm_wf_suite_t *suite)
{
    if (suite == NULL)
    {
        return;
    }
    for (int i = 0; i < suite->n_panels; i++)
    {
        tlm_panel_free(&suite->panels[i]);
    }
    memset(suite, 0, sizeof(*suite));
}

static void tlm_find_dm_cfg(
    const cacaosim_bench_cfg_t *bcfg,
    int                         dm_ordinal,
    cacaosim_dm_cfg_t          *out_dm,
    char                       *out_cmd,
    size_t                      cmd_cap)
{
    memset(out_dm, 0, sizeof(*out_dm));
    int found = 0;
    for (uint32_t i = 0; i < bcfg->n_nodes; i++)
    {
        if (bcfg->nodes[i].kind == CACAOSIM_NODE_DM && bcfg->nodes[i].dm.dm_mode == 0)
        {
            if (found == dm_ordinal)
            {
                *out_dm = bcfg->nodes[i].dm;
                snprintf(out_cmd, cmd_cap, "%s", bcfg->nodes[i].in_cmd);
                return;
            }
            found++;
        }
    }
    if (dm_ordinal == 0)
    {
        out_dm->nact_x        = 64u;
        out_dm->nact_y        = 64u;
        out_dm->dm_diam       = 0.984375f;
        out_dm->if_coupling   = 0.08f;
        out_dm->dyn_mode      = 3;
        out_dm->plate_drive   = 1;
        out_dm->rim_bc        = 1;
        out_dm->f0_hz         = 1000.0f;
        out_dm->act_pitch_mm  = 1.5f;
        out_dm->wave_c_ms     = 14.0f;
        out_dm->bend_beta_m2s = 0.0085f;
        out_dm->delay_sec     = 1e-3f;
        out_dm->refl_scale    = 2.0f;
        snprintf(out_cmd, cmd_cap, "dm01disp");
    }
    else
    {
        out_dm->nact_x      = 50u;
        out_dm->nact_y      = 50u;
        out_dm->dm_diam     = 0.9986413f;
        out_dm->if_coupling = 0.15f;
        out_dm->dyn_mode    = 1;
        out_dm->delay_sec   = 5e-4f;
        out_dm->refl_scale  = 2.0f;
        snprintf(out_cmd, cmd_cap, "dm02disp");
    }
}

static int *tlm_dup_iarr(const int *src, int n)
{
    int *d = (int *) malloc((size_t) n * sizeof(int));
    if (d != NULL)
    {
        memcpy(d, src, (size_t) n * sizeof(int));
    }
    return d;
}

void tlm_load_wf_and_dm_panels(
    const char                 *telem_dir,
    const char                 *report_dir,
    const cacaosim_bench_cfg_t *bcfg,
    double                      tel_diam_m,
    double                      phys_time_s,
    double                      fs_stg1,
    double                      fs_stg2,
    const double               *t_grid,
    const int64_t              *wfs2_cnt0_clip,
    int                         n_clip,
    int                         realtime,
    tlm_wf_suite_t             *suite)
{
    memset(suite, 0, sizeof(*suite));
    snprintf(suite->wf_in_src, sizeof(suite->wf_in_src), "none");
    snprintf(suite->psol_src, sizeof(suite->psol_src), "none");
    snprintf(suite->dm1_src, sizeof(suite->dm1_src), "none");
    snprintf(suite->dm2_src, sizeof(suite->dm2_src), "open");
    snprintf(suite->wf_res_src, sizeof(suite->wf_res_src), "none");

    /* Load pupil mask or synthesize via cacaosim_make_pupil() */
    float *pup = NULL;
    int    px = 0, py = 0;
    char   cand[3][TLM_PATH_MAX];
    snprintf(cand[0], sizeof(cand[0]), "%s/csim_pup.fits", telem_dir);
    snprintf(cand[1], sizeof(cand[1]), "%s/csim_pup.fits", report_dir);
    snprintf(cand[2], sizeof(cand[2]), "%s/wf_pupil_mask.fits", report_dir);
    for (int i = 0; i < 3; i++)
    {
        if (access(cand[i], R_OK) == 0 && tlm_fits_read_2d(cand[i], &pup, &px, &py) == 0)
        {
            if (px == py && px >= 16)
            {
                break;
            }
            free(pup);
            pup = NULL;
        }
    }
    int nwf = (pup != NULL) ? px : (int) (bcfg->nwf >= 16u ? bcfg->nwf : 256u);
    if (pup == NULL)
    {
        pup = (float *) calloc((size_t) nwf * (size_t) nwf, sizeof(float));
        cacaosim_pupil_cfg_t pcfg = {
            .nwf           = (uint32_t) nwf,
            .pup_diam      = bcfg->pup_diam > 0.05f ? bcfg->pup_diam : 0.9375f,
            .cobs          = bcfg->cobs,
            .nspider       = bcfg->nspider,
            .spider_w      = bcfg->spider_w,
            .spider_deg    = bcfg->spider_deg,
            .spider_offset = bcfg->spider_offset,
        };
        (void) cacaosim_make_pupil(&pcfg, pup);
    }

    size_t   npix    = (size_t) nwf * (size_t) nwf;
    uint8_t *pmask   = (uint8_t *) calloc(npix, 1u);
    double  *weights = (double *) calloc(npix, sizeof(double));
    double   wsum    = 0.0;
    for (size_t p = 0; p < npix; p++)
    {
        if (pup[p] > 0.5f)
        {
            pmask[p]   = 1u;
            weights[p] = (double) pup[p] * (double) pup[p];
            wsum += weights[p];
        }
    }
    if (wsum < 1e-12)
    {
        for (size_t p = 0; p < npix; p++)
        {
            pmask[p]   = 1u;
            weights[p] = 1.0 / (double) npix;
        }
    }
    else
    {
        for (size_t p = 0; p < npix; p++)
        {
            weights[p] /= wsum;
        }
    }
    free(pup);

    double pup_pix = fmax(1.0, (bcfg->pup_diam > 0.05f ? bcfg->pup_diam : 0.9375) * (double) nwf);
    suite->half_m  = 0.5 * (double) nwf * (tel_diam_m / pup_pix);

    cacaosim_dm_cfg_t dm1_cfg, dm2_cfg;
    char              dm1_cmd[64], dm2_cmd[64];
    tlm_find_dm_cfg(bcfg, 0, &dm1_cfg, dm1_cmd, sizeof(dm1_cmd));
    tlm_find_dm_cfg(bcfg, 1, &dm2_cfg, dm2_cmd, sizeof(dm2_cmd));

    tlm_wfstat_clip_t exact;
    tlm_load_wfstat_clip(telem_dir, report_dir, t_grid, wfs2_cnt0_clip, n_clip, realtime, &exact);

    tlm_dm_stencil_t   st1 = { 0 }, st2 = { 0 };
    tlm_plate_solver_t pl1 = { 0 }, pl2 = { 0 };
    int                st1_ok = 0, pl1_ok = 0, pl2_ok = 0;
    const int          dm1_has_sstat = tlm_detect_dm1_has_sstat(report_dir);
    const double       dm1_if_eff =
        (dm1_cfg.dyn_mode == 3 && dm1_cfg.plate_drive == 1) ? 0.0 : (double) dm1_cfg.if_coupling;

    tlm_wf_panel_t p_dm1 = { 0 }, p_dm2 = { 0 }, p_in = { 0 }, p_psol = { 0 }, p_res = { 0 };
    int            has_dm1 = 0, has_dm2 = 0, has_in = 0, has_psol = 0, has_res = 0;
    double         wf_in_rate = fs_stg2;
    char           rbuf[32];

    /* 1. Stage-1 DM1 Shape [nm] */
    if (exact.valid && exact.dm1_opd.data != NULL)
    {
        tlm_finalize_opd_cube(&exact.dm1_opd, pmask, weights, &p_dm1.cube, &p_dm1.rms, &p_dm1.ptv);
        p_dm1.map_idx = tlm_dup_iarr(exact.map_idx, n_clip);
        snprintf(p_dm1.source, sizeof(p_dm1.source), "%s", exact.dm_src);
        tlm_fmt_rate_hz(exact.rate_hz, rbuf, sizeof(rbuf));
        snprintf(p_dm1.title, sizeof(p_dm1.title),
                 "Stg 1 AO3k DM1 Shape (%ux%u)\n(csim_dm01_opd, %s)",
                 dm1_cfg.nact_x, dm1_cfg.nact_y, rbuf);
        has_dm1 = 1;
    }
    else
    {
        tlm_cube_t c1;
        int       *m1 = NULL;
        double     r1 = 0.0;
        if (tlm_discover_and_slice(telem_dir, "csim_dm01_opd", phys_time_s, fs_stg2, t_grid, n_clip,
                                   &c1, &m1, &r1) == 0)
        {
            for (size_t i = 0; i < (size_t) c1.n * (size_t) c1.nx * (size_t) c1.ny; i++)
            {
                c1.data[i] *= 1000.0f;
            }
            tlm_finalize_opd_cube(&c1, pmask, weights, &p_dm1.cube, &p_dm1.rms, &p_dm1.ptv);
            tlm_cube_free(&c1);
            p_dm1.map_idx = m1;
            snprintf(p_dm1.source, sizeof(p_dm1.source), "csim_dm01_opd");
            tlm_fmt_rate_hz(r1, rbuf, sizeof(rbuf));
            snprintf(p_dm1.title, sizeof(p_dm1.title),
                     "Stg 1 AO3k DM1 Shape (%ux%u)\n(csim_dm01_opd, %s)", dm1_cfg.nact_x,
                     dm1_cfg.nact_y, rbuf);
            has_dm1 = 1;
        }
        else
        {
            double *tq = (double *) malloc((size_t) n_clip * sizeof(double));
            double  d1 = (dm1_cfg.delay_sec > 0.0f) ? (double) dm1_cfg.delay_sec : 1e-3;
            for (int k = 0; k < n_clip; k++)
            {
                tq[k] = (t_grid[k] > d1) ? (t_grid[k] - d1) : 0.0;
            }
            const char *cands[3] = {
                (strcmp(dm1_cmd, "dm01shaped") == 0) ? "dm01shaped" : "dm01disp",
                (strcmp(dm1_cmd, "dm01shaped") == 0) ? "dm01disp" : "dm01shaped",
                "aol1_dmC",
            };
            const double noms[3] = {
                (strcmp(cands[0], "dm01shaped") == 0) ? fs_stg2 : fs_stg1,
                (strcmp(cands[1], "dm01shaped") == 0) ? fs_stg2 : fs_stg1,
                fs_stg1,
            };
            for (int ci = 0; ci < 3; ci++)
            {
                if (tlm_discover_and_slice(telem_dir, cands[ci], phys_time_s, noms[ci], tq, n_clip,
                                           &c1, &m1, &r1) == 0)
                {
                    tlm_build_dm_stencil(&st1, nwf, c1.nx, c1.ny, dm1_cfg.dm_diam, dm1_if_eff,
                                         dm1_cfg.refl_scale > 0.1f ? dm1_cfg.refl_scale : 2.0);
                    st1_ok = 1;
                    pl1_ok = (tlm_plate_init(&pl1, &dm1_cfg, c1.nx, c1.ny) == 0);
                    const int apply_plate1 =
                        (pl1_ok && (!dm1_has_sstat || strcmp(cands[ci], "dm01shaped") == 0)) ? 1
                                                                                             : 0;
                    tlm_cube_t surf = c1;
                    if (apply_plate1)
                    {
                        tlm_plate_solve_cube(&pl1, &c1, &surf);
                        tlm_cube_free(&c1);
                    }
                    tlm_cube_t opd1;
                    tlm_apply_dm_stencil(&st1, &surf, 1000.0, &opd1);
                    tlm_cube_free(&surf);
                    tlm_finalize_opd_cube(&opd1, pmask, weights, &p_dm1.cube, &p_dm1.rms,
                                          &p_dm1.ptv);
                    tlm_cube_free(&opd1);
                    p_dm1.map_idx = m1;
                    snprintf(p_dm1.source, sizeof(p_dm1.source), "%s_%s", cands[ci],
                             apply_plate1 ? "plate" : "stencil");
                    tlm_fmt_rate_hz(r1, rbuf, sizeof(rbuf));
                    snprintf(p_dm1.title, sizeof(p_dm1.title),
                             "Stg 1 AO3k DM1 Shape (%dx%d)\n(%s \xE2\x86\x92 Pupil OPD, %s)",
                             st1.nact_x, st1.nact_y, cands[ci], rbuf);
                    has_dm1 = 1;
                    break;
                }
            }
            free(tq);
        }
    }
    if (has_dm1)
    {
        snprintf(suite->dm1_src, sizeof(suite->dm1_src), "%s", p_dm1.source);
    }

    /* 2. Stage-2 DM2 Shape [nm] */
    if (exact.valid && exact.dm2_opd.data != NULL)
    {
        tlm_finalize_opd_cube(&exact.dm2_opd, pmask, weights, &p_dm2.cube, &p_dm2.rms, &p_dm2.ptv);
        p_dm2.map_idx = tlm_dup_iarr(exact.map_idx, n_clip);
        snprintf(p_dm2.source, sizeof(p_dm2.source), "%s", exact.dm_src);
        double max_r = 0.0;
        for (int i = 0; i < p_dm2.cube.n; i++)
        {
            if (p_dm2.rms[i] > max_r)
            {
                max_r = p_dm2.rms[i];
            }
        }
        p_dm2.is_open = (max_r < 1e-3);
        tlm_fmt_rate_hz(exact.rate_hz, rbuf, sizeof(rbuf));
        snprintf(p_dm2.title, sizeof(p_dm2.title),
                 p_dm2.is_open ? "Stg 2 SCExAO DM2 Shape (%ux%u)\n(csim_dm02_opd, Loop Open)"
                               : "Stg 2 SCExAO DM2 Shape (%ux%u)\n(csim_dm02_opd, %s)",
                 dm2_cfg.nact_x, dm2_cfg.nact_y, rbuf);
        has_dm2 = 1;
    }
    else
    {
        tlm_cube_t c2;
        int       *m2 = NULL;
        double     r2 = 0.0;
        if (tlm_discover_and_slice(telem_dir, "csim_dm02_opd", phys_time_s, fs_stg2, t_grid, n_clip,
                                   &c2, &m2, &r2) == 0)
        {
            for (size_t i = 0; i < (size_t) c2.n * (size_t) c2.nx * (size_t) c2.ny; i++)
            {
                c2.data[i] *= 1000.0f;
            }
            tlm_finalize_opd_cube(&c2, pmask, weights, &p_dm2.cube, &p_dm2.rms, &p_dm2.ptv);
            tlm_cube_free(&c2);
            p_dm2.map_idx = m2;
            snprintf(p_dm2.source, sizeof(p_dm2.source), "csim_dm02_opd");
            double max_r = 0.0;
            for (int i = 0; i < p_dm2.cube.n; i++)
            {
                if (p_dm2.rms[i] > max_r)
                {
                    max_r = p_dm2.rms[i];
                }
            }
            p_dm2.is_open = (max_r < 1e-3);
            tlm_fmt_rate_hz(r2, rbuf, sizeof(rbuf));
            snprintf(p_dm2.title, sizeof(p_dm2.title),
                     "Stg 2 SCExAO DM2 Shape (%ux%u)\n(csim_dm02_opd, %s)", dm2_cfg.nact_x,
                     dm2_cfg.nact_y, rbuf);
            has_dm2 = 1;
        }
        else
        {
            double *tq = (double *) malloc((size_t) n_clip * sizeof(double));
            double  d2 = (dm2_cfg.delay_sec > 0.0f) ? (double) dm2_cfg.delay_sec : 5e-4;
            for (int k = 0; k < n_clip; k++)
            {
                tq[k] = (t_grid[k] > d2) ? (t_grid[k] - d2) : 0.0;
            }
            const char *cands2[2] = { "dm02disp", "aol2_dmC" };
            for (int ci = 0; ci < 2; ci++)
            {
                if (tlm_discover_and_slice(telem_dir, cands2[ci], phys_time_s, fs_stg2, tq, n_clip,
                                           &c2, &m2, &r2) == 0)
                {
                    tlm_build_dm_stencil(&st2, nwf, c2.nx, c2.ny, dm2_cfg.dm_diam,
                                         dm2_cfg.if_coupling,
                                         dm2_cfg.refl_scale > 0.1f ? dm2_cfg.refl_scale : 2.0);
                    pl2_ok = (tlm_plate_init(&pl2, &dm2_cfg, c2.nx, c2.ny) == 0);
                    tlm_cube_t surf2 = c2;
                    if (pl2_ok)
                    {
                        tlm_plate_solve_cube(&pl2, &c2, &surf2);
                        tlm_cube_free(&c2);
                    }
                    tlm_cube_t opd2;
                    tlm_apply_dm_stencil(&st2, &surf2, 1000.0, &opd2);
                    tlm_cube_free(&surf2);
                    tlm_finalize_opd_cube(&opd2, pmask, weights, &p_dm2.cube, &p_dm2.rms,
                                          &p_dm2.ptv);
                    tlm_cube_free(&opd2);
                    p_dm2.map_idx = m2;
                    snprintf(p_dm2.source, sizeof(p_dm2.source), "%s_stencil", cands2[ci]);
                    double max_r = 0.0;
                    for (int i = 0; i < p_dm2.cube.n; i++)
                    {
                        if (p_dm2.rms[i] > max_r)
                        {
                            max_r = p_dm2.rms[i];
                        }
                    }
                    p_dm2.is_open = (max_r < 1e-3);
                    tlm_fmt_rate_hz(r2, rbuf, sizeof(rbuf));
                    snprintf(p_dm2.title, sizeof(p_dm2.title),
                             "Stg 2 SCExAO DM2 Shape (%dx%d)\n(%s \xE2\x86\x92 Pupil OPD, %s)",
                             st2.nact_x, st2.nact_y, cands2[ci], rbuf);
                    has_dm2 = 1;
                    break;
                }
            }
            free(tq);
        }
    }
    if (!has_dm2)
    {
        p_dm2.cube.data = (float *) malloc(npix * sizeof(float));
        p_dm2.cube.n    = 1;
        p_dm2.cube.nx   = nwf;
        p_dm2.cube.ny   = nwf;
        for (size_t p = 0; p < npix; p++)
        {
            p_dm2.cube.data[p] = pmask[p] ? 0.0f : NAN;
        }
        p_dm2.rms     = (double *) calloc(1u, sizeof(double));
        p_dm2.ptv     = (double *) calloc(1u, sizeof(double));
        p_dm2.map_idx = (int *) calloc((size_t) n_clip, sizeof(int));
        p_dm2.is_open = 1;
        snprintf(p_dm2.source, sizeof(p_dm2.source), "open");
        snprintf(p_dm2.title, sizeof(p_dm2.title),
                 "Stg 2 SCExAO DM2 Shape (%ux%u)\n(Stage-2 Loop Open)", dm2_cfg.nact_x,
                 dm2_cfg.nact_y);
        has_dm2 = 1;
    }
    snprintf(suite->dm2_src, sizeof(suite->dm2_src), "%s", p_dm2.source);

    /* 3. True Incoming Pupil WF [nm] */
    if (exact.valid && exact.wf_raw.data != NULL)
    {
        tlm_finalize_opd_cube(&exact.wf_raw, pmask, weights, &p_in.cube, &p_in.rms, &p_in.ptv);
        p_in.map_idx = tlm_dup_iarr(exact.map_idx, n_clip);
        snprintf(p_in.source, sizeof(p_in.source), "%s", exact.wf_src);
        wf_in_rate = exact.rate_hz;
        tlm_fmt_rate_hz(wf_in_rate, rbuf, sizeof(rbuf));
        snprintf(p_in.title, sizeof(p_in.title), "Incoming Pupil WF\n(b_pup, %s, %dx%d)", rbuf, nwf,
                 nwf);
        has_in = 1;
    }
    else
    {
        tlm_cube_t ci;
        int       *mi = NULL;
        double     ri = 0.0;
        if (tlm_discover_and_slice(telem_dir, "b_pup", phys_time_s, fs_stg2, t_grid, n_clip, &ci,
                                   &mi, &ri) == 0)
        {
            for (size_t i = 0; i < (size_t) ci.n * (size_t) ci.nx * (size_t) ci.ny; i++)
            {
                ci.data[i] *= 1000.0f;
            }
            tlm_finalize_opd_cube(&ci, pmask, weights, &p_in.cube, &p_in.rms, &p_in.ptv);
            tlm_cube_free(&ci);
            p_in.map_idx = mi;
            snprintf(p_in.source, sizeof(p_in.source), "b_pup");
            wf_in_rate = ri;
            tlm_fmt_rate_hz(ri, rbuf, sizeof(rbuf));
            snprintf(p_in.title, sizeof(p_in.title), "Incoming Pupil WF\n(b_pup, %s, %dx%d)", rbuf,
                     nwf, nwf);
            has_in = 1;
        }
        else if (tlm_discover_and_slice(telem_dir, "outarraypha", phys_time_s, fs_stg2, t_grid,
                                        n_clip, &ci, &mi, &ri) == 0)
        {
            double ref_l = (bcfg->ref_lambda > 0.05f) ? (double) bcfg->ref_lambda : 0.50;
            float  sc    = (bcfg->wf_unit == 1) ? (float) (ref_l * 1000.0 / (2.0 * M_PI)) : 1000.0f;
            for (size_t i = 0; i < (size_t) ci.n * (size_t) ci.nx * (size_t) ci.ny; i++)
            {
                ci.data[i] *= sc;
            }
            tlm_finalize_opd_cube(&ci, pmask, weights, &p_in.cube, &p_in.rms, &p_in.ptv);
            tlm_cube_free(&ci);
            p_in.map_idx = mi;
            snprintf(p_in.source, sizeof(p_in.source), "outarraypha");
            wf_in_rate = ri;
            tlm_fmt_rate_hz(ri, rbuf, sizeof(rbuf));
            snprintf(p_in.title, sizeof(p_in.title), "Incoming Atm WF\n(outarraypha, %s, %dx%d)",
                     rbuf, nwf, nwf);
            has_in = 1;
        }
    }
    if (has_in)
    {
        snprintf(suite->wf_in_src, sizeof(suite->wf_in_src), "%s", p_in.source);
    }

    /* 4. PSOL Reconstructed Pupil WF [nm] */
    char cm1_p[TLM_PATH_MAX];
    snprintf(cm1_p, sizeof(cm1_p), "%s/calib_stg1/CMmodesDM.fits", telem_dir);
    if (access(cm1_p, R_OK) == 0)
    {
        tlm_cube_t ol_c, cm1;
        int       *m_ol = NULL;
        double     r_ol = 0.0;
        if (tlm_discover_and_slice(telem_dir, "aol1_modevalOL", phys_time_s, fs_stg1, t_grid,
                                   n_clip, &ol_c, &m_ol, &r_ol) == 0 &&
            tlm_fits_read_3d(cm1_p, &cm1) == 0)
        {
            int    nmode_ol = ol_c.nx * ol_c.ny;
            int    nmode    = (nmode_ol < cm1.n) ? nmode_ol : cm1.n;
            int    nx_c     = cm1.nx;
            int    ny_c     = cm1.ny;
            size_t nact_c   = (size_t) nx_c * (size_t) ny_c;

            /* Optional Stage-1 petal-unwrap (dm01disp06: aol1_petal_cmd) and continuous
             * LWE offload (dm01disp07: aol1_petal_off) DM1 channels outside aol1_dmC. */
            tlm_cube_t pdm = { 0 }, pc_c = { 0 }, po_c = { 0 };
            int       *m_pc    = NULL;
            int       *m_po    = NULL;
            int        has_pc  = 0;
            int        has_po  = 0;
            char pdm_p[TLM_PATH_MAX];
            snprintf(pdm_p, sizeof(pdm_p), "%s/petal_ctrl/petal_dm_modes.fits", report_dir);
            if (access(pdm_p, R_OK) != 0)
            {
                snprintf(pdm_p, sizeof(pdm_p), "%s/../petal_ctrl/petal_dm_modes.fits", telem_dir);
            }
            if (access(pdm_p, R_OK) != 0)
            {
                snprintf(pdm_p, sizeof(pdm_p), "%s/calib_stg1/petal_dm_modes.fits", telem_dir);
            }
            if (access(pdm_p, R_OK) == 0 && tlm_fits_read_3d(pdm_p, &pdm) == 0 && pdm.n >= 4 &&
                pdm.nx == nx_c && pdm.ny == ny_c)
            {
                double *t_pet = (double *) malloc((size_t) n_clip * sizeof(double));
                double  d1p   = (dm1_cfg.delay_sec > 0.0f) ? (double) dm1_cfg.delay_sec : 1e-3;
                for (int k = 0; k < n_clip; k++)
                {
                    t_pet[k] = (t_grid[k] > d1p) ? (t_grid[k] - d1p) : 0.0;
                }
                if (tlm_discover_and_slice(telem_dir, "aol1_petal_cmd", phys_time_s, fs_stg1,
                                           t_pet, n_clip, &pc_c, &m_pc, NULL) == 0 &&
                    pc_c.nx * pc_c.ny >= 4)
                {
                    has_pc = 1;
                }
                if (tlm_discover_and_slice(telem_dir, "aol1_petal_off", phys_time_s, fs_stg1,
                                           t_pet, n_clip, &po_c, &m_po, NULL) == 0 &&
                    po_c.nx * po_c.ny >= 4)
                {
                    has_po = 1;
                }
                free(t_pet);
            }
            int has_petal = (has_pc || has_po);

            tlm_cube_t pcmd;
            int       *psol_map = NULL;
            if (has_petal)
            {
                pcmd.data = (float *) calloc((size_t) n_clip * nact_c, sizeof(float));
                pcmd.n    = n_clip;
                pcmd.ny   = ny_c;
                pcmd.nx   = nx_c;
                psol_map  = (int *) malloc((size_t) n_clip * sizeof(int));
                int pc_stride = has_pc ? (pc_c.nx * pc_c.ny) : 0;
                int po_stride = has_po ? (po_c.nx * po_c.ny) : 0;
#pragma omp parallel for schedule(static)
                for (int k = 0; k < n_clip; k++)
                {
                    psol_map[k]     = k;
                    const float *ov = ol_c.data + (size_t) m_ol[k] * (size_t) nmode_ol;
                    float       *dm = pcmd.data + (size_t) k * nact_c;
                    for (int m = 0; m < nmode; m++)
                    {
                        float        cval = -ov[m];
                        const float *mode = cm1.data + (size_t) m * nact_c;
                        for (size_t p = 0; p < nact_c; p++)
                        {
                            dm[p] += cval * mode[p];
                        }
                    }
                    if (has_pc)
                    {
                        const float *wv = pc_c.data + (size_t) m_pc[k] * (size_t) pc_stride;
                        for (int j = 0; j < 4; j++)
                        {
                            float wj = wv[j];
                            if (fabsf(wj) > 1e-7f)
                            {
                                const float *pm = pdm.data + (size_t) j * nact_c;
                                for (size_t p = 0; p < nact_c; p++)
                                {
                                    dm[p] += wj * pm[p];
                                }
                            }
                        }
                    }
                    if (has_po)
                    {
                        const float *ofv = po_c.data + (size_t) m_po[k] * (size_t) po_stride;
                        for (int j = 0; j < 4; j++)
                        {
                            float oj = ofv[j];
                            if (fabsf(oj) > 1e-7f)
                            {
                                const float *pm = pdm.data + (size_t) j * nact_c;
                                for (size_t p = 0; p < nact_c; p++)
                                {
                                    dm[p] += oj * pm[p];
                                }
                            }
                        }
                    }
                }
                free(m_ol);
            }
            else
            {
                pcmd.data = (float *) calloc((size_t) ol_c.n * nact_c, sizeof(float));
                pcmd.n    = ol_c.n;
                pcmd.ny   = ny_c;
                pcmd.nx   = nx_c;
                psol_map  = m_ol;
#pragma omp parallel for schedule(static)
                for (int f = 0; f < ol_c.n; f++)
                {
                    const float *ov = ol_c.data + (size_t) f * (size_t) nmode_ol;
                    float       *dm = pcmd.data + (size_t) f * nact_c;
                    for (int m = 0; m < nmode; m++)
                    {
                        float        cval = -ov[m];
                        const float *mode = cm1.data + (size_t) m * nact_c;
                        for (size_t p = 0; p < nact_c; p++)
                        {
                            dm[p] += cval * mode[p];
                        }
                    }
                }
            }
            tlm_cube_free(&pdm);
            tlm_cube_free(&pc_c);
            tlm_cube_free(&po_c);
            free(m_pc);
            free(m_po);
            tlm_cube_free(&ol_c);
            tlm_cube_free(&cm1);

            if (!st1_ok || st1.nact_x != nx_c || st1.nact_y != ny_c)
            {
                tlm_dm_stencil_free(&st1);
                tlm_plate_free(&pl1);
                tlm_build_dm_stencil(&st1, nwf, nx_c, ny_c, dm1_cfg.dm_diam, dm1_if_eff,
                                     dm1_cfg.refl_scale > 0.1f ? dm1_cfg.refl_scale : 2.0);
                st1_ok = 1;
                pl1_ok = (tlm_plate_init(&pl1, &dm1_cfg, nx_c, ny_c) == 0);
            }
            tlm_cube_t psurf = pcmd;
            if (pl1_ok && !dm1_has_sstat)
            {
                tlm_plate_solve_cube(&pl1, &pcmd, &psurf);
                tlm_cube_free(&pcmd);
            }
            tlm_cube_t popd;
            tlm_apply_dm_stencil(&st1, &psurf, 1000.0, &popd);
            tlm_cube_free(&psurf);

            tlm_finalize_opd_cube(&popd, pmask, weights, &p_psol.cube, &p_psol.rms, &p_psol.ptv);
            tlm_cube_free(&popd);
            p_psol.map_idx = psol_map;
            snprintf(p_psol.source, sizeof(p_psol.source), "%s",
                     has_petal ? "aol1_modevalOL+petal" : "aol1_modevalOL");
            tlm_fmt_rate_hz(r_ol, rbuf, sizeof(rbuf));
            snprintf(p_psol.title, sizeof(p_psol.title), "PSOL Recon. WF\n(%s, %s)", p_psol.source,
                     rbuf);
            snprintf(suite->psol_src, sizeof(suite->psol_src), "%s", p_psol.source);
            has_psol = 1;
        }
        else
        {
            tlm_cube_free(&ol_c);
            free(m_ol);
        }
    }

    /* 5. Optional Exact Final Residual Pupil WF [nm] */
    if (exact.valid && exact.wf_final.data != NULL)
    {
        tlm_finalize_opd_cube(&exact.wf_final, pmask, weights, &p_res.cube, &p_res.rms, &p_res.ptv);
        p_res.map_idx = tlm_dup_iarr(exact.map_idx, n_clip);
        snprintf(p_res.source, sizeof(p_res.source), "%s", exact.wf_src);
        tlm_fmt_rate_hz(exact.rate_hz, rbuf, sizeof(rbuf));
        snprintf(p_res.title, sizeof(p_res.title),
                 "Final Residual Pupil WF\n(b_post_stg2, %s, %dx%d)", rbuf, nwf, nwf);
        snprintf(suite->wf_res_src, sizeof(suite->wf_res_src), "%s", p_res.source);
        has_res = 1;
    }
    else
    {
        tlm_cube_t cr;
        int       *mr = NULL;
        double     rr = 0.0;
        if (tlm_discover_and_slice(telem_dir, "b_post_stg2", phys_time_s, fs_stg2, t_grid, n_clip,
                                   &cr, &mr, &rr) == 0)
        {
            for (size_t i = 0; i < (size_t) cr.n * (size_t) cr.nx * (size_t) cr.ny; i++)
            {
                cr.data[i] *= 1000.0f;
            }
            tlm_finalize_opd_cube(&cr, pmask, weights, &p_res.cube, &p_res.rms, &p_res.ptv);
            tlm_cube_free(&cr);
            p_res.map_idx = mr;
            snprintf(p_res.source, sizeof(p_res.source), "b_post_stg2");
            tlm_fmt_rate_hz(rr, rbuf, sizeof(rbuf));
            snprintf(p_res.title, sizeof(p_res.title),
                     "Final Residual Pupil WF\n(b_post_stg2, %s, %dx%d)", rbuf, nwf, nwf);
            snprintf(suite->wf_res_src, sizeof(suite->wf_res_src), "b_post_stg2");
            has_res = 1;
        }
    }

    /* Assemble final Row-0 panel layout (5-panel, 3/4-panel, or 3-panel PSOL) */
    if (has_in && has_psol && has_dm1)
    {
        tlm_cube_t diff_in = { (float *) malloc((size_t) n_clip * npix * sizeof(float)), n_clip,
                               nwf, nwf };
#pragma omp parallel for schedule(static)
        for (int k = 0; k < n_clip; k++)
        {
            const float *ai = p_in.cube.data + (size_t) p_in.map_idx[k] * npix;
            const float *ap = p_psol.cube.data + (size_t) p_psol.map_idx[k] * npix;
            float       *df = diff_in.data + (size_t) k * npix;
            for (size_t p = 0; p < npix; p++)
            {
                float vi = isfinite(ai[p]) ? ai[p] : 0.0f;
                float vp = isfinite(ap[p]) ? ap[p] : 0.0f;
                df[p]    = vi - vp;
            }
        }
        tlm_wf_panel_t p_diff = { 0 };
        tlm_finalize_opd_cube(&diff_in, pmask, weights, &p_diff.cube, &p_diff.rms, &p_diff.ptv);
        tlm_cube_free(&diff_in);
        p_diff.map_idx = (int *) malloc((size_t) n_clip * sizeof(int));
        for (int k = 0; k < n_clip; k++)
        {
            p_diff.map_idx[k] = k;
        }
        tlm_fmt_rate_hz(wf_in_rate, rbuf, sizeof(rbuf));
        const char *ds = (strcmp(p_in.source, "wf_clip") == 0 ||
                          strcmp(p_in.source, "wf_full") == 0)
                             ? "b_pup"
                             : p_in.source;
        snprintf(p_diff.key, sizeof(p_diff.key), "wf_diff");
        snprintf(p_diff.source, sizeof(p_diff.source), "%.56s-psol", p_in.source);
        snprintf(p_diff.title, sizeof(p_diff.title),
                 "Diff: Incoming \xE2\x88\x92 PSOL\n(%s - PSOL, %s)",
                 ds, rbuf);

        double v_in   = tlm_nice_opd_vlim(&p_in.cube, 25.0);
        double v_ps   = tlm_nice_opd_vlim(&p_psol.cube, 25.0);
        double v_dm1  = tlm_nice_opd_vlim(&p_dm1.cube, 25.0);
        double v_sh   = fmax(v_in, fmax(v_ps, v_dm1));
        snprintf(p_in.key, sizeof(p_in.key), "wf_in");
        snprintf(p_psol.key, sizeof(p_psol.key), "wf_psol");
        snprintf(p_dm1.key, sizeof(p_dm1.key), "dm1");
        snprintf(p_dm2.key, sizeof(p_dm2.key), "dm2");
        p_in.vlim   = v_sh;
        p_psol.vlim = v_sh;
        p_diff.vlim = tlm_nice_opd_vlim(&p_diff.cube, 25.0);
        p_dm1.vlim  = v_sh;
        p_dm2.vlim  = tlm_nice_opd_vlim(&p_dm2.cube, 10.0);

        suite->panels[0] = p_in;
        suite->panels[1] = p_psol;
        suite->panels[2] = p_diff;
        suite->panels[3] = p_dm1;
        suite->panels[4] = p_dm2;
        suite->n_panels  = 5;
        if (has_res)
        {
            tlm_panel_free(&p_res);
        }
    }
    else if (has_in && has_dm1)
    {
        double v_sh = fmax(tlm_nice_opd_vlim(&p_in.cube, 25.0),
                           tlm_nice_opd_vlim(&p_dm1.cube, 25.0));
        snprintf(p_in.key, sizeof(p_in.key), "wf_in");
        snprintf(p_dm1.key, sizeof(p_dm1.key), "dm1");
        snprintf(p_dm2.key, sizeof(p_dm2.key), "dm2");
        p_in.vlim        = v_sh;
        p_dm1.vlim       = v_sh;
        p_dm2.vlim       = tlm_nice_opd_vlim(&p_dm2.cube, 10.0);
        suite->panels[0] = p_in;
        suite->panels[1] = p_dm1;
        suite->panels[2] = p_dm2;
        suite->n_panels  = 3;
        if (has_res)
        {
            snprintf(p_res.key, sizeof(p_res.key), "wf_res");
            p_res.vlim       = tlm_nice_opd_vlim(&p_res.cube, 25.0);
            suite->panels[3] = p_res;
            suite->n_panels  = 4;
        }
        if (has_psol)
        {
            tlm_panel_free(&p_psol);
        }
    }
    else if (has_psol && has_dm1)
    {
        snprintf(suite->wf_in_src, sizeof(suite->wf_in_src), "psol");
        double v_sh = fmax(tlm_nice_opd_vlim(&p_psol.cube, 25.0),
                           tlm_nice_opd_vlim(&p_dm1.cube, 25.0));
        snprintf(p_psol.key, sizeof(p_psol.key), "wf_psol");
        snprintf(p_dm1.key, sizeof(p_dm1.key), "dm1");
        snprintf(p_dm2.key, sizeof(p_dm2.key), "dm2");
        p_psol.vlim      = v_sh;
        p_dm1.vlim       = v_sh;
        p_dm2.vlim       = tlm_nice_opd_vlim(&p_dm2.cube, 10.0);
        suite->panels[0] = p_psol;
        suite->panels[1] = p_dm1;
        suite->panels[2] = p_dm2;
        suite->n_panels  = 3;
        if (has_in)
        {
            tlm_panel_free(&p_in);
        }
        if (has_res)
        {
            tlm_panel_free(&p_res);
        }
    }
    else
    {
        if (has_in)
        {
            tlm_panel_free(&p_in);
        }
        if (has_psol)
        {
            tlm_panel_free(&p_psol);
        }
        if (has_dm1)
        {
            tlm_panel_free(&p_dm1);
        }
        if (has_dm2)
        {
            tlm_panel_free(&p_dm2);
        }
        if (has_res)
        {
            tlm_panel_free(&p_res);
        }
    }

    tlm_dm_stencil_free(&st1);
    tlm_dm_stencil_free(&st2);
    tlm_plate_free(&pl1);
    tlm_plate_free(&pl2);
    tlm_wfstat_clip_free(&exact);
    free(pmask);
    free(weights);
}
