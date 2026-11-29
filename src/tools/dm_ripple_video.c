// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    dm_ripple_video.c
 * @brief   Native C + OpenMP 20 kHz ALPAO DM poke ripple video & contact-sheet renderer
 *
 * Replaces `scripts/cacaosim-dm-ripple-video` (Python/matplotlib/PIL/astropy) with native C,
 * OpenMP batch frame rendering, `cfitsio` FITS export, `zlib` PNG contact sheet, and direct
 * planar `yuv420p` streaming into `ffmpeg`.
 */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef HAVE_CFITSIO
#include <fitsio.h>
#endif

#include "common/cacaosim_raster.h"

typedef struct
{
    int    n_total;
    int    n_diff;
    int    nwf;
    int    ncam;
    double rate_hz;
    double pre_ms;
    int    poke_x;
    int    poke_y;
} dm_meta_t;

static void print_help(const char *prog)
{
    printf(
        "Usage: %s [options] <indir>\n\n"
        "Render 20 kHz DM poke ripple comparison MP4 & contact sheet.\n\n"
        "Options:\n"
        "  --fps <float>               Output MP4 framerate (default: 7.55)\n"
        "  --panel-px <int>            Pixel size of each sub-panel (default: 256)\n"
        "  --gain-1x <float>           1x display limit as fraction of peak diff (default: 0.25)\n"
        "  --diff-mode <mode>          boxcar (default) or pointwise\n"
        "  --no-video                  Skip MP4 encoding; write PNG & JSON only\n"
        "  --save-fits                 Also save 1 ms diff FITS cubes via cfitsio\n"
        "  -h, --help                  Show help\n",
        prog);
}

static char *read_entire_text(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0)
    {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *buf = (char *) malloc((size_t) sz + 1u);
    if (buf == NULL)
    {
        fclose(fp);
        return NULL;
    }
    size_t nr = fread(buf, 1u, (size_t) sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    return buf;
}

static int json_get_double(const char *json, const char *key, double *out)
{
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL)
    {
        return -1;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL)
    {
        return -1;
    }
    p++;
    while (*p && isspace((unsigned char) *p))
    {
        p++;
    }
    char  *end = NULL;
    double v   = strtod(p, &end);
    if (end == p)
    {
        return -1;
    }
    *out = v;
    return 0;
}

static int parse_meta_json(const char *json, dm_meta_t *m)
{
    double v = 0.0;
    memset(m, 0, sizeof(*m));
    if (json_get_double(json, "n_total", &v) != 0)
    {
        return -1;
    }
    m->n_total = (int) llround(v);
    if (json_get_double(json, "n_diff", &v) != 0)
    {
        return -1;
    }
    m->n_diff = (int) llround(v);
    if (json_get_double(json, "nwf", &v) != 0)
    {
        return -1;
    }
    m->nwf = (int) llround(v);
    if (json_get_double(json, "ncam", &v) != 0)
    {
        return -1;
    }
    m->ncam = (int) llround(v);
    if (json_get_double(json, "rate_hz", &m->rate_hz) != 0)
    {
        return -1;
    }
    if (json_get_double(json, "pre_ms", &m->pre_ms) != 0)
    {
        return -1;
    }
    if (json_get_double(json, "poke_x", &v) != 0)
    {
        return -1;
    }
    m->poke_x = (int) llround(v);
    if (json_get_double(json, "poke_y", &v) != 0)
    {
        return -1;
    }
    m->poke_y = (int) llround(v);
    return 0;
}

static float *read_f32_file(const char *path, size_t n_expected)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        fprintf(stderr, "[dm-ripple-video] Cannot open '%s'\n", path);
        return NULL;
    }
    float *buf = (float *) malloc(n_expected * sizeof(float));
    if (buf == NULL)
    {
        fclose(fp);
        return NULL;
    }
    size_t nr = fread(buf, sizeof(float), n_expected, fp);
    fclose(fp);
    if (nr != n_expected)
    {
        fprintf(stderr, "[dm-ripple-video] Short read on '%s' (%zu vs %zu floats)\n", path, nr,
                n_expected);
        free(buf);
        return NULL;
    }
    return buf;
}

static void render_2x3_panel(
    cs_raster_t *dst,
    const float *wfs_im,
    int          ncam,
    const float *dm_im,
    int          nwf,
    float        wfs_lim,
    float        dm_lim,
    int          panel_px,
    int          pad)
{
    cs_ras_clear(dst, cs_rgb(255u, 255u, 255u));

    float  w_auto = 1e-12f;
    size_t n_w    = (size_t) ncam * (size_t) ncam;
    for (size_t i = 0; i < n_w; i++)
    {
        float a = fabsf(wfs_im[i]);
        if (a > w_auto)
        {
            w_auto = a;
        }
    }
    float  d_auto = 1e-12f;
    size_t n_d    = (size_t) nwf * (size_t) nwf;
    for (size_t i = 0; i < n_d; i++)
    {
        float a = fabsf(dm_im[i]);
        if (a > d_auto)
        {
            d_auto = a;
        }
    }

    const float w_lims[3] = { wfs_lim, wfs_lim / 50.0f, w_auto };
    const float d_lims[3] = { dm_lim, dm_lim / 50.0f, d_auto };
    cs_rgba_t   bad       = cs_rgb(128u, 128u, 128u);

    for (int col = 0; col < 3; col++)
    {
        int   x0    = pad + col * (panel_px + pad);
        int   y_top = pad;
        int   y_bot = 2 * pad + panel_px;
        float wl    = (w_lims[col] > 1e-12f) ? w_lims[col] : 1e-12f;
        float dl    = (d_lims[col] > 1e-12f) ? d_lims[col] : 1e-12f;
        cs_ras_blit_f32(dst, x0, y_top, panel_px, panel_px, wfs_im, ncam, ncam, -wl, wl,
                        CS_CMAP_GRAY, CS_SCALE_LINEAR, 0, bad);
        cs_ras_blit_f32(dst, x0, y_bot, panel_px, panel_px, dm_im, nwf, nwf, -dl, dl,
                        CS_CMAP_GRAY, CS_SCALE_LINEAR, 0, bad);
    }
}

#ifdef HAVE_CFITSIO
static int write_fits_cube_f32(const char *path, const float *data, int nx, int ny, int nz)
{
    char bang_path[1100];
    snprintf(bang_path, sizeof(bang_path), "!%s", path);
    fitsfile *fptr   = NULL;
    int       status = 0;
    long      naxes[3] = { (long) nx, (long) ny, (long) nz };
    if (fits_create_file(&fptr, bang_path, &status) != 0)
    {
        return -1;
    }
    fits_create_img(fptr, FLOAT_IMG, 3, naxes, &status);
    LONGLONG nelem = (LONGLONG) nx * (LONGLONG) ny * (LONGLONG) nz;
    fits_write_img(fptr, TFLOAT, 1, nelem, (void *) data, &status);
    fits_close_file(fptr, &status);
    return (status == 0) ? 0 : -1;
}
#endif

static void compute_diffs(
    const float *wfs,
    const float *opd,
    const float *pup,
    const dm_meta_t *m,
    int          use_boxcar,
    float       *wfs_diff,
    float       *dm_diff,
    int          n_out)
{
    const size_t nw_px = (size_t) m->ncam * (size_t) m->ncam;
    const size_t nd_px = (size_t) m->nwf * (size_t) m->nwf;
    const int    nd    = m->n_diff;

    if (use_boxcar)
    {
        const double inv_nd = 1.0 / (double) nd;
#pragma omp parallel for schedule(static)
        for (int t = 0; t < n_out; t++)
        {
            float *wd = wfs_diff + (size_t) t * nw_px;
            for (size_t p = 0; p < nw_px; p++)
            {
                double s1 = 0.0;
                double s0 = 0.0;
                for (int k = 0; k < nd; k++)
                {
                    s0 += (double) wfs[(size_t) (t + k) * nw_px + p];
                    s1 += (double) wfs[(size_t) (t + nd + k) * nw_px + p];
                }
                wd[p] = (float) ((s1 - s0) * inv_nd);
            }
            float *dd = dm_diff + (size_t) t * nd_px;
            for (size_t p = 0; p < nd_px; p++)
            {
                if (pup[p] <= 0.5f)
                {
                    dd[p] = 0.0f;
                    continue;
                }
                double s1 = 0.0;
                double s0 = 0.0;
                for (int k = 0; k < nd; k++)
                {
                    s0 += 0.5 * (double) opd[(size_t) (t + k) * nd_px + p];
                    s1 += 0.5 * (double) opd[(size_t) (t + nd + k) * nd_px + p];
                }
                dd[p] = (float) ((s1 - s0) * inv_nd);
            }
        }
    }
    else
    {
#pragma omp parallel for schedule(static)
        for (int t = 0; t < n_out; t++)
        {
            float       *wd = wfs_diff + (size_t) t * nw_px;
            const float *w1 = wfs + (size_t) (t + nd) * nw_px;
            const float *w0 = wfs + (size_t) t * nw_px;
            for (size_t p = 0; p < nw_px; p++)
            {
                wd[p] = w1[p] - w0[p];
            }
            float       *dd = dm_diff + (size_t) t * nd_px;
            const float *o1 = opd + (size_t) (t + nd) * nd_px;
            const float *o0 = opd + (size_t) t * nd_px;
            for (size_t p = 0; p < nd_px; p++)
            {
                dd[p] = (pup[p] > 0.5f) ? (0.5f * (o1[p] - o0[p])) : 0.0f;
            }
        }
    }
}

static int render_contact_sheet(
    const char      *sheet_path,
    const dm_meta_t *m,
    const float     *wfs_diff,
    const float     *dm_diff,
    int              n_out,
    float            wfs_lim,
    float            dm_lim)
{
    static const double sheet_dt_ms[9] = { 0.6, 1.6, 2.6, 3.6, 5.2, 7.5, 10.5, 14.0, 17.5 };
    const int           ppx            = 160;
    const int           ppad           = 6;
    const int           tile_w         = 3 * ppx + 4 * ppad;
    const int           tile_h         = 2 * ppx + 3 * ppad;
    const int           hdr_h          = 74;
    const int           sub_h          = 26;
    const int           gap_x          = 24;
    const int           gap_y          = 18;
    const int           margin         = 28;
    const int           sheet_w        = 2 * margin + 3 * tile_w + 2 * gap_x;
    const int           sheet_h        = hdr_h + margin + 3 * (sub_h + tile_h) + 2 * gap_y;

    cs_raster_t sheet;
    if (cs_ras_init(&sheet, sheet_w, sheet_h, cs_rgb(255u, 255u, 255u)) != 0)
    {
        return -1;
    }

    cs_rgba_t ink = cs_rgb(20u, 24u, 32u);
    cs_ras_draw_text(&sheet, sheet_w / 2, 16, CS_FONT_SANS_BOLD, 20, ink, CS_ALIGN_CENTER,
                     "Simulated 64x64 ALPAO DM (dyn_mode=plate) \xE2\x80\x94 20 kHz 1 ms Diff");
    cs_ras_draw_text(&sheet, sheet_w / 2, 42, CS_FONT_SANS, 16, cs_rgb(55u, 62u, 75u),
                     CS_ALIGN_CENTER,
                     "Top: NIR PyWFS | Bottom: DM Shape | Cols: 1x / 50x / Autoscale");

    const size_t nw_px = (size_t) m->ncam * (size_t) m->ncam;
    const size_t nd_px = (size_t) m->nwf * (size_t) m->nwf;

#pragma omp parallel for schedule(static)
    for (int k = 0; k < 9; k++)
    {
        double t_vid_ms = m->pre_ms + sheet_dt_ms[k];
        int    idx      = (int) llround(t_vid_ms * m->rate_hz * 1e-3);
        if (idx < 0)
        {
            idx = 0;
        }
        if (idx >= n_out)
        {
            idx = n_out - 1;
        }
        cs_raster_t tile;
        if (cs_ras_init(&tile, tile_w, tile_h, cs_rgb(255u, 255u, 255u)) != 0)
        {
            continue;
        }
        const float *wf = wfs_diff + (size_t) idx * nw_px;
        const float *dm = dm_diff + (size_t) idx * nd_px;
        render_2x3_panel(&tile, wf, m->ncam, dm, m->nwf, wfs_lim, dm_lim, ppx, ppad);

        float d_max_nm = 0.0f;
        for (size_t p = 0; p < nd_px; p++)
        {
            float a = fabsf(dm[p]) * 1e3f;
            if (a > d_max_nm)
            {
                d_max_nm = a;
            }
        }
        int row = k / 3;
        int col = k % 3;
        int tx  = margin + col * (tile_w + gap_x);
        int ty  = hdr_h + row * (sub_h + tile_h + gap_y);
        char lbl[128];
        snprintf(lbl, sizeof(lbl), "t = +%.1f ms  (DM auto \xC2\xB1%.1f nm)", sheet_dt_ms[k],
                 d_max_nm);
        cs_ras_draw_text(&sheet, tx + tile_w / 2, ty + 2, CS_FONT_SANS, 15, ink, CS_ALIGN_CENTER,
                         lbl);
        cs_ras_blit_rgb(&sheet, tx, ty + sub_h, &tile);
        cs_ras_free(&tile);
    }

    int rc = cs_ras_write_png(&sheet, sheet_path);
    cs_ras_free(&sheet);
    return rc;
}

int main(int argc, char **argv)
{
#ifdef _OPENMP
    if (getenv("OMP_NUM_THREADS") == NULL && omp_get_max_threads() > 16)
    {
        omp_set_num_threads(16);
    }
#endif
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-h1") == 0)
        {
            puts("render 20 kHz ALPAO DM poke ripple comparison MP4 and contact sheet");
            return 0;
        }
        if (strcmp(argv[i], "-h2") == 0)
        {
            puts("Compute 1 ms boxcar/pointwise diffs of 20 kHz DM poke telemetry, export\n"
                 "far-ring ripple metrics JSON, 3x3 contact sheet PNG, and H.264 MP4 video.");
            return 0;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0 ||
            strcmp(argv[i], "-hm") == 0)
        {
            print_help(argv[0]);
            return 0;
        }
    }

    const char *indir      = NULL;
    double      fps        = 7.55;
    int         panel_px   = 256;
    double      gain_1x    = 0.25;
    int         use_boxcar = 1;
    int         no_video   = 0;
    int         save_fits  = 0;

    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        if (strcmp(a, "--fps") == 0 && i + 1 < argc)
        {
            fps = strtod(argv[++i], NULL);
        }
        else if (strcmp(a, "--panel-px") == 0 && i + 1 < argc)
        {
            panel_px = atoi(argv[++i]);
        }
        else if (strcmp(a, "--gain-1x") == 0 && i + 1 < argc)
        {
            gain_1x = strtod(argv[++i], NULL);
        }
        else if (strcmp(a, "--diff-mode") == 0 && i + 1 < argc)
        {
            use_boxcar = (strcmp(argv[++i], "pointwise") != 0);
        }
        else if (strcmp(a, "--no-video") == 0)
        {
            no_video = 1;
        }
        else if (strcmp(a, "--save-fits") == 0)
        {
            save_fits = 1;
        }
        else if (a[0] == '-')
        {
            fprintf(stderr, "[dm-ripple-video] Unknown option '%s'\n", a);
            return 2;
        }
        else if (indir == NULL)
        {
            indir = a;
        }
    }
    if (indir == NULL)
    {
        print_help(argv[0]);
        return 2;
    }

    char path_buf[1024];
    snprintf(path_buf, sizeof(path_buf), "%s/meta.json", indir);
    char *meta_raw = read_entire_text(path_buf);
    if (meta_raw == NULL)
    {
        fprintf(stderr, "[dm-ripple-video] Cannot read '%s'\n", path_buf);
        return 1;
    }
    dm_meta_t m;
    if (parse_meta_json(meta_raw, &m) != 0 || m.n_total <= 0 || m.nwf <= 0 || m.ncam <= 0)
    {
        fprintf(stderr, "[dm-ripple-video] Invalid meta.json in '%s'\n", indir);
        free(meta_raw);
        return 1;
    }

    const size_t nw_px = (size_t) m.ncam * (size_t) m.ncam;
    const size_t nd_px = (size_t) m.nwf * (size_t) m.nwf;

    snprintf(path_buf, sizeof(path_buf), "%s/dm_opd_20khz.f32", indir);
    float *opd = read_f32_file(path_buf, (size_t) m.n_total * nd_px);
    snprintf(path_buf, sizeof(path_buf), "%s/pyrwfs_20khz.f32", indir);
    float *wfs = read_f32_file(path_buf, (size_t) m.n_total * nw_px);
    snprintf(path_buf, sizeof(path_buf), "%s/pup.f32", indir);
    float *pup = read_f32_file(path_buf, nd_px);
    if (opd == NULL || wfs == NULL || pup == NULL)
    {
        free(opd);
        free(wfs);
        free(pup);
        free(meta_raw);
        return 1;
    }

    int boxcar_ok = (use_boxcar && m.n_total >= 2 * m.n_diff + 1);
    int n_out     = boxcar_ok ? (m.n_total - 2 * m.n_diff) : (m.n_total - m.n_diff);
    if (n_out <= 0)
    {
        fprintf(stderr, "[dm-ripple-video] Not enough frames (%d) for n_diff=%d\n", m.n_total,
                m.n_diff);
        free(opd);
        free(wfs);
        free(pup);
        free(meta_raw);
        return 1;
    }

    float *wfs_diff = (float *) malloc((size_t) n_out * nw_px * sizeof(float));
    float *dm_diff  = (float *) malloc((size_t) n_out * nd_px * sizeof(float));
    if (wfs_diff == NULL || dm_diff == NULL)
    {
        fprintf(stderr, "[dm-ripple-video] Out of memory\n");
        free(wfs_diff);
        free(dm_diff);
        free(opd);
        free(wfs);
        free(pup);
        free(meta_raw);
        return 1;
    }

    compute_diffs(wfs, opd, pup, &m, boxcar_ok, wfs_diff, dm_diff, n_out);
    free(opd);
    free(wfs);

    float wfs_peak = 0.0f;
    float dm_peak  = 0.0f;
#pragma omp parallel for reduction(max : wfs_peak) schedule(static)
    for (size_t i = 0; i < (size_t) n_out * nw_px; i++)
    {
        float a = fabsf(wfs_diff[i]);
        if (a > wfs_peak)
        {
            wfs_peak = a;
        }
    }
#pragma omp parallel for reduction(max : dm_peak) schedule(static)
    for (size_t i = 0; i < (size_t) n_out * nd_px; i++)
    {
        float a = fabsf(dm_diff[i]);
        if (a > dm_peak)
        {
            dm_peak = a;
        }
    }

    float g_eff   = (gain_1x > 0.05) ? (float) gain_1x : 0.05f;
    float wfs_lim = g_eff * wfs_peak;
    float dm_lim  = g_eff * dm_peak;

    /* Build far-ring mask (18..36 actuators from poke center) */
    uint8_t *far_mask = (uint8_t *) calloc(nd_px, 1u);
    size_t   n_far    = 0u;
    double   px_wf    = 1.5 + 4.0 * (double) m.poke_x;
    double   py_wf    = 1.5 + 4.0 * (double) m.poke_y;
    for (int y = 0; y < m.nwf; y++)
    {
        for (int x = 0; x < m.nwf; x++)
        {
            size_t idx = (size_t) y * (size_t) m.nwf + (size_t) x;
            if (pup[idx] <= 0.5f)
            {
                continue;
            }
            double r_act = hypot((double) x - px_wf, (double) y - py_wf) / 4.0;
            if (r_act >= 18.0 && r_act <= 36.0)
            {
                far_mask[idx] = 1u;
                n_far++;
            }
        }
    }
    free(pup);

    printf("[dm-ripple-video] %d diff frames @ %.0f Hz | peak 1ms-diff DM surf = %.1f nm "
           "(OPD %.1f nm)\n",
           n_out, m.rate_hz, dm_peak * 1e3, 2.0 * dm_peak * 1e3);

    static const double sample_ms[10] = { 0.5, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0, 10.0, 14.0, 18.0 };
    double              s_dt[10], s_max[10], s_rms[10];
    int                 n_samp = 0;

    for (int k = 0; k < 10; k++)
    {
        int idx = (int) llround((m.pre_ms + sample_ms[k]) * m.rate_hz * 1e-3);
        if (idx < 0 || idx >= n_out || n_far == 0u)
        {
            continue;
        }
        const float *fr   = dm_diff + (size_t) idx * nd_px;
        double       sum  = 0.0;
        double       sum2 = 0.0;
        double       pmax = 0.0;
        for (size_t p = 0; p < nd_px; p++)
        {
            if (!far_mask[p])
            {
                continue;
            }
            double v = (double) fr[p] * 1e3;
            double a = fabs(v);
            if (a > pmax)
            {
                pmax = a;
            }
            sum += v;
            sum2 += v * v;
        }
        double mean = sum / (double) n_far;
        double var  = sum2 / (double) n_far - mean * mean;
        double rms  = (var > 0.0) ? sqrt(var) : 0.0;
        s_dt[n_samp]  = sample_ms[k];
        s_max[n_samp] = pmax;
        s_rms[n_samp] = rms;
        n_samp++;
        printf("  dt=+%4.1f ms | far-ring 1ms-diff surf: max=%6.2f nm, rms=%5.2f nm\n",
               sample_ms[k], pmax, rms);
    }
    free(far_mask);

    /* Write ripple_metrics.json */
    snprintf(path_buf, sizeof(path_buf), "%s/ripple_metrics.json", indir);
    FILE *jfp = fopen(path_buf, "w");
    if (jfp != NULL)
    {
        /* Trim trailing whitespace from meta_raw */
        size_t ml = strlen(meta_raw);
        while (ml > 0u && isspace((unsigned char) meta_raw[ml - 1u]))
        {
            meta_raw[--ml] = '\0';
        }
        fprintf(jfp,
                "{\n"
                "  \"meta\": %s,\n"
                "  \"gain_1x\": %.6g,\n"
                "  \"peak_dm_surf_1ms_diff_nm\": %.6f,\n"
                "  \"peak_wfs_1ms_diff\": %.6g,\n"
                "  \"lim_1x_dm_surf_nm\": %.6f,\n"
                "  \"lim_50x_dm_surf_nm\": %.6f,\n"
                "  \"samples\": [\n",
                meta_raw, gain_1x, dm_peak * 1e3, wfs_peak, dm_lim * 1e3, (dm_lim / 50.0) * 1e3);
        for (int k = 0; k < n_samp; k++)
        {
            fprintf(jfp,
                    "    {\"dt_post_poke_ms\": %.2f, \"far_max_nm\": %.6f, "
                    "\"far_rms_nm\": %.6f}%s\n",
                    s_dt[k], s_max[k], s_rms[k], (k + 1 < n_samp) ? "," : "");
        }
        fprintf(jfp, "  ]\n}\n");
        fclose(jfp);
    }
    free(meta_raw);

    if (save_fits)
    {
#ifdef HAVE_CFITSIO
        snprintf(path_buf, sizeof(path_buf), "%s/pyrwfs_diff1ms_20khz.fits", indir);
        write_fits_cube_f32(path_buf, wfs_diff, m.ncam, m.ncam, n_out);
        snprintf(path_buf, sizeof(path_buf), "%s/dm_surf_diff1ms_20khz.fits", indir);
        write_fits_cube_f32(path_buf, dm_diff, m.nwf, m.nwf, n_out);
#else
        fprintf(stderr, "[dm-ripple-video] WARNING: built without cfitsio; --save-fits skipped\n");
#endif
    }

    snprintf(path_buf, sizeof(path_buf), "%s/dm_poke_sim_contact_sheet.png", indir);
    if (render_contact_sheet(path_buf, &m, wfs_diff, dm_diff, n_out, wfs_lim, dm_lim) != 0)
    {
        fprintf(stderr, "[dm-ripple-video] Failed to write contact sheet '%s'\n", path_buf);
        free(wfs_diff);
        free(dm_diff);
        return 1;
    }
    printf("[dm-ripple-video] Saved contact sheet: %s\n", path_buf);

    if (!no_video)
    {
        const int pad = 10;
        int       H   = 2 * panel_px + 3 * pad;
        int       W   = 3 * panel_px + 4 * pad;
        H += H & 1;
        W += W & 1;

        snprintf(path_buf, sizeof(path_buf), "%s/dm_poke_sim_20khz.mp4", indir);
        cs_video_writer_t *vw = cs_video_open(path_buf, W, H, fps, 18, "superfast", 16);
        if (vw == NULL)
        {
            fprintf(stderr, "[dm-ripple-video] WARNING: ffmpeg unavailable; skipped MP4\n");
        }
        else
        {
            /* Render frames in parallel OpenMP batches -> ordered planar YUV420p pipe write */
            const int    batch   = 32;
            const size_t yuv_sz  = (size_t) W * (size_t) H * 3u / 2u;
            uint8_t     *yuv_blk = (uint8_t *) malloc((size_t) batch * yuv_sz);
            int          werr    = 0;
            for (int base = 0; base < n_out && !werr; base += batch)
            {
                int cnt = (base + batch <= n_out) ? batch : (n_out - base);
#pragma omp parallel for schedule(static)
                for (int bi = 0; bi < cnt; bi++)
                {
                    int         idx = base + bi;
                    cs_raster_t fr;
                    if (cs_ras_init(&fr, W, H, cs_rgb(255u, 255u, 255u)) == 0)
                    {
                        render_2x3_panel(&fr, wfs_diff + (size_t) idx * nw_px, m.ncam,
                                         dm_diff + (size_t) idx * nd_px, m.nwf, wfs_lim, dm_lim,
                                         panel_px, pad);
                        cs_ras_to_yuv420p(&fr, yuv_blk + (size_t) bi * yuv_sz);
                        cs_ras_free(&fr);
                    }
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
            int rc = cs_video_close(vw);
            if (rc != 0 || werr)
            {
                fprintf(stderr, "[dm-ripple-video] ffmpeg encoding failed\n");
                free(wfs_diff);
                free(dm_diff);
                return 1;
            }
            printf("[dm-ripple-video] Saved MP4 (%dx%d, %d fr @ %.2f fps = %.1fs): %s\n", W, H,
                   n_out, fps, (double) n_out / fps, path_buf);
        }
    }

    free(wfs_diff);
    free(dm_diff);
    return 0;
}
