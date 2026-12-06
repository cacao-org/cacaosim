// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    report_plots_hw_eof.c
 * @brief   Native C renderers for report Slots 4, 5, 18, 19 (WFS, DM, 3D EOF PF & lag slices)
 */

#include "report/report_plots_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rp_draw_suptitle2_hw(cs_raster_t *r, const char *l1, const char *l2)
{
    cs_ras_draw_text(r, r->w / 2, 14, CS_FONT_SANS_BOLD, 17, cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER,
                     l1);
    if (l2 != NULL && l2[0] != '\0')
    {
        cs_ras_draw_text(r, r->w / 2, 38, CS_FONT_SANS, 13, cs_rgb(51u, 65u, 85u), CS_ALIGN_CENTER,
                         l2);
    }
}

/* ── Slot 4: wfs_samples_5x4.png ──────────────────────────────────────────── */

int rp_plot_slot4_wfs_samples(const rp_ctx_t *ctx)
{
    const rp_json_t *wf = rp_jget(ctx->root, "wavefront_metrics");
    const rp_json_t *sm = rp_jget(wf, "samples");
    int              ns = rp_jlen(sm);
    if (ns <= 0)
    {
        return -1;
    }

    const char *keys[4]  = { "wfs_raw_stg1", "wfs_sig_stg1", "wfs_raw_stg2", "wfs_sig_stg2" };
    const int   is_rw[4] = { 1, 0, 1, 0 };
    const char *labs[4]  = {
        "Stage 1 AO3k Raw PyWFS\n(csim_wfs_nir, 1.22 \xC2\xB5m @ 1 kHz)",
        "Stage 1 AO3k Ref-Sub Signal\n(aol1_imWFS2, 160x160)",
        "Stage 2 SCExAO Raw PyWFS\n(csim_wfs_vis, 0.75 \xC2\xB5m @ 2 kHz)",
        "Stage 2 SCExAO Ref-Sub Signal\n(aol2_imWFS2, 120x120)",
    };

    rp_arr_t cubes[4];
    for (int c = 0; c < 4; c++)
    {
        char stem[64];
        snprintf(stem, sizeof(stem), "%s_samples", keys[c]);
        if (rp_load_npy_or_fits(ctx->out_dir, stem, &cubes[c]) != 0 || cubes[c].ndim != 3)
        {
            for (int j = 0; j <= c; j++)
            {
                rp_arr_free(&cubes[j]);
            }
            return -1;
        }
    }

    const int sq = 248, gx = 54, gy = 30, x0 = 104, y0 = 114;
    const int W  = x0 + 4 * sq + 3 * gx + 48;
    const int H  = y0 + ns * sq + (ns - 1) * gy + 96;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int c = 0; c < 4; c++)
        {
            rp_arr_free(&cubes[c]);
        }
        return -1;
    }

    char l1[192];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Instantaneous Pyramid WFS Frames",
             ctx->tel_d);
    rp_draw_suptitle2_hw(&ras, l1,
                         "(Raw Detector [ADU] & Reference-Subtracted Differential Signal)");

    for (int c = 0; c < 4; c++)
    {
        const rp_arr_t *cb   = &cubes[c];
        int             nx   = cb->shape[2];
        int             ny   = cb->shape[1];
        size_t          fpix = (size_t) nx * (size_t) ny;

        double vmin = 0.0, vmax = 1.0, scale_w = 1.0;
        char   cblab[80];
        cs_cmap_t cmap = is_rw[c] ? CS_CMAP_MAGMA : CS_CMAP_RDBU_R;
        if (is_rw[c])
        {
            vmin = rp_percentile_f32(cb->data, cb->nelem, 1.0, 0, 0);
            vmax = rp_percentile_f32(cb->data, cb->nelem, 99.5, 0, 0);
            if (!isfinite(vmin))
            {
                vmin = 0.0;
            }
            if (!isfinite(vmax) || vmax <= vmin + 1e-6)
            {
                double hi = rp_percentile_f32(cb->data, cb->nelem, 100.0, 0, 0);
                vmax      = (isfinite(hi) && hi > vmin + 1e-6) ? hi : (vmin + 1.0);
            }
            snprintf(cblab, sizeof(cblab), "Detector [ADU]");
        }
        else
        {
            double rl = rp_percentile_f32(cb->data, cb->nelem, 99.0, 1, 1);
            if (!isfinite(rl) || rl <= 1e-12)
            {
                rl = 1e-6;
            }
            int exp10 = (int) floor(log10(rl));
            scale_w   = pow(10.0, -(double) exp10);
            double lm = fmax(0.1, rl * scale_w);
            vmin      = -lm;
            vmax      = lm;
            char exps[32] = "\xC3\x97" "10";
            rp_append_sup_int(exp10, exps, sizeof(exps));
            snprintf(cblab, sizeof(cblab), "Ref-Sub Signal [%s norm]", exps);
        }

        float *scaled = NULL;
        if (!is_rw[c])
        {
            scaled = (float *) malloc(fpix * sizeof(float));
        }

        for (int r = 0; r < ns && r < cb->shape[0]; r++)
        {
            const rp_json_t *s_i = rp_jidx(sm, r);
            const rp_json_t *ex  = rp_jget(rp_jget(s_i, "extra"), keys[c]);
            cs_axes_t        ax;
            cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, 0.0, (double) nx, 0.0,
                       (double) ny);
            ax.show_grid   = 0;
            ax.show_xticks = (r == ns - 1);
            ax.max_xticks  = 4;
            ax.max_yticks  = 4;
            ax.title_px    = 11;
            char ylab[64];
            snprintf(ylab, sizeof(ylab), "S%d (t=%.2fs) y [pix]", r + 1,
                     rp_jnum(rp_jget(s_i, "t_phys_s"), 0.0));
            cs_ax_draw_frame(&ras, &ax, (r == 0) ? labs[c] : NULL,
                             (r == ns - 1) ? "x [pix]" : NULL, (c == 0) ? ylab : NULL);
            const float *src = cb->data + (size_t) r * fpix;
            if (scaled != NULL)
            {
                float sf = (float) scale_w;
                for (size_t p = 0; p < fpix; p++)
                {
                    scaled[p] = src[p] * sf;
                }
                cs_ax_imshow(&ras, &ax, scaled, nx, ny, (float) vmin, (float) vmax, cmap,
                             CS_SCALE_LINEAR, 1, cs_rgb(0u, 0u, 0u));
            }
            else
            {
                cs_ax_imshow(&ras, &ax, src, nx, ny, (float) vmin, (float) vmax, cmap,
                             CS_SCALE_LINEAR, 1, cs_rgb(0u, 0u, 0u));
            }
            cs_ax_draw_spines(&ras, &ax);

            char bd[96];
            if (is_rw[c])
            {
                snprintf(bd, sizeof(bd), "Max = %6.0f ADU\nSum = %5.0f kADU",
                         rp_jnum(rp_jget(ex, "max_adu"), 0.0),
                         rp_jnum(rp_jget(ex, "sum_adu"), 0.0) * 1e-3);
            }
            else
            {
                double s2 = 0.0, lo = src[0], hi = src[0];
                for (size_t p = 0; p < fpix; p++)
                {
                    s2 += (double) src[p] * (double) src[p];
                    if (src[p] < lo)
                    {
                        lo = src[p];
                    }
                    if (src[p] > hi)
                    {
                        hi = src[p];
                    }
                }
                char rs[24], ps[24];
                rp_fmt_sci(sqrt(s2 / (double) fpix), rs, sizeof(rs));
                rp_fmt_sci(hi - lo, ps, sizeof(ps));
                snprintf(bd, sizeof(bd), "RMS = %s\nPTV = %s", rs, ps);
            }
            cs_rgba_t fg = is_rw[c] ? cs_rgb(255u, 255u, 255u) : cs_rgb(15u, 23u, 42u);
            cs_rgba_t bg = is_rw[c] ? cs_rgba(0u, 0u, 0u, 185u) : cs_rgba(255u, 255u, 255u, 205u);
            cs_ax_draw_badge(&ras, &ax, 1, bd, 10, fg, bg);
        }
        free(scaled);
        cs_ax_draw_colorbar_h(&ras, x0 + c * (sq + gx) + 10, y0 + ns * sq + (ns - 1) * gy + 44,
                              sq - 20, 14, (float) vmin, (float) vmax, cmap, cblab, NULL, NULL, 0);
    }

    for (int c = 0; c < 4; c++)
    {
        rp_arr_free(&cubes[c]);
    }
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/wfs_samples_5x4.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slot 5: dm_samples_5x4.png ───────────────────────────────────────────── */

int rp_plot_slot5_dm_samples(const rp_ctx_t *ctx)
{
    const rp_json_t *wf = rp_jget(ctx->root, "wavefront_metrics");
    const rp_json_t *sm = rp_jget(wf, "samples");
    int              ns = rp_jlen(sm);
    if (ns <= 0)
    {
        return -1;
    }
    rp_arr_t pup;
    if (rp_load_npy_or_fits(ctx->out_dir, "wf_pupil_mask", &pup) != 0 || pup.ndim < 2)
    {
        return -1;
    }
    int      nwf   = pup.shape[0];
    size_t   npix  = (size_t) nwf * (size_t) nwf;
    uint8_t *pmask = (uint8_t *) calloc(npix, 1u);
    for (size_t p = 0; p < npix; p++)
    {
        pmask[p] = (pup.data[p] > 0.5f) ? 1u : 0u;
    }
    rp_arr_free(&pup);

    const char *keys[4]   = { "dm_cmd_stg1", "dm_opd_stg1", "dm_cmd_stg2", "dm_opd_stg2" };
    const int   is_cmd[4] = { 1, 0, 1, 0 };
    const char *labs[4]   = {
        "Stage 1 AO3k Actuator Cmd\n(dm01disp, 64x64 Stroke [\xC2\xB5m])",
        "Stage 1 AO3k Pupil DM OPD\n(csim_dm01_opd, 256x256 [nm])",
        "Stage 2 SCExAO Actuator Cmd\n(dm02disp, 50x50 Stroke [\xC2\xB5m])",
        "Stage 2 SCExAO Pupil DM OPD\n(csim_dm02_opd, 256x256 [nm])",
    };

    rp_arr_t cubes[4];
    for (int c = 0; c < 4; c++)
    {
        char stem[64];
        snprintf(stem, sizeof(stem), "%s_samples", keys[c]);
        if (rp_load_npy_or_fits(ctx->out_dir, stem, &cubes[c]) != 0 || cubes[c].ndim != 3)
        {
            for (int j = 0; j <= c; j++)
            {
                rp_arr_free(&cubes[j]);
            }
            free(pmask);
            return -1;
        }
    }

    double pup_pix = 0.9375 * (double) nwf;
    double half_m  = 0.5 * (double) nwf * (ctx->tel_d / pup_pix);

    const int sq = 248, gx = 54, gy = 30, x0 = 104, y0 = 114;
    const int W  = x0 + 4 * sq + 3 * gx + 48;
    const int H  = y0 + ns * sq + (ns - 1) * gy + 96;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int c = 0; c < 4; c++)
        {
            rp_arr_free(&cubes[c]);
        }
        free(pmask);
        return -1;
    }

    char l1[200];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 DM Commands & Pupil OPD Shapes",
             ctx->tel_d);
    rp_draw_suptitle2_hw(&ras, l1,
                         "(Mechanical Stroke [\xC2\xB5m] & Piston-Removed Reflective OPD [nm])");

    float    *tmp = (float *) malloc(npix * sizeof(float));
    cs_rgba_t bad = cs_rgb(20u, 24u, 32u);

    for (int c = 0; c < 4; c++)
    {
        const rp_arr_t *cb   = &cubes[c];
        int             nx   = cb->shape[2];
        int             ny   = cb->shape[1];
        size_t          fpix = (size_t) nx * (size_t) ny;

        double vlim = 10.0;
        char   cblab[80];
        if (is_cmd[c])
        {
            double lim = fmax(0.05, rp_percentile_f32(cb->data, cb->nelem, 99.5, 0, 1));
            vlim       = ceil(lim * 20.0) / 20.0;
            snprintf(cblab, sizeof(cblab), "Stroke [\xC2\xB5m] (\xC2\xB1%.2f \xC2\xB5m)", vlim);
        }
        else
        {
            double p99  = rp_percentile_masked(cb->data, cb->shape[0], npix, pmask, 99.3, 1);
            double lim  = fmax(10.0, p99);
            double step = (lim > 800.0) ? 100.0 : ((lim > 200.0) ? 25.0 : 10.0);
            vlim        = fmax(step, ceil(lim / step) * step);
            snprintf(cblab, sizeof(cblab), "DM OPD [nm] (\xC2\xB1%.0f nm)", vlim);
        }

        for (int r = 0; r < ns && r < cb->shape[0]; r++)
        {
            const rp_json_t *s_i = rp_jidx(sm, r);
            const rp_json_t *ex  = rp_jget(rp_jget(s_i, "extra"), keys[c]);
            cs_axes_t        ax;
            if (is_cmd[c])
            {
                cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, 0.0, (double) nx,
                           0.0, (double) ny);
            }
            else
            {
                cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, -half_m, half_m,
                           -half_m, half_m);
            }
            ax.show_grid   = 0;
            ax.show_xticks = (r == ns - 1);
            ax.max_xticks  = 4;
            ax.max_yticks  = 4;
            ax.title_px    = 11;
            char ylab[64];
            snprintf(ylab, sizeof(ylab), "S%d (t=%.2fs) %s", r + 1,
                     rp_jnum(rp_jget(s_i, "t_phys_s"), 0.0), is_cmd[c] ? "act y" : "y [m]");
            cs_ax_draw_frame(&ras, &ax, (r == 0) ? labs[c] : NULL,
                             (r == ns - 1) ? (is_cmd[c] ? "act x" : "x [m]") : NULL,
                             (c == 0) ? ylab : NULL);
            const float *src = cb->data + (size_t) r * fpix;
            if (is_cmd[c])
            {
                cs_ax_imshow(&ras, &ax, src, nx, ny, (float) -vlim, (float) vlim, CS_CMAP_RDBU_R,
                             CS_SCALE_LINEAR, 1, bad);
            }
            else
            {
                for (size_t p = 0; p < npix; p++)
                {
                    tmp[p] = pmask[p] ? src[p] : NAN;
                }
                cs_ax_imshow(&ras, &ax, tmp, nwf, nwf, (float) -vlim, (float) vlim, CS_CMAP_RDBU_R,
                             CS_SCALE_LINEAR, 1, bad);
            }
            cs_ax_draw_spines(&ras, &ax);
            char bd[96];
            if (is_cmd[c])
            {
                snprintf(bd, sizeof(bd), "RMS = %.3f \xC2\xB5m\nPTV = %.2f \xC2\xB5m",
                         rp_jnum(rp_jget(ex, "rms_um"), 0.0), rp_jnum(rp_jget(ex, "ptv_um"), 0.0));
            }
            else
            {
                snprintf(bd, sizeof(bd), "RMS = %6.1f nm\nPTV = %6.0f nm",
                         rp_jnum(rp_jget(ex, "rms_nm"), 0.0), rp_jnum(rp_jget(ex, "ptv_nm"), 0.0));
            }
            cs_rgba_t fg = is_cmd[c] ? cs_rgb(15u, 23u, 42u) : cs_rgb(255u, 255u, 255u);
            cs_rgba_t bg = is_cmd[c] ? cs_rgba(255u, 255u, 255u, 205u) : cs_rgba(0u, 0u, 0u, 185u);
            cs_ax_draw_badge(&ras, &ax, 1, bd, 10, fg, bg);
        }
        cs_ax_draw_colorbar_h(&ras, x0 + c * (sq + gx) + 10, y0 + ns * sq + (ns - 1) * gy + 44,
                              sq - 20, 14, (float) -vlim, (float) vlim, CS_CMAP_RDBU_R, cblab, NULL,
                              NULL, 0);
    }

    free(tmp);
    free(pmask);
    for (int c = 0; c < 4; c++)
    {
        rp_arr_free(&cubes[c]);
    }
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/dm_samples_5x4.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── EOF Tensor Loader Shared by Slots 18 & 19 ────────────────────────────── */

typedef struct
{
    int              stg_i;
    const char      *lbl;
    double           rate_hz;
    int              n_m;
    int              b0;
    int              p_o;
    float           *sub0; /**< `[b0, p_o, b0]` row-major */
    const rp_json_t *st_pc;
} rp_eof_stage_t;

static int rp_load_eof_stages(const rp_ctx_t *ctx, rp_eof_stage_t out[2])
{
    memset(out, 0, 2u * sizeof(rp_eof_stage_t));
    const rp_json_t *pc = rp_jget(ctx->root, "predictive_control");
    if (pc == NULL || !rp_jbool(rp_jget(pc, "enabled"), 0))
    {
        return 0;
    }
    if (strcmp(rp_jstr(rp_jget(pc, "pf_mode"), ""), "eof") != 0)
    {
        return 0;
    }
    int b_cfg = (int) llround(rp_jnum(rp_jget(pc, "pf_blocksize"), 128.0));
    int p_cfg = (int) llround(rp_jnum(rp_jget(pc, "pf_order"), 8.0));

    static const char *const k_sk[2]  = { "stage1", "stage2" };
    static const char *const k_lbl[2] = { "Stage 1 (AO3k, 1.0 kHz)", "Stage 2 (SCExAO, 2.0 kHz)" };
    static const double      k_hz[2]  = { 1000.0, 2000.0 };

    int n_st = 0;
    for (int s = 0; s < 2; s++)
    {
        char     stem[64];
        rp_arr_t fmat;
        snprintf(stem, sizeof(stem), "pf_eofmat_stg%d", s + 1);
        if (rp_load_npy_or_fits(ctx->out_dir, stem, &fmat) != 0 || fmat.ndim != 2)
        {
            rp_arr_free(&fmat);
            continue;
        }
        const rp_json_t *st_pc = rp_jget(pc, k_sk[s]);
        int b_sz = (int) llround(rp_jnum(rp_jget(st_pc, "blocksize"), (double) b_cfg));
        int p_o  = (int) llround(rp_jnum(rp_jget(st_pc, "tap_order"), (double) p_cfg));
        if (b_sz < 1)
        {
            b_sz = 1;
        }
        if (p_o < 1)
        {
            p_o = 1;
        }
        int n_m = fmat.shape[0];
        int pb  = fmat.shape[1];
        if (pb < p_o * b_sz)
        {
            p_o = (pb / b_sz > 0) ? (pb / b_sz) : 1;
        }
        int b0 = (b_sz < n_m) ? b_sz : n_m;
        float *sub0 = (float *) calloc((size_t) b0 * (size_t) p_o * (size_t) b0, sizeof(float));
        for (int i = 0; i < b0; i++)
        {
            for (int k = 0; k < p_o; k++)
            {
                size_t       off = (size_t) i * (size_t) pb + (size_t) k * (size_t) b_sz;
                const float *row = fmat.data + off;
                float       *dst = sub0 + ((size_t) i * (size_t) p_o + (size_t) k) * (size_t) b0;
                memcpy(dst, row, (size_t) b0 * sizeof(float));
            }
        }
        rp_arr_free(&fmat);
        out[n_st].stg_i   = s + 1;
        out[n_st].lbl     = k_lbl[s];
        out[n_st].rate_hz = k_hz[s];
        out[n_st].n_m     = n_m;
        out[n_st].b0      = b0;
        out[n_st].p_o     = p_o;
        out[n_st].sub0    = sub0;
        out[n_st].st_pc   = st_pc;
        n_st++;
    }
    return n_st;
}

static float rp_symlog_norm(float v, float vmax)
{
    float lt   = 0.015f;
    float sv   = copysignf(log1pf(fabsf(v) / lt), v);
    float smax = log1pf(vmax / lt);
    return 0.5f + 0.5f * (sv / (smax > 1e-12f ? smax : 1.0f));
}

/* Isometric 3D projection: u,v,w in [0,1] -> screen pixel (px, py) */
static void rp_proj_iso(
    float u,
    float v,
    float w,
    float ox,
    float oy,
    float sx,
    float sy,
    float sz,
    float *px,
    float *py)
{
    *px = ox + (u - 0.5f) * sx + (v - 0.5f) * (0.72f * sx);
    *py = oy + (u - 0.5f) * (0.34f * sy) - (v - 0.5f) * (0.38f * sy) - w * sz;
}

/* ── Slot 18: eof_pf_matrix_3d.png ────────────────────────────────────────── */

int rp_plot_slot18_eof_3d(const rp_ctx_t *ctx)
{
    rp_eof_stage_t stages[2];
    int            nst = rp_load_eof_stages(ctx, stages);
    if (nst <= 0)
    {
        return -1;
    }
    const rp_json_t *pc    = rp_jget(ctx->root, "predictive_control");
    int              p_blk = (int) llround(rp_jnum(rp_jget(pc, "pf_blocksize"), 128.0));
    int              p_ord = (int) llround(rp_jnum(rp_jget(pc, "pf_order"), 8.0));

    const int W = 1720, row_h = 470, hdr_h = 74;
    const int H = hdr_h + nst * row_h + 24;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int s = 0; s < nst; s++)
        {
            free(stages[s].sub0);
        }
        return -1;
    }

    char l1[224];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 3D Modal Predictive Matrix "
             "PF[i,k,j] (Block-EOF B=%d, P=%d)",
             ctx->tel_d, p_blk, p_ord);
    rp_draw_suptitle2_hw(&ras, l1,
                         "(Block 0 Volumetric Slices, Cross-Mode L2 Coupling & Block/Lag Energy)");

    for (int r = 0; r < nst; r++)
    {
        const rp_eof_stage_t *st   = &stages[r];
        int                   b0   = st->b0;
        int                   po   = st->p_o;
        int                   ytop = hdr_h + r * row_h + 36;

        float vmax = 0.1f;
        size_t tot = (size_t) b0 * (size_t) po * (size_t) b0;
        for (size_t i = 0; i < tot; i++)
        {
            float a = fabsf(st->sub0[i]);
            if (a > vmax)
            {
                vmax = a;
            }
        }

        /* Col 0: Isometric stacked translucent lag slices (painter's algorithm) */
        int   bx0 = 32, bw0 = 560, bh0 = 385;
        char  t3d[160];
        double dt_ms = 1000.0 / st->rate_hz;
        snprintf(t3d, sizeof(t3d), "%s \xE2\x80\x94 3D PF (%dx%dx%d), PFlat=%.2f fr", st->lbl,
                 b0, po, b0, rp_jnum(rp_jget(st->st_pc, "pflatency_fr"), 0.0));
        cs_ras_draw_text(&ras, bx0 + bw0 / 2, ytop - 22, CS_FONT_SANS_BOLD, 12,
                         cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER, t3d);
        cs_ras_fill_round_rect(&ras, bx0, ytop, bw0, bh0, 6, cs_rgb(248u, 250u, 252u),
                               cs_rgb(203u, 213u, 225u), 1);

        float ox = (float) (bx0 + bw0 / 2 - 18);
        float oy = (float) (ytop + bh0 - 76);
        float sx = 240.0f, sy = 210.0f, sz = 210.0f;
        int   ng = (b0 < 32) ? b0 : 32;

        for (int k = 0; k < po; k++)
        {
            float w = (po > 1) ? ((float) k / (float) (po - 1)) : 0.0f;
            /* Painter order: back-to-front in (u, v) */
            for (int bi = ng - 1; bi >= 0; bi--)
            {
                int i0 = (bi * b0) / ng;
                int i1 = ((bi + 1) * b0) / ng;
                if (i1 <= i0)
                {
                    i1 = i0 + 1;
                }
                float v0 = (float) bi / (float) ng;
                float v1 = (float) (bi + 1) / (float) ng;
                for (int bj = 0; bj < ng; bj++)
                {
                    int j0 = (bj * b0) / ng;
                    int j1 = ((bj + 1) * b0) / ng;
                    if (j1 <= j0)
                    {
                        j1 = j0 + 1;
                    }
                    float best = 0.0f;
                    for (int ii = i0; ii < i1; ii++)
                    {
                        const float *row =
                            st->sub0 + ((size_t) ii * (size_t) po + (size_t) k) * (size_t) b0;
                        for (int jj = j0; jj < j1; jj++)
                        {
                            if (fabsf(row[jj]) > fabsf(best))
                            {
                                best = row[jj];
                            }
                        }
                    }
                    float mag = fabsf(best) / vmax;
                    float alp = (mag > 0.008f) ? (0.16f + 0.80f * sqrtf(mag > 1.0f ? 1.0f : mag))
                                               : 0.045f;
                    cs_rgba_t c = cs_cmap_sample(CS_CMAP_RDBU_R, rp_symlog_norm(best, vmax));
                    c.a         = (uint8_t) (alp * 255.0f + 0.5f);

                    float u0 = (float) bj / (float) ng;
                    float u1 = (float) (bj + 1) / (float) ng;
                    float xs[4], ys[4];
                    rp_proj_iso(u0, v0, w, ox, oy, sx, sy, sz, &xs[0], &ys[0]);
                    rp_proj_iso(u1, v0, w, ox, oy, sx, sy, sz, &xs[1], &ys[1]);
                    rp_proj_iso(u1, v1, w, ox, oy, sx, sy, sz, &xs[2], &ys[2]);
                    rp_proj_iso(u0, v1, w, ox, oy, sx, sy, sz, &xs[3], &ys[3]);
                    cs_ras_fill_poly(&ras, xs, ys, 4, c);
                }
            }
            /* Slice wireframe perimeter */
            float cx[4], cy[4];
            rp_proj_iso(0, 0, w, ox, oy, sx, sy, sz, &cx[0], &cy[0]);
            rp_proj_iso(1, 0, w, ox, oy, sx, sy, sz, &cx[1], &cy[1]);
            rp_proj_iso(1, 1, w, ox, oy, sx, sy, sz, &cx[2], &cy[2]);
            rp_proj_iso(0, 1, w, ox, oy, sx, sy, sz, &cx[3], &cy[3]);
            cs_rgba_t ec = cs_rgba(100u, 116u, 139u, 120u);
            for (int e = 0; e < 4; e++)
            {
                cs_ras_line_aa(&ras, cx[e], cy[e], cx[(e + 1) % 4], cy[(e + 1) % 4], 0.9f, ec);
            }
            int kstep = (po > 12) ? 4 : ((po > 8) ? 2 : 1);
            if (k % kstep == 0 || k == po - 1)
            {
                char klbl[16];
                snprintf(klbl, sizeof(klbl), "k=%d", k);
                cs_ras_draw_text(&ras, (int) cx[1] + 6, (int) cy[1] - 5, CS_FONT_SANS, 9,
                                 cs_rgb(71u, 85u, 105u), CS_ALIGN_LEFT, klbl);
            }
        }
        cs_ras_draw_text(&ras, bx0 + 18, ytop + bh0 - 20, CS_FONT_SANS, 10, cs_rgb(51u, 65u, 85u),
                         CS_ALIGN_LEFT, "Axes: Input Mode j / Output Mode i / Lag k [frames]");
        (void) dt_ms;

        /* Col 1: 2D Block-0 L2 coupling norm heatmap (magma, log10) */
        float *l2   = (float *) malloc((size_t) b0 * (size_t) b0 * sizeof(float));
        float  l2mx = 1.0f;
        for (int i = 0; i < b0; i++)
        {
            for (int j = 0; j < b0; j++)
            {
                double s2 = 0.0;
                for (int k = 0; k < po; k++)
                {
                    float v = st->sub0[((size_t) i * (size_t) po + (size_t) k) * (size_t) b0 +
                                       (size_t) j];
                    s2 += (double) v * (double) v;
                }
                float nrm = (float) sqrt(s2);
                if (nrm < 1e-4f)
                {
                    nrm = 1e-4f;
                }
                if (nrm > l2mx)
                {
                    l2mx = nrm;
                }
                l2[(size_t) i * (size_t) b0 + (size_t) j] = nrm;
            }
        }
        cs_axes_t ax2;
        cs_ax_init(&ax2, 668, ytop + 12, 360, 360, 0.0, (double) b0, 0.0, (double) b0);
        ax2.show_grid = 0;
        const rp_json_t *off_arr = rp_jget(st->st_pc, "offdiag_by_block");
        double           b0_off  = rp_jnum(rp_jidx(off_arr, 0), 0.0) * 100.0;
        char             t2[128];
        snprintf(t2, sizeof(t2), "%s \xE2\x80\x94 Block 0 L2 (Off-Diag = %.1f%%)", st->lbl, b0_off);
        cs_ax_draw_frame(&ras, &ax2, t2, "Input Mode j (Past History)", "Predicted Output Mode i");
        cs_ax_imshow(&ras, &ax2, l2, b0, b0, 3e-3f, l2mx, CS_CMAP_MAGMA, CS_SCALE_LOG10, 1,
                     cs_rgb(0u, 0u, 0u));
        cs_ax_draw_spines(&ras, &ax2);
        cs_ax_draw_colorbar(&ras, &ax2, 8, 14, log10f(3e-3f), log10f(l2mx), CS_CMAP_MAGMA,
                            "log10 ||F[i,:,j]||2", NULL, NULL, 0);
        free(l2);

        /* Col 2 Top: Off-Diag Energy vs Block bar chart */
        int nblk = rp_jlen(off_arr);
        if (nblk <= 0)
        {
            nblk = 1;
        }
        double *xb = (double *) malloc((size_t) nblk * sizeof(double));
        double *yb = (double *) malloc((size_t) nblk * sizeof(double));
        double  ym = 10.0;
        for (int i = 0; i < nblk; i++)
        {
            xb[i] = (double) i;
            yb[i] = rp_jnum(rp_jidx(off_arr, i), 0.0) * 100.0;
            if (yb[i] * 1.25 > ym)
            {
                ym = yb[i] * 1.25;
            }
        }
        cs_axes_t axb;
        cs_ax_init(&axb, 1170, ytop + 12, 505, 152, -0.6, fmax(0.6, (double) nblk - 0.4), 0.0, ym);
        axb.title_px = 11;
        char tb[96];
        snprintf(tb, sizeof(tb), "Off-Diagonal Energy vs Block (%d blocks, %d modes)",
                 nblk, st->n_m);
        cs_ax_draw_frame(&ras, &axb, tb, "Spatial Mode Block Index", "Off-Diag [%]");
        cs_ax_plot_bars(&ras, &axb, xb, yb, nblk, 0.72, cs_rgba(217u, 119u, 6u, 220u),
                        cs_rgb(120u, 53u, 15u));
        double g_off = rp_jnum(rp_jget(st->st_pc, "offdiag_frac"), 0.0) * 100.0;
        cs_ax_hline(&ras, &axb, g_off, 1.4f, cs_rgb(15u, 23u, 42u), 1);
        char gl[48];
        snprintf(gl, sizeof(gl), "Global: %.1f%%", g_off);
        cs_leg_item_t gl_i[1] = { { gl, cs_rgb(15u, 23u, 42u), 1, 0 } };
        cs_ax_draw_legend(&ras, &axb, gl_i, 1, CS_LEG_UPPER_LEFT, 1, 0);
        free(xb);
        free(yb);

        /* Col 2 Bottom: Per-Lag Energy & Cross-Mode Share */
        const rp_json_t *le_j = rp_jget(st->st_pc, "lag_energy_frac");
        const rp_json_t *lo_j = rp_jget(st->st_pc, "lag_offdiag_frac");
        int              nl   = (rp_jlen(le_j) > 0) ? rp_jlen(le_j) : po;
        double          *xk1  = (double *) malloc((size_t) nl * sizeof(double));
        double          *xk2  = (double *) malloc((size_t) nl * sizeof(double));
        double          *yle  = (double *) calloc((size_t) nl, sizeof(double));
        double          *ylo  = (double *) calloc((size_t) nl, sizeof(double));
        if (rp_jlen(le_j) > 0)
        {
            for (int k = 0; k < nl; k++)
            {
                xk1[k] = (double) k - 0.18;
                xk2[k] = (double) k + 0.18;
                yle[k] = rp_jnum(rp_jidx(le_j, k), 0.0) * 100.0;
                ylo[k] = rp_jnum(rp_jidx(lo_j, k), 0.0) * 100.0;
            }
        }
        else
        {
            double etot = 0.0;
            for (int k = 0; k < nl; k++)
            {
                xk1[k]     = (double) k - 0.18;
                xk2[k]     = (double) k + 0.18;
                double ek = 0.0, dk = 0.0;
                for (int i = 0; i < b0; i++)
                {
                    for (int j = 0; j < b0; j++)
                    {
                        float v = st->sub0[((size_t) i * (size_t) po + (size_t) k) * (size_t) b0 +
                                           (size_t) j];
                        ek += (double) v * (double) v;
                        if (i == j)
                        {
                            dk += (double) v * (double) v;
                        }
                    }
                }
                yle[k] = ek;
                ylo[k] = (ek > 1e-30) ? ((ek - dk) / ek * 100.0) : 0.0;
                etot += ek;
            }
            for (int k = 0; k < nl; k++)
            {
                yle[k] = (etot > 1e-30) ? (yle[k] / etot * 100.0) : 0.0;
            }
        }
        cs_axes_t axl;
        double x_hi = fmax(0.6, (double) nl - 0.4);
        cs_ax_init(&axl, 1170, ytop + 220, 505, 152, -0.6, x_hi, 0.0, 124.0);
        axl.title_px = 11;
        axl.n_yticks = 6;
        for (int i = 0; i < 6; i++)
        {
            axl.yticks[i] = (double) (i * 20);
        }
        cs_ax_draw_frame(&ras, &axl, "Per-Lag Energy Share & Cross-Mode Fraction",
                         "Lookback Lag k [frames]", "Share [%]");
        cs_ax_plot_bars(&ras, &axl, xk1, yle, nl, 0.34, cs_rgb(37u, 99u, 235u),
                        cs_rgba(0u, 0u, 0u, 0u));
        cs_ax_plot_bars(&ras, &axl, xk2, ylo, nl, 0.34, cs_rgb(5u, 150u, 105u),
                        cs_rgba(0u, 0u, 0u, 0u));
        cs_leg_item_t ll_i[2] = {
            { "Lag Energy %", cs_rgb(37u, 99u, 235u), 0, 2 },
            { "Off-Diag % in Lag", cs_rgb(5u, 150u, 105u), 0, 2 },
        };
        cs_ax_draw_legend(&ras, &axl, ll_i, 2, CS_LEG_UPPER_RIGHT, 2, 0);
        free(xk1);
        free(xk2);
        free(yle);
        free(ylo);
    }

    for (int s = 0; s < nst; s++)
    {
        free(stages[s].sub0);
    }
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/eof_pf_matrix_3d.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slot 19: eof_pf_lag_slices.png ───────────────────────────────────────── */

int rp_plot_slot19_eof_slices(const rp_ctx_t *ctx)
{
    rp_eof_stage_t stages[2];
    int            nst = rp_load_eof_stages(ctx, stages);
    if (nst <= 0)
    {
        return -1;
    }
    const rp_json_t *pc    = rp_jget(ctx->root, "predictive_control");
    int              p_blk = (int) llround(rp_jnum(rp_jget(pc, "pf_blocksize"), 128.0));
    int              p_ord = (int) llround(rp_jnum(rp_jget(pc, "pf_order"), 8.0));

    int po_max = 1;
    float vmax = 0.1f;
    for (int s = 0; s < nst; s++)
    {
        if (stages[s].p_o > po_max)
        {
            po_max = stages[s].p_o;
        }
        size_t tot = (size_t) stages[s].b0 * (size_t) stages[s].p_o * (size_t) stages[s].b0;
        for (size_t i = 0; i < tot; i++)
        {
            float a = fabsf(stages[s].sub0[i]);
            if (a > vmax)
            {
                vmax = a;
            }
        }
    }

    int lag_idxs[8];
    int ncols = (po_max <= 8) ? po_max : 8;
    for (int c = 0; c < ncols; c++)
    {
        lag_idxs[c] = (po_max <= 8) ? c : (int) llround((double) c * (double) (po_max - 1) / 7.0);
    }

    const int sq = 190, gx = 28, gy = 68, x0 = 86, y0 = 96;
    const int W  = x0 + ncols * sq + (ncols - 1) * gx + 104;
    const int H  = y0 + nst * sq + (nst - 1) * gy + 64;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int s = 0; s < nst; s++)
        {
            free(stages[s].sub0);
        }
        return -1;
    }

    char l1[224];
    snprintf(l1, sizeof(l1),
             "3D Modal Predictive Matrix PF[out_i, k, in_j] \xE2\x80\x94 Signed Block-0 Lag Slices "
             "(Block-EOF B=%d, P=%d)",
             p_blk, p_ord);
    rp_draw_suptitle2_hw(&ras, l1, NULL);

    cs_axes_t last_ax;
    for (int r = 0; r < nst; r++)
    {
        const rp_eof_stage_t *st    = &stages[r];
        int                   b0    = st->b0;
        int                   po    = st->p_o;
        double                dt_ms = 1000.0 / st->rate_hz;
        const rp_json_t      *lo_j  = rp_jget(st->st_pc, "lag_offdiag_frac");
        float                *sl    = (float *) malloc((size_t) b0 * (size_t) b0 * sizeof(float));

        for (int c = 0; c < ncols; c++)
        {
            int k_idx = lag_idxs[c];
            if (k_idx >= po)
            {
                continue;
            }
            double ek = 0.0, dk = 0.0;
            for (int i = 0; i < b0; i++)
            {
                const float *row =
                    st->sub0 + ((size_t) i * (size_t) po + (size_t) k_idx) * (size_t) b0;
                memcpy(sl + (size_t) i * (size_t) b0, row, (size_t) b0 * sizeof(float));
                for (int j = 0; j < b0; j++)
                {
                    ek += (double) row[j] * (double) row[j];
                    if (i == j)
                    {
                        dk += (double) row[j] * (double) row[j];
                    }
                }
            }
            double off_k = (k_idx < rp_jlen(lo_j))
                               ? (rp_jnum(rp_jidx(lo_j, k_idx), 0.0) * 100.0)
                               : ((ek > 1e-30) ? ((ek - dk) / ek * 100.0) : 0.0);

            cs_axes_t ax;
            cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, 0.0, (double) b0, 0.0,
                       (double) b0);
            ax.show_grid  = 0;
            ax.max_xticks = 3;
            ax.max_yticks = 3;
            ax.title_px   = 11;
            ax.tick_px    = 9;
            char tt[64];
            snprintf(tt, sizeof(tt), "k=%d (t-%.1fms)\nOff=%.0f%%", k_idx, (double) k_idx * dt_ms,
                     off_k);
            cs_ax_draw_frame(&ras, &ax, tt, (r == nst - 1) ? "Input Mode j" : NULL,
                             (c == 0) ? ((st->stg_i == 1) ? "Stg1 Out i" : "Stg2 Out i") : NULL);
            cs_ax_imshow(&ras, &ax, sl, b0, b0, -vmax, vmax, CS_CMAP_RDBU_R, CS_SCALE_SYMLOG, 1,
                         cs_rgb(20u, 24u, 32u));
            cs_ax_draw_spines(&ras, &ax);
            if (r == 0 && c == ncols - 1)
            {
                last_ax = ax;
            }
        }
        free(sl);
    }

    last_ax.h = nst * sq + (nst - 1) * gy;
    cs_ax_draw_colorbar(&ras, &last_ax, 14, 16, -vmax, vmax, CS_CMAP_RDBU_R,
                        "Signed EOF Weight F[i,k,j]", NULL, NULL, 0);

    for (int s = 0; s < nst; s++)
    {
        free(stages[s].sub0);
    }
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/eof_pf_lag_slices.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}
