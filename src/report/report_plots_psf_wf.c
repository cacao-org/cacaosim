// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    report_plots_psf_wf.c
 * @brief   Native C renderers for report Slots 0, 1, 2, 3, 6, 7 (PSFs & pupil wavefronts)
 */

#include "report/report_plots_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double      k_log_psf_ticks[6] = { -6.0, -5.0, -4.0, -3.0, -2.0, -1.0 };
static const char *const k_log_psf_lbls[6]  = {
    "10\xE2\x81\xBB\xE2\x81\xB6", "10\xE2\x81\xBB\xE2\x81\xB5",
    "10\xE2\x81\xBB\xE2\x81\xB4", "10\xE2\x81\xBB\xC2\xB3",
    "10\xE2\x81\xBB\xC2\xB2",     "10\xE2\x81\xBB\xC2\xB9",
};
static const cs_leg_item_t k_airy_leg[2] = {
    { "AO3k 30 \xCE\xBB/D", { 0u, 255u, 255u, 255u }, 1, 0 },
    { "SCExAO 23 \xCE\xBB/D", { 50u, 255u, 50u, 255u }, 1, 0 },
};

static void rp_draw_suptitle2(
    cs_raster_t *r,
    const char  *line1,
    const char  *line2)
{
    cs_ras_draw_text(r, r->w / 2, 14, CS_FONT_SANS_BOLD, 17, cs_rgb(15u, 23u, 42u), CS_ALIGN_CENTER,
                     line1);
    if (line2 != NULL && line2[0] != '\0')
    {
        cs_ras_draw_text(r, r->w / 2, 38, CS_FONT_SANS, 13, cs_rgb(51u, 65u, 85u), CS_ALIGN_CENTER,
                         line2);
    }
}

static float *rp_crop_log10_psf(const float *img, int nx, int c0, int hw)
{
    int    cw  = 2 * hw;
    float *out = (float *) malloc((size_t) cw * (size_t) cw * sizeof(float));
    if (out == NULL)
    {
        return NULL;
    }
    for (int y = 0; y < cw; y++)
    {
        for (int x = 0; x < cw; x++)
        {
            float v = img[(size_t) (c0 - hw + y) * (size_t) nx + (size_t) (c0 - hw + x)];
            if (v < 1e-6f)
            {
                v = 1e-6f;
            }
            if (v > 1e-1f)
            {
                v = 1e-1f;
            }
            out[(size_t) y * (size_t) cw + (size_t) x] = log10f(v);
        }
    }
    return out;
}

static void rp_mask_pupil_nan(const float *src, const uint8_t *pmask, size_t npix, float *dst)
{
    for (size_t p = 0; p < npix; p++)
    {
        dst[p] = pmask[p] ? src[p] : NAN;
    }
}

/* ── Slot 0: psf_comparison_2x3.png ───────────────────────────────────────── */

int rp_plot_slot0_psf_comparison(const rp_ctx_t *ctx)
{
    const rp_json_t *pm_all = rp_jget(ctx->root, "psf_metrics");
    if (pm_all == NULL)
    {
        return -1;
    }
    const rp_json_t *sa      = rp_jget(ctx->root, "star_and_atmosphere");
    const rp_json_t *exp_all = rp_jget(sa, "expected_fwhm_mas");

    const char  *bkeys[2] = { "vis", "nir" };
    const char  *blabs[2] = { "Visible I-Band (0.75 \xC2\xB5m, 15% BW, 3ch)",
                              "Near-IR H-Band (1.65 \xC2\xB5m, 18% BW, 3ch)" };
    const double hfov[2]  = { 0.72, 1.50 };
    const char  *skeys[3] = { "raw", "stg1", "final" };
    char         st0[96];
    snprintf(st0, sizeof(st0), "Uncorrected (%.2f\" @ 0.50 \xC2\xB5m, %s)",
             ctx->seeing, ctx->l0_lbl);
    const char *slabs[3] = { st0, "After Stage 1 (AO3k NIR PyWFS)",
                             "Final Stage 1+2+3 (AO3k + SCExAO)" };

    const int W = 1520, H = 980;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        return -1;
    }

    char l1[200], l2[240];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO Correction \xE2\x80\x94 %.1f s Polychromatic PSFs",
             ctx->tel_d, ctx->phys_t);
    snprintf(l2, sizeof(l2),
             "(Seeing = %.2f\" @ 0.50 \xC2\xB5m, r0 = %.1f cm, %s; Tput = %.0f%%, "
             "Stg1 = 1 kHz J, Stg2 = 2 kHz Vis, Stg3 = 500 Hz LLOWFS)",
             ctx->seeing, ctx->r0_cm, ctx->l0_lbl, ctx->tput_pct);
    rp_draw_suptitle2(&ras, l1, l2);

    const int sq = 368, gx = 74, gy = 76;
    const int x0 = 104, y0 = 96;

    for (int r = 0; r < 2; r++)
    {
        const rp_json_t *pm_b = rp_jget(pm_all, bkeys[r]);
        cs_axes_t        last_ax;
        for (int c = 0; c < 3; c++)
        {
            char stem[64];
            snprintf(stem, sizeof(stem), "psf_%s_%s", bkeys[r], skeys[c]);
            rp_arr_t arr;
            if (rp_load_npy_or_fits(ctx->out_dir, stem, &arr) != 0 || arr.ndim < 2)
            {
                rp_arr_free(&arr);
                continue;
            }
            const rp_json_t *m    = rp_jget(pm_b, skeys[c]);
            int              nx   = arr.shape[arr.ndim - 1];
            int              c0   = nx / 2;
            double           pas  = rp_jnum(rp_jget(m, "pixscale_mas"), 5.0) / 1000.0;
            double           ldas = rp_jnum(rp_jget(m, "ld_mas"), 20.0) / 1000.0;
            int              hw   = (int) llround(hfov[r] / (pas > 1e-6 ? pas : 1e-6));
            if (hw > c0)
            {
                hw = c0;
            }
            if (hw < 4)
            {
                hw = 4;
            }
            double ext = (double) hw * pas;

            cs_axes_t ax;
            cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, -ext, ext, -ext, ext);
            ax.show_grid  = 0;
            ax.max_xticks = 5;
            ax.max_yticks = 5;
            ax.title_px   = 13;
            char ylab[96];
            if (c == 0)
            {
                snprintf(ylab, sizeof(ylab), "%s  \xCE\x94" "Dec [\"]",
                         (r == 0) ? "Vis 0.75 \xC2\xB5m" : "H-Band 1.65 \xC2\xB5m");
            }
            else
            {
                snprintf(ylab, sizeof(ylab), "\xCE\x94" "Dec [\"]");
            }
            cs_ax_draw_frame(&ras, &ax, (r == 0) ? slabs[c] : NULL,
                             "\xCE\x94RA [arcsec]", (c == 0) ? ylab : NULL);

            float *crop = rp_crop_log10_psf(arr.data, nx, c0, hw);
            if (crop != NULL)
            {
                cs_ax_imshow(&ras, &ax, crop, 2 * hw, 2 * hw, -6.0f, -1.0f, CS_CMAP_INFERNO,
                             CS_SCALE_LINEAR, 1, cs_rgb(0u, 0u, 0u));
                free(crop);
            }
            cs_ax_circle_dashed(&ras, &ax, 0.0, 0.0, 30.0 * ldas, 1.2f, 6.0f,
                                cs_rgba(0u, 255u, 255u, 200u));
            cs_ax_circle_dashed(&ras, &ax, 0.0, 0.0, 23.0 * ldas, 1.2f, 3.0f,
                                cs_rgba(50u, 255u, 50u, 215u));
            cs_ax_draw_spines(&ras, &ax);
            if (r == 0 && c == 2)
            {
                cs_ax_draw_legend(&ras, &ax, k_airy_leg, 2, CS_LEG_UPPER_RIGHT, 1, 1);
            }

            double sr   = rp_jnum(rp_jget(m, "strehl_peak"), 0.0) * 100.0;
            double fw   = rp_jnum(rp_jget(m, "fwhm_mas"), 0.0);
            double fwld = rp_jnum(rp_jget(m, "fwhm_ld"), 0.0);
            double ee   = rp_jnum(rp_jget(m, "ee_1p22ld"), 0.0) * 100.0;
            char   bd[220];
            const rp_json_t *eb = (c == 0) ? rp_jget(exp_all, bkeys[r]) : NULL;
            if (eb != NULL && rp_jget(eb, "vk_mas") != NULL)
            {
                snprintf(bd, sizeof(bd),
                         "Strehl = %.1f%%\nFWHM = %.1f mas (%.2f \xCE\xBB/D)\n"
                         "vK = %.0f mas (Kolm %.0f)\nEE(1.22 \xCE\xBB/D) = %.1f%%",
                         sr, fw, fwld, rp_jnum(rp_jget(eb, "vk_mas"), 0.0),
                         rp_jnum(rp_jget(eb, "kolm_mas"), 0.0), ee);
            }
            else
            {
                snprintf(bd, sizeof(bd),
                         "Strehl = %.1f%%\nFWHM = %.1f mas (%.2f \xCE\xBB/D)\n"
                         "EE(1.22 \xCE\xBB/D) = %.1f%%",
                         sr, fw, fwld, ee);
            }
            cs_ax_draw_badge(&ras, &ax, 1, bd, 11, cs_rgb(255u, 255u, 255u),
                             cs_rgba(0u, 0u, 0u, 180u));
            last_ax = ax;
            rp_arr_free(&arr);
        }
        cs_ax_draw_colorbar(&ras, &last_ax, 12, 16, -6.0f, -1.0f, CS_CMAP_INFERNO,
                            "Strehl-Normalized Intensity", k_log_psf_ticks, k_log_psf_lbls, 6);
        (void) blabs;
    }

    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/psf_comparison_2x3.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slot 1: psf_radial_profiles.png ──────────────────────────────────────── */

int rp_plot_slot1_psf_radial(const rp_ctx_t *ctx)
{
    const rp_json_t *pm_all = rp_jget(ctx->root, "psf_metrics");
    if (pm_all == NULL)
    {
        return -1;
    }
    const int W = 1480, H = 960;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        return -1;
    }
    char l1[200];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO Radial PSF Profiles & Encircled Energy (%.1f s)",
             ctx->tel_d, ctx->phys_t);
    rp_draw_suptitle2(&ras, l1, NULL);

    const char *bkeys[2] = { "vis", "nir" };
    const char *blabs[2] = {
        "Visible I-Band (0.75 \xC2\xB5m)",
        "Near-IR H-Band (1.65 \xC2\xB5m)",
    };
    const double xmaxs[2] = { 750.0, 1500.0 };
    const char  *skeys[4] = { "dl", "raw", "stg1", "final" };
    const cs_rgba_t cols[4] = {
        { 15u, 23u, 42u, 255u },
        { 214u, 39u, 40u, 255u },
        { 255u, 127u, 14u, 255u },
        { 31u, 119u, 180u, 255u },
    };
    const int   dashed[4] = { 1, 0, 0, 0 };
    const float lws[4]    = { 1.7f, 2.0f, 2.2f, 2.4f };

    const int pw = 610, ph = 345, gx = 100, gy = 95, x0 = 92, y0 = 86;

    for (int col = 0; col < 2; col++)
    {
        const rp_json_t *pm_b   = rp_jget(pm_all, bkeys[col]);
        double           ld_mas = rp_jnum(rp_jget(rp_jget(pm_b, "dl"), "ld_mas"), 20.0);

        cs_axes_t ax_p, ax_e;
        cs_ax_init(&ax_p, x0 + col * (pw + gx), y0, pw, ph, 0.0, xmaxs[col], 2e-5, 1.3);
        ax_p.log_y = 1;
        char tp[128], te[128];
        snprintf(tp, sizeof(tp), "%s \xE2\x80\x94 Radial Intensity Profile", blabs[col]);
        snprintf(te, sizeof(te), "%s \xE2\x80\x94 Encircled Energy", blabs[col]);
        cs_ax_draw_frame(&ras, &ax_p, tp, "Angular Separation [mas]",
                         "Azimuthal Mean Intensity [Strehl]");

        cs_ax_init(&ax_e, x0 + col * (pw + gx), y0 + ph + gy, pw, ph, 0.0, xmaxs[col], 0.0, 102.0);
        cs_ax_draw_frame(&ras, &ax_e, te, "Aperture Radius [mas]", "Encircled Energy [%]");

        cs_leg_item_t leg_p[6], leg_e[4];
        char          lp_s[4][96], le_s[4][96];
        for (int s = 0; s < 4; s++)
        {
            const rp_json_t *m   = rp_jget(pm_b, skeys[s]);
            const rp_json_t *rm  = rp_jget(m, "rad_mas");
            const rp_json_t *rp  = rp_jget(m, "rad_prof");
            int              nr  = rp_jlen(rm);
            if (nr > 1 && rp_jlen(rp) == nr)
            {
                double *xs = (double *) malloc((size_t) nr * sizeof(double));
                double *ys = (double *) malloc((size_t) nr * sizeof(double));
                for (int i = 0; i < nr; i++)
                {
                    xs[i] = rp_jnum(rp_jidx(rm, i), 0.0);
                    double v = rp_jnum(rp_jidx(rp, i), 1e-6);
                    ys[i]    = (v < 1e-6) ? 1e-6 : ((v > 1.2) ? 1.2 : v);
                }
                cs_ax_plot_line(&ras, &ax_p, xs, ys, nr, lws[s], cols[s], dashed[s]);
                free(xs);
                free(ys);
            }
            const rp_json_t *em = rp_jget(m, "ee_grid_mas");
            const rp_json_t *ev = rp_jget(m, "ee_grid_val");
            int              ne = rp_jlen(em);
            if (ne > 1 && rp_jlen(ev) == ne)
            {
                double *xs = (double *) malloc((size_t) ne * sizeof(double));
                double *ys = (double *) malloc((size_t) ne * sizeof(double));
                for (int i = 0; i < ne; i++)
                {
                    xs[i] = rp_jnum(rp_jidx(em, i), 0.0);
                    ys[i] = rp_jnum(rp_jidx(ev, i), 0.0) * 100.0;
                }
                cs_ax_plot_line(&ras, &ax_e, xs, ys, ne, lws[s], cols[s], dashed[s]);
                free(xs);
                free(ys);
            }

            static const char *const k_sn[4] = { "DL (turb=0)", "Uncorrected", "Stage 1 (AO3k)",
                                                 "Final (Stg 1+2+3)" };
            double sr  = rp_jnum(rp_jget(m, "strehl_peak"), 0.0) * 100.0;
            double r50 = rp_jnum(rp_jget(m, "ee50_radius_mas"), 0.0);
            snprintf(lp_s[s], sizeof(lp_s[s]), "%s (SR=%.1f%%)", k_sn[s], sr);
            if (s == 0)
            {
                snprintf(le_s[s], sizeof(le_s[s]), "%s", k_sn[s]);
            }
            else
            {
                snprintf(le_s[s], sizeof(le_s[s]), "%s (r50=%.0f mas)", k_sn[s], r50);
            }
            leg_p[s] = (cs_leg_item_t) { lp_s[s], cols[s], dashed[s], 0 };
            leg_e[s] = (cs_leg_item_t) { le_s[s], cols[s], dashed[s], 0 };
        }
        cs_ax_vline(&ras, &ax_p, 30.0 * ld_mas, 1.2f, cs_rgba(13u, 148u, 136u, 190u), 1);
        cs_ax_vline(&ras, &ax_p, 23.0 * ld_mas, 1.3f, cs_rgba(22u, 163u, 74u, 210u), 1);
        cs_ax_vline(&ras, &ax_e, 30.0 * ld_mas, 1.2f, cs_rgba(13u, 148u, 136u, 190u), 1);
        cs_ax_vline(&ras, &ax_e, 23.0 * ld_mas, 1.3f, cs_rgba(22u, 163u, 74u, 210u), 1);

        leg_p[4] = (cs_leg_item_t) { "AO3k 30 \xCE\xBB/D", cs_rgb(13u, 148u, 136u), 1, 0 };
        leg_p[5] = (cs_leg_item_t) { "SCExAO 23 \xCE\xBB/D", cs_rgb(22u, 163u, 74u), 1, 0 };
        cs_ax_draw_legend(&ras, &ax_p, leg_p, 6, CS_LEG_UPPER_RIGHT, 1, 0);
        cs_ax_draw_legend(&ras, &ax_e, leg_e, 4, CS_LEG_LOWER_RIGHT, 1, 0);
    }

    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/psf_radial_profiles.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slot 2: wf_samples_5x3.png ───────────────────────────────────────────── */

int rp_plot_slot2_wf_samples(const rp_ctx_t *ctx)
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

    const char *keys[3]   = { "raw", "stg1", "final" };
    const char *titles[3] = {
        "Before Stage 1\n(Entrance Pupil b_pup)",
        "Between Stages 1 & 2\n(Post-AO3k b_post_stg1)",
        "After Stage 2+3\n(Post-SCExAO b_post_stg2)",
    };
    rp_arr_t cubes[3];
    double   vlims[3];
    for (int c = 0; c < 3; c++)
    {
        char stem[64];
        snprintf(stem, sizeof(stem), "wf_samples_%s", keys[c]);
        if (rp_load_npy_or_fits(ctx->out_dir, stem, &cubes[c]) != 0 || cubes[c].ndim != 3)
        {
            for (int j = 0; j <= c; j++)
            {
                rp_arr_free(&cubes[j]);
            }
            free(pmask);
            return -1;
        }
        double lim  = rp_percentile_masked(cubes[c].data, cubes[c].shape[0], npix, pmask, 99.3, 1);
        double step = (lim > 800.0) ? 100.0 : ((lim > 250.0) ? 25.0 : 10.0);
        vlims[c]    = fmax(step, ceil(lim / step) * step);
    }

    double pup_pix = 0.9375 * (double) nwf;
    double half_m  = 0.5 * (double) nwf * (ctx->tel_d / pup_pix);

    const int sq = 264, gx = 68, gy = 34, x0 = 112, y0 = 114;
    const int W  = x0 + 3 * sq + 2 * gx + 54;
    const int H  = y0 + ns * sq + (ns - 1) * gy + 96;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int c = 0; c < 3; c++)
        {
            rp_arr_free(&cubes[c]);
        }
        free(pmask);
        return -1;
    }

    char l1[192], l2[224];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Instantaneous Pupil Wavefront Samples",
             ctx->tel_d);
    snprintf(l2, sizeof(l2),
             "(Piston-removed OPD [nm] across %.0f-pix Subaru pupil, %.2f\" @ 0.50 \xC2\xB5m, "
             "r0 = %.1f cm, %s)",
             pup_pix, ctx->seeing, ctx->r0_cm, ctx->l0_lbl);
    rp_draw_suptitle2(&ras, l1, l2);

    float    *tmp = (float *) malloc(npix * sizeof(float));
    cs_rgba_t bad = cs_rgb(20u, 24u, 32u);
    for (int c = 0; c < 3; c++)
    {
        for (int r = 0; r < ns && r < cubes[c].shape[0]; r++)
        {
            const rp_json_t *s_i = rp_jidx(sm, r);
            const rp_json_t *km  = rp_jget(s_i, keys[c]);
            cs_axes_t        ax;
            cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, -half_m, half_m,
                       -half_m, half_m);
            ax.show_grid   = 0;
            ax.show_xticks = (r == ns - 1);
            ax.max_xticks  = 4;
            ax.max_yticks  = 4;
            char ylab[64];
            snprintf(ylab, sizeof(ylab), "S%d (t=%.2fs) y [m]", r + 1,
                     rp_jnum(rp_jget(s_i, "t_phys_s"), 0.0));
            cs_ax_draw_frame(&ras, &ax, (r == 0) ? titles[c] : NULL,
                             (r == ns - 1) ? "x [m]" : NULL, (c == 0) ? ylab : NULL);
            rp_mask_pupil_nan(cubes[c].data + (size_t) r * npix, pmask, npix, tmp);
            cs_ax_imshow(&ras, &ax, tmp, nwf, nwf, (float) -vlims[c], (float) vlims[c],
                         CS_CMAP_RDBU_R, CS_SCALE_LINEAR, 1, bad);
            cs_ax_draw_spines(&ras, &ax);
            char bd[80];
            snprintf(bd, sizeof(bd), "RMS = %6.1f nm\nPTV = %6.0f nm",
                     rp_jnum(rp_jget(km, "rms_nm"), 0.0), rp_jnum(rp_jget(km, "ptv_nm"), 0.0));
            cs_ax_draw_badge(&ras, &ax, 1, bd, 10, cs_rgb(255u, 255u, 255u),
                             cs_rgba(0u, 0u, 0u, 185u));
        }
        char cbl[64];
        snprintf(cbl, sizeof(cbl), "OPD [nm] (\xC2\xB1%.0f nm)", vlims[c]);
        cs_ax_draw_colorbar_h(&ras, x0 + c * (sq + gx) + 12, y0 + ns * sq + (ns - 1) * gy + 44,
                              sq - 24, 14, (float) -vlims[c], (float) vlims[c], CS_CMAP_RDBU_R,
                              cbl, NULL, NULL, 0);
    }
    free(tmp);
    free(pmask);
    for (int c = 0; c < 3; c++)
    {
        rp_arr_free(&cubes[c]);
    }

    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/wf_samples_5x3.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slot 3: wf_stats_2x3.png ─────────────────────────────────────────────── */

int rp_plot_slot3_wf_stats(const rp_ctx_t *ctx)
{
    const rp_json_t *wf   = rp_jget(ctx->root, "wavefront_metrics");
    const rp_json_t *locs = rp_jget(wf, "locations");
    if (locs == NULL)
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

    double pup_pix = 0.9375 * (double) nwf;
    double half_m  = 0.5 * (double) nwf * (ctx->tel_d / pup_pix);

    const int W = 1520, H = 980;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        free(pmask);
        return -1;
    }
    char l1[200];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Wavefront Mean & Std Dev Maps "
             "(%.1f s, %.0f frames)",
             ctx->tel_d, rp_jnum(rp_jget(wf, "phys_time_recorded_s"), 0.0),
             rp_jnum(rp_jget(wf, "n_frames"), 0.0));
    rp_draw_suptitle2(&ras, l1,
                      "(Row 1: Time-Averaged WF <OPD>_t [nm] | Row 2: Temporal Std Dev [nm])");

    const char *keys[3]   = { "raw", "stg1", "final" };
    const char *titles[3] = {
        "Before Stage 1 (Entrance Pupil b_pup)",
        "Between Stages 1 & 2 (Post-AO3k)",
        "After Stage 2+3 (Post-SCExAO)",
    };
    const int sq = 340, gx = 138, gy = 92, x0 = 96, y0 = 104;
    float    *tmp = (float *) malloc(npix * sizeof(float));
    cs_rgba_t bad = cs_rgb(20u, 24u, 32u);

    for (int c = 0; c < 3; c++)
    {
        const rp_json_t *lm = rp_jget(locs, keys[c]);
        char             sm_n[64], ss_n[64];
        snprintf(sm_n, sizeof(sm_n), "wf_mean_%s", keys[c]);
        snprintf(ss_n, sizeof(ss_n), "wf_std_%s", keys[c]);
        rp_arr_t ma, sa;
        if (rp_load_npy_or_fits(ctx->out_dir, sm_n, &ma) != 0 ||
            rp_load_npy_or_fits(ctx->out_dir, ss_n, &sa) != 0)
        {
            rp_arr_free(&ma);
            rp_arr_free(&sa);
            continue;
        }
        double mlim  = rp_percentile_masked(ma.data, 1, npix, pmask, 99.5, 1);
        double mstep = (mlim > 120.0) ? 20.0 : ((mlim > 25.0) ? 5.0 : 2.0);
        double mvmax = fmax(mstep, ceil(mlim / mstep) * mstep);

        cs_axes_t ax_m;
        cs_ax_init(&ax_m, x0 + c * (sq + gx), y0, sq, sq, -half_m, half_m, -half_m, half_m);
        ax_m.show_grid  = 0;
        ax_m.max_xticks = 4;
        ax_m.max_yticks = 4;
        cs_ax_draw_frame(&ras, &ax_m, titles[c], "x [m]",
                         (c == 0) ? "Average WF <OPD>_t  y [m]" : NULL);
        rp_mask_pupil_nan(ma.data, pmask, npix, tmp);
        cs_ax_imshow(&ras, &ax_m, tmp, nwf, nwf, (float) -mvmax, (float) mvmax, CS_CMAP_RDBU_R,
                     CS_SCALE_LINEAR, 1, bad);
        cs_ax_draw_spines(&ras, &ax_m);
        cs_ax_draw_colorbar(&ras, &ax_m, 8, 14, (float) -mvmax, (float) mvmax, CS_CMAP_RDBU_R,
                            "Mean OPD [nm]", NULL, NULL, 0);
        char bdm[96];
        snprintf(bdm, sizeof(bdm), "RMS(mean) = %.1f nm\nPTV(mean) = %.0f nm",
                 rp_jnum(rp_jget(lm, "mean_map_rms_nm"), 0.0),
                 rp_jnum(rp_jget(lm, "mean_map_ptv_nm"), 0.0));
        cs_ax_draw_badge(&ras, &ax_m, 1, bdm, 10, cs_rgb(255u, 255u, 255u),
                         cs_rgba(0u, 0u, 0u, 185u));

        double slim  = rp_percentile_masked(sa.data, 1, npix, pmask, 99.5, 0);
        double sstep = (slim > 600.0) ? 100.0 : ((slim > 150.0) ? 20.0 : 10.0);
        double svmax = fmax(sstep, ceil(slim / sstep) * sstep);

        cs_axes_t ax_s;
        cs_ax_init(&ax_s, x0 + c * (sq + gx), y0 + sq + gy, sq, sq, -half_m, half_m, -half_m,
                   half_m);
        ax_s.show_grid  = 0;
        ax_s.max_xticks = 4;
        ax_s.max_yticks = 4;
        cs_ax_draw_frame(&ras, &ax_s, NULL, "x [m]",
                         (c == 0) ? "Std Dev std_t(OPD)  y [m]" : NULL);
        rp_mask_pupil_nan(sa.data, pmask, npix, tmp);
        cs_ax_imshow(&ras, &ax_s, tmp, nwf, nwf, 0.0f, (float) svmax, CS_CMAP_INFERNO,
                     CS_SCALE_LINEAR, 1, bad);
        cs_ax_draw_spines(&ras, &ax_s);
        cs_ax_draw_colorbar(&ras, &ax_s, 8, 14, 0.0f, (float) svmax, CS_CMAP_INFERNO,
                            "Std Dev OPD [nm]", NULL, NULL, 0);
        char bds[112];
        snprintf(bds, sizeof(bds), "RMS(std) = %.1f nm\nMed=%.0f, P95=%.0f nm",
                 rp_jnum(rp_jget(lm, "std_map_rms_nm"), 0.0),
                 rp_jnum(rp_jget(lm, "std_map_median_nm"), 0.0),
                 rp_jnum(rp_jget(lm, "std_map_p95_nm"), 0.0));
        cs_ax_draw_badge(&ras, &ax_s, 1, bds, 10, cs_rgb(255u, 255u, 255u),
                         cs_rgba(0u, 0u, 0u, 185u));

        rp_arr_free(&ma);
        rp_arr_free(&sa);
    }

    free(tmp);
    free(pmask);
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/wf_stats_2x3.png", ctx->out_dir);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}

/* ── Slots 6 & 7: psf_inst_{vis,nir}_5x3.png ──────────────────────────────── */

int rp_plot_slot6_7_psf_inst(const rp_ctx_t *ctx, int band_idx)
{
    const char  *bkey = (band_idx == 0) ? "vis" : "nir";
    const char  *blab = (band_idx == 0) ? "Visible I-Band (0.75 \xC2\xB5m)"
                                        : "Near-IR H-Band (1.65 \xC2\xB5m)";
    const double hfov = (band_idx == 0) ? 0.72 : 1.50;

    const rp_json_t *wf = rp_jget(ctx->root, "wavefront_metrics");
    const rp_json_t *sm = rp_jget(wf, "samples");
    int              ns = rp_jlen(sm);
    if (ns <= 0)
    {
        return -1;
    }

    const char *skeys[3]  = { "raw", "stg1", "final" };
    const char *slabs[3]  = {
        "Before Stage 1\n(Uncorrected Entrance Pupil)",
        "Between Stages 1 & 2\n(After AO3k 1 kHz NIR PyWFS)",
        "After Stage 2\n(Final AO3k + SCExAO 2 kHz)",
    };
    rp_arr_t cubes[3];
    for (int c = 0; c < 3; c++)
    {
        char stem[64];
        snprintf(stem, sizeof(stem), "psf_inst_%s_%s_sr", bkey, skeys[c]);
        if (rp_load_npy_or_fits(ctx->out_dir, stem, &cubes[c]) != 0 || cubes[c].ndim != 3)
        {
            for (int j = 0; j <= c; j++)
            {
                rp_arr_free(&cubes[j]);
            }
            return -1;
        }
    }

    const rp_json_t *mref = rp_jget(rp_jget(rp_jget(ctx->root, "psf_metrics"), bkey), "final");
    double           pas  = rp_jnum(rp_jget(mref, "pixscale_mas"), 5.0) / 1000.0;
    double           ldas = rp_jnum(rp_jget(mref, "ld_mas"), 20.0) / 1000.0;
    int              nx   = cubes[2].shape[2];
    int              c0   = nx / 2;
    int              hw   = (int) llround(hfov / (pas > 1e-6 ? pas : 1e-6));
    if (hw > c0)
    {
        hw = c0;
    }
    if (hw < 4)
    {
        hw = 4;
    }
    double ext = (double) hw * pas;

    const int sq = 264, gx = 68, gy = 34, x0 = 112, y0 = 114;
    const int W  = x0 + 3 * sq + 2 * gx + 54;
    const int H  = y0 + ns * sq + (ns - 1) * gy + 96;
    cs_raster_t ras;
    if (cs_ras_init(&ras, W, H, cs_rgb(255u, 255u, 255u)) != 0)
    {
        for (int c = 0; c < 3; c++)
        {
            rp_arr_free(&cubes[c]);
        }
        return -1;
    }

    char l1[200], l2[200];
    snprintf(l1, sizeof(l1),
             "Subaru %.2f m AO3k + SCExAO \xE2\x80\x94 Instantaneous %s PSFs (10 ms Exposures)",
             ctx->tel_d, blab);
    snprintf(l2, sizeof(l2),
             "(Detector Speckle Snapshots Normalized to Strehl Units, %.2f\" @ 0.50 \xC2\xB5m, %s)",
             ctx->seeing, ctx->l0_lbl);
    rp_draw_suptitle2(&ras, l1, l2);

    size_t fpix = (size_t) nx * (size_t) nx;
    for (int c = 0; c < 3; c++)
    {
        for (int r = 0; r < ns && r < cubes[c].shape[0]; r++)
        {
            const rp_json_t *s_i = rp_jidx(sm, r);
            const rp_json_t *pm  = rp_jget(rp_jget(rp_jget(s_i, "inst_psf"), bkey), skeys[c]);
            cs_axes_t        ax;
            cs_ax_init(&ax, x0 + c * (sq + gx), y0 + r * (sq + gy), sq, sq, -ext, ext, -ext, ext);
            ax.show_grid   = 0;
            ax.show_xticks = (r == ns - 1);
            ax.max_xticks  = 4;
            ax.max_yticks  = 4;
            char ylab[64];
            snprintf(ylab, sizeof(ylab), "S%d (t=%.2fs) \xCE\x94" "Dec [\"]", r + 1,
                     rp_jnum(rp_jget(s_i, "t_phys_s"), 0.0));
            cs_ax_draw_frame(&ras, &ax, (r == 0) ? slabs[c] : NULL,
                             (r == ns - 1) ? "\xCE\x94RA [\"]" : NULL, (c == 0) ? ylab : NULL);
            float *crop = rp_crop_log10_psf(cubes[c].data + (size_t) r * fpix, nx, c0, hw);
            if (crop != NULL)
            {
                cs_ax_imshow(&ras, &ax, crop, 2 * hw, 2 * hw, -6.0f, -1.0f, CS_CMAP_INFERNO,
                             CS_SCALE_LINEAR, 1, cs_rgb(0u, 0u, 0u));
                free(crop);
            }
            cs_ax_circle_dashed(&ras, &ax, 0.0, 0.0, 30.0 * ldas, 1.0f, 5.0f,
                                cs_rgba(0u, 255u, 255u, 190u));
            cs_ax_circle_dashed(&ras, &ax, 0.0, 0.0, 23.0 * ldas, 1.0f, 2.5f,
                                cs_rgba(50u, 255u, 50u, 210u));
            cs_ax_draw_spines(&ras, &ax);
            if (r == 0 && c == 2)
            {
                cs_ax_draw_legend(&ras, &ax, k_airy_leg, 2, CS_LEG_UPPER_RIGHT, 1, 1);
            }
            char bd[80];
            snprintf(bd, sizeof(bd), "Inst SR = %5.1f%%\nr50 = %5.0f mas",
                     rp_jnum(rp_jget(pm, "strehl_peak"), 0.0) * 100.0,
                     rp_jnum(rp_jget(pm, "ee50_radius_mas"), 0.0));
            cs_ax_draw_badge(&ras, &ax, 1, bd, 10, cs_rgb(255u, 255u, 255u),
                             cs_rgba(0u, 0u, 0u, 180u));
        }
        cs_ax_draw_colorbar_h(&ras, x0 + c * (sq + gx) + 12, y0 + ns * sq + (ns - 1) * gy + 44,
                              sq - 24, 14, -6.0f, -1.0f, CS_CMAP_INFERNO,
                              "Strehl-Normalized Intensity", k_log_psf_ticks, k_log_psf_lbls, 6);
    }

    for (int c = 0; c < 3; c++)
    {
        rp_arr_free(&cubes[c]);
    }
    char out_p[RP_PATH_MAX + 64];
    snprintf(out_p, sizeof(out_p), "%.960s/psf_inst_%s_5x3.png", ctx->out_dir, bkey);
    int rc = cs_ras_write_png(&ras, out_p);
    cs_ras_free(&ras);
    return rc;
}
