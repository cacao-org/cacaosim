// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_view_builder.c
 * @brief   Node metadata formatting, optical scales, and F2:BUILDER 3-pane renderer
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

/* ── Compact Formatting & Node Metadata Helpers ───────────────────────────── */

/**
 * cs_tui_fmt_flux() - Format a photon count or photon rate into a short human-readable string
 * @ph:  Photon count (`[ph/fr]`) or photon flux (`[ph/s]`; `<= 0` formats as `"0 ph"`)
 * @out: Destination character buffer (non-NULL)
 * @cap: Capacity of @out in bytes
 *
 * Role:
 *   Formats stellar entrance flux and per-sensor integrated photon counts into compact strings
 *   (`"0 ph"`, `"850"`, `"12.4k"`, `"3.45M"`, `"1.20e9"`) for 2D schematic sensor tails, pupil
 *   dock readouts, and the `CS_MODAL_WIRE` beam picker.
 *
 * Rationale:
 *   Schematic sensor annotations share horizontal space with node cards and 32-bin sparklines;
 *   4-6 character SI-scaled strings preserve 2-3 significant digits across 10 orders of magnitude
 *   without widening the schematic canvas.
 */
void cs_tui_fmt_flux(float ph, char *out, size_t cap)
{
    if (ph <= 0.0f)
    {
        snprintf(out, cap, "0 ph");
    }
    else if (ph >= 1.0e9f)
    {
        snprintf(out, cap, "%.2fe9", ph * 1.0e-9f);
    }
    else if (ph >= 1.0e6f)
    {
        snprintf(out, cap, "%.2fM", ph * 1.0e-6f);
    }
    else if (ph >= 1.0e3f)
    {
        snprintf(out, cap, "%.1fk", ph * 1.0e-3f);
    }
    else
    {
        snprintf(out, cap, "%.0f", ph);
    }
}

/**
 * cs_tui_node_badge() - Return a short 2-to-4 character hardware category tag for an optical node
 * @nd: Optical element configuration descriptor (non-NULL)
 *
 * Role:
 *   Provides the uppercase type badge (`"DM"`, `"TTM"`, `"BS"`, `"CORO"`, `"PYR"`, `"SH"`,
 *   `"ZWFS"`, `"CAM"`, `"WFE"`) rendered in `ELEMENTS & ARRANGER` rows, 2D schematic chip headers,
 *   and hover tooltips.
 *
 * Rationale:
 *   Distinguishing `"TTM"` (`dm_mode == 1`) from zonal `"DM"` (`dm_mode == 0`) at the badge level
 *   reflects their distinct control roles (2-axis tip-tilt vs. high-order wavefront correction)
 *   even though both share `CACAOSIM_NODE_DM` (`cacaosim.dmsim`) underneath.
 *
 * Return: Pointer to a static NUL-terminated uppercase tag literal.
 */
const char *cs_tui_node_badge(const cacaosim_node_cfg_t *nd)
{
    switch (nd->kind)
    {
    case CACAOSIM_NODE_DM:
        return (nd->dm.dm_mode == 1) ? "TTM" : "DM";
    case CACAOSIM_NODE_SPLITTER:
        return "BS";
    case CACAOSIM_NODE_CORO:
        return "CORO";
    case CACAOSIM_NODE_PYRWFS:
        return "PYR";
    case CACAOSIM_NODE_SHWFS:
        return "SH";
    case CACAOSIM_NODE_ZWFS:
        return "ZWFS";
    case CACAOSIM_NODE_FPCAM:
        return "CAM";
    case CACAOSIM_NODE_WFE:
        return "WFE";
    case CACAOSIM_NODE_ADC:
        return "ADC";
    case CACAOSIM_NODE_OPTIC:
        return "OPT";
    }
    return "NODE";
}

/**
 * cs_tui_node_color() - Select the semantic theme accent color for an optical element's category
 * @nd:  Optical element configuration descriptor (non-NULL)
 * @pal: Active `milk-CTRL` RGB theme palette (non-NULL)
 *
 * Role:
 *   Maps each subsystem family onto a consistent semantic color from @pal: active correctors
 *   (`DM`/`TTM` -> `fg_accent`), beamsplitters (`BS` -> `fg_proc`), phase/coronagraphic masks
 *   (`CORO`/`WFE` -> `fg_warn`), wavefront sensors (`PYR`/`SH`/`ZWFS` -> `fg_stream`), and focal
 *   science cameras (`CAM` -> `fg_active`).
 *
 * Rationale:
 *   Color-coding by physical role lets the eye immediately separate active mirrors, dichroic
 *   routing optics, WFS control sensors, and science cameras in both the 1D arranger list and the
 *   2D schematic across all five color themes (including colorblind-safe `accessible`).
 *
 * Return: RGB color value from @pal for borders and badge text.
 */
cs_tui_rgb_t cs_tui_node_color(const cacaosim_node_cfg_t *nd, const cs_tui_pal_t *pal)
{
    switch (nd->kind)
    {
    case CACAOSIM_NODE_DM:
        return pal->fg_accent;
    case CACAOSIM_NODE_SPLITTER:
        return pal->fg_proc;
    case CACAOSIM_NODE_CORO:
    case CACAOSIM_NODE_WFE:
        return pal->fg_warn;
    case CACAOSIM_NODE_ADC:
        return pal->fg_stream;
    case CACAOSIM_NODE_OPTIC:
        return nd->optic.enabled ? pal->fg_proc : pal->fg_dim;
    case CACAOSIM_NODE_PYRWFS:
    case CACAOSIM_NODE_SHWFS:
    case CACAOSIM_NODE_ZWFS:
        return pal->fg_stream;
    case CACAOSIM_NODE_FPCAM:
        return pal->fg_active;
    }
    return pal->fg_text;
}

/**
 * utf8_cols() - Count display columns of a single-width UTF-8 string
 * @s: NUL-terminated UTF-8 string (nullable)
 *
 * Return: Number of terminal character columns occupied by @s.
 */
/**
 * cs_tui_fmt_hz() - Format a frame rate in Hz into a short 4-6 char string ("100Hz", "2kHz")
 * @hz:  Cadence in Hz
 * @out: Destination buffer
 * @cap: Buffer capacity in bytes
 */
void cs_tui_fmt_hz(float hz, char *out, size_t cap)
{
    if (hz >= 1000.0f)
    {
        float khz = hz * 1.0e-3f;
        if (fabsf(khz - roundf(khz)) < 0.01f)
        {
            snprintf(out, cap, "%.0fkHz", khz);
        }
        else
        {
            snprintf(out, cap, "%.1fkHz", khz);
        }
    }
    else
    {
        snprintf(out, cap, "%.0fHz", hz);
    }
}

/**
 * cs_tui_node_short_spec() - Format a compact one-line hardware specification subtitle for an
 *   optical node
 * @cfg:        Parent bench configuration supplying fallback `master_hz` (non-NULL)
 * @nd:         Optical element configuration to summarize (non-NULL)
 * @ascii_only: Non-zero to restrict glyphs to 7-bit ASCII ("+/-", "d"); 0 for UTF-8 ("±", "°")
 * @out:        Destination character buffer (non-NULL)
 * @cap:        Capacity of @out in bytes
 *
 * Role:
 *   Generates a dense (< 18 col) subtitle displayed inside each 3-row 2D schematic chip and in
 *   the right column of `ELEMENTS & ARRANGER` rows (e.g., `"64x64 ±8u"`, `"LP 0.94u"`,
 *   `"Lyot 3.0l/D"`, `"160 1.22u 1kHz"`, `"IN 3mm SiO2 45°"`, `"OUT (bypass)"`).
 */
void cs_tui_node_short_spec(
    const cacaosim_bench_cfg_t *cfg,
    const cacaosim_node_cfg_t  *nd,
    int                         ascii_only,
    char                       *out,
    size_t                      cap)
{
    float       mhz = (cfg->master_hz > 0.0f) ? cfg->master_hz : 2000.0f;
    const char *pm  = ascii_only ? "+/-" : "\xc2\xb1";
    const char *deg = ascii_only ? "d" : "\xc2\xb0";
    switch (nd->kind)
    {
    case CACAOSIM_NODE_DM:
        if (nd->dm.dm_mode == 1)
        {
            snprintf(out, cap, "2ax %s%.0fu", pm, nd->dm.max_stroke);
        }
        else
        {
            snprintf(out, cap, "%ux%u %s%.0fu", nd->dm.nact_x, nd->dm.nact_y, pm,
                     nd->dm.max_stroke);
        }
        break;
    case CACAOSIM_NODE_SPLITTER:
        if (nd->split.mode == CACAOSIM_SPLIT_GRAY)
        {
            snprintf(out, cap, "%.0f/%.0f gray", nd->split.r_gray * 100.0f,
                     nd->split.t_gray * 100.0f);
        }
        else if (nd->split.mode == CACAOSIM_SPLIT_DICHROIC_BP)
        {
            snprintf(out, cap, "BP %.2fu", nd->split.lambda_cut);
        }
        else
        {
            snprintf(out, cap, "%s %.2fu",
                     (nd->split.mode == CACAOSIM_SPLIT_DICHROIC_SP) ? "SP" : "LP",
                     nd->split.lambda_cut);
        }
        break;
    case CACAOSIM_NODE_CORO:
    {
        /* Append "+M" whenever one or more custom FITS/SHM pupil, FPM, or Lyot masks are bound */
        int has_cmask = (nd->in_pup_amp[0] != '\0' || nd->in_pup_pha[0] != '\0' ||
                         nd->in_fpm_amp[0] != '\0' || nd->in_fpm_pha[0] != '\0' ||
                         nd->in_lyot[0] != '\0' || nd->in_lyot_pha[0] != '\0');
        if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
        {
            if (nd->coro.nlambda > 1)
            {
                snprintf(out, cap, "MFT %dch %.2fu", nd->coro.nlambda, nd->coro.lambda_um);
            }
            else
            {
                snprintf(out, cap, "CustMFT %.2fu", nd->coro.lambda_um);
            }
        }
        else if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_FFT)
        {
            if (nd->coro.nlambda > 1)
            {
                snprintf(out, cap, "FFT %dch %.2fu", nd->coro.nlambda, nd->coro.lambda_um);
            }
            else
            {
                snprintf(out, cap, "CustFFT %.2fu", nd->coro.lambda_um);
            }
        }
        else if (nd->coro.mode == CACAOSIM_CORO_VORTEX)
        {
            snprintf(out, cap, "Vortex l=%d%s", nd->coro.vortex_charge, has_cmask ? "+M" : "");
        }
        else if (nd->coro.mode == CACAOSIM_CORO_4QPM)
        {
            snprintf(out, cap, "4QPM %.2fu%s", nd->coro.lambda_um, has_cmask ? "+M" : "");
        }
        else if (nd->coro.mode == CACAOSIM_CORO_PHASE_DIMPLE)
        {
            snprintf(out, cap, "Dimple %.1fl/D%s", nd->coro.fpm_rad_ld, has_cmask ? "+M" : "");
        }
        else if (nd->coro.mode == CACAOSIM_CORO_CONE_PEDESTAL)
        {
            snprintf(out, cap, "Cone %.0fum%s", nd->coro.fpm_diam_um, has_cmask ? "+M" : "");
        }
        else
        {
            snprintf(out, cap, "Lyot %.1fl/D%s", nd->coro.fpm_rad_ld, has_cmask ? "+M" : "");
        }
        break;
    }
    case CACAOSIM_NODE_PYRWFS:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        cs_tui_fmt_hz(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%u %.2fu %s", nd->pyrwfs.ncam, nd->pyrwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_SHWFS:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        cs_tui_fmt_hz(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%ux%u %.2fu %s", nd->shwfs.n_sub, nd->shwfs.n_sub,
                 nd->shwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_ZWFS:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        cs_tui_fmt_hz(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%u %.2fu %s", nd->zwfs.ncam, nd->zwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_FPCAM:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        cs_tui_fmt_hz(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%u %.2fu %s", nd->fpcam.ncam, nd->fpcam.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_WFE:
        if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f && nd->wfe_rms_nm <= 1.0e-3f)
        {
            snprintf(out, cap, "Z4=%+.0fnm", nd->wfe_defocus_nm * nd->wfe_gain);
        }
        else if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f)
        {
            snprintf(out, cap, "%.0fnm Z4=%+.0f", nd->wfe_rms_nm * fabsf(nd->wfe_gain),
                     nd->wfe_defocus_nm * nd->wfe_gain);
        }
        else
        {
            snprintf(out, cap, "%.0fnm OPD", nd->wfe_rms_nm * fabsf(nd->wfe_gain));
        }
        break;
    case CACAOSIM_NODE_ADC:
    {
        const char *pn = cacaosim_adc_preset_name(nd->adc.preset);
        if (strcmp(pn, nd->id) == 0)
        {
            snprintf(out, cap, "%s(%s)", cacaosim_adc_mode_name(nd->adc.mode),
                     cacaosim_adc_opt_band_name(nd->adc.opt_band));
        }
        else
        {
            snprintf(out, cap, "%s %s(%s)", pn, cacaosim_adc_mode_name(nd->adc.mode),
                     cacaosim_adc_opt_band_name(nd->adc.opt_band));
        }
        break;
    }
    case CACAOSIM_NODE_OPTIC:
        if (!nd->optic.enabled)
        {
            snprintf(out, cap, "OUT (bypass)");
        }
        else
        {
            const char *mat = nd->optic.mat1[0] ? nd->optic.mat1 : "-";
            float       th  = nd->optic.thick1_mm;
            if (fabsf(th - roundf(th)) < 0.05f)
            {
                snprintf(out, cap, "IN %.0fmm %.8s %.0f%s", th, mat, nd->optic.aoi1_deg, deg);
            }
            else
            {
                snprintf(out, cap, "IN %.1fmm %.8s %.0f%s", th, mat, nd->optic.aoi1_deg, deg);
            }
        }
        break;
    }
}

/**
 * node_focal_scale() - Compute the focal-plane angular sampling (`lambda/D` per pixel) of a node
 * @cfg:        Parent bench configuration providing normalized pupil diameter `pup_diam` (non-NULL)
 * @nd:         Candidate optical element configuration (non-NULL)
 * @out_ld_pix: Output focal-plane plate scale in units of full-aperture `lambda/D` per pixel
 * @out_lam_um: Output reference central wavelength `[um]` at which @out_ld_pix is defined
 *
 * Role:
 *   Evaluates the exact numerical diffraction-propagator focal sampling for elements that form an
 *   internal or detector focal plane (`FPCAM`, `CORO`, `SHWFS`, `PYRWFS`, `ZWFS`), returning `0`
 *   for purely pupil-plane elements (`DM`, `SPLITTER`, `WFE`).
 *
 * Rationale:
 *   Each `cacaosim` propagator parameterizes its focal grid differently:
 *     - Padded full-pupil FFT (`FPCAM` FFT mode, `PYRWFS`, and `CORO` vortex/4QPM/custom_fft):
 *       A beam of diameter `D_px = pup_diam * N` zero-padded to `N_fft = pad_factor * N` yields
 *       `Delta_foc = 1 / (pup_diam * pad_factor)` `lambda/D` per pixel (Nyquist-sampled at `<= 0.5`
 *       `lambda/D/pix` whenever `pup_diam * pad_factor >= 2`).
 *     - Soummer Matrix-DFT (`FPCAM` MFT & `CORO` `custom_mft`): Configured directly in pixels per
 *       `lambda/D` (`pixscale_ld`), so `Delta_foc = 1 / pixscale_ld` `lambda/D/pix`.
 *     - Analytic Babinet MFT masks (`CORO` Lyot spot / phase dimple & `ZWFS`): Sample a compact
 *       focal box spanning `2.4 * fpm_rad_ld` (or `1.2 * dimple_ld` diameter) across `n_mft`
 *       pixels, giving `(2.4 * fpm_rad_ld) / n_mft` (or `(1.2 * dimple_ld) / n_mft`) in
 *       `lambda/D/pix`.
 *     - Shack-Hartmann lenslet FFT (`SHWFS`): Each subaperture has diameter `d_sub = D / n_sub`,
 *       so `1 / pad_factor` in subaperture `(lambda / d_sub)/pix` equals `n_sub / pad_factor` in
 *       full-telescope `(lambda / D)/pix`.
 *   Unifying all five conventions into full-telescope `lambda/D/pix` lets `cs_tui_compute_scales()`
 *   convert any selected instrument directly into on-sky arcseconds/milliarcseconds per pixel.
 *
 * Return: 1 if @nd defines a focal plane (@out_ld_pix and @out_lam_um written), 0 otherwise.
 */
static int node_focal_scale(
    const cacaosim_bench_cfg_t *cfg,
    const cacaosim_node_cfg_t  *nd,
    float                      *out_ld_pix,
    float                      *out_lam_um)
{
    float pdia = (cfg->pup_diam > 0.05f) ? cfg->pup_diam : 1.0f;
    switch (nd->kind)
    {
    case CACAOSIM_NODE_FPCAM:
        *out_lam_um = (nd->fpcam.lambda_um > 0.1f) ? nd->fpcam.lambda_um : 1.65f;
        if (nd->fpcam.prop_mode == CACAOSIM_FPCAM_PROP_FFT)
        {
            /* Padded FFT: 1 / (pup_diam * pad_factor) lambda/D per detector pixel */
            float pad   = (nd->fpcam.pad_factor >= 2u) ? (float) nd->fpcam.pad_factor : 2.0f;
            *out_ld_pix = 1.0f / (pdia * pad);
        }
        else
        {
            /* Matrix-DFT: user specifies pixels per lambda/D, invert to lambda/D per pixel */
            float px    = (nd->fpcam.pixscale_ld > 0.05f) ? nd->fpcam.pixscale_ld : 3.0f;
            *out_ld_pix = 1.0f / px;
        }
        return 1;
    case CACAOSIM_NODE_CORO:
        *out_lam_um = (nd->coro.lambda_um > 0.1f) ? nd->coro.lambda_um : 1.65f;
        if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
        {
            float px    = (nd->coro.fpm_pixscale_ld > 0.05f) ? nd->coro.fpm_pixscale_ld : 8.0f;
            *out_ld_pix = 1.0f / px;
        }
        else if (nd->coro.mode == CACAOSIM_CORO_VORTEX || nd->coro.mode == CACAOSIM_CORO_4QPM ||
                 nd->coro.mode == CACAOSIM_CORO_CUSTOM_FFT)
        {
            float pad   = (nd->coro.pad_factor >= 2u) ? (float) nd->coro.pad_factor : 4.0f;
            *out_ld_pix = 1.0f / (pdia * pad);
        }
        else
        {
            /* Analytic Babinet spot/dimple MFT grid spans 2.4 * fpm_rad_ld across n_mft pixels */
            float r_ld  = (nd->coro.fpm_rad_ld > 0.1f) ? nd->coro.fpm_rad_ld : 2.5f;
            float nmft  = (nd->coro.n_mft >= 8u) ? (float) nd->coro.n_mft : 32.0f;
            *out_ld_pix = (2.4f * r_ld) / nmft;
        }
        return 1;
    case CACAOSIM_NODE_SHWFS:
    {
        /* Lenslet d_sub = D / n_sub -> (1 / pad) (lambda / d_sub) = (n_sub / pad) (lambda / D) */
        float nsub  = (nd->shwfs.n_sub >= 1u) ? (float) nd->shwfs.n_sub : 16.0f;
        float pad   = (nd->shwfs.pad_factor >= 1u) ? (float) nd->shwfs.pad_factor : 2.0f;
        *out_lam_um = (nd->shwfs.lambda_um > 0.1f) ? nd->shwfs.lambda_um : 0.75f;
        *out_ld_pix = nsub / pad;
        return 1;
    }
    case CACAOSIM_NODE_PYRWFS:
    {
        float pad   = (nd->pyrwfs.pad_factor >= 2u) ? (float) nd->pyrwfs.pad_factor : 2.0f;
        *out_lam_um = (nd->pyrwfs.lambda_um > 0.1f) ? nd->pyrwfs.lambda_um : 0.75f;
        *out_ld_pix = 1.0f / (pdia * pad);
        return 1;
    }
    case CACAOSIM_NODE_ZWFS:
    {
        /* Babinet ZWFS MFT grid spans 1.2 * dimple_ld diameter across n_mft focal pixels */
        float d_ld  = (nd->zwfs.dimple_ld > 0.1f) ? nd->zwfs.dimple_ld : 1.06f;
        float nmft  = (nd->zwfs.n_mft >= 8u) ? (float) nd->zwfs.n_mft : 32.0f;
        *out_lam_um = (nd->zwfs.lambda_um > 0.1f) ? nd->zwfs.lambda_um : 0.85f;
        *out_ld_pix = (1.2f * d_ld) / nmft;
        return 1;
    }
    default:
        return 0;
    }
}

/**
 * cs_tui_compute_scales() - Compute pupil spatial and focal angular pixel scales for UI display
 * @cfg:      Bench configuration supplying `nwf`, `pup_diam`, `tel_diam_m`, and nodes (nullable)
 * @sel_item: Currently selected element (`0` = `[bench]`, `1..n_nodes` = `cfg->nodes[sel_item-1]`)
 * @out:      Destination `cs_optical_scales_t` struct receiving computed scales (no-op if NULL)
 *
 * Role:
 *   Populates `d_beam_px` (`[pix]` across primary diameter), `pup_m_pix` (`[m/pix]` in the entrance
 *   pupil), `foc_ld_pix` (`[lambda/D/pix]`), `ref_lam_um` (`[um]`), `foc_src` (source node ID or
 *   `"2xFFT"`), and `foc_arcsec_pix` (`[arcsec/pix]` on sky, i.e., `1e-3 * mas/pix`) for both the
 *   `F2:BUILDER` pupil dock and the `F3:SCHEMATIC` bottom deck.
 *
 * Rationale:
 *   When the user clicks a focal-plane node (`FPCAM`, `CORO`, `SHWFS`, `PYRWFS`, `ZWFS`), the
 *   readout dynamically tracks that specific node's focal plate scale (`foc_src = nd->id`) so the
 *   user can verify Nyquist sampling and detector FoV immediately while stepping `pad_factor`,
 *   `pixscale_ld`, or `n_sub`. When `[bench]` or a pure pupil-plane optic (`DM`, `BS`, `WFE`) is
 *   selected, a deterministic priority search (`FPCAM -> CORO -> SHWFS -> PYRWFS -> ZWFS -> 2xFFT`)
 *   anchors the focal readout to the bench's primary science camera or wavefront sensor.
 */
void cs_tui_compute_scales(
    const cacaosim_bench_cfg_t *cfg,
    int                         sel_item,
    cs_optical_scales_t        *out)
{
    if (out == NULL)
    {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (cfg == NULL)
    {
        return;
    }

    /* Pupil-plane geometry: beam diameter in pixels and physical meters per wavefront pixel */
    float nwf_f     = (cfg->nwf > 0u) ? (float) cfg->nwf : 128.0f;
    float pdia      = (cfg->pup_diam > 0.05f) ? cfg->pup_diam : 1.0f;
    float tel_d     = (cfg->tel_diam_m > 0.05f) ? cfg->tel_diam_m : 8.2f;
    out->d_beam_px  = pdia * nwf_f;
    out->pup_m_pix  = tel_d / out->d_beam_px;
    out->foc_ld_pix = 1.0f / (pdia * 2.0f);
    out->ref_lam_um = (cfg->ref_lambda > 0.1f) ? cfg->ref_lambda : 1.65f;
    snprintf(out->foc_src, sizeof(out->foc_src), "2xFFT");

    /* 1. Prefer the actively selected element if it forms an internal or detector focal plane */
    int found = 0;
    if (sel_item > 0 && (uint32_t) (sel_item - 1) < cfg->n_nodes)
    {
        const cacaosim_node_cfg_t *nd = &cfg->nodes[sel_item - 1];
        if (node_focal_scale(cfg, nd, &out->foc_ld_pix, &out->ref_lam_um))
        {
            snprintf(out->foc_src, sizeof(out->foc_src), "%s", nd->id);
            found = 1;
        }
    }

    /* 2. Otherwise fall back to the highest-priority focal element in the bench (SciCam first) */
    if (!found)
    {
        static const cacaosim_node_kind_t prio[5] = {
            CACAOSIM_NODE_FPCAM, CACAOSIM_NODE_CORO,   CACAOSIM_NODE_SHWFS,
            CACAOSIM_NODE_PYRWFS, CACAOSIM_NODE_ZWFS
        };
        for (int p = 0; p < 5 && !found; p++)
        {
            for (uint32_t i = 0; i < cfg->n_nodes; i++)
            {
                if (cfg->nodes[i].kind == prio[p] &&
                    node_focal_scale(cfg, &cfg->nodes[i], &out->foc_ld_pix, &out->ref_lam_um))
                {
                    snprintf(out->foc_src, sizeof(out->foc_src), "%s", cfg->nodes[i].id);
                    found = 1;
                    break;
                }
            }
        }
    }

    /* Convert diffraction units (lambda/D) to sky arcseconds (1 rad = 206264.8062 arcsec) */
    float ld_arcsec     = (out->ref_lam_um * 1.0e-6f / tel_d) * 206264.8062f;
    out->foc_arcsec_pix = out->foc_ld_pix * ld_arcsec;
}

/**
 * cs_tui_find_analyzed_node() - Look up a node's precomputed zero-FFT telemetry record by
 *   section ID
 * @app:     Master TUI application state holding `app->ctx` (non-NULL)
 * @node_id: Node identifier string to match (nullable)
 *
 * Role:
 *   Retrieves the `cacaosim_bench_node_t` produced by `cacaosim_bench_analyze()` so schematic
 *   sensor annotations can display `eff_flux_ph` (`[ph/fr]`) even though topological sort order in
 *   `app->ctx.nodes[]` may differ from user declaration order in `app->cfg.nodes[]`.
 *
 * Rationale:
 *   `app->cfg.nodes[]` preserves the user's editable arranger order, whereas `app->ctx.nodes[]`
 *   stores topologically sorted execution stages; matching by `node_id` bridges the two cleanly
 *   whenever `app->dag_valid` holds.
 *
 * Return: Pointer to the analyzed node in `app->ctx.nodes[]`, or NULL if invalid/not found.
 */
const cacaosim_bench_node_t *cs_tui_find_analyzed_node(
    const cs_tui_app_t *app,
    const char         *node_id)
{
    if (!app->dag_valid || node_id == NULL)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < app->ctx.n_nodes; i++)
    {
        if (strcmp(app->ctx.nodes[i].cfg.id, node_id) == 0)
        {
            return &app->ctx.nodes[i];
        }
    }
    return NULL;
}

/**
 * cs_tui_find_beam_spec() - Look up the 32-bin polychromatic photon spectrum of a named optical
 *   beam
 * @app:       Master TUI application state holding `app->ctx.beams[]` (non-NULL)
 * @beam_name: Optical beam identifier (e.g., `"b_pup"`, `"b_sci"`, nullable)
 *
 * Role:
 *   Fetches the `cacaosim_spec_t` (`0.40 .. 2.40 um` photon-rate histogram) propagated to
 *   @beam_name so terminal sensors in the 2D schematic and rows in `CS_MODAL_WIRE` can draw
 *   accurate wavelength-colored spectral sparklines.
 *
 * Rationale:
 *   Reading directly from the cached zero-FFT `app->ctx.beams[]` table lets both schematic
 *   rendering and interactive beam-wiring modals display instant spectral passbands with zero
 *   per-frame recomputation.
 *
 * Return: Pointer to the beam's `cacaosim_spec_t`, or NULL if the DAG is invalid or unmatched.
 */
const cacaosim_spec_t *cs_tui_find_beam_spec(const cs_tui_app_t *app, const char *beam_name)
{
    if (!app->dag_valid || beam_name == NULL || beam_name[0] == '\0')
    {
        return NULL;
    }
    for (uint32_t i = 0; i < app->ctx.n_beams; i++)
    {
        if (strcmp(app->ctx.beams[i].name, beam_name) == 0)
        {
            return &app->ctx.beams[i].spec;
        }
    }
    return NULL;
}

/**
 * cs_tui_node_primary_shm_live() - Query the live `MILK_SHM_DIR` status of an element's primary
 *   stream
 * @app: Master TUI application state containing scanned `app->shm` entries (non-NULL)
 * @nd:  Optical element configuration to inspect (non-NULL)
 *
 * Role:
 *   Maps hardware elements that bind a primary external `ImageStreamIO` stream (`DM` -> `in_cmd`,
 *   `WFE` -> `in_wfe`, `PYRWFS`/`SHWFS`/`ZWFS`/`FPCAM` -> `out_cam`) to a tri-state liveness code
 *   rendered as a status dot (`●` / `○`) in `ELEMENTS & ARRANGER`.
 *
 * Rationale:
 *   Giving each mirror and detector a live indicator dot directly inside `F2:BUILDER` lets the
 *   operator verify at a glance whether `InitSHM` or `Deploy` has created and started streaming
 *   each element's SHM endpoint without leaving the builder tab.
 *
 * Return: `-1` if the node has no primary external SHM stream (`BS`, `CORO`), `0` if offline /
 *         missing, `1` if present on disk but static, or `2` if actively written (`alive`).
 */
int cs_tui_node_primary_shm_live(const cs_tui_app_t *app, const cacaosim_node_cfg_t *nd)
{
    const char *s = NULL;
    if (nd->kind == CACAOSIM_NODE_DM)
    {
        s = nd->in_cmd;
    }
    else if (nd->kind == CACAOSIM_NODE_WFE)
    {
        s = nd->in_wfe;
    }
    else if (nd->kind == CACAOSIM_NODE_ADC)
    {
        s = (nd->out_state[0] != '\0') ? nd->out_state : nd->in_cmd;
    }
    else if (nd->kind == CACAOSIM_NODE_PYRWFS || nd->kind == CACAOSIM_NODE_SHWFS ||
             nd->kind == CACAOSIM_NODE_ZWFS || nd->kind == CACAOSIM_NODE_FPCAM)
    {
        s = nd->out_cam;
    }
    if (s == NULL || s[0] == '\0')
    {
        return -1;
    }
    int idx = cs_shm_find_stream(&app->shm, s);
    if (idx < 0 || !app->shm.streams[idx].exists)
    {
        return 0;
    }
    return app->shm.streams[idx].alive ? 2 : 1;
}


/* ── F2:BUILDER 3-Pane View (Elements + 2D Schematic + Inspector) ─────────── */

/**
 * cs_tui_draw_btn() - Render a bold clickable pill button and register its hit-test box
 * @app: Active TUI application state owning the screen backbuffer and hit table (non-NULL)
 * @x:   Left terminal column of the button in 0-based screen coordinates
 * @y:   Terminal row of the button in 0-based screen coordinates
 * @lbl: NUL-terminated button caption string (clamped to 24 columns)
 * @hk:  Semantic hit-box action kind dispatched on mouse click
 * @arg: Integer payload associated with @hk (e.g. tab index or 0)
 * @fg:  Foreground RGB color for the button label
 * @bg:  Background RGB color for the button pill
 * @tip: Optional NUL-terminated hover tooltip message (may be NULL)
 *
 * Role: Paints a single-row bold button widget onto the backbuffer and atomically records
 * its exact rendered width in `app->hits` for mouse click and hover-tooltip dispatch.
 *
 * Rationale: Co-locating `cs_put_str()` and `cs_tui_add_hit()` in one immediate-mode helper
 * guarantees that button click regions always match the true rendered glyph width across
 * dynamic label changes (e.g. `[T:dark]` vs. `[T:milk]`) and terminal resizes, eliminating
 * manual coordinate arithmetic bugs.
 *
 * Return: Number of terminal columns occupied by the rendered button label.
 */
int cs_tui_draw_btn(
    cs_tui_app_t       *app,
    int                 x,
    int                 y,
    const char         *lbl,
    cs_hit_kind_t       hk,
    int                 arg,
    cs_tui_rgb_t        fg,
    cs_tui_rgb_t        bg,
    const char         *tip)
{
    int len = cs_put_str(&app->scr, x, y, 36, lbl, fg, bg, CS_ATTR_BOLD, 1);
    cs_tui_add_hit(app, hk, arg, x, y, len, 1, tip);
    return len;
}

/**
 * cs_render_view_builder() - Render the primary 3-pane F2:BUILDER interactive workspace
 * @app: Active TUI application state (non-NULL)
 * @x:   Left column of the workspace body area in screen coordinates
 * @y:   Top row of the workspace body area in screen coordinates
 * @w:   Available workspace width in terminal columns
 * @h:   Available workspace height in terminal rows
 *
 * Role: Lays out and renders the primary `F2:BUILDER` configurator screen comprising three
 * synchronized, mouse-resizable panes:
 *   1. Left `ELEMENTS & ARRANGER` pane: topological toolbar (`+Add`, `Dup`, `Up`, `Dn`,
 *      `Swp`, `Del`), scrollable element list (`[0] TEL` entrance source plus all hardware
 *      nodes with live SHM activity dots), and an adaptive 16x16 pupil preview & physical
 *      optical scale dock (`m/pix`, `lambda/D/pix`, `arcsec/pix`, `[g:InitSHM]`).
 *   2. Top-right `2D OPTICAL SCHEMATIC & PHOTOMETRY` pane: interactive DAG canvas showing
 *      beams, splitters, coronagraph arms, and `[+]` optical splice targets.
 *   3. Bottom-right `INSPECTOR` pane: 3-subtab (`1:OPTICS`, `2:DYN/DET`, `3:SHM/WIRING`)
 *      declarative parameter table with inline text editing, `< enum >` stepper badges, and
 *      smart `.../basename` path truncation.
 *
 * Rationale: Combining the linear hardware list, 2D optical table schematic, physical
 * sampling dock, and categorized parameter inspector in a single split view gives AO
 * engineers immediate visual feedback whenever they splice a node or tweak an optical
 * parameter. Clamping `lw` and `sh` to safe minimum dimensions and switching the pupil dock
 * between compact (`h >= 24`) and tall (`h >= 28`) layouts keeps all three panes legible
 * from compact 80x24 SSH sessions up to ultrawide control-room monitors.
 */
void cs_render_view_builder(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    /*
     * Compute resizable split geometry: clamp the left Elements pane width so both the
     * element list (>= 28 cols when possible) and right Schematic/Inspector (>= 42 cols)
     * remain usable, and derive the Schematic height from `schem_h_pct` with safe bounds.
     */
    int                 lw  = app->left_w;
    if (lw < 28)
    {
        lw = 28;
    }
    if (lw > w - 42)
    {
        lw = w - 42;
    }
    if (lw < 24)
    {
        lw = w / 3;
    }
    int rx = x + lw;
    int rw = w - lw;

    int sh = (h * app->schem_h_pct) / 100;
    if (sh < 8)
    {
        sh = 8;
    }
    if (sh > h - 9)
    {
        sh = h - 9;
    }
    int ih = h - sh;

    /* 1. Left Pane: Optical Elements & Arranger + draggable vertical splitter handle */
    int f_el = (app->focus == CS_FOCUS_ELEMS);
    char nbadge[32];
    snprintf(nbadge, sizeof(nbadge), "%u nodes", app->cfg.n_nodes);
    cs_draw_box(&app->scr, x, y, lw, h, f_el, "ELEMENTS & ARRANGER", nbadge,
                f_el ? pal->fg_border_focus : pal->fg_border, pal->fg_title, pal->fg_muted,
                pal->bg_panel);
    cs_tui_add_hit(app, CS_HIT_SPLIT_LEFT, 0, x + lw - 1, y, 2, h,
                   "Drag vertical divider to resize Elements pane");

    /* Action toolbar inside Elements pane (progressively elides right pills on narrow panes) */
    int bx = x + 1;
    int by = y + 1;
    bx += cs_tui_draw_btn(app, bx, by, "[+Add]", CS_HIT_ACT_ADD, 0, pal->fg_active,
                          pal->bg_panel_alt, "Add optical element [a]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[Dup]", CS_HIT_ACT_CLONE, 0, pal->fg_stream,
                          pal->bg_panel_alt, "Duplicate selected element [c]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[Up]", CS_HIT_ACT_UP, 0, pal->fg_text, pal->bg_panel_alt,
                   "Move element upstream [K / Shift+Up]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[Dn]", CS_HIT_ACT_DOWN, 0, pal->fg_text, pal->bg_panel_alt,
                   "Move element downstream [J / Shift+Down]") +
          1;
    if (bx + 5 <= x + lw - 1)
    {
        bx += cs_tui_draw_btn(app, bx, by, "[Swp]", CS_HIT_ACT_SWAP, 0, pal->fg_proc,
                              pal->bg_panel_alt, "Swap splitter/coro output arms [x]") +
              1;
    }
    if (bx + 5 <= x + lw - 1)
    {
        cs_tui_draw_btn(app, bx, by, "[Del]", CS_HIT_ACT_DEL, 0, pal->fg_error, pal->bg_panel_alt,
                 "Remove selected element [d / Del]");
    }

    /* Compact 10-row 16x16 pupil & optical scale dock (saves 5 rows for elements vs 15-row dock) */
    int show_pup_dock = (h >= 22 && lw >= 30);
    int dock_rows     = (h >= 26) ? 10 : 9;
    int list_top      = y + 3;
    int list_bot      = show_pup_dock ? (y + h - 1 - dock_rows) : (y + h - 1);
    int list_rows     = list_bot - list_top;
    int total_items   = 1 + (int) app->cfg.n_nodes;

    /* Auto-scroll element list viewport to keep `sel_item` visible */
    if (app->sel_item < app->elem_scroll)
    {
        app->elem_scroll = app->sel_item;
    }
    if (list_rows > 0 && app->sel_item >= app->elem_scroll + list_rows)
    {
        app->elem_scroll = app->sel_item - list_rows + 1;
    }

    cs_printf_at(&app->scr, x + 2, y + 2, lw - 3, pal->fg_dim, pal->bg_panel, 0u, 1,
                 " # TYPE ID         SPEC");

    for (int r = 0; r < list_rows; r++)
    {
        int item = app->elem_scroll + r;
        int ry   = list_top + r;
        if (item >= total_items)
        {
            break;
        }
        int          sel    = (item == app->sel_item);
        cs_tui_rgb_t row_bg = sel ? pal->bg_selected : pal->bg_panel;
        cs_fill_rect(&app->scr, x + 1, ry, lw - 2, 1, pal->fg_text, row_bg);

        const char *ptr = sel ? (app->scr.ascii_only ? ">" : "\xe2\x96\xb6") : " ";
        cs_put_str(&app->scr, x + 1, ry, 1, ptr, pal->fg_accent, row_bg, CS_ATTR_BOLD, 1);

        if (item == 0)
        {
            /* Item 0 always represents the `[bench]` telescope pupil & stellar source */
            cs_printf_at(&app->scr, x + 2, ry, lw - 3, sel ? pal->fg_bright : pal->fg_title, row_bg,
                         CS_ATTR_BOLD, 1, "%2d TEL  %-10.10s %.1fm V%.1f", 0,
                         app->cfg.name[0] ? app->cfg.name : "bench", app->cfg.tel_diam_m,
                         app->cfg.star_mag);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, 0, x + 1, ry, lw - 2, 1,
                           "Select [bench] entrance telescope & star");
        }
        else
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[item - 1];
            char                       spec[32];
            cs_tui_node_short_spec(&app->cfg, nd, app->scr.ascii_only, spec, sizeof(spec));
            cs_tui_rgb_t nc = cs_tui_node_color(nd, pal);
            cs_printf_at(&app->scr, x + 2, ry, 7, sel ? pal->fg_bright : nc, row_bg, CS_ATTR_BOLD,
                         1, "%2d %-4s", item, cs_tui_node_badge(nd));
            int live     = cs_tui_node_primary_shm_live(app, nd);
            int has_dot  = (live >= 0 && lw >= 28);
            int spec_max = lw - 10 - (has_dot ? 2 : 1);
            if (spec_max > 0)
            {
                cs_printf_at(&app->scr, x + 10, ry, spec_max, sel ? pal->fg_bright : pal->fg_text,
                             row_bg, sel ? CS_ATTR_BOLD : 0u, 1, "%-10.10s %s", nd->id, spec);
            }

            /* Trailing SHM liveness indicator: active green (2), present cyan (1), missing (0) */
            if (has_dot)
            {
                const char  *dot = (live > 0) ? (app->scr.ascii_only ? "*" : "\xe2\x97\x8f")
                                              : (app->scr.ascii_only ? "o" : "\xe2\x97\x8b");
                cs_tui_rgb_t dfg = (live == 2) ? pal->fg_active
                                               : (live == 1 ? pal->fg_stream : pal->fg_dim);
                cs_put_str(&app->scr, x + lw - 2, ry, 1, dot, dfg, row_bg, 0u, 1);
            }
            char rtip[96];
            snprintf(rtip, sizeof(rtip), "Select [%s.%s] (in=%s)", cs_tui_node_badge(nd), nd->id,
                     nd->in_beam);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, item, x + 1, ry, lw - 2, 1, rtip);
        }
    }

    /*
     * Compact 16x16 anti-aliased pupil preview and physical optical scale dock (9-10 rows total,
     * zero blank filler lines, zero duplicated dimensions).
     */
    if (show_pup_dock)
    {
        cs_optical_scales_t sc;
        cs_tui_compute_scales(&app->cfg, app->sel_item, &sc);

        int py = list_bot + 1;
        for (int cx = x + 1; cx < x + lw - 1; cx++)
        {
            cs_put_cell(&app->scr, cx, list_bot, app->scr.ascii_only ? "-" : "\xe2\x94\x80",
                        pal->fg_border, pal->bg_panel, 0u, 1);
        }
        cs_draw_pupil16(&app->scr, x + 1, py, app->pup16, pal);
        int tx = x + 18;
        int tw = lw - 19;
        if (tw > 6)
        {
            cs_printf_at(&app->scr, tx, py, tw, pal->fg_title, pal->bg_panel, CS_ATTR_BOLD, 1,
                         "%ux%u pix %.0f%%", app->cfg.nwf, app->cfg.nwf,
                         app->cfg.pup_diam * 100.0f);
            cs_printf_at(&app->scr, tx, py + 1, tw, pal->fg_text, pal->bg_panel, 0u, 1,
                         "Beam %.1f pix", sc.d_beam_px);
            cs_printf_at(&app->scr, tx, py + 2, tw, pal->fg_muted, pal->bg_panel, 0u, 1,
                         "D=%.1fm obs=%.0f%%", app->cfg.tel_diam_m, app->cfg.cobs * 100.0f);
            cs_printf_at(&app->scr, tx, py + 3, tw, pal->fg_stream, pal->bg_panel, 0u, 1,
                         "%.4f m/pix", sc.pup_m_pix);
            cs_printf_at(&app->scr, tx, py + 4, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                         "%.3f l/D/pix", sc.foc_ld_pix);
            if (app->dag_valid && app->ctx.n_beams > 0u)
            {
                char f0[20];
                cs_tui_fmt_flux(cacaosim_spec_total(&app->ctx.beams[0].spec), f0, sizeof(f0));
                cs_printf_at(&app->scr, tx, py + 5, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                             "V%.1f %s/s", app->cfg.star_mag, f0);
            }
            else
            {
                cs_printf_at(&app->scr, tx, py + 5, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                             "mV=%.1f %.0fK", app->cfg.star_mag, app->cfg.star_teff);
            }
            cs_printf_at(&app->scr, tx, py + 6, tw, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%.0fK %dsp", app->cfg.star_teff, app->cfg.nspider);
            cs_tui_draw_btn(app, tx, py + 7, "[g:InitSHM]", CS_HIT_ACT_MKPUP, 0, pal->fg_stream,
                     pal->bg_panel_alt,
                     "Generate pupil & static WFE streams in MILK_SHM_DIR [g]");
        }
        if (dock_rows >= 10)
        {
            cs_printf_at(&app->scr, x + 1, py + 8, lw - 2, pal->fg_muted, pal->bg_panel, 0u, 1,
                         "%.4f arcsec/pix @%.2fum (%.6s)", sc.foc_arcsec_pix, sc.ref_lam_um,
                         sc.foc_src);
        }
    }

    /* 2. Top-Right Pane: 2D Interactive Optical Schematic (compact mode if width < 88 cols) */
    int f_sc = (app->focus == CS_FOCUS_SCHEM);
    cs_draw_box(&app->scr, rx, y, rw, sh, f_sc, "2D OPTICAL SCHEMATIC & PHOTOMETRY",
                app->dag_valid ? "Click:Inspect" : "CHECK WIRING",
                f_sc ? pal->fg_border_focus : pal->fg_border, pal->fg_title,
                app->dag_valid ? pal->fg_muted : pal->fg_error, pal->bg_panel);
    cs_render_dag_canvas(app, rx + 1, y + 1, rw - 2, sh - 2, rw >= 96);

    /* 3. Bottom-Right Pane: Declarative Parameter Inspector (subtabs embedded in top border) */
    int iy   = y + sh;
    int f_pa = (app->focus == CS_FOCUS_PARAMS);
    char ititle[64];
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        snprintf(ititle, sizeof(ititle), "INSPECTOR [bench]");
    }
    else
    {
        const cacaosim_node_cfg_t *nd    = &app->cfg.nodes[app->sel_item - 1];
        const char                *kname = "fpcam";
        if (nd->kind == CACAOSIM_NODE_DM)
        {
            kname = (nd->dm.dm_mode == 1) ? "ttm" : "dm";
        }
        else if (nd->kind == CACAOSIM_NODE_SPLITTER)
        {
            kname = "splitter";
        }
        else if (nd->kind == CACAOSIM_NODE_CORO)
        {
            kname = "coro";
        }
        else if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            kname = "pyrwfs";
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            kname = "shwfs";
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            kname = "zwfs";
        }
        else if (nd->kind == CACAOSIM_NODE_WFE)
        {
            kname = "wfe";
        }
        else if (nd->kind == CACAOSIM_NODE_ADC)
        {
            kname = "adc";
        }
        else if (nd->kind == CACAOSIM_NODE_OPTIC)
        {
            kname = "optic";
        }
        snprintf(ititle, sizeof(ititle), "INSPECTOR [%s.%s]", kname, nd->id);
    }
    cs_draw_box(&app->scr, rx, iy, rw, ih, f_pa, ititle,
                (rw >= 96) ? "Enter:Edit <-/->" : NULL,
                f_pa ? pal->fg_border_focus : pal->fg_border, pal->fg_title, pal->fg_muted,
                pal->bg_panel);
    cs_tui_add_hit(app, CS_HIT_SPLIT_SCHEM, 0, rx, iy, rw, 1,
                   "Drag horizontal divider to resize Schematic / Inspector");

    /* Embed Inspector category subtabs along top border (per milk-CTRL convention) to save 1 row */
    static const char *const st_names[3] = { "1:OPTICS", "2:DYN/DET", "3:SHM/WIRE" };
    int                      stx         = rx + 4 + (int) strlen(ititle) + 1;
    int                      st_max      = rx + rw - ((rw >= 96) ? 20 : 2);
    int                      inline_tabs = (stx + 32 <= st_max);
    int                      tab_y       = inline_tabs ? iy : (iy + 1);
    if (!inline_tabs)
    {
        stx    = rx + 2;
        st_max = rx + rw - 2;
    }
    for (int st = 0; st < 3; st++)
    {
        int          act = (app->subtab == st);
        cs_tui_rgb_t sfg = act ? pal->fg_bright : pal->fg_muted;
        cs_tui_rgb_t sbg = act ? pal->bg_selected : pal->bg_panel_alt;
        int          len = cs_put_str(&app->scr, stx, tab_y, 14, st_names[st], sfg, sbg,
                                      act ? CS_ATTR_BOLD : 0u, 1);
        cs_tui_add_hit(app, CS_HIT_SUBTAB, st, stx, tab_y, len, 1,
                       "Switch parameter category [1 / 2 / 3]");
        stx += len + 1;
    }
    if (stx + 9 <= st_max)
    {
        const char  *albl = app->show_advanced ? "[v:Adv+]" : "[v:Adv]";
        cs_tui_rgb_t afg  = app->show_advanced ? pal->fg_active : pal->fg_muted;
        cs_tui_rgb_t abg  = app->show_advanced ? pal->bg_selected : pal->bg_panel_alt;
        stx += cs_tui_draw_btn(app, stx, tab_y, albl, CS_HIT_ACT_ADVANCED, 0, afg, abg,
                        "Toggle Advanced .bench options in Inspector [v]") +
               1;
    }
    if (app->sel_item > 0 && stx + 8 <= st_max)
    {
        cs_tui_draw_btn(app, stx, tab_y, "[w:Wire]", CS_HIT_ACT_WIRE, 0, pal->fg_stream,
                 pal->bg_panel_alt, "Pick upstream optical beam for this element [w]");
    }

    int hdr_y  = inline_tabs ? (iy + 1) : (iy + 2);
    int p_top  = hdr_y + 1;
    int p_rows = (iy + ih - 1) - p_top;
    cs_printf_at(&app->scr, rx + 2, hdr_y, rw - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                 "%-13s %-16s %-16s %-5s %s", "KEY", "PARAMETER", "VALUE", "UNIT", "NOTES");

    /* Clamp and auto-scroll parameter selection when switching nodes or subtabs */
    if (app->param_sel >= app->n_params && app->n_params > 0)
    {
        app->param_sel = app->n_params - 1;
    }
    if (app->param_sel < 0)
    {
        app->param_sel = 0;
    }
    if (app->param_sel < app->param_scroll)
    {
        app->param_scroll = app->param_sel;
    }
    if (p_rows > 0 && app->param_sel >= app->param_scroll + p_rows)
    {
        app->param_scroll = app->param_sel - p_rows + 1;
    }

    for (int r = 0; r < p_rows; r++)
    {
        int pi = app->param_scroll + r;
        int py = p_top + r;
        if (pi >= app->n_params)
        {
            break;
        }
        const cs_param_desc_t *pd  = &app->params[pi];
        int                    sel = (pi == app->param_sel && f_pa);
        cs_tui_rgb_t           rbg = sel ? pal->bg_selected : pal->bg_panel;
        cs_fill_rect(&app->scr, rx + 1, py, rw - 2, 1, pal->fg_text, rbg);

        char vbuf[96];
        cs_param_format_val(&app->cfg, app->sel_item, pd, vbuf, sizeof(vbuf));

        cs_printf_at(&app->scr, rx + 2, py, 13, pal->fg_fps, rbg, 0u, 1, "%-13.13s", pd->key);
        cs_printf_at(&app->scr, rx + 16, py, 16, sel ? pal->fg_bright : pal->fg_text, rbg,
                     sel ? CS_ATTR_BOLD : 0u, 1, "%-16.16s", pd->label);

        /* Render value cell as live input cursor, `< discrete >` stepper, or scalar/path */
        if (sel && app->editing)
        {
            cs_fill_rect(&app->scr, rx + 33, py, 16, 1, pal->fg_bright, pal->bg_input);
            cs_printf_at(&app->scr, rx + 33, py, 15, pal->fg_accent, pal->bg_input, CS_ATTR_BOLD, 1,
                         "%s_", app->edit_buf);
        }
        else if (pd->type == CS_PTYPE_ENUM || pd->type == CS_PTYPE_BOOL ||
                 pd->type == CS_PTYPE_BEAM)
        {
            char disp[32];
            snprintf(disp, sizeof(disp), "< %.24s >", vbuf[0] ? vbuf : "-");
            cs_tui_rgb_t vfg = (pd->type == CS_PTYPE_BOOL && strcmp(vbuf, "ON") == 0)
                                   ? pal->fg_active
                                   : pal->fg_accent;
            cs_printf_at(&app->scr, rx + 33, py, 16, vfg, rbg, CS_ATTR_BOLD, 1, "%-16.16s", disp);
        }
        else
        {
            /* Preserve FITS/SHM filename suffix (`.../basename`) when long paths exceed 16 cols */
            char        pdisp[32];
            const char *vshow = vbuf[0] ? vbuf : "\"\"";
            if (strlen(vbuf) > 16u && strchr(vbuf, '/') != NULL)
            {
                const char *bn = strrchr(vbuf, '/');
                snprintf(pdisp, sizeof(pdisp), ".../%.12s", (bn != NULL) ? (bn + 1) : vbuf);
                vshow = pdisp;
            }
            cs_printf_at(&app->scr, rx + 33, py, 16, sel ? pal->fg_bright : pal->fg_stream, rbg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-16.16s", vshow);
        }

        cs_printf_at(&app->scr, rx + 50, py, 5, pal->fg_muted, rbg, 0u, 1, "%-5.5s", pd->unit);
        if (rw > 58)
        {
            cs_printf_at(&app->scr, rx + 56, py, rw - 58, pal->fg_dim, rbg, 0u, 1, "%s", pd->tip);
        }
        cs_tui_add_hit(app, CS_HIT_PARAM_ROW, pi, rx + 1, py, rw - 2, 1, pd->tip);
    }
}

