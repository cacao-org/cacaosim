// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_tui_render.c
 * @brief   2D topological schematic router, optical scale engine, F2:BUILDER, chrome, and modals
 *
 * Architectural Role in `cacaosim-CTRL`:
 *   Implements the core visual compositor and optical layout engine for `cacaosim-CTRL`, turning
 *   declarative `cacaosim_bench_cfg_t` topologies and live `MILK_SHM_DIR` telemetry into an
 *   interactive `milk-CTRL`-style terminal workspace:
 *     1. Physical Pupil & Focal-Plane Scale Engine (`node_focal_scale()`,
 *        `cs_tui_compute_scales()`): Computes pupil spatial sampling (`d_beam_px`, `m/pix`) and
 *        per-instrument focal-plane angular sampling (`lambda/D/pix` and `arcsec/pix` on sky,
 *        where `1 arcsec = 1000 mas`), covering padded FFTs, Soummer Matrix-DFTs (FPCAM, Lyot /
 *        dimple / custom coronagraphs, ZWFS), and Shack-Hartmann subaperture lenslet arrays.
 *     2. Interactive 2D Topological DAG Auto-Layout & Orthogonal Beam Router (`dag_draw_t`,
 *        `dc_put()`, `dc_draw_node_chip()`, `dc_draw_harrow()`, `dc_draw_vbranch()`,
 *        `dc_trace_beam()`, `cs_render_dag_canvas()`): Places the `[TEL]` entrance source and
 *        traces named optical beams recursively onto a 2D logical character grid, keeping inline
 *        and transmitted paths colinear on horizontal rails while dropping reflective splitter
 *        arms (`out_refl`), coronagraphic LOWFS pickoffs (`out_lowfs`), and secondary fan-out
 *        consumers onto vertical branches, terminating each sensor with a 32-bin polychromatic
 *        (`0.40 .. 2.40 um`) spectrum sparkline and `ph/fr -> out_cam` flux readout.
 *     3. `F2:BUILDER` 3-Pane Configurator (`render_view_builder()`): Renders the resizable left
 *        `ELEMENTS & ARRANGER` list (with splicing toolbar, live SHM status dots, and docked
 *        16x16 anti-aliased pupil + physical scale summary), top-right `2D OPTICAL SCHEMATIC`,
 *        and bottom-right categorized `INSPECTOR` (`1:OPTICS`, `2:DYN/DET`, `3:SHM/WIRING`).
 *     4. Global Chrome, Floating Modals & Hover Tooltips (`render_header_and_tabs()`,
 *        `render_bottom_bars()`, `render_modal()`, `render_hover_tooltip()`,
 *        `cs_tui_render_frame()`): Draws the `milk-CTRL` header/tab/status bars, all 8 modal
 *        overlays (Add/Splice wizard, Beam Wire picker, Preset gallery, Theme selector, Save/Open
 *        file prompt, Unsaved confirmation, Help cheatsheet), and mouse hover tooltips.
 *
 * Design Rationale & Motivation:
 *   - Physical Optical-Table Layout Convention: Real AO benches propagate transmitted relays
 *     (`out_beam`, `out_trans`) colinearly along horizontal optical rails while folding dichroic
 *     reflections (`out_refl`) and focal/Lyot LOWFS pickoffs (`out_lowfs`) onto perpendicular
 *     arms. Encoding that exact convention in `dc_trace_beam()` yields deterministic, crossing-free
 *     schematics for complex multi-stage coronagraphic benches without iterative graph-layout
 *     oscillations.
 *   - Two-Pass `measure_only` Viewport Tracking: Running a zero-draw `measure_only = 1` layout
 *     pass before rendering automatically pans `(schem_scroll_x, schem_scroll_y)` to keep the
 *     selected element card and its output spectrum visible while navigating `ELEMENTS` or
 *     `INSPECTOR`, yet yields full manual panning when focus enters `CS_FOCUS_SCHEM`.
 *   - Design-Time Nyquist & Plate-Scale Verification: Surfacing `d_beam_px`, `m/pix`,
 *     `lambda/D/pix`, and `arcsec/pix` live alongside the 16x16 pupil preview lets engineers catch
 *     FFT Nyquist undersampling (`pup_diam * pad < 2`), coarse DM actuator sampling, or mismatched
 *     WFS/coronagraph/camera fields of view before launching heavy GPU/CPU simulations.
 *   - Immediate-Mode Hit-Box Registration (`cs_tui_add_hit()`): Recording viewport-clipped click
 *     and tooltip rectangles at draw time eliminates brittle inverse coordinate formulas across
 *     terminal resizes, draggable pane dividers, and scrolled 2D schematics.
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "bench/cacaosim_tui_internal.h"

/* ── Compact Formatting & Node Metadata Helpers ───────────────────────────── */

/**
 * fmt_flux_compact() - Format a photon count or photon rate into a short human-readable string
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
static void fmt_flux_compact(float ph, char *out, size_t cap)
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
 * node_badge() - Return a short 2-to-4 character hardware category tag for an optical node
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
static const char *node_badge(const cacaosim_node_cfg_t *nd)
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
 * node_color() - Select the semantic theme accent color for an optical element's category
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
static cs_tui_rgb_t node_color(const cacaosim_node_cfg_t *nd, const cs_tui_pal_t *pal)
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
static int utf8_cols(const char *s)
{
    if (s == NULL)
    {
        return 0;
    }
    int cols = 0;
    while (*s != '\0')
    {
        unsigned char b = (unsigned char) *s;
        size_t        n = ((b & 0x80u) == 0u)
                              ? 1u
                              : (((b & 0xE0u) == 0xC0u) ? 2u
                                                        : (((b & 0xF0u) == 0xE0u) ? 3u : 4u));
        for (size_t i = 0u; i < n && *s != '\0'; i++)
        {
            s++;
        }
        cols++;
    }
    return cols;
}

/**
 * fmt_hz_compact() - Format a frame rate in Hz into a short 4-6 char string ("100Hz", "2kHz")
 * @hz:  Cadence in Hz
 * @out: Destination buffer
 * @cap: Buffer capacity in bytes
 */
static void fmt_hz_compact(float hz, char *out, size_t cap)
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
 * node_short_spec() - Format a compact one-line hardware specification subtitle for an optical node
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
static void node_short_spec(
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
        fmt_hz_compact(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%u %.2fu %s", nd->pyrwfs.ncam, nd->pyrwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_SHWFS:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        fmt_hz_compact(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%ux%u %.2fu %s", nd->shwfs.n_sub, nd->shwfs.n_sub,
                 nd->shwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_ZWFS:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        fmt_hz_compact(hz, hzs, sizeof(hzs));
        snprintf(out, cap, "%u %.2fu %s", nd->zwfs.ncam, nd->zwfs.lambda_um, hzs);
        break;
    }
    case CACAOSIM_NODE_FPCAM:
    {
        char  hzs[16];
        float hz = (nd->rate_hz > 0.0f) ? nd->rate_hz : (mhz / (float) (nd->navg ? nd->navg : 1u));
        fmt_hz_compact(hz, hzs, sizeof(hzs));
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
 * find_analyzed_node() - Look up a node's precomputed zero-FFT telemetry record by section ID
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
static const cacaosim_bench_node_t *find_analyzed_node(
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
 * find_beam_spec() - Look up the 32-bin polychromatic photon spectrum of a named optical beam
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
static const cacaosim_spec_t *find_beam_spec(const cs_tui_app_t *app, const char *beam_name)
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
 * node_primary_shm_live() - Query the live `MILK_SHM_DIR` status of an element's primary stream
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
static int node_primary_shm_live(const cs_tui_app_t *app, const cacaosim_node_cfg_t *nd)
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

/* ── Interactive 2D Optical Schematic Canvas ──────────────────────────────── */

#define DAG_MAX_ROWS  128
#define DAG_MAX_COLS  512
#define DAG_MAX_FOLDS 32
#define DAG_MAX_LOCAL 32

typedef struct
{
    char beam[CACAOSIM_BENCH_NAME_LEN];
    char label[24];
    int  drop_x;    /* logical column of vertical drop stem */
    int  parent_y;  /* first row below parent where vertical stem starts (cur_y + 3) */
    int  stem_y0;   /* starting row of vertical stem (cur_y + 2 for arrow tap, cur_y + 3 for box) */
    int  patch_y;   /* row to patch with '┬'/'╤' (cur_y + 1 for arrow tap, cur_y + 2 for box) */
    int  patch_sel; /* 1 if parent chip was selected (use '╤' on double bottom border) */
    int  is_tap;    /* 1 = compact 1-row side-tap sensor, 0 = normal vertical branch */
    int  tap_idx;   /* cfg.nodes index for is_tap == 1 */
    int  depth;
} dag_local_br_t;

typedef struct
{
    char beam[CACAOSIM_BENCH_NAME_LEN];
    char label[24];
    int  depth;
} dag_fold_t;

/**
 * struct dag_draw_t - Ephemeral layout and viewport-clipping context for compact 2D schematic
 *
 * Uses 3-row embedded-title node chips, 3-col horizontal arrows, primary-trunk-first consumer
 * ordering, 1-row side-tap sensor strips, right-to-left 2D occupancy skyline packing, and
 * viewport-width stage folding so complex multi-stage AO benches (up to 32 nodes) display densely
 * with minimal wasted empty space.
 */
typedef struct
{
    cs_tui_app_t       *app;
    const cs_tui_pal_t *pal;
    int                 vx;
    int                 vy;
    int                 vw;
    int                 vh;
    int                 wrap_w;
    int                 wide_spec;
    int                 measure_only;
    int                 sel_found;
    int                 sel_lx;
    int                 sel_ly;
    int                 sel_bw;
    int                 sel_bh;
    int                 max_x;
    int                 max_y;
    uint8_t             visited[CACAOSIM_BENCH_MAX_NODES];
    uint8_t             occ[DAG_MAX_ROWS][DAG_MAX_COLS / 8];
    dag_fold_t          folds[DAG_MAX_FOLDS];
    int                 n_folds;
} dag_draw_t;

static int is_leaf_sensor_kind(cacaosim_node_kind_t k)
{
    return (k == CACAOSIM_NODE_PYRWFS || k == CACAOSIM_NODE_SHWFS || k == CACAOSIM_NODE_ZWFS ||
            k == CACAOSIM_NODE_FPCAM);
}

static int occ_is_free(const dag_draw_t *d, int x0, int x1, int y0, int y1)
{
    if (y0 < 0)
    {
        y0 = 0;
    }
    if (x0 < 0)
    {
        x0 = 0;
    }
    if (y1 >= DAG_MAX_ROWS)
    {
        y1 = DAG_MAX_ROWS - 1;
    }
    if (x1 >= DAG_MAX_COLS)
    {
        x1 = DAG_MAX_COLS - 1;
    }
    for (int y = y0; y <= y1; y++)
    {
        for (int x = x0; x <= x1; x++)
        {
            if ((d->occ[y][x >> 3] & (uint8_t) (1u << (x & 7))) != 0u)
            {
                return 0;
            }
        }
    }
    return 1;
}

static void occ_mark(dag_draw_t *d, int x0, int x1, int y0, int y1)
{
    if (y0 < 0)
    {
        y0 = 0;
    }
    if (x0 < 0)
    {
        x0 = 0;
    }
    if (y1 >= DAG_MAX_ROWS)
    {
        y1 = DAG_MAX_ROWS - 1;
    }
    if (x1 >= DAG_MAX_COLS)
    {
        x1 = DAG_MAX_COLS - 1;
    }
    for (int y = y0; y <= y1; y++)
    {
        for (int x = x0; x <= x1; x++)
        {
            d->occ[y][x >> 3] |= (uint8_t) (1u << (x & 7));
        }
    }
    if (x1 > d->max_x)
    {
        d->max_x = x1;
    }
    if (y1 > d->max_y)
    {
        d->max_y = y1;
    }
}

static int occ_find_row(
    const dag_draw_t *d,
    int               drop_x,
    int               stem_y0,
    int               start_y,
    int               x0,
    int               x1,
    int               h)
{
    if (start_y < 0)
    {
        start_y = 0;
    }
    for (int cy = start_y; cy + h <= DAG_MAX_ROWS; cy++)
    {
        int stem_end = (h >= 3) ? (cy + 1) : (cy + h - 1);
        if (drop_x >= 0 && stem_y0 <= stem_end)
        {
            if (!occ_is_free(d, drop_x, drop_x, stem_y0, stem_end))
            {
                continue;
            }
        }
        if (occ_is_free(d, x0, x1, cy, cy + h - 1))
        {
            return cy;
        }
    }
    return (d->max_y + 1 < DAG_MAX_ROWS - h) ? (d->max_y + 1) : (DAG_MAX_ROWS - h);
}

static void dc_put(
    dag_draw_t  *d,
    int          lx,
    int          ly,
    const char  *str,
    cs_tui_rgb_t fg,
    cs_tui_rgb_t bg,
    uint8_t      attrs)
{
    if (d->measure_only)
    {
        return;
    }
    int sy = d->vy + (ly - d->app->schem_scroll_y);
    if (sy < d->vy || sy >= d->vy + d->vh)
    {
        return;
    }
    int         col = 0;
    const char *p   = str;
    while (*p != '\0')
    {
        unsigned char b    = (unsigned char) *p;
        size_t        clen = ((b & 0x80u) == 0u)
                                 ? 1u
                                 : (((b & 0xE0u) == 0xC0u) ? 2u
                                                           : (((b & 0xF0u) == 0xE0u) ? 3u : 4u));
        char g[5] = { 0 };
        for (size_t i = 0u; i < clen && p[i] != '\0'; i++)
        {
            g[i] = p[i];
        }
        int sx = d->vx + (lx + col - d->app->schem_scroll_x);
        if (sx >= d->vx && sx < d->vx + d->vw)
        {
            cs_put_cell(&d->app->scr, sx, sy, g, fg, bg, attrs, 1);
        }
        p += clen;
        col++;
    }
}

/**
 * dc_chip_width() - Compute outer column width of a compact 3-row embedded-title node chip
 */
static int dc_chip_width(const char *tag, const char *title, const char *sub)
{
    int tlen  = utf8_cols(tag) + 1 + utf8_cols(title);
    int slen  = utf8_cols(sub);
    int inner = tlen + 2;
    if (slen > inner)
    {
        inner = slen;
    }
    if (inner < 10)
    {
        inner = 10;
    }
    if (inner > 20)
    {
        inner = 20;
    }
    return inner + 2;
}

/**
 * dc_draw_node_chip() - Draw and hit-register a compact 3-row embedded-title optical chip
 *
 * Row ly+0: ╭─TAG:title─╮  (selected: ╔═TAG:title═╗)
 * Row ly+1: │spec       │  (selected: ║spec       ║)
 * Row ly+2: ╰───────────╯  (selected: ╚═══════════╝)
 */
static int dc_draw_node_chip(
    dag_draw_t         *d,
    int                 lx,
    int                 ly,
    int                 item_idx,
    const char         *tag,
    const char         *title,
    const char         *sub,
    cs_tui_rgb_t        accent,
    const char         *tip)
{
    int          sel   = (d->app->sel_item == item_idx);
    cs_tui_rgb_t bg    = sel ? d->pal->bg_selected : d->pal->bg_panel_alt;
    cs_tui_rgb_t bfg   = sel ? d->pal->fg_bright : accent;
    uint8_t      at    = sel ? CS_ATTR_BOLD : 0u;
    int          bw    = dc_chip_width(tag, title, sub);
    int          inner = bw - 2;

    if (sel)
    {
        d->sel_found = 1;
        d->sel_lx    = lx;
        d->sel_ly    = ly;
        d->sel_bw    = bw;
        d->sel_bh    = 3;
    }
    occ_mark(d, lx, lx + bw - 1, ly, ly + 2);
    if (d->measure_only)
    {
        return bw;
    }

    const char *tl = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x94" : "\xe2\x95\xad");
    const char *tr = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x97" : "\xe2\x95\xae");
    const char *bl = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x9a" : "\xe2\x95\xb0");
    const char *br = d->app->scr.ascii_only ? "+" : (sel ? "\xe2\x95\x9d" : "\xe2\x95\xaf");
    const char *hz = d->app->scr.ascii_only ? (sel ? "=" : "-")
                                            : (sel ? "\xe2\x95\x90" : "\xe2\x94\x80");
    const char *vt = d->app->scr.ascii_only ? "|" : (sel ? "\xe2\x95\x91" : "\xe2\x94\x82");

    /* Top and bottom borders + filled middle content row */
    dc_put(d, lx, ly, tl, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly, tr, bfg, bg, at);
    dc_put(d, lx, ly + 2, bl, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly + 2, br, bfg, bg, at);
    for (int i = 1; i < bw - 1; i++)
    {
        dc_put(d, lx + i, ly, hz, bfg, bg, at);
        dc_put(d, lx + i, ly + 2, hz, bfg, bg, at);
        dc_put(d, lx + i, ly + 1, " ", d->pal->fg_text, bg, 0u);
    }
    dc_put(d, lx, ly + 1, vt, bfg, bg, at);
    dc_put(d, lx + bw - 1, ly + 1, vt, bfg, bg, at);

    /* Embed TAG:title cleanly inside top border starting at lx + 2 */
    int  max_hdr = inner - 2;
    char hdr[64];
    snprintf(hdr, sizeof(hdr), "%s:%s", tag, title);
    int tag_c = utf8_cols(tag);
    if (max_hdr > 0)
    {
        char tag_clip[16];
        snprintf(tag_clip, sizeof(tag_clip), "%.*s", (tag_c < max_hdr) ? tag_c : max_hdr, tag);
        dc_put(d, lx + 2, ly, tag_clip, sel ? d->pal->fg_bright : accent, bg, CS_ATTR_BOLD);
        int rem = max_hdr - tag_c;
        if (rem > 1)
        {
            dc_put(d, lx + 2 + tag_c, ly, ":", d->pal->fg_dim, bg, 0u);
            char id_clip[32];
            snprintf(id_clip, sizeof(id_clip), "%.*s", rem - 1, title);
            dc_put(d, lx + 3 + tag_c, ly, id_clip, sel ? d->pal->fg_bright : d->pal->fg_text, bg,
                   CS_ATTR_BOLD);
        }
    }

    /* Spec line on row ly + 1 clipped cleanly to inner columns (UTF-8 aware) */
    {
        char        sclip[64];
        const char *p = sub;
        size_t      o = 0u;
        int         c = 0;
        while (*p != '\0' && c < inner && o + 5u < sizeof(sclip))
        {
            unsigned char b    = (unsigned char) *p;
            size_t        clen = ((b & 0x80u) == 0u)
                                     ? 1u
                                     : (((b & 0xE0u) == 0xC0u)
                                            ? 2u
                                            : (((b & 0xF0u) == 0xE0u) ? 3u : 4u));
            for (size_t i = 0u; i < clen && p[i] != '\0'; i++)
            {
                sclip[o++] = p[i];
            }
            p += clen;
            c++;
        }
        sclip[o] = '\0';
        dc_put(d, lx + 1, ly + 1, sclip, sel ? d->pal->fg_text : d->pal->fg_muted, bg, 0u);
    }

    /* Register clickable hit region clipped to viewport */
    int sx = d->vx + (lx - d->app->schem_scroll_x);
    int sy = d->vy + (ly - d->app->schem_scroll_y);
    int x0 = (sx < d->vx) ? d->vx : sx;
    int y0 = (sy < d->vy) ? d->vy : sy;
    int x1 = (sx + bw > d->vx + d->vw) ? (d->vx + d->vw) : (sx + bw);
    int y1 = (sy + 3 > d->vy + d->vh) ? (d->vy + d->vh) : (sy + 3);
    if (x1 > x0 && y1 > y0)
    {
        cs_tui_add_hit(d->app, CS_HIT_SCHEM_NODE, item_idx, x0, y0, x1 - x0, y1 - y0, tip);
    }
    return bw;
}

/**
 * dc_draw_harrow() - Draw a compact 3-column horizontal optical arrow (`──▶` / `-->`)
 */
static void dc_draw_harrow(dag_draw_t *d, int lx, int ly, const char *arm_tag, cs_tui_rgb_t fg)
{
    const char *dash = d->app->scr.ascii_only ? "-" : "\xe2\x94\x80";
    const char *arr  = d->app->scr.ascii_only ? ">" : "\xe2\x96\xb6";
    if (arm_tag != NULL && arm_tag[0] != '\0')
    {
        char lbuf[8];
        snprintf(lbuf, sizeof(lbuf), "%.3s", arm_tag);
        dc_put(d, lx, ly, lbuf, d->pal->fg_dim, d->pal->bg_panel, 0u);
    }
    dc_put(d, lx, ly + 1, dash, fg, d->pal->bg_panel, 0u);
    dc_put(d, lx + 1, ly + 1, dash, fg, d->pal->bg_panel, 0u);
    dc_put(d, lx + 2, ly + 1, arr, fg, d->pal->bg_panel, CS_ATTR_BOLD);
    occ_mark(d, lx, lx + 2, ly + 1, ly + 1);
}

static void dc_patch_junction(dag_draw_t *d, int lx, int ly, int double_hz, cs_tui_rgb_t fg,
                              cs_tui_rgb_t bg)
{
    const char *jn = d->app->scr.ascii_only ? "+"
                                            : (double_hz ? "\xe2\x95\xa4" : "\xe2\x94\xac");
    dc_put(d, lx, ly, jn, fg, bg, double_hz ? CS_ATTR_BOLD : 0u);
}

static void dc_enqueue_fold(dag_draw_t *d, const char *beam, const char *label, int depth)
{
    if (beam == NULL || beam[0] == '\0' || d->n_folds >= DAG_MAX_FOLDS)
    {
        return;
    }
    for (int i = 0; i < d->n_folds; i++)
    {
        if (strcmp(d->folds[i].beam, beam) == 0)
        {
            return;
        }
    }
    dag_fold_t *f = &d->folds[d->n_folds++];
    snprintf(f->beam, sizeof(f->beam), "%s", beam);
    snprintf(f->label, sizeof(f->label), "%s", (label != NULL) ? label : "");
    f->depth = depth;
}

/**
 * dc_draw_sensor_tail() - Draw compact spectrum sparkline & flux readout to the right of a sensor
 */
static void dc_draw_sensor_tail(
    dag_draw_t                *d,
    const cacaosim_node_cfg_t *nd,
    int                        nx,
    int                        ly)
{
    const cacaosim_spec_t       *sp    = find_beam_spec(d->app, nd->in_beam);
    const cacaosim_bench_node_t *an    = find_analyzed_node(d->app, nd->id);
    int                          avail = d->wrap_w - (nx + 2);
    int                          sw    = d->wide_spec ? 18 : 12;
    if (avail < sw)
    {
        sw = avail;
    }
    int tail_w = 0;

    if (sp != NULL && sw >= 6)
    {
        if (!d->measure_only)
        {
            int spx = d->vx + (nx + 1 - d->app->schem_scroll_x);
            int spy = d->vy + (ly - d->app->schem_scroll_y);
            if (spy >= d->vy && spy < d->vy + d->vh && spx >= d->vx && spx + sw <= d->vx + d->vw)
            {
                cs_draw_spectrum32(&d->app->scr, spx, spy, sw, sp, d->app->opts.theme,
                                   d->pal->bg_panel);
            }
        }
        if (sw > tail_w)
        {
            tail_w = sw;
        }
    }
    if (an != NULL && avail >= 4)
    {
        char fstr[20], info[56];
        fmt_flux_compact(an->eff_flux_ph, fstr, sizeof(fstr));
        if (avail >= 18)
        {
            snprintf(info, sizeof(info), "%s->%s", fstr, nd->out_cam);
            if ((int) strlen(info) > avail)
            {
                info[avail] = '\0';
            }
        }
        else if (avail >= (int) strlen(fstr) + 3)
        {
            snprintf(info, sizeof(info), "%s ph", fstr);
        }
        else
        {
            snprintf(info, sizeof(info), "%.*s", avail, fstr);
        }
        dc_put(d, nx + 1, ly + 1, info, d->pal->fg_stream, d->pal->bg_panel, 0u);
        int il = (int) strlen(info);
        if (il > tail_w)
        {
            tail_w = il;
        }
    }
    if (tail_w > 0)
    {
        occ_mark(d, nx + 1, nx + tail_w, ly, ly + 1);
    }
}

/**
 * dc_draw_tap_sensor() - Render a compact 1-row side-tap diagnostic sensor beneath a beam arrow
 */
static int dc_draw_tap_sensor(
    dag_draw_t *d,
    int         node_idx,
    int         drop_x,
    int         ty,
    int         is_last)
{
    const cacaosim_node_cfg_t *nd   = &d->app->cfg.nodes[node_idx];
    int                        sel  = (d->app->sel_item == node_idx + 1);
    cs_tui_rgb_t               bg   = sel ? d->pal->bg_selected : d->pal->bg_panel;
    cs_tui_rgb_t               acc  = node_color(nd, d->pal);
    const char                *conn = is_last
                                          ? (d->app->scr.ascii_only ? "`>" : "\xe2\x95\xb0\xe2\x96\xb6")
                                          : (d->app->scr.ascii_only ? "|>" : "\xe2\x94\x9c\xe2\x96\xb6");
    char                       spec[32], fstr[20];
    node_short_spec(&d->app->cfg, nd, d->app->scr.ascii_only, spec, sizeof(spec));
    const cacaosim_bench_node_t *an = find_analyzed_node(d->app, nd->id);
    if (an != NULL)
    {
        fmt_flux_compact(an->eff_flux_ph, fstr, sizeof(fstr));
    }
    else
    {
        fstr[0] = '\0';
    }

    char head[40];
    snprintf(head, sizeof(head), "%s:%s", node_badge(nd), nd->id);
    int hlen  = utf8_cols(head);
    int slen  = utf8_cols(spec);
    int flen  = (fstr[0] != '\0') ? (1 + (int) strlen(fstr)) : 0;
    int avail = d->wrap_w - (drop_x + 3);
    if (avail < hlen)
    {
        avail = hlen;
    }
    /* Progressively elide trailing sparkline / spec detail so tap never clips right border */
    int show_sp   = 0;
    int show_flux = (fstr[0] != '\0');
    int sw        = d->wide_spec ? 10 : 8;
    if (hlen + 1 + slen + flen > avail)
    {
        /* Drop rate suffix from spec (e.g. "256 1.65u 100Hz" -> "256 1.65u") to keep flux */
        char *sp2 = strrchr(spec, ' ');
        if (sp2 != NULL && hlen + 1 + (int) (sp2 - spec) + flen <= avail)
        {
            *sp2 = '\0';
            slen = utf8_cols(spec);
        }
        else if (hlen + flen <= avail)
        {
            spec[0] = '\0';
            slen    = 0;
        }
        else
        {
            show_flux = 0;
            flen      = 0;
            if (hlen + 1 + slen > avail)
            {
                spec[0] = '\0';
                slen    = 0;
            }
        }
    }
    int used_w = hlen + (slen > 0 ? (1 + slen) : 0) + flen;
    if (used_w + 1 + sw <= avail)
    {
        show_sp = 1;
        used_w += 1 + sw;
    }
    int total_w = 2 + used_w;

    if (sel)
    {
        d->sel_found = 1;
        d->sel_lx    = drop_x;
        d->sel_ly    = ty;
        d->sel_bw    = total_w;
        d->sel_bh    = 1;
    }
    occ_mark(d, drop_x, drop_x + total_w - 1, ty, ty);
    if (d->measure_only)
    {
        return total_w;
    }

    dc_put(d, drop_x, ty, conn, d->pal->fg_conn, d->pal->bg_panel, 0u);
    int cx = drop_x + 2;
    dc_put(d, cx, ty, head, sel ? d->pal->fg_bright : acc, bg, CS_ATTR_BOLD);
    cx += hlen;
    if (slen > 0)
    {
        dc_put(d, cx, ty, " ", d->pal->fg_text, bg, 0u);
        cx++;
        dc_put(d, cx, ty, spec, sel ? d->pal->fg_text : d->pal->fg_muted, bg, 0u);
        cx += slen;
    }
    if (show_flux)
    {
        dc_put(d, cx, ty, " ", d->pal->fg_text, bg, 0u);
        cx++;
        dc_put(d, cx, ty, fstr, d->pal->fg_stream, bg, 0u);
        cx += (int) strlen(fstr);
    }
    if (show_sp)
    {
        const cacaosim_spec_t *sp = find_beam_spec(d->app, nd->in_beam);
        if (sp != NULL)
        {
            int spx = d->vx + (cx + 1 - d->app->schem_scroll_x);
            int spy = d->vy + (ty - d->app->schem_scroll_y);
            if (spy >= d->vy && spy < d->vy + d->vh && spx >= d->vx && spx + sw <= d->vx + d->vw)
            {
                cs_draw_spectrum32(&d->app->scr, spx, spy, sw, sp, d->app->opts.theme, bg);
            }
        }
    }

    /* Register 1-row clickable hit box clipped to viewport */
    int sx = d->vx + (drop_x + 2 - d->app->schem_scroll_x);
    int sy = d->vy + (ty - d->app->schem_scroll_y);
    int x0 = (sx < d->vx) ? d->vx : sx;
    int x1 = (sx + total_w - 2 > d->vx + d->vw) ? (d->vx + d->vw) : (sx + total_w - 2);
    if (sy >= d->vy && sy < d->vy + d->vh && x1 > x0)
    {
        char tip[96];
        snprintf(tip, sizeof(tip), "Click to inspect [%s.%s] (tap on %s -> %s)", node_badge(nd),
                 nd->id, nd->in_beam, nd->out_cam);
        cs_tui_add_hit(d->app, CS_HIT_SCHEM_NODE, node_idx + 1, x0, sy, x1 - x0, 1, tip);
    }
    return total_w;
}

static int dc_collect_consumers(
    const dag_draw_t *d,
    const char       *beam,
    int              *out_cons,
    int               max_cons)
{
    int n_cons = 0;
    if (beam == NULL || beam[0] == '\0')
    {
        return 0;
    }
    for (uint32_t i = 0; i < d->app->cfg.n_nodes && n_cons < max_cons; i++)
    {
        if (!d->visited[i] && strcmp(d->app->cfg.nodes[i].in_beam, beam) == 0)
        {
            out_cons[n_cons++] = (int) i;
        }
    }
    /* Promote the first non-leaf optical relay/splitter/coro to index 0 so the main trunk stays
     * horizontal and leaf diagnostic monitor cameras branch cleanly as 1-row side-taps */
    if (n_cons > 1 && is_leaf_sensor_kind(d->app->cfg.nodes[out_cons[0]].kind))
    {
        for (int k = 1; k < n_cons; k++)
        {
            if (!is_leaf_sensor_kind(d->app->cfg.nodes[out_cons[k]].kind))
            {
                int main_idx = out_cons[k];
                for (int j = k; j > 0; j--)
                {
                    out_cons[j] = out_cons[j - 1];
                }
                out_cons[0] = main_idx;
                break;
            }
        }
    }
    return n_cons;
}

static void dc_layout_band(
    dag_draw_t *d,
    const char *start_beam,
    int         start_x,
    int         cur_y,
    int         has_in_arrow,
    int         depth)
{
    if (start_beam == NULL || start_beam[0] == '\0' || depth > 24)
    {
        return;
    }

    dag_local_br_t local[DAG_MAX_LOCAL];
    int            n_local = 0;

    const char *cur_beam      = start_beam;
    int         cur_x         = start_x;
    int         in_arrow_x    = has_in_arrow ? (start_x - 3) : -1;
    int         nodes_on_band = 0;

    while (cur_beam != NULL && cur_beam[0] != '\0')
    {
        int consumers[CACAOSIM_BENCH_MAX_NODES];
        int n_cons = dc_collect_consumers(d, cur_beam, consumers, CACAOSIM_BENCH_MAX_NODES);

        if (n_cons == 0)
        {
            char ubuf[28];
            snprintf(ubuf, sizeof(ubuf), "(%.18s)", cur_beam);
            dc_put(d, cur_x, cur_y + 1, ubuf, d->pal->fg_dim, d->pal->bg_panel, CS_ATTR_DIM);
            occ_mark(d, cur_x, cur_x + (int) strlen(ubuf) - 1, cur_y + 1, cur_y + 1);
            break;
        }

        int                        pidx  = consumers[0];
        const cacaosim_node_cfg_t *pnd   = &d->app->cfg.nodes[pidx];
        int                        pleaf = is_leaf_sensor_kind(pnd->kind);
        char                       pspec[40], ptip[96];
        node_short_spec(&d->app->cfg, pnd, d->app->scr.ascii_only, pspec, sizeof(pspec));
        snprintf(ptip, sizeof(ptip), "Click to inspect [%s.%s] (in=%s)", node_badge(pnd), pnd->id,
                 pnd->in_beam);

        /* Record secondary consumers (side-tap monitors or extra fan-out branches) */
        if (n_cons > 1 && in_arrow_x >= 0)
        {
            int tap_drop_x = in_arrow_x + 1;
            int added_tap  = 0;
            for (int ci = 1; ci < n_cons && n_local < DAG_MAX_LOCAL; ci++)
            {
                int                        cidx = consumers[ci];
                const cacaosim_node_cfg_t *cnd  = &d->app->cfg.nodes[cidx];
                if (!pleaf && is_leaf_sensor_kind(cnd->kind))
                {
                    dag_local_br_t *lb = &local[n_local++];
                    memset(lb, 0, sizeof(*lb));
                    snprintf(lb->beam, sizeof(lb->beam), "%s", cur_beam);
                    lb->drop_x   = tap_drop_x;
                    lb->stem_y0  = cur_y + 2;
                    lb->parent_y = cur_y + 3;
                    lb->patch_y  = cur_y + 1;
                    lb->is_tap   = 1;
                    lb->tap_idx  = cidx;
                    lb->depth    = depth;
                    d->visited[cidx] = 1u;
                    added_tap        = 1;
                }
                else
                {
                    dag_local_br_t *lb = &local[n_local++];
                    memset(lb, 0, sizeof(*lb));
                    snprintf(lb->beam, sizeof(lb->beam), "%s", cur_beam);
                    lb->drop_x   = tap_drop_x;
                    lb->stem_y0  = cur_y + 2;
                    lb->parent_y = cur_y + 3;
                    lb->patch_y  = cur_y + 1;
                    lb->is_tap   = 0;
                    lb->depth    = depth;
                    added_tap    = 1;
                    break;
                }
            }
            if (added_tap)
            {
                dc_patch_junction(d, tap_drop_x, cur_y + 1, 0, d->pal->fg_conn, d->pal->bg_panel);
            }
        }

        d->visited[pidx] = 1u;
        int bw = dc_draw_node_chip(d, cur_x, cur_y, pidx + 1, node_badge(pnd), pnd->id, pspec,
                                   node_color(pnd, d->pal), ptip);
        int nx = cur_x + bw;
        nodes_on_band++;

        /* Queue vertical downward arms (Splitter R arm / Coronagraph LOWFS arm) */
        if (pnd->kind == CACAOSIM_NODE_SPLITTER && pnd->out_refl[0] != '\0' &&
            n_local < DAG_MAX_LOCAL)
        {
            dag_local_br_t *lb = &local[n_local++];
            memset(lb, 0, sizeof(*lb));
            snprintf(lb->beam, sizeof(lb->beam), "%s", pnd->out_refl);
            snprintf(lb->label, sizeof(lb->label), "R");
            lb->drop_x    = cur_x + bw / 2;
            lb->stem_y0   = cur_y + 3;
            lb->parent_y  = cur_y + 3;
            lb->patch_y   = cur_y + 2;
            lb->patch_sel = (d->app->sel_item == pidx + 1);
            lb->depth     = depth;
        }
        else if (pnd->kind == CACAOSIM_NODE_CORO && pnd->out_lowfs[0] != '\0' &&
                 n_local < DAG_MAX_LOCAL)
        {
            dag_local_br_t *lb = &local[n_local++];
            memset(lb, 0, sizeof(*lb));
            snprintf(lb->beam, sizeof(lb->beam), "%s", pnd->out_lowfs);
            snprintf(lb->label, sizeof(lb->label),
                     (pnd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL) ? "Lyot" : "FPM");
            lb->drop_x    = cur_x + bw / 2;
            lb->stem_y0   = cur_y + 3;
            lb->parent_y  = cur_y + 3;
            lb->patch_y   = cur_y + 2;
            lb->patch_sel = (d->app->sel_item == pidx + 1);
            lb->depth     = depth;
        }

        /* Determine horizontal continuation beam */
        const char *next_beam = NULL;
        const char *arm_tag   = "";
        if (pnd->kind == CACAOSIM_NODE_DM || pnd->kind == CACAOSIM_NODE_WFE ||
            pnd->kind == CACAOSIM_NODE_ADC || pnd->kind == CACAOSIM_NODE_OPTIC ||
            pnd->kind == CACAOSIM_NODE_CORO)
        {
            next_beam = pnd->out_beam;
        }
        else if (pnd->kind == CACAOSIM_NODE_SPLITTER)
        {
            next_beam = pnd->out_trans;
            arm_tag   = "T";
        }
        else
        {
            dc_draw_sensor_tail(d, pnd, nx, cur_y);
            break;
        }

        if (next_beam == NULL || next_beam[0] == '\0')
        {
            break;
        }

        /* Peek next primary consumer to decide whether to continue right or fold cleanly */
        int ncons[CACAOSIM_BENCH_MAX_NODES];
        int nn = dc_collect_consumers(d, next_beam, ncons, CACAOSIM_BENCH_MAX_NODES);
        if (nn == 0)
        {
            dc_draw_harrow(d, nx, cur_y, arm_tag, d->pal->fg_conn);
            cur_x      = nx + 3;
            in_arrow_x = nx;
            cur_beam   = next_beam;
            continue;
        }

        const cacaosim_node_cfg_t *nnd = &d->app->cfg.nodes[ncons[0]];
        char                       nspec[40];
        node_short_spec(&d->app->cfg, nnd, d->app->scr.ascii_only, nspec, sizeof(nspec));
        int nbw   = dc_chip_width(node_badge(nnd), nnd->id, nspec);
        int nneed = nbw + (is_leaf_sensor_kind(nnd->kind) ? 14 : 3);

        if (nodes_on_band >= 1 && (nx + 3 + nneed > d->wrap_w))
        {
            /* Viewport-aware stage fold: mark compact exit stub and queue left-aligned band */
            const char *fstub = d->app->scr.ascii_only ? "->v" : "\xe2\x94\x80\xe2\x96\xb6\xe2\x86\xb4";
            dc_put(d, nx, cur_y + 1, fstub, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
            int fw  = 3;
            int rem = d->wrap_w - (nx + 4);
            if (rem >= 4)
            {
                char        bl[16];
                const char *bn = (strncmp(next_beam, "b_", 2) == 0 && (int) strlen(next_beam) > rem)
                                     ? (next_beam + 2)
                                     : next_beam;
                snprintf(bl, sizeof(bl), "%.*s", (rem > 12) ? 12 : rem, bn);
                dc_put(d, nx + 3, cur_y + 1, bl, d->pal->fg_dim, d->pal->bg_panel, 0u);
                fw += (int) strlen(bl);
            }
            occ_mark(d, nx, nx + fw - 1, cur_y + 1, cur_y + 1);
            dc_enqueue_fold(d, next_beam, arm_tag, depth + 1);
            break;
        }

        dc_draw_harrow(d, nx, cur_y, arm_tag, d->pal->fg_conn);
        cur_x      = nx + 3;
        in_arrow_x = nx;
        cur_beam   = next_beam;
    }

    /* Render local branches in right-to-left order with 2D skyline occupancy packing so upstream
     * vertical stems never collide with downstream branches and non-overlapping arms share rows */
    int bi = n_local - 1;
    while (bi >= 0)
    {
        if (local[bi].is_tap)
        {
            /* Gather contiguous group of 1-row side-tap sensors sharing the same drop_x */
            int g_end   = bi;
            int g_start = bi;
            while (g_start > 0 && local[g_start - 1].is_tap &&
                   local[g_start - 1].drop_x == local[g_end].drop_x)
            {
                g_start--;
            }
            int n_taps = g_end - g_start + 1;
            int drop_x = local[g_start].drop_x;
            int max_tw = 28;
            for (int t = g_start; t <= g_end; t++)
            {
                const cacaosim_node_cfg_t *tnd = &d->app->cfg.nodes[local[t].tap_idx];
                char                       tsp[32];
                node_short_spec(&d->app->cfg, tnd, d->app->scr.ascii_only, tsp, sizeof(tsp));
                int tw = 2 + utf8_cols(node_badge(tnd)) + 1 + utf8_cols(tnd->id) + 1 +
                         utf8_cols(tsp) + 8;
                if (tw > max_tw)
                {
                    max_tw = tw;
                }
            }
            int est_x1 = drop_x + max_tw - 1;
            if (est_x1 >= d->wrap_w)
            {
                est_x1 = d->wrap_w - 1;
            }
            int ty = occ_find_row(d, drop_x, local[g_start].stem_y0, local[g_start].parent_y,
                                  drop_x, est_x1, n_taps);
            const char *vt = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
            for (int ry = local[g_start].stem_y0; ry < ty; ry++)
            {
                dc_put(d, drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
                occ_mark(d, drop_x, drop_x, ry, ry);
            }
            for (int t = g_start; t <= g_end; t++)
            {
                dc_draw_tap_sensor(d, local[t].tap_idx, drop_x, ty + (t - g_start), t == g_end);
            }
            bi = g_start - 1;
            continue;
        }

        const dag_local_br_t *br = &local[bi];
        bi--;

        int ccons[CACAOSIM_BENCH_MAX_NODES];
        int nc = dc_collect_consumers(d, br->beam, ccons, CACAOSIM_BENCH_MAX_NODES);
        if (nc == 0)
        {
            continue;
        }

        const cacaosim_node_cfg_t *cnd = &d->app->cfg.nodes[ccons[0]];
        char                       cspec[40];
        node_short_spec(&d->app->cfg, cnd, d->app->scr.ascii_only, cspec, sizeof(cspec));
        int cbw     = dc_chip_width(node_badge(cnd), cnd->id, cspec);
        int lbl_len = (int) strlen(br->label);
        int elbow_w = (lbl_len <= 1) ? 3 : (lbl_len + 2);
        int child_x = br->drop_x + elbow_w;
        int cneed   = cbw + (is_leaf_sensor_kind(cnd->kind) ? 8 : 10);

        /* Patch parent border junction */
        if (br->patch_y >= 0)
        {
            cs_tui_rgb_t jfg = br->patch_sel ? d->pal->fg_bright : d->pal->fg_conn;
            cs_tui_rgb_t jbg = br->patch_sel ? d->pal->bg_selected : d->pal->bg_panel_alt;
            if (br->patch_y == cur_y + 1)
            {
                jbg = d->pal->bg_panel;
            }
            dc_patch_junction(d, br->drop_x, br->patch_y, br->patch_sel, jfg, jbg);
        }

        /* Fold branch to left-aligned band when too close to right edge */
        if (child_x + cneed > d->wrap_w && br->drop_x > 16)
        {
            char ftag[24];
            if (br->label[0] != '\0')
            {
                snprintf(ftag, sizeof(ftag), "%s%.4s",
                         d->app->scr.ascii_only ? "`v" : "\xe2\x95\xb0\xe2\x86\xb4", br->label);
            }
            else
            {
                snprintf(ftag, sizeof(ftag), "%s",
                         d->app->scr.ascii_only ? "`v" : "\xe2\x95\xb0\xe2\x86\xb4");
            }
            int fy = occ_find_row(d, br->drop_x, br->stem_y0, br->parent_y, br->drop_x,
                                  br->drop_x + utf8_cols(ftag) - 1, 1);
            const char *vt = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
            for (int ry = br->stem_y0; ry < fy; ry++)
            {
                dc_put(d, br->drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
                occ_mark(d, br->drop_x, br->drop_x, ry, ry);
            }
            dc_put(d, br->drop_x, fy, ftag, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
            occ_mark(d, br->drop_x, br->drop_x + utf8_cols(ftag) - 1, fy, fy);
            dc_enqueue_fold(d, br->beam, br->label, br->depth + 1);
            continue;
        }

        int est_x1 = child_x + cbw + 10;
        if (est_x1 >= d->wrap_w)
        {
            est_x1 = d->wrap_w - 1;
        }
        int cy = occ_find_row(d, br->drop_x, br->stem_y0, br->parent_y, child_x, est_x1, 3);

        const char *vt  = d->app->scr.ascii_only ? "|" : "\xe2\x94\x82";
        const char *cbl = d->app->scr.ascii_only ? "`" : "\xe2\x95\xb0";
        const char *hz  = d->app->scr.ascii_only ? "-" : "\xe2\x94\x80";
        const char *arr = d->app->scr.ascii_only ? ">" : "\xe2\x96\xb6";

        for (int ry = br->stem_y0; ry <= cy; ry++)
        {
            dc_put(d, br->drop_x, ry, vt, d->pal->fg_conn, d->pal->bg_panel, 0u);
            occ_mark(d, br->drop_x, br->drop_x, ry, ry);
        }
        if (br->label[0] != '\0')
        {
            dc_put(d, br->drop_x + 1, cy, br->label, d->pal->fg_warn, d->pal->bg_panel, 0u);
        }
        dc_put(d, br->drop_x, cy + 1, cbl, d->pal->fg_conn, d->pal->bg_panel, 0u);
        for (int k = 1; k < elbow_w - 1; k++)
        {
            dc_put(d, br->drop_x + k, cy + 1, hz, d->pal->fg_conn, d->pal->bg_panel, 0u);
        }
        dc_put(d, br->drop_x + elbow_w - 1, cy + 1, arr, d->pal->fg_conn, d->pal->bg_panel,
               CS_ATTR_BOLD);
        occ_mark(d, br->drop_x, child_x - 1, cy, cy + 1);

        dc_layout_band(d, br->beam, child_x, cy, 1, br->depth + 1);
    }
}

static void dc_run_layout(dag_draw_t *d)
{
    char tel_sub[40], hz_s[16];
    fmt_hz_compact((d->app->cfg.master_hz > 0.0f) ? d->app->cfg.master_hz : 2000.0f, hz_s,
                   sizeof(hz_s));
    snprintf(tel_sub, sizeof(tel_sub), "%.1fm V%.1f %s", d->app->cfg.tel_diam_m,
             d->app->cfg.star_mag, hz_s);
    const char *root_beam = d->app->cfg.out_beam[0] ? d->app->cfg.out_beam : "b_pup";

    int bw = dc_draw_node_chip(
        d, 1, 0, 0, "TEL", d->app->cfg.name[0] ? d->app->cfg.name : "bench", tel_sub,
        d->pal->fg_title, "Click to inspect [bench] telescope, pupil & guide star");
    dc_draw_harrow(d, 1 + bw, 0, "", d->pal->fg_conn);
    dc_layout_band(d, root_beam, 1 + bw + 3, 0, 1, 0);

    /* Drain viewport-folded optical bands, packing short terminal stubs side-by-side */
    int fold_ys[DAG_MAX_FOLDS];
    int fold_xends[DAG_MAX_FOLDS];
    int n_frows = 0;
    for (int fi = 0; fi < d->n_folds; fi++)
    {
        int ccons[CACAOSIM_BENCH_MAX_NODES];
        int nc = dc_collect_consumers(d, d->folds[fi].beam, ccons, CACAOSIM_BENCH_MAX_NODES);
        if (nc == 0)
        {
            continue;
        }
        const char *bn = d->folds[fi].beam;
        if (strncmp(bn, "b_", 2) == 0 && strlen(bn) > 8u)
        {
            bn += 2;
        }
        char lead[32];
        if (d->folds[fi].label[0] != '\0')
        {
            snprintf(lead, sizeof(lead), "%s%.4s:%.8s",
                     d->app->scr.ascii_only ? ">" : "\xe2\x86\xb3", d->folds[fi].label, bn);
        }
        else
        {
            snprintf(lead, sizeof(lead), "%s%.10s",
                     d->app->scr.ascii_only ? ">" : "\xe2\x86\xb3", bn);
        }
        int lcols = utf8_cols(lead);

        /* Pack single terminal sensor folds side-by-side onto any earlier fold band with room */
        const cacaosim_node_cfg_t *fnd           = &d->app->cfg.nodes[ccons[0]];
        int                        is_short_leaf = (nc == 1 && is_leaf_sensor_kind(fnd->kind));
        int                        est_w         = 0;
        if (is_short_leaf)
        {
            char fsp[40];
            node_short_spec(&d->app->cfg, fnd, d->app->scr.ascii_only, fsp, sizeof(fsp));
            est_w = lcols + 3 + dc_chip_width(node_badge(fnd), fnd->id, fsp) + 20;
        }

        int band_x = 1;
        int band_y = d->max_y + 1;
        int packed_slot = -1;
        if (is_short_leaf)
        {
            for (int sr = 0; sr < n_frows; sr++)
            {
                int cx = fold_xends[sr] + 3;
                if (cx + est_w <= d->wrap_w &&
                    occ_is_free(d, cx, d->wrap_w - 1, fold_ys[sr], fold_ys[sr] + 2))
                {
                    band_x      = cx;
                    band_y      = fold_ys[sr];
                    packed_slot = sr;
                    break;
                }
            }
        }
        if (band_y + 3 > DAG_MAX_ROWS)
        {
            break;
        }

        int before_max_y = d->max_y;
        dc_put(d, band_x, band_y + 1, lead, d->pal->fg_accent, d->pal->bg_panel, CS_ATTR_BOLD);
        dc_draw_harrow(d, band_x + lcols, band_y, "", d->pal->fg_conn);
        occ_mark(d, band_x, band_x + lcols + 2, band_y + 1, band_y + 1);
        dc_layout_band(d, d->folds[fi].beam, band_x + lcols + 3, band_y, 1, d->folds[fi].depth);

        /* Record/update rightmost occupied column on band_y if it remained a 3-row strip */
        if (d->max_y <= ((before_max_y > band_y + 2) ? before_max_y : (band_y + 2)))
        {
            int row_end = band_x + lcols + 3;
            for (int xscan = d->wrap_w - 1; xscan >= row_end; xscan--)
            {
                if (!occ_is_free(d, xscan, xscan, band_y, band_y + 2))
                {
                    row_end = xscan + 1;
                    break;
                }
            }
            if (packed_slot >= 0)
            {
                fold_xends[packed_slot] = row_end;
            }
            else if (n_frows < DAG_MAX_FOLDS)
            {
                fold_ys[n_frows]    = band_y;
                fold_xends[n_frows] = row_end;
                n_frows++;
            }
        }
    }

    /* Pack any disconnected/unwired nodes horizontally below main tree so user can click & wire */
    int ux = 1;
    int uy = -1;
    for (uint32_t i = 0; i < d->app->cfg.n_nodes; i++)
    {
        if (!d->visited[i])
        {
            const cacaosim_node_cfg_t *nd = &d->app->cfg.nodes[i];
            char                       sub[40];
            snprintf(sub, sizeof(sub), "UNWIRED %s", nd->in_beam);
            int ubw = dc_chip_width(node_badge(nd), nd->id, sub);
            if (uy < 0)
            {
                uy = d->max_y + 1;
            }
            else if (ux + ubw > d->wrap_w && ux > 1)
            {
                ux = 1;
                uy = d->max_y + 1;
            }
            if (uy + 3 > DAG_MAX_ROWS)
            {
                break;
            }
            dc_draw_node_chip(d, ux, uy, (int) i + 1, node_badge(nd), nd->id, sub, d->pal->fg_error,
                              "Unwired optical element -- press 'w' to connect");
            ux += ubw + 2;
        }
    }
}

int cs_measure_dag_height(cs_tui_app_t *app, int w, int wide_spectra)
{
    if (app == NULL || w < 8)
    {
        return 3;
    }
    dag_draw_t md;
    memset(&md, 0, sizeof(md));
    md.app          = app;
    md.pal          = cs_tui_get_palette(app->opts.theme);
    md.vw           = w;
    md.vh           = DAG_MAX_ROWS;
    md.wrap_w       = (w >= 56) ? w : 56;
    md.wide_spec    = wide_spectra;
    md.measure_only = 1;
    dc_run_layout(&md);
    int rows = md.max_y + 1 + (!app->dag_valid ? 1 : 0);
    return (rows < 3) ? 3 : rows;
}

/**
 * cs_render_dag_canvas() - Auto-scroll and render the compact 2D optical bench schematic
 */
void cs_render_dag_canvas(
    cs_tui_app_t *app,
    int           x,
    int           y,
    int           w,
    int           h,
    int           wide_spectra)
{
    if (w < 8 || h < 3)
    {
        return;
    }
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    int                 cy  = y;
    int                 ch  = h;

    if (!app->dag_valid)
    {
        cs_fill_rect(&app->scr, x, cy, w, 1, pal->fg_error, pal->bg_selected);
        cs_printf_at(&app->scr, x + 1, cy, w - 2, pal->fg_error, pal->bg_selected, CS_ATTR_BOLD, 1,
                     "[!] DAG WIRING WARNING: %s (select node & press 'w' to rewire)",
                     app->dag_err);
        cy++;
        ch--;
    }

    int wrap_w = (w >= 56) ? w : 56;

    /* Pass 1: measure layout bounds and auto-follow selected element when not manually panning */
    {
        dag_draw_t md;
        memset(&md, 0, sizeof(md));
        md.app          = app;
        md.pal          = pal;
        md.vw           = w;
        md.vh           = ch;
        md.wrap_w       = wrap_w;
        md.wide_spec    = wide_spectra;
        md.measure_only = 1;
        dc_run_layout(&md);

        /* Clamp scroll offsets to actual content bounds so viewport never shows empty void */
        int max_sx = (md.max_x + 2 > w) ? (md.max_x + 2 - w) : 0;
        int max_sy = (md.max_y + 1 > ch) ? (md.max_y + 1 - ch) : 0;
        if (app->schem_scroll_x > max_sx)
        {
            app->schem_scroll_x = max_sx;
        }
        if (app->schem_scroll_x < 0)
        {
            app->schem_scroll_x = 0;
        }
        if (app->schem_scroll_y > max_sy)
        {
            app->schem_scroll_y = max_sy;
        }
        if (app->schem_scroll_y < 0)
        {
            app->schem_scroll_y = 0;
        }

        if (app->focus != CS_FOCUS_SCHEM && md.sel_found)
        {
            int rx_need = md.sel_lx + md.sel_bw + 12;
            if (md.sel_lx < app->schem_scroll_x)
            {
                app->schem_scroll_x = (md.sel_lx > 1) ? (md.sel_lx - 1) : 0;
            }
            else if (rx_need > app->schem_scroll_x + w)
            {
                app->schem_scroll_x = rx_need - w;
                if (app->schem_scroll_x > md.sel_lx)
                {
                    app->schem_scroll_x = (md.sel_lx > 1) ? (md.sel_lx - 1) : 0;
                }
            }
            if (app->schem_scroll_x > max_sx)
            {
                app->schem_scroll_x = max_sx;
            }

            int ry_need = md.sel_ly + md.sel_bh + 1;
            if (md.sel_ly < app->schem_scroll_y)
            {
                app->schem_scroll_y = md.sel_ly;
            }
            else if (ry_need > app->schem_scroll_y + ch)
            {
                app->schem_scroll_y = ry_need - ch;
                if (app->schem_scroll_y > md.sel_ly)
                {
                    app->schem_scroll_y = md.sel_ly;
                }
            }
            if (app->schem_scroll_y > max_sy)
            {
                app->schem_scroll_y = max_sy;
            }
        }
    }

    /* Pass 2: live draw onto virtual screen backbuffer */
    dag_draw_t d;
    memset(&d, 0, sizeof(d));
    d.app       = app;
    d.pal       = pal;
    d.vx        = x;
    d.vy        = cy;
    d.vw        = w;
    d.vh        = ch;
    d.wrap_w    = wrap_w;
    d.wide_spec = wide_spectra;
    dc_run_layout(&d);
}

/* ── F2:BUILDER 3-Pane View (Elements + 2D Schematic + Inspector) ─────────── */

/**
 * draw_btn() - Render a bold clickable pill button and register its hit-test box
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
static int draw_btn(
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
    int len = cs_put_str(&app->scr, x, y, 24, lbl, fg, bg, CS_ATTR_BOLD, 1);
    cs_tui_add_hit(app, hk, arg, x, y, len, 1, tip);
    return len;
}

/**
 * render_view_builder() - Render the primary 3-pane F2:BUILDER interactive workspace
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
static void render_view_builder(cs_tui_app_t *app, int x, int y, int w, int h)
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
    bx += draw_btn(app, bx, by, "[+Add]", CS_HIT_ACT_ADD, 0, pal->fg_active, pal->bg_panel_alt,
                   "Add optical element [a]") +
          1;
    bx += draw_btn(app, bx, by, "[Dup]", CS_HIT_ACT_CLONE, 0, pal->fg_stream, pal->bg_panel_alt,
                   "Duplicate selected element [c]") +
          1;
    bx += draw_btn(app, bx, by, "[Up]", CS_HIT_ACT_UP, 0, pal->fg_text, pal->bg_panel_alt,
                   "Move element upstream [K / Shift+Up]") +
          1;
    bx += draw_btn(app, bx, by, "[Dn]", CS_HIT_ACT_DOWN, 0, pal->fg_text, pal->bg_panel_alt,
                   "Move element downstream [J / Shift+Down]") +
          1;
    if (bx + 5 <= x + lw - 1)
    {
        bx += draw_btn(app, bx, by, "[Swp]", CS_HIT_ACT_SWAP, 0, pal->fg_proc, pal->bg_panel_alt,
                       "Swap splitter/coro output arms [x]") +
              1;
    }
    if (bx + 5 <= x + lw - 1)
    {
        draw_btn(app, bx, by, "[Del]", CS_HIT_ACT_DEL, 0, pal->fg_error, pal->bg_panel_alt,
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
            node_short_spec(&app->cfg, nd, app->scr.ascii_only, spec, sizeof(spec));
            cs_tui_rgb_t nc = node_color(nd, pal);
            cs_printf_at(&app->scr, x + 2, ry, 7, sel ? pal->fg_bright : nc, row_bg, CS_ATTR_BOLD,
                         1, "%2d %-4s", item, node_badge(nd));
            int live     = node_primary_shm_live(app, nd);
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
            snprintf(rtip, sizeof(rtip), "Select [%s.%s] (in=%s)", node_badge(nd), nd->id,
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
                fmt_flux_compact(cacaosim_spec_total(&app->ctx.beams[0].spec), f0, sizeof(f0));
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
            draw_btn(app, tx, py + 7, "[g:InitSHM]", CS_HIT_ACT_MKPUP, 0, pal->fg_stream,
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
        stx += draw_btn(app, stx, tab_y, albl, CS_HIT_ACT_ADVANCED, 0, afg, abg,
                        "Toggle Advanced .bench options in Inspector [v]") +
               1;
    }
    if (app->sel_item > 0 && stx + 8 <= st_max)
    {
        draw_btn(app, stx, tab_y, "[w:Wire]", CS_HIT_ACT_WIRE, 0, pal->fg_stream,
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

/* ── Top Header, Tab Bar, Bottom Status Bar, Modals & Tooltips ────────────── */

/**
 * render_header_and_tabs() - Render the 2-row milk-CTRL top telemetry header and tab bar
 * @app: Active TUI application state (non-NULL)
 *
 * Role: Paints Rows 0 and 1 of the full-screen terminal frame:
 *   - Row 0 (`milk-CTRL` banner): alternating heartbeat diamond, application badge, active
 *     `[bench]` name and `.bench` filename, `[*MODIFIED]` unsaved-edits indicator, and
 *     right-aligned live telemetry (`DAG:OK|ERR`, `SHM:live/total`, `FPS:running`, science
 *     `SR` Strehl ratio when available, and differential terminal I/O `tx_kbps`).
 *   - Row 1 (navigation & quick actions): clickable `F2:BUILDER` .. `F6:SOURCE` workspace
 *     tabs on the left and `[P:Presets]`, `[s:Save]`, `[f:Run]`, `[S:Stop]`, `[h:HELP]`
 *     action pills on the right.
 *
 * Rationale: Keeping DAG health, SHM/FPS liveness, science Strehl, and serial bandwidth pinned
 * to Row 0 across all five workspace tabs mirrors `milk-CTRL` operational ergonomics so the
 * user can spot broken wiring or stalled simulation processes while editing parameters or
 * reading `.bench` source, while the oscillating heartbeat confirms the TUI event loop itself
 * has not hung over a slow SSH link.
 */
static void render_header_and_tabs(cs_tui_app_t *app)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    int                 W   = app->scr.cols;

    /* Row 0: milk-CTRL Header Bar with frame-tick heartbeat glyph */
    cs_fill_rect(&app->scr, 0, 0, W, 1, pal->fg_text, pal->bg_bar);
    const char *hb = ((app->frame_tick % 2u) == 0u)
                         ? (app->scr.ascii_only ? "*" : "\xe2\x97\x86")
                         : (app->scr.ascii_only ? "o" : "\xe2\x97\x87");
    cs_put_str(&app->scr, 1, 0, 2, hb, pal->fg_active, pal->bg_bar, CS_ATTR_BOLD, 1);
    cs_put_str(&app->scr, 3, 0, 14, "cacaosim-CTRL", pal->fg_title, pal->bg_bar, CS_ATTR_BOLD, 1);

    char path_copy[512];
    snprintf(path_copy, sizeof(path_copy), "%s",
             app->file_path[0] ? app->file_path : "unsaved.bench");
    const char *bname = basename(path_copy);
    int         cx    = 18;
    cx += cs_printf_at(&app->scr, cx, 0, 44, pal->fg_bright, pal->bg_bar, 0u, 1, "[%s] %s",
                       app->cfg.name[0] ? app->cfg.name : "bench", bname);
    if (app->dirty)
    {
        cx += cs_put_str(&app->scr, cx + 1, 0, 12, "[*MODIFIED]", pal->fg_warn, pal->bg_bar,
                         CS_ATTR_BOLD, 1) +
              1;
    }

    /* Right-aligned status pills on Row 0 (omitted if terminal is too narrow) */
    char rstat[128];
    if (app->shm.has_strehl)
    {
        snprintf(rstat, sizeof(rstat), "%s  SHM:%d/%d  FPS:%d  SR:%.2f  %4.1f kB/s ",
                 app->dag_valid ? "DAG:OK" : "DAG:ERR", app->shm.n_live_streams, app->shm.n_streams,
                 app->shm.n_running_fps, app->shm.strehl_ave, app->scr.tx_kbps);
    }
    else
    {
        snprintf(rstat, sizeof(rstat), "%s  SHM:%d/%d  FPS:%d  %4.1f kB/s ",
                 app->dag_valid ? "DAG:OK" : "DAG:ERR", app->shm.n_live_streams, app->shm.n_streams,
                 app->shm.n_running_fps, app->scr.tx_kbps);
    }
    int rlen = (int) strlen(rstat);
    if (W - rlen > cx + 2)
    {
        cs_put_str(&app->scr, W - rlen, 0, rlen, rstat,
                   !app->dag_valid
                       ? pal->fg_error
                       : (app->shm.n_running_fps > 0 ? pal->fg_active : pal->fg_muted),
                   pal->bg_bar, CS_ATTR_BOLD, 1);
    }

    /* Row 1: Compact F2..F6 View Tabs + Progressive Right-Side Action Pills */
    cs_fill_rect(&app->scr, 0, 1, W, 1, pal->fg_text, pal->bg_bar);
    static const char *const vtabs[CACAOSIM_TUI_VIEW_COUNT] = {
        "F2:BUILDER", "F3:SCHEMATIC", "F4:TABLES", "F5:STATUS", "F6:SOURCE"
    };
    static const char *const vtips[CACAOSIM_TUI_VIEW_COUNT] = {
        "Interactive 3-pane hardware builder & inspector [F2]",
        "Full-screen 2D optical schematic & 32-bin spectra [F3]",
        "Hardware mirrors, sensors & optical beams tables [F4]",
        "Live MILK_SHM_DIR streams, FPS units & deployment [F5]",
        "Formatted .bench INI/TOML configuration preview [F6]",
    };

    int tx = 1;
    for (int v = 0; v < CACAOSIM_TUI_VIEW_COUNT; v++)
    {
        int          act = (app->view == v);
        cs_tui_rgb_t fg  = act ? pal->fg_bright : pal->fg_muted;
        cs_tui_rgb_t bg  = act ? pal->bg_selected : pal->bg_panel_alt;
        int          len = cs_put_str(&app->scr, tx, 1, 16, vtabs[v], fg, bg,
                                      act ? CS_ATTR_BOLD : 0u, 1);
        cs_tui_add_hit(app, CS_HIT_VIEW_TAB, v, tx, 1, len, 1, vtips[v]);
        tx += len + 1;
    }

    /* Quick right-side action pills packed tightly so all 6 remain visible down to ~112 cols */
    typedef struct
    {
        const char   *lbl;
        cs_hit_kind_t hk;
        cs_tui_rgb_t  fg;
        cs_tui_rgb_t  bg;
        const char   *tip;
    } top_act_t;
    top_act_t acts[6] = {
        { "[P:Pre]", CS_HIT_ACT_PRESET, pal->fg_accent, pal->bg_panel_alt,
          "Load built-in optical bench template [P]" },
        { "[s:Save]", CS_HIT_ACT_SAVE, pal->fg_stream, pal->bg_panel_alt,
          "Save .bench configuration to disk [s]" },
        { "[f:Run]", CS_HIT_ACT_DEPLOY_F, pal->fg_active, pal->bg_panel_alt,
          "Deploy & start fused htsim bench [f]" },
        { "[S:Stop]", CS_HIT_ACT_STOP, pal->fg_error, pal->bg_panel_alt,
          "Stop running cacaosim FPS units [S]" },
        { "[?:Opts]", CS_HIT_ACT_OPTREF, pal->fg_proc, pal->bg_panel_alt,
          "Search all .bench & simulator options [?]" },
        { "[h:Help]", CS_HIT_HELP_BTN, pal->fg_bright, pal->bg_selected,
          "Show keyboard & mouse shortcuts [h / F1]" },
    };
    int rx_cur = W - 1;
    for (int a = 5; a >= 0; a--)
    {
        int alen = (int) strlen(acts[a].lbl);
        if (rx_cur - alen <= tx + 1)
        {
            break;
        }
        rx_cur -= alen;
        draw_btn(app, rx_cur, 1, acts[a].lbl, acts[a].hk, 0, acts[a].fg, acts[a].bg, acts[a].tip);
        rx_cur -= 1;
    }
}

/**
 * render_bottom_bars() - Render the 2-row bottom notification banner and shortcut footer
 * @app: Active TUI application state (non-NULL)
 *
 * Role: Paints the final two terminal rows (`rows - 2` and `rows - 1`):
 *   - Row `rows - 2`: priority-cascaded context line displaying (1) severity-colored transient
 *     toast notifications while `now < toast_until_s`, else (2) the full description of the
 *     currently highlighted parameter in `F2:BUILDER`, else (3) the most recent session log
 *     entry.
 *   - Row `rows - 1`: mode-sensitive keyboard cheat-sheet (`editing` vs. normal navigation),
 *     clickable `[m:tips|off]`, `[T:<theme>]`, and `[q:exit]` pills, and a local `HH:MM:SS`
 *     wall-clock readout.
 *
 * Rationale: Dedicating a persistent single-line banner to toast alerts and full parameter
 * descriptions avoids disruptive modal popups for routine actions (saves, undo steps, stepping
 * bounds) and ensures long parameter documentation remains readable even when the Inspector's
 * inline `NOTES` column is clipped on narrow 80-column terminals.
 */
static void render_bottom_bars(cs_tui_app_t *app)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    int                 W   = app->scr.cols;
    int                 ty  = app->scr.rows - 2;
    int                 sy  = app->scr.rows - 1;

    /* Row rows-2: Priority cascade (1: active toast -> 2: selected param tip -> 3: last log) */
    cs_fill_rect(&app->scr, 0, ty, W, 1, pal->fg_muted, pal->bg_panel_alt);
    double now = cs_tui_now_sec();
    if (app->toast[0] != '\0' && now < app->toast_until_s)
    {
        cs_tui_rgb_t tfg = (app->toast_level == 3)
                               ? pal->fg_error
                               : (app->toast_level == 2
                                      ? pal->fg_warn
                                      : (app->toast_level == 1 ? pal->fg_active : pal->fg_bright));
        cs_printf_at(&app->scr, 2, ty, W - 4, tfg, pal->bg_panel_alt, CS_ATTR_BOLD, 1, "%s",
                     app->toast);
    }
    else if (app->view == CACAOSIM_TUI_VIEW_BUILDER && app->param_sel >= 0 &&
             app->param_sel < app->n_params)
    {
        const cs_param_desc_t *pd = &app->params[app->param_sel];
        cs_printf_at(&app->scr, 2, ty, W - 4, pal->fg_muted, pal->bg_panel_alt, 0u, 1,
                     "%s: %s", pd->key, pd->tip);
    }
    else if (app->n_logs > 0)
    {
        cs_printf_at(&app->scr, 2, ty, W - 4, pal->fg_muted, pal->bg_panel_alt, 0u, 1, "%s",
                     app->logs[app->n_logs - 1]);
    }

    /* Row rows-1: milk-CTRL Status Bar with mode-aware key hints and utility toggles */
    cs_fill_rect(&app->scr, 0, sy, W, 1, pal->fg_text, pal->bg_bar);
    const char *hints =
        (app->editing)
            ? " Type value  Enter:Apply  Esc:Cancel  Bksp:Delete"
            : " Tab:Pane  a:Add  c:Dup  K/J:Move  x:Swap  w:Wire  d:Del  u:Undo  s:Save  f:Run";
    char m_lbl[16], t_lbl[20];
    snprintf(m_lbl, sizeof(m_lbl), "[m:%s]", app->show_tooltips ? "tips" : "off");
    snprintf(t_lbl, sizeof(t_lbl), "[T:%s]", pal->name);
    int rbar_w = (int) strlen(m_lbl) + 1 + (int) strlen(t_lbl) + 1 + 8 + 2 + 9;
    int rx     = W - rbar_w;
    cs_put_str(&app->scr, 0, sy, (rx > 2) ? (rx - 1) : (W - 2), hints, pal->fg_muted, pal->bg_bar,
               0u, 1);

    if (rx > 10)
    {
        rx += draw_btn(app, rx, sy, m_lbl, CS_HIT_TOOLTIP_BTN, 0,
                       app->show_tooltips ? pal->fg_active : pal->fg_dim, pal->bg_bar,
                       "Toggle mouse hover tooltips") +
              1;
        rx += draw_btn(app, rx, sy, t_lbl, CS_HIT_THEME_BTN, 0, pal->fg_accent, pal->bg_bar,
                       "Open color theme selector [T]") +
              1;
        rx += draw_btn(app, rx, sy, "[q:exit]", CS_HIT_EXIT_BTN, 0, pal->fg_error, pal->bg_bar,
                       "Quit cacaosim-CTRL [q]") +
              2;

        time_t     wall = time(NULL);
        struct tm *tmv  = localtime(&wall);
        if (tmv != NULL && rx + 8 <= W)
        {
            cs_printf_at(&app->scr, W - 9, sy, 9, pal->fg_dim, pal->bg_bar, 0u, 1, "%02d:%02d:%02d",
                         tmv->tm_hour, tmv->tm_min, tmv->tm_sec);
        }
    }
}

/**
 * render_modal() - Render the active centered modal dialog overlay onto the backbuffer
 * @app: Active TUI application state inspecting `app->modal` (non-NULL)
 *
 * Role: Draws a drop-shadowed centered popup dialog and registers modal hit-test boxes when
 * `app->modal != CS_MODAL_NONE`:
 *   - `CS_MODAL_ADD`: 9-kind optical hardware catalog with `Tab`-cyclable target input beam
 *     (`AUTO` smart splice vs. explicit upstream beam).
 *   - `CS_MODAL_WIRE`: upstream optical beam picker displaying photon flux, flux-weighted mean
 *     wavelength, and an inline 32-bin polychromatic spectrum bar per beam.
 *   - `CS_MODAL_PRESET`: built-in `.bench` hardware template gallery with summary blurbs.
 *   - `CS_MODAL_THEME`: `milk-CTRL` color palette selector with live RGB swatch blocks and
 *     7-bit ASCII border toggle status.
 *   - `CS_MODAL_SAVE` / `CS_MODAL_OPEN`: `.bench` file path text prompt.
 *   - `CS_MODAL_CONFIRM`: unsaved-changes guard dialog before destructive reload/preset/quit.
 *   - `CS_MODAL_HELP`: categorized keyboard and mouse reference card.
 *
 * Rationale: Rendering modals after the main workspace onto the same cell backbuffer preserves
 * the live schematic context visually dimmed behind a drop shadow, and because hit-test boxes
 * are scanned in reverse registration order (`n_hits - 1` down to `0`), modal rows and buttons
 * automatically capture clicks ahead of underlying workspace widgets while `handle_mouse_event`
 * blocks clicks outside the dialog. Showing live 32-bin spectra inside `CS_MODAL_WIRE` prevents
 * accidentally wiring an infrared sensor onto a visible-only reflected arm.
 */
static void render_modal(cs_tui_app_t *app)
{
    if (app->modal == CS_MODAL_NONE)
    {
        return;
    }
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    int                 W   = app->scr.cols;
    int                 H   = app->scr.rows;

    /* 1. Add-Element & Splice Wizard (`a` / `+` or clicking `[+]` on a schematic beam) */
    if (app->modal == CS_MODAL_ADD)
    {
        static const char *const names[11] = {
            "1. [dm]       Zonal Deformable Mirror",
            "2. [ttm]      2-Axis Tip-Tilt Mirror",
            "3. [splitter] Dichroic / Gray Beamsplitter",
            "4. [coro]     Coronagraph + LOWFS Pickoff",
            "5. [pyrwfs]   4-Sided Pyramid WFS",
            "6. [shwfs]    Shack-Hartmann Lenslet WFS",
            "7. [zwfs]     Zernike Phase-Contrast WFS",
            "8. [fpcam]    Focal-Plane Science Camera",
            "9. [wfe]      Static Wavefront Error [OPD m]",
            "0. [adc]      Atmospheric Dispersion Compensator (AO188)",
            "-. [optic]    Transmissive Optic (HWP / BS / DM Window)",
        };
        static const char *const descs[11] = {
            "Actuator grid with ZOH servo dynamics, stroke clip & DAC bits",
            "Fast steering tip-tilt mirror (dm_mode=1) with servo latency",
            "Splits beam into out_refl + out_trans (gray, LP, SP, or BP)",
            "Analytic/custom FPM & pupil masks + reflective FPM or Lyot LOWFS",
            "Modulated/unmodulated diffractive 4-quadrant Pyramid WFS",
            "Diffractive lenslet array Shack-Hartmann wavefront sensor",
            "Babinet Matrix-DFT Zernike phase-contrast wavefront sensor",
            "Polychromatic MFT/FFT science PSF camera + Strehl telemetry",
            "Inline static wavefront error SHM stream in unit of OPD [meter]",
            "Subaru AO188 counter-rotating prism ADC (LUT, manual, or SHM)",
            "Exact 3D Snell refractive plate/retarder/BS/window chromatic dispersion & WFE",
        };

        char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
        uint32_t nb = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
        int      mw = (W > 80) ? 76 : (W - 4);
        int      mh = 18;
        int      mx = (W - mw) / 2;
        int      my = (H - mh) / 2;

        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "ADD OPTICAL ELEMENT", "1..9 / Enter  Esc:Cancel",
                    pal->fg_border_focus, pal->fg_title, pal->fg_muted, pal->bg_popup);

        const char *b_lbl = (app->modal_beam_idx >= 0 && (uint32_t) app->modal_beam_idx < nb)
                                ? beams[app->modal_beam_idx]
                                : "AUTO (smart splice after selection)";
        cs_printf_at(&app->scr, mx + 2, my + 1, mw - 4, pal->fg_stream, pal->bg_popup, 0u, 1,
                     "Target Input Beam [Tab to cycle]: %s", b_lbl);
        cs_tui_add_hit(app, CS_HIT_MODAL_EXTRA, 0, mx + 2, my + 1, mw - 4, 1,
                       "Click or press Tab to cycle target input beam");

        for (int i = 0; i < 11; i++)
        {
            int          sel = (app->modal_sel == i);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_popup;
            cs_fill_rect(&app->scr, mx + 1, my + 3 + i, mw - 2, 1, pal->fg_text, bg);
            cs_printf_at(&app->scr, mx + 2, my + 3 + i, mw - 4,
                         sel ? pal->fg_bright : pal->fg_text, bg, sel ? CS_ATTR_BOLD : 0u, 1,
                         "%-58s", names[i]);
            cs_tui_add_hit(app, CS_HIT_MODAL_ROW, i, mx + 1, my + 3 + i, mw - 2, 1, descs[i]);
        }
        cs_printf_at(&app->scr, mx + 2, my + 15, mw - 4, pal->fg_muted, pal->bg_popup, 0u, 1, "%s",
                     descs[(app->modal_sel >= 0 && app->modal_sel < 11) ? app->modal_sel : 0]);
        draw_btn(app, mx + mw - 22, my + 16, "[Enter:Insert]", CS_HIT_MODAL_OK, 0, pal->fg_active,
                 pal->bg_panel_alt, "Insert selected optical element");
        draw_btn(app, mx + mw - 7, my + 16, "[Esc]", CS_HIT_MODAL_CANCEL, 0, pal->fg_error,
                 pal->bg_panel_alt, "Cancel");
        return;
    }

    /* 2. Upstream Optical Beam Rewiring Picker (`w`) with inline 32-bin spectra */
    if (app->modal == CS_MODAL_WIRE)
    {
        char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
        uint32_t nb = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
        int      mw = (W > 76) ? 72 : (W - 4);
        int      mh = (int) nb + 6;
        if (mh > H - 4)
        {
            mh = H - 4;
        }
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;

        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "WIRE UPSTREAM OPTICAL BEAM",
                    "Enter:Connect  Esc:Cancel", pal->fg_border_focus, pal->fg_title, pal->fg_muted,
                    pal->bg_popup);
        cs_printf_at(&app->scr, mx + 2, my + 1, mw - 4, pal->fg_dim, pal->bg_popup, 0u, 1,
                     "%-18s %-12s %-10s %s", "BEAM NAME", "FLUX [ph/s]", "MEAN LAM", "SPECTRUM");

        int max_r = mh - 4;
        for (int i = 0; i < (int) nb && i < max_r; i++)
        {
            int          sel = (app->modal_sel == i);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_popup;
            cs_fill_rect(&app->scr, mx + 1, my + 2 + i, mw - 2, 1, pal->fg_text, bg);

            const cacaosim_spec_t *sp = find_beam_spec(app, beams[i]);
            char                   fstr[24] = "-";
            float                  mlam     = 0.0f;
            if (sp != NULL)
            {
                fmt_flux_compact(cacaosim_spec_total(sp), fstr, sizeof(fstr));
                mlam = cs_tui_spec_mean_lambda(sp);
            }
            cs_printf_at(&app->scr, mx + 2, my + 2 + i, 44, sel ? pal->fg_bright : pal->fg_stream,
                         bg, sel ? CS_ATTR_BOLD : 0u, 1, "%-18.18s %-12s %.2f um", beams[i], fstr,
                         mlam);
            if (sp != NULL && mw >= 62)
            {
                cs_draw_spectrum32(&app->scr, mx + 44, my + 2 + i, 20, sp, app->opts.theme, bg);
            }
            cs_tui_add_hit(app, CS_HIT_MODAL_ROW, i, mx + 1, my + 2 + i, mw - 2, 1,
                           "Connect element input to this optical beam");
        }
        return;
    }

    /* 3. Built-in Optical Bench Preset Gallery (`P`) */
    if (app->modal == CS_MODAL_PRESET)
    {
        int mw = (W > 84) ? 80 : (W - 4);
        int mh = CACAOSIM_PRESET_COUNT + 6;
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "LOAD HARDWARE TEMPLATE (.bench PRESET)",
                    "Enter:Load  Esc:Cancel", pal->fg_border_focus, pal->fg_title, pal->fg_muted,
                    pal->bg_popup);
        for (int i = 0; i < CACAOSIM_PRESET_COUNT; i++)
        {
            int          sel = (app->modal_sel == i);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_popup;
            cs_fill_rect(&app->scr, mx + 1, my + 2 + i, mw - 2, 1, pal->fg_text, bg);
            cs_printf_at(&app->scr, mx + 2, my + 2 + i, mw - 4,
                         sel ? pal->fg_bright : pal->fg_accent, bg, sel ? CS_ATTR_BOLD : 0u, 1,
                         "%d. %s", i + 1, cacaosim_bench_preset_name(i));
            cs_tui_add_hit(app, CS_HIT_MODAL_ROW, i, mx + 1, my + 2 + i, mw - 2, 1,
                           cacaosim_bench_preset_desc(i));
        }
        cs_printf_at(&app->scr, mx + 2, my + mh - 2, mw - 4, pal->fg_muted, pal->bg_popup, 0u, 1,
                     "%s", cacaosim_bench_preset_desc(app->modal_sel));
        return;
    }

    /* 4. Color Theme & 7-bit ASCII Selector (`T`) */
    if (app->modal == CS_MODAL_THEME)
    {
        int mw = 58;
        int mh = CACAOSIM_THEME_COUNT + 6;
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "SELECT MILK COLOR THEME",
                    "Enter:Select  a:ASCII", pal->fg_border_focus, pal->fg_title, pal->fg_muted,
                    pal->bg_popup);
        for (int i = 0; i < CACAOSIM_THEME_COUNT; i++)
        {
            const cs_tui_pal_t *tp  = cs_tui_get_palette(i);
            int                 sel = (app->modal_sel == i);
            cs_tui_rgb_t        bg  = sel ? pal->bg_selected : pal->bg_popup;
            cs_fill_rect(&app->scr, mx + 1, my + 2 + i, mw - 2, 1, pal->fg_text, bg);
            cs_printf_at(&app->scr, mx + 2, my + 2 + i, 38, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%d. %-33s", i + 1, tp->label);
            /* Preview title, stream, active, and accent swatches against each theme's panel bg */
            cs_put_str(&app->scr, mx + 42, my + 2 + i, 3, "###", tp->fg_title, tp->bg_panel,
                       CS_ATTR_BOLD, 1);
            cs_put_str(&app->scr, mx + 45, my + 2 + i, 3, "###", tp->fg_stream, tp->bg_panel,
                       CS_ATTR_BOLD, 1);
            cs_put_str(&app->scr, mx + 48, my + 2 + i, 3, "###", tp->fg_active, tp->bg_panel,
                       CS_ATTR_BOLD, 1);
            cs_put_str(&app->scr, mx + 51, my + 2 + i, 3, "###", tp->fg_accent, tp->bg_panel,
                       CS_ATTR_BOLD, 1);
            cs_tui_add_hit(app, CS_HIT_MODAL_ROW, i, mx + 1, my + 2 + i, mw - 2, 1, tp->label);
        }
        cs_printf_at(&app->scr, mx + 2, my + mh - 2, mw - 4, pal->fg_muted, pal->bg_popup, 0u, 1,
                     "7-bit ASCII borders [press 'a']: %s", app->scr.ascii_only ? "ON" : "OFF");
        return;
    }

    /* 5. File Path Prompt for Save As (`A` / first `s`) and Open (`o`) */
    if (app->modal == CS_MODAL_SAVE || app->modal == CS_MODAL_OPEN)
    {
        int mw = (W > 72) ? 68 : (W - 4);
        int mh = 7;
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1,
                    (app->modal == CS_MODAL_SAVE) ? "SAVE .bench CONFIGURATION"
                                                  : "OPEN .bench CONFIGURATION",
                    "Enter:OK  Esc:Cancel", pal->fg_border_focus, pal->fg_title, pal->fg_muted,
                    pal->bg_popup);
        cs_put_str(&app->scr, mx + 2, my + 2, mw - 4, "File path:", pal->fg_muted, pal->bg_popup,
                   0u, 1);
        cs_fill_rect(&app->scr, mx + 2, my + 3, mw - 4, 1, pal->fg_bright, pal->bg_input);
        cs_printf_at(&app->scr, mx + 2, my + 3, mw - 5, pal->fg_accent, pal->bg_input, CS_ATTR_BOLD,
                     1, "%s_", app->modal_input);
        draw_btn(app, mx + mw - 18, my + 5, "[Enter:Confirm]", CS_HIT_MODAL_OK, 0, pal->fg_active,
                 pal->bg_panel_alt, "Confirm file operation");
        return;
    }

    /* 6. Unsaved Changes Confirmation Guard (`q`, `P`, `o` when `app->dirty != 0`) */
    if (app->modal == CS_MODAL_CONFIRM)
    {
        int mw = 56;
        int mh = 7;
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "UNSAVED CONFIGURATION CHANGES", "y / n",
                    pal->fg_warn, pal->fg_warn, pal->fg_muted, pal->bg_popup);
        cs_put_str(&app->scr, mx + 2, my + 2, mw - 4,
                   "Discard unsaved optical bench edits and continue?", pal->fg_bright,
                   pal->bg_popup, 0u, 1);
        draw_btn(app, mx + 12, my + 4, "[y: Discard & Continue]", CS_HIT_MODAL_OK, 0, pal->fg_error,
                 pal->bg_panel_alt, "Proceed without saving");
        draw_btn(app, mx + 38, my + 4, "[n: Cancel]", CS_HIT_MODAL_CANCEL, 0, pal->fg_active,
                 pal->bg_panel_alt, "Return to builder");
        return;
    }

    /* 7. Interactive Keyboard & Mouse Reference Overlay (`h` / `?` / `F1`) */
    if (app->modal == CS_MODAL_HELP)
    {
        static const char *const hlines[] = {
            "NAVIGATION & VIEWS",
            "  F2..F6            Switch Builder / Schematic / Tables / Status / Source",
            "  Tab / Shift+Tab   Cycle focus between Elements, Schematic & Inspector",
            "  Up / Down / Click Select element, parameter, or click any 2D schematic box",
            "HARDWARE ARRANGER",
            "  a / +             Add element (DM, TTM, BS, Coro, PyWFS, SH, ZWFS, Cam, WFE)",
            "  c                 Duplicate (clone) selected element with auto-wiring",
            "  K / J (Shift+U/D) Move element upstream / downstream (optically splices chain!)",
            "  x                 Swap downstream arms on Beamsplitter (R/T) or Coro (Sci/LOWFS)",
            "  w                 Rewire selected element's input beam from upstream beams",
            "  d / Delete        Remove element & automatically bridge upstream/downstream beams",
            "  u / Ctrl+R        Undo / Redo configuration edits (24-step history)",
            "PARAMETER INSPECTOR & DEPLOYMENT",
            "  1 / 2 / 3         Switch Inspector subtab (Optics, Dyn/Det, SHM/Wiring)",
            "  v                 Toggle Advanced .bench options in Inspector",
            "  ?                 Open searchable Option Reference across all .bench keys",
            "  Enter / Space     Edit parameter inline or cycle enum/boolean value",
            "  Left / Right      Step numeric/enum value ([ / ] for 5x coarse step)",
            "  P / s / A / o / e Presets / Save / Save As / Open / Edit in $EDITOR",
            "  f / M / S / g / t Deploy Fused / Deploy Modular / Stop / InitSHM / AtmTurb",
            "  T / m / q         Theme selector / Toggle hover tooltips / Quit",
        };
        int n_hl = (int) (sizeof(hlines) / sizeof(hlines[0]));
        int mw   = (W > 86) ? 84 : (W - 2);
        int mh   = n_hl + 4;
        if (mh > H - 2)
        {
            mh = H - 2;
        }
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "cacaosim-CTRL KEYBOARD & MOUSE REFERENCE",
                    "?:Options  Esc/h:Close", pal->fg_border_focus, pal->fg_title, pal->fg_muted,
                    pal->bg_popup);
        for (int i = 0; i < n_hl && i < mh - 3; i++)
        {
            int hdr = (hlines[i][0] != ' ');
            cs_put_str(&app->scr, mx + 2, my + 2 + i, mw - 4, hlines[i],
                       hdr ? pal->fg_accent : pal->fg_text, pal->bg_popup, hdr ? CS_ATTR_BOLD : 0u,
                       1);
        }
        cs_tui_add_hit(app, CS_HIT_MODAL_CANCEL, 0, mx, my, mw, mh, "Click to close help");
        return;
    }

    /* 8. Searchable Option Reference Overlay (`?` or `[?:Opts]`) */
    if (app->modal == CS_MODAL_OPTIONS)
    {
        size_t total = cacaosim_schema_bench_count();
        size_t matches[256];
        size_t n_match = 0u;
        const char *q  = app->opt_search;
        size_t qlen    = strlen(q);
        for (size_t i = 0u; i < total && n_match < 256u; i++)
        {
            const cacaosim_bench_opt_t *o = cacaosim_schema_bench_get(i);
            if (o == NULL)
            {
                continue;
            }
            if (qlen == 0u)
            {
                matches[n_match++] = i;
                continue;
            }
            const char *fields[5] = { o->section, o->key, o->aliases, o->fps_param, o->description };
            int         hit       = 0;
            for (int f = 0; f < 5 && !hit; f++)
            {
                const char *h = fields[f];
                if (h == NULL)
                {
                    continue;
                }
                for (const char *p = h; *p != '\0'; p++)
                {
                    size_t k = 0u;
                    while (k < qlen && p[k] != '\0' &&
                           tolower((unsigned char) p[k]) == tolower((unsigned char) q[k]))
                    {
                        k++;
                    }
                    if (k == qlen)
                    {
                        hit = 1;
                        break;
                    }
                }
            }
            if (hit)
            {
                matches[n_match++] = i;
            }
        }

        int mw = (W > 108) ? 104 : (W - 4);
        int mh = (H > 26) ? (H - 4) : (H - 2);
        if (mw < 50)
        {
            mw = W - 2;
        }
        if (mh < 12)
        {
            mh = H - 2;
        }
        int mx = (W - mw) / 2;
        int my = (H - mh) / 2;

        if (n_match == 0u)
        {
            app->opt_sel    = 0;
            app->opt_scroll = 0;
        }
        else
        {
            if (app->opt_sel >= (int) n_match)
            {
                app->opt_sel = (int) n_match - 1;
            }
            if (app->opt_sel < 0)
            {
                app->opt_sel = 0;
            }
        }

        int list_top  = my + 4;
        int list_rows = mh - 8;
        if (list_rows < 2)
        {
            list_rows = 2;
        }
        if (app->opt_sel < app->opt_scroll)
        {
            app->opt_scroll = app->opt_sel;
        }
        if (app->opt_sel >= app->opt_scroll + list_rows)
        {
            app->opt_scroll = app->opt_sel - list_rows + 1;
        }
        if (app->opt_scroll < 0)
        {
            app->opt_scroll = 0;
        }

        char rbadge[48];
        snprintf(rbadge, sizeof(rbadge), "%zu/%zu  Esc:Close", n_match, total);
        cs_draw_shadow(&app->scr, mx, my, mw, mh, pal);
        cs_draw_box(&app->scr, mx, my, mw, mh, 1, "cacaosim .bench OPTION REFERENCE", rbadge,
                    pal->fg_border_focus, pal->fg_title, pal->fg_muted, pal->bg_popup);

        cs_put_str(&app->scr, mx + 2, my + 1, 9, "Search:", pal->fg_muted, pal->bg_popup, 0u, 1);
        cs_fill_rect(&app->scr, mx + 10, my + 1, mw - 28, 1, pal->fg_bright, pal->bg_input);
        cs_printf_at(&app->scr, mx + 11, my + 1, mw - 30, pal->fg_accent, pal->bg_input,
                     CS_ATTR_BOLD, 1, "%s_", app->opt_search);
        cs_put_str(&app->scr, mx + mw - 17, my + 1, 15, "Ctrl+U:Clear", pal->fg_dim, pal->bg_popup,
                   0u, 1);

        cs_printf_at(&app->scr, mx + 2, my + 3, mw - 4, pal->fg_dim, pal->bg_popup, 0u, 1,
                     "%-8s %-17s %-6s %-11s %-10s %s", "SECTION", "KEY", "TYPE", "DEFAULT",
                     "MODE", "DESCRIPTION");

        for (int r = 0; r < list_rows; r++)
        {
            size_t mi = (size_t) (app->opt_scroll + r);
            if (mi >= n_match)
            {
                break;
            }
            const cacaosim_bench_opt_t *o   = cacaosim_schema_bench_get(matches[mi]);
            int                         ry  = list_top + r;
            int                         sel = ((int) mi == app->opt_sel);
            cs_tui_rgb_t                rbg = sel ? pal->bg_selected : pal->bg_popup;
            cs_fill_rect(&app->scr, mx + 1, ry, mw - 2, 1, pal->fg_text, rbg);
            const char *mstr = (o->mode == CACAOSIM_OPT_MODE_FUSED) ? "fused" : "fused+mod";
            cs_printf_at(&app->scr, mx + 2, ry, 8, pal->fg_proc, rbg, 0u, 1, "%-8.8s", o->section);
            cs_printf_at(&app->scr, mx + 11, ry, 17, sel ? pal->fg_bright : pal->fg_fps, rbg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-17.17s", o->key);
            cs_printf_at(&app->scr, mx + 29, ry, 6, pal->fg_muted, rbg, 0u, 1, "%-6.6s", o->type);
            cs_printf_at(&app->scr, mx + 36, ry, 11, pal->fg_stream, rbg, 0u, 1, "%-11.11s",
                         o->default_str[0] ? o->default_str : "\"\"");
            cs_printf_at(&app->scr, mx + 48, ry, 10,
                         (o->mode == CACAOSIM_OPT_MODE_FUSED) ? pal->fg_warn : pal->fg_active, rbg,
                         0u, 1, "%-10.10s", mstr);
            if (mw > 61)
            {
                cs_printf_at(&app->scr, mx + 59, ry, mw - 61, sel ? pal->fg_bright : pal->fg_text,
                             rbg, 0u, 1, "%s", o->description);
            }
            cs_tui_add_hit(app, CS_HIT_MODAL_ROW, (int) mi, mx + 1, ry, mw - 2, 1, o->description);
        }

        /* Detailed footer for currently highlighted option */
        if (n_match > 0u && app->opt_sel >= 0 && (size_t) app->opt_sel < n_match)
        {
            const cacaosim_bench_opt_t *sel_o = cacaosim_schema_bench_get(matches[app->opt_sel]);
            int                         fy    = my + mh - 3;
            cs_printf_at(&app->scr, mx + 2, fy, mw - 4, pal->fg_accent, pal->bg_popup, CS_ATTR_BOLD,
                         1, "[%s] %s  unit:%s  aliases:%s  fps:%s", sel_o->applies_to, sel_o->key,
                         sel_o->unit[0] ? sel_o->unit : "-",
                         sel_o->aliases[0] ? sel_o->aliases : "-",
                         sel_o->fps_param[0] ? sel_o->fps_param : "-");
            cs_printf_at(&app->scr, mx + 2, fy + 1, mw - 4, pal->fg_muted, pal->bg_popup, 0u, 1,
                         "%s%s%s", sel_o->description, sel_o->enum_values[0] ? "  choices: " : "",
                         sel_o->enum_values);
        }
        else
        {
            cs_put_str(&app->scr, mx + 2, my + mh - 3, mw - 4,
                       "No matching .bench options (press Backspace or Ctrl+U to clear filter)",
                       pal->fg_warn, pal->bg_popup, 0u, 1);
        }
        draw_btn(app, mx + mw - 12, my + mh - 2, "[Esc:Close]", CS_HIT_MODAL_CANCEL, 0,
                 pal->fg_error, pal->bg_panel_alt, "Close option reference");
    }
}

/**
 * render_hover_tooltip() - Render a floating mouse-hover tooltip callout near the cursor
 * @app: Active TUI application state holding mouse coordinates and `app->hits` (non-NULL)
 *
 * Role: Scans `app->hits` from front to back (`n_hits - 1` down to `0`) for the topmost
 * interactive widget under `(mouse_x, mouse_y)` carrying a non-empty `tip` string, and paints
 * a screen-clamped single-line callout pill just above (or below, near Row 0..3) the cursor.
 *
 * Rationale: Reusing the exact immediate-mode hit-test boxes registered during widget drawing
 * provides zero-maintenance hover discovery for abbreviated schematic badges (`[LP 0.95]`,
 * `[+]`, SHM dots) and toolbar pills without maintaining parallel tooltip geometry tables.
 * Suppressing tooltips while a modal is open (`app->modal != CS_MODAL_NONE`) prevents background
 * callouts from bleeding over modal overlays.
 */
static void render_hover_tooltip(cs_tui_app_t *app)
{
    if (!app->show_tooltips || app->modal != CS_MODAL_NONE || app->mouse_x < 0 || app->mouse_y < 0)
    {
        return;
    }
    /* Reverse scan matches the topmost overlapping hit-box painted latest in the frame */
    const char *tip = NULL;
    for (int i = app->n_hits - 1; i >= 0; i--)
    {
        const cs_hit_t *h = &app->hits[i];
        if (app->mouse_x >= h->x && app->mouse_x < h->x + h->w && app->mouse_y >= h->y &&
            app->mouse_y < h->y + h->h && h->tip[0] != '\0')
        {
            tip = h->tip;
            break;
        }
    }
    if (tip == NULL)
    {
        return;
    }
    const cs_tui_pal_t *pal  = cs_tui_get_palette(app->opts.theme);
    int                 tlen = (int) strlen(tip) + 2;
    if (tlen > app->scr.cols - 4)
    {
        tlen = app->scr.cols - 4;
    }
    /* Flip below the cursor near the top header rows and clamp horizontally inside screen edges */
    int tx = app->mouse_x + 2;
    int ty = (app->mouse_y > 3) ? (app->mouse_y - 1) : (app->mouse_y + 1);
    if (tx + tlen >= app->scr.cols)
    {
        tx = app->scr.cols - tlen - 1;
    }
    if (tx < 1)
    {
        tx = 1;
    }
    cs_fill_rect(&app->scr, tx, ty, tlen, 1, pal->fg_bright, pal->bg_popup);
    cs_printf_at(&app->scr, tx + 1, ty, tlen - 2, pal->fg_accent, pal->bg_popup, 0u, 1, "%s", tip);
}

/**
 * cs_tui_render_frame() - Execute one complete immediate-mode TUI frame into the backbuffer
 * @app: Active TUI application state (safe no-op if NULL)
 *
 * Role: Master per-frame rendering entry point shared by both the interactive `cacaosim_tui_run()`
 * event loop and headless `cacaosim_tui_render_headless()` snapshots:
 *   1. Lazily refreshes zero-FFT spectral/DAG analysis and the 16x16 pupil mask if dirty.
 *   2. Rebuilds the active node/category `cs_param_desc_t` descriptor table (`app->params`).
 *   3. Resets the immediate-mode hit-test table (`app->n_hits = 0`) and clears `app->scr`.
 *   4. Paints top chrome (`render_header_and_tabs`), the active `F2..F6` workspace body,
 *      bottom status bars (`render_bottom_bars`), any active modal (`render_modal`), and the
 *      floating mouse tooltip (`render_hover_tooltip`).
 *
 * Rationale: Rebuilding parameter descriptors and hit-test rectangles unconditionally at the
 * start of every frame enforces strict immediate-mode UI invariants: the screen backbuffer,
 * mouse click targets, and keyboard parameter indices can never drift out of sync after undo,
 * hot-reload, terminal `SIGWINCH` resizes, or headless `--dump` captures, while `cs_scr_flush()`
 * subsequently diffs `cells` against `prev` so unchanged terminal cells emit zero ANSI bytes.
 */
void cs_tui_render_frame(cs_tui_app_t *app)
{
    if (app == NULL)
    {
        return;
    }
    cs_tui_refresh_analysis(app);
    app->n_params = cs_params_build(&app->cfg, app->sel_item, app->subtab, app->show_advanced,
                                    app->params, CS_MAX_PARAMS);
    app->n_hits   = 0;

    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    cs_scr_clear(&app->scr, pal->fg_text, pal->bg_panel);

    render_header_and_tabs(app);

    int bx = 0;
    int by = 2;
    int bw = app->scr.cols;
    int bh = app->scr.rows - 4;

    if (bh >= 6)
    {
        switch (app->view)
        {
        case CACAOSIM_TUI_VIEW_SCHEMATIC:
            cs_render_view_schematic(app, bx, by, bw, bh);
            break;
        case CACAOSIM_TUI_VIEW_TABLES:
            cs_render_view_tables(app, bx, by, bw, bh);
            break;
        case CACAOSIM_TUI_VIEW_STATUS:
            cs_render_view_status(app, bx, by, bw, bh);
            break;
        case CACAOSIM_TUI_VIEW_SOURCE:
            cs_render_view_source(app, bx, by, bw, bh);
            break;
        case CACAOSIM_TUI_VIEW_BUILDER:
        default:
            render_view_builder(app, bx, by, bw, bh);
            break;
        }
    }

    render_bottom_bars(app);
    render_modal(app);
    render_hover_tooltip(app);
}
