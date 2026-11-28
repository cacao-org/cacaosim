// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_tui_views.c
 * @brief   Secondary full-screen workspace tabs (`F3:SCHEMATIC` .. `F6:SOURCE`) for `cacaosim-CTRL`
 *
 * Architectural Role in `cacaosim-CTRL`:
 *   Implements the four dedicated full-width workspace views rendered by `cs_tui_render_frame()`
 *   when the operator switches tabs away from the 3-pane `F2:BUILDER` configurator:
 *     - `F3:SCHEMATIC` (`cs_render_view_schematic()`): Full-screen 2D interactive optical bench
 *       schematic paired with an 11-row bottom deck showing the 16x16 anti-aliased telescope pupil,
 *       physical pupil/focal/sky pixel scales (`m/pix`, `l/D/pix`, `arcsec/pix`), and 32-bin
 *       polychromatic (`0.40 .. 2.40 um`) spectral & photon-flux budgets for every beam in the DAG.
 *     - `F4:TABLES` (`cs_render_view_tables()`): Structured engineering and photometry audit tables
 *       grouped into Active Mirrors (DM/TTM geometry, stroke, ZOH servo dynamics, frame delay),
 *       Wavefront & Focal-Plane Sensors (detector size, passband, rate, `navg`, effective flux in
 *       `ph/fr`, read noise), and Beamsplitters / Coronagraphs / Static WFE elements.
 *     - `F5:STATUS` (`cs_render_view_status()`): Live `MILK_SHM_DIR` shared-memory stream and
 *       `milk` FPS process monitor with an integrated runtime control bar (`[f:Deploy Fused]`,
 *       `[M:Deploy Modular]`, `[S:Stop Bench]`, `[g:Init Pupil+WFE]`, `[t:AtmTurb]`), stream frame
 *       counters (`cnt0`), measured frame rates (`Hz`), writer PIDs, Strehl telemetry, and a
 *       tailing deployment/activity event log.
 *     - `F6:SOURCE` (`cs_render_view_source()`): Scrollable, line-numbered, syntax-highlighted live
 *       preview of the serialized `.bench` INI/TOML configuration text with one-click disk save
 *       and `$VISUAL` / `$EDITOR` round-trip launch buttons.
 *
 * Design Rationale & Motivation:
 *   - Separating dedicated full-width views (`F3`..`F6`) from the 3-pane builder (`F2`) preserves
 *     legibility on `80x24` .. `120x38` SSH sessions while giving optical engineers full horizontal
 *     width to audit multi-branch polychromatic flux budgets, compare sensor noise/rate budgets
 *     side by side, monitor live RTC `ImageStreamIO` streams, and verify exact `.bench` output.
 *   - Registering clickable hit regions (`cs_tui_add_hit()`) directly during row and button
 *     rendering keeps `app->sel_item` synchronized across tabs: clicking a mirror or WFS row in
 *     `F4:TABLES` or a node box in `F3:SCHEMATIC` and pressing `Enter` jumps straight into its
 *     parameter inspector in `F2:BUILDER` with zero duplicate layout state.
 *   - Generating `F6:SOURCE` on demand from `cacaosim_bench_format_str(&app->cfg, ...)` guarantees
 *     the preview always matches the exact canonical serializer output consumed by `cacaosim.htsim`
 *     and `cacaosim-bench`.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench/cacaosim_tui_internal.h"

/**
 * fmt_flux_v() - Format a photon rate or per-frame photon count into a compact metric string
 * @ph:  Photon count or rate (`[ph/s]` or `[ph/frame]`; `<= 0` prints `"0"`)
 * @out: Destination character buffer (non-NULL)
 * @cap: Capacity of @out in bytes
 *
 * Role:
 *   Formats wide-dynamic-range stellar and sensor photon budgets (`0` up to `> 10^9` photons)
 *   into fixed-width table cells across `F3:SCHEMATIC` and `F4:TABLES`.
 *
 * Rationale:
 *   AO benches span bright natural guide stars (`10^8 .. 10^10 ph/s`) down to faint coronagraphic
 *   leakage (`< 100 ph/fr`). Compact SI-style suffixes (`k`, `M`, `e9`) prevent table columns
 *   from overflowing 10-12 character cell widths without sacrificing 2-3 significant digits.
 */
static void fmt_flux_v(float ph, char *out, size_t cap)
{
    if (ph <= 0.0f)
    {
        snprintf(out, cap, "0");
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
 * shm_dtype_label() - Map an `ImageStreamIO` pixel datatype code to a 3-char mnemonic
 * @dt: `ImageStreamIO` `_DATATYPE_*` enum byte read from shared-memory stream metadata
 *
 * Role:
 *   Supplies the compact `"DTYPE"` column label in the `F5:STATUS` live shared-memory stream
 *   table (`"u8"`, `"i16"`, `"u16"`, `"i32"`, `"u32"`, `"f32"`, `"f64"`, or fallback `"img"`).
 *
 * Rationale:
 *   AO hardware streams mix `f32` OPD/DM command maps with `u16` / `i32` camera readout frames;
 *   a 3-character type badge lets operators spot datatype mismatches between WFS outputs and
 *   CACAO calibration loops at a glance while using only 6 columns of horizontal space.
 *
 * Return: Pointer to a static NUL-terminated string literal.
 */
static const char *shm_dtype_label(uint8_t dt)
{
    switch (dt)
    {
    case _DATATYPE_UINT8:
        return "u8";
    case _DATATYPE_INT16:
        return "i16";
    case _DATATYPE_UINT16:
        return "u16";
    case _DATATYPE_INT32:
        return "i32";
    case _DATATYPE_UINT32:
        return "u32";
    case _DATATYPE_FLOAT:
        return "f32";
    case _DATATYPE_DOUBLE:
        return "f64";
    default:
        return "img";
    }
}

/**
 * view_btn() - Render a clickable action pill button and register its SGR mouse hit box
 * @app: Master TUI application state (non-NULL)
 * @x:   Leftmost terminal column (0-based)
 * @y:   Terminal row (0-based)
 * @lbl: Button label text (e.g., `"[f:Deploy Fused]"`, non-NULL, clipped at 36 columns)
 * @hk:  Semantic hit-box action kind (`cs_hit_kind_t`) dispatched on left-click
 * @arg: Auxiliary integer payload stored in the hit entry
 * @fg:  Foreground RGB color
 * @bg:  Background RGB fill color
 * @tip: Hover tooltip message displayed in the status/tooltip overlay (nullable)
 *
 * Role:
 *   Draws toolbar buttons inside full-screen secondary views (`F5:STATUS` and `F6:SOURCE`) and
 *   atomically records their exact screen bounding box in `app->hits[]`.
 *
 * Rationale:
 *   Coupling `cs_put_str()` and `cs_tui_add_hit()` into a single immediate-mode call guarantees
 *   that clickable coordinates and hover tooltips never drift out of sync with button label widths
 *   when dynamic text (such as seeing `[t:AtmTurb ON 0.70"]`) changes length.
 *
 * Return: Number of terminal columns occupied by the rendered label.
 */
static int view_btn(
    cs_tui_app_t *app,
    int           x,
    int           y,
    const char   *lbl,
    cs_hit_kind_t hk,
    int           arg,
    cs_tui_rgb_t  fg,
    cs_tui_rgb_t  bg,
    const char   *tip)
{
    int len = cs_put_str(&app->scr, x, y, 36, lbl, fg, bg, CS_ATTR_BOLD, 1);
    cs_tui_add_hit(app, hk, arg, x, y, len, 1, tip);
    return len;
}

/* ── F3:SCHEMATIC — Full-Width Optical Schematic & 32-Bin Spectral Deck ───── */

/**
 * cs_render_view_schematic() - Render the `F3:SCHEMATIC` full-screen diagram and spectral deck
 * @app: Master TUI application state containing bench config, zero-FFT analysis, and pupil cache
 * @x:   Viewport left terminal column (0-based)
 * @y:   Viewport top terminal row (0-based)
 * @w:   Viewport width in columns
 * @h:   Viewport height in rows
 *
 * Role:
 *   Draws the dedicated full-width optical architecture view (`F3`), combining the interactive 2D
 *   DAG canvas (with wide 24-column terminal sensor sparklines enabled) on top with an 11-row
 *   optical summary deck on the bottom showing the 16x16 entrance pupil, pupil/focal/sky pixel
 *   scales, and 32-bin polychromatic (`0.40 .. 2.40 um`) spectral bars + integrated photon flux
 *   for every optical beam in `app->ctx.beams[]`.
 *
 * Rationale:
 *   In multi-stage benches with several dichroic splits and LOWFS arms, the right-hand schematic
 *   pane in `F2:BUILDER` may require horizontal scrolling. `F3:SCHEMATIC` gives the DAG the full
 *   terminal width while juxtaposing every intermediate beam's passband and flux budget below it,
 *   making missing throughput or misordered dichroic cutoffs immediately visible. On short
 *   terminals (`h < 24`), the bottom deck collapses gracefully (`deck_h = 0`) so the schematic
 *   remains usable.
 */
void cs_render_view_schematic(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal    = cs_tui_get_palette(app->opts.theme);
    int                 deck_h = 0;

    if (h >= 20)
    {
        /* Measure compact DAG height so neither schematic nor spectral deck wastes empty rows */
        int dag_h     = cs_measure_dag_height(app, w - 2, 1);
        int left_blk  = 49;
        int sw        = w - left_blk - 2;
        int nb        = app->dag_valid ? (int) app->ctx.n_beams : 0;
        int two_col   = (sw >= 76 && nb > 7);
        int beam_rows = two_col ? ((nb + 1) / 2) : nb;
        int need_deck = 10; /* 2 borders + 8 pupil rows (zero blank bottom row) */
        if (beam_rows + 3 > need_deck)
        {
            need_deck = beam_rows + 3;
        }
        int max_deck = h - (dag_h + 2);
        if (max_deck < 10)
        {
            max_deck = (h >= 28) ? 10 : 0;
        }
        if (max_deck > (h * 55) / 100)
        {
            max_deck = (h * 55) / 100;
        }
        deck_h = (need_deck <= max_deck) ? need_deck : max_deck;
        if (deck_h > 0 && deck_h < 10)
        {
            deck_h = 10;
        }
        if (h - deck_h < 6)
        {
            deck_h = 0;
        }
    }
    int schem_h = h - deck_h;

    cs_draw_box(&app->scr, x, y, w, schem_h, 1, "2D OPTICAL BENCH SCHEMATIC",
                "Click node  Enter->F2:Builder", pal->fg_border_focus, pal->fg_title,
                pal->fg_muted, pal->bg_panel);
    cs_render_dag_canvas(app, x + 1, y + 1, w - 2, schem_h - 2, 1);

    if (deck_h == 0)
    {
        return;
    }

    int dy = y + schem_h;
    cs_draw_box(&app->scr, x, dy, w, deck_h, 0,
                "PUPIL, PIXEL SCALES & 32-BIN SPECTRA (0.40..2.40 um)", NULL, pal->fg_border,
                pal->fg_title, pal->fg_muted, pal->bg_panel);

    cs_optical_scales_t sc;
    cs_tui_compute_scales(&app->cfg, app->sel_item, &sc);

    /* Left block (cols x+1 .. x+48): 16x8 anti-aliased pupil + compact physical scale lines */
    cs_draw_pupil16(&app->scr, x + 1, dy + 1, app->pup16, pal);
    int tx = x + 18;
    int tw = 30;
    cs_printf_at(&app->scr, tx, dy + 1, tw, pal->fg_bright, pal->bg_panel, CS_ATTR_BOLD, 1,
                 "Tel %.2fm (obs %.0f%% %dsp)", app->cfg.tel_diam_m, app->cfg.cobs * 100.0f,
                 app->cfg.nspider);
    cs_printf_at(&app->scr, tx, dy + 2, tw, pal->fg_text, pal->bg_panel, 0u, 1,
                 "%ux%u pix  Beam %.1f pix", app->cfg.nwf, app->cfg.nwf, sc.d_beam_px);
    cs_printf_at(&app->scr, tx, dy + 3, tw, pal->fg_stream, pal->bg_panel, 0u, 1,
                 "Pupil: %.4f m/pix (%.0f%%)", sc.pup_m_pix, app->cfg.pup_diam * 100.0f);
    cs_printf_at(&app->scr, tx, dy + 4, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                 "Focal: %.3f l/D/pix (%.7s)", sc.foc_ld_pix, sc.foc_src);
    cs_printf_at(&app->scr, tx, dy + 5, tw, pal->fg_muted, pal->bg_panel, 0u, 1,
                 "%.4f arcsec/pix @%.2fum", sc.foc_arcsec_pix, sc.ref_lam_um);
    cs_printf_at(&app->scr, tx, dy + 6, tw, pal->fg_accent, pal->bg_panel, 0u, 1,
                 "Star : mV=%.1f %.0fK %.0fHz", app->cfg.star_mag, app->cfg.star_teff,
                 app->cfg.master_hz);
    cs_printf_at(&app->scr, tx, dy + 7, tw, pal->fg_dim, pal->bg_panel, 0u, 1,
                 "SHM  : %s / %s", app->cfg.in_wf, app->cfg.in_pup);
    if (app->dag_valid && app->ctx.n_beams > 0u)
    {
        char f0[20];
        fmt_flux_v(cacaosim_spec_total(&app->ctx.beams[0].spec), f0, sizeof(f0));
        cs_printf_at(&app->scr, tx, dy + 8, tw, pal->fg_text, pal->bg_panel, 0u, 1,
                     "Flux : %s ph/s (%u beams)", f0, app->ctx.n_beams);
    }

    /* Right deck: 32-bin beam spectra (auto 2-column when many beams & wide terminal) */
    int sx = x + 49;
    int sw = w - 50;
    if (sw > 36 && app->dag_valid)
    {
        int max_rows = deck_h - 3;
        int nb       = (int) app->ctx.n_beams;
        int two_col  = (nb > max_rows && sw >= 76);

        if (two_col)
        {
            int cw   = (sw - 2) / 2;
            int id_c = (cw >= 46) ? 11 : 10;
            int sp_w = cw - (id_c + 1 + 1 + 5 + 1 + 7);
            if (sp_w > 24)
            {
                sp_w = 24;
            }
            if (sp_w < 10)
            {
                sp_w = 10;
            }
            for (int col = 0; col < 2; col++)
            {
                int cx = sx + col * (cw + 2);
                cs_printf_at(&app->scr, cx, dy + 1, cw, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-*s %-*s %4s %s", id_c, "BEAM", sp_w, "0.4..2.4u", "LAM", "FLUX");
            }
            int split = (nb + 1) / 2;
            if (split > max_rows)
            {
                split = max_rows;
            }
            for (int bi = 0; bi < nb && bi < max_rows * 2; bi++)
            {
                int col = (bi < split) ? 0 : 1;
                int row = (bi < split) ? bi : (bi - split);
                if (row >= max_rows)
                {
                    continue;
                }
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         cx = sx + col * (cw + 2);
                int                         ry = dy + 2 + row;
                char                        fl[16];
                fmt_flux_v(cacaosim_spec_total(&bs->spec), fl, sizeof(fl));
                cs_printf_at(&app->scr, cx, ry, id_c, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD,
                             1, "%-*.*s", id_c, id_c, bs->name);
                cs_draw_spectrum32(&app->scr, cx + id_c + 1, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, cx + id_c + 2 + sp_w, ry, cw - (id_c + 2 + sp_w),
                             pal->fg_text, pal->bg_panel, 0u, 1, "%.2f %s",
                             cs_tui_spec_mean_lambda(&bs->spec), fl);
            }
        }
        else
        {
            int sp_w = (sw >= 96) ? 32 : ((sw >= 76) ? 20 : (sw - 30));
            if (sp_w < 12)
            {
                sp_w = 12;
            }
            int tbl_end = 15 + sp_w + 14;
            cs_printf_at(&app->scr, sx, dy + 1, sw, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-14s %-*s %-5s %s", "BEAM", sp_w,
                         (sp_w >= 30) ? "0.4u      1.0u      1.6u    2.4u" : "0.4..2.4u", "LAM",
                         "FLUX/s");
            for (int bi = 0; bi < nb && bi < max_rows; bi++)
            {
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         ry = dy + 2 + bi;
                char                        fl[16];
                fmt_flux_v(cacaosim_spec_total(&bs->spec), fl, sizeof(fl));
                cs_printf_at(&app->scr, sx, ry, 14, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD, 1,
                             "%-14.14s", bs->name);
                cs_draw_spectrum32(&app->scr, sx + 15, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, sx + 16 + sp_w, ry, 14, pal->fg_text, pal->bg_panel, 0u, 1,
                             "%.2f %-7s", cs_tui_spec_mean_lambda(&bs->spec), fl);
            }

            /* Fill extra right-side space on >=128-col screens with live sensor flux summary */
            int rx_s = sx + tbl_end + 1;
            int rw_s = (x + w - 1) - rx_s;
            if (rw_s >= 28 && app->ctx.n_sensors > 0u)
            {
                cs_printf_at(&app->scr, rx_s, dy + 1, rw_s, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-9s %-5s %-5s %s", "SENSOR", "LAM", "RATE", "PH/FR");
                for (uint32_t si = 0; si < app->ctx.n_sensors && (int) si < max_rows; si++)
                {
                    const cacaosim_bench_node_t *sn = &app->ctx.nodes[app->ctx.sensor_node_idx[si]];
                    float lam = (sn->cfg.kind == CACAOSIM_NODE_PYRWFS)
                                    ? sn->cfg.pyrwfs.lambda_um
                                    : (sn->cfg.kind == CACAOSIM_NODE_SHWFS
                                           ? sn->cfg.shwfs.lambda_um
                                           : (sn->cfg.kind == CACAOSIM_NODE_ZWFS
                                                  ? sn->cfg.zwfs.lambda_um
                                                  : sn->cfg.fpcam.lambda_um));
                    float mhz = (app->cfg.master_hz > 0.0f) ? app->cfg.master_hz : 2000.0f;
                    float hz  = (sn->cfg.rate_hz > 0.0f)
                                    ? sn->cfg.rate_hz
                                    : (mhz / (float) (sn->eff_navg ? sn->eff_navg : 1u));
                    char  fl[16];
                    fmt_flux_v(sn->eff_flux_ph, fl, sizeof(fl));
                    cs_printf_at(&app->scr, rx_s, dy + 2 + (int) si, rw_s, pal->fg_active,
                                 pal->bg_panel, 0u, 1, "%-9.9s %.2fu %4.0fH %s", sn->cfg.id, lam,
                                 hz, fl);
                }
            }
        }
    }
}

/* ── F4:TABLES — Hardware Active Mirrors, Sensors & Beams Summary ─────────── */

/**
 * cs_render_view_tables() - Render the `F4:TABLES` hardware and photometry summary tables
 * @app: Master TUI application state (non-NULL)
 * @x:   Viewport left terminal column (0-based)
 * @y:   Viewport top terminal row (0-based)
 * @w:   Viewport width in columns
 * @h:   Viewport height in rows
 *
 * Role:
 *   Draws three stacked, category-specialized hardware audit tables inside the `F4` workspace tab:
 *     1. `ACTIVE MIRRORS (DM & TIP-TILT)`: Actuator grid or 2-axis geometry, stroke saturation
 *        (`+/- um`), discrete ZOH servo dynamics (`instant`, 1st-order `rc`, or 2nd-order `osc`),
 *        fractional frame delay, input command SHM stream, and `in_beam -> out_beam` chain.
 *     2. `WAVEFRONT & FOCAL-PLANE SENSORS`: Detector pixel dimensions (`ncam` or
 *        `n_sub * pix_per_sub`), central wavelength & fractional bandwidth, effective readout
 *        rate (`Hz` and `navg` divisor), zero-FFT integrated flux (`ph/fr`), detector read noise
 *        (`e-`), output camera SHM stream, and upstream input beam.
 *     3. `BEAMSPLITTERS, CORONAGRAPHS & STATIC WFE`: Gray/dichroic split specs, analytic/custom
 *        coronagraph mask modes + `fpm_refl`/`lyot_refl` LOWFS pickoff descriptors, and inline
 *        `[meter]` OPD static WFE stream gains.
 *
 * Rationale:
 *   Different optical subsystem classes have fundamentally incompatible parameter sets (servo
 *   pole frequencies and DAC stroke for DMs vs. read noise and `ph/frame` for WFS detectors vs.
 *   dual output arms for splitters/coronagraphs). Grouping them into three domain-specific tables
 *   with aligned columns lets system engineers cross-check multi-stage timing, latency, and SNR
 *   budgets in a single glance, while registering `CS_HIT_ELEM_ROW` on every row so clicking any
 *   row highlights the element globally and `Enter` opens it in `F2:BUILDER`.
 */
static void draw_section_rule(
    cs_tui_app_t *app,
    int           x,
    int           y,
    int           w,
    const char   *title,
    cs_tui_rgb_t  fg,
    const cs_tui_pal_t *pal)
{
    const char *hz = app->scr.ascii_only ? "-" : "\xe2\x94\x80";
    for (int cx = x + 1; cx < x + w - 1; cx++)
    {
        cs_put_cell(&app->scr, cx, y, hz, pal->fg_border, pal->bg_panel, 0u, 1);
    }
    char hdr[96];
    snprintf(hdr, sizeof(hdr), " %s ", title);
    cs_put_str(&app->scr, x + 2, y, w - 4, hdr, fg, pal->bg_panel, CS_ATTR_BOLD, 1);
}

void cs_render_view_tables(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    cs_draw_box(&app->scr, x, y, w, h, 1, "OPTICAL BENCH HARDWARE & PHOTOMETRY TABLES",
                "Click:Select  Enter->F2:Builder", pal->fg_border_focus, pal->fg_title,
                pal->fg_muted, pal->bg_panel);

    int id_w  = (w >= 136) ? 15 : 12;
    int shm_w = (w >= 136) ? 17 : 14;
    int bm_w  = (w >= 136) ? 16 : 13;

    /* Count logical rows across all 4 sections to clamp app->table_scroll */
    int n_dm = 0, n_sens = 0, n_aux = 0;
    for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
    {
        cacaosim_node_kind_t k = app->cfg.nodes[i].kind;
        if (k == CACAOSIM_NODE_DM)
        {
            n_dm++;
        }
        else if (k == CACAOSIM_NODE_PYRWFS || k == CACAOSIM_NODE_SHWFS ||
                 k == CACAOSIM_NODE_ZWFS || k == CACAOSIM_NODE_FPCAM)
        {
            n_sens++;
        }
        else
        {
            n_aux++;
        }
    }
    int n_beams   = app->dag_valid ? (int) app->ctx.n_beams : 0;
    int two_bcol  = (w >= 130 && n_beams > 6);
    int beam_rows = two_bcol ? ((n_beams + 1) / 2) : n_beams;
    int tot_rows  = (n_dm > 0 ? (2 + n_dm) : 0) + (n_sens > 0 ? (2 + n_sens) : 0) +
                    (n_aux > 0 ? (2 + n_aux) : 0) + (beam_rows > 0 ? (2 + beam_rows) : 0);
    int view_h    = h - 2;
    if (app->table_scroll > tot_rows - view_h)
    {
        app->table_scroll = tot_rows - view_h;
    }
    if (app->table_scroll < 0)
    {
        app->table_scroll = 0;
    }

    int lrow = 0;
    int top  = y + 1;
    int bot  = y + h - 1;

    /* Section 1: Active Mirrors (DM & Tip-Tilt) */
    if (n_dm > 0)
    {
        char sec[48];
        snprintf(sec, sizeof(sec), "ACTIVE MIRRORS (%d)", n_dm);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_accent, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-4s %-7s %-8s %-14s %-8s %-*s %s", id_w, "ID", "KIND", "GRID",
                         "STROKE", "SERVO DYN", "DELAY", shm_w, "CMD SHM", "BEAMS");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_DM)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            char grid[16], strk[16], dyn[24], dly[16], bms[48];
            if (nd->dm.dm_mode == 1)
            {
                snprintf(grid, sizeof(grid), "2-axis");
            }
            else
            {
                snprintf(grid, sizeof(grid), "%ux%u", nd->dm.nact_x, nd->dm.nact_y);
            }
            snprintf(strk, sizeof(strk), "+/-%.1fu", nd->dm.max_stroke);
            if (nd->dm.dyn_mode == 0)
            {
                snprintf(dyn, sizeof(dyn), "instant");
            }
            else if (nd->dm.dyn_mode == 2)
            {
                snprintf(dyn, sizeof(dyn), "osc %.0fHz", nd->dm.f0_hz);
            }
            else if (nd->dm.dyn_mode == 3)
            {
                snprintf(dyn, sizeof(dyn), "plate %.0fHz", nd->dm.f0_hz);
            }
            else
            {
                snprintf(dyn, sizeof(dyn), "rc %.0fus", nd->dm.tau_sec * 1.0e6f);
            }
            if (nd->dm.delay_sec > 0.0f)
            {
                snprintf(dly, sizeof(dly), "%.0fus", nd->dm.delay_sec * 1.0e6f);
            }
            else
            {
                snprintf(dly, sizeof(dly), "%.2ffr", nd->dm.delay_frames);
            }
            snprintf(bms, sizeof(bms), "%s -> %s", nd->in_beam, nd->out_beam);

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-*.*s %-4s %-7s %-8s %-14s %-8s %-*.*s %s",
                         id_w, id_w, nd->id, (nd->dm.dm_mode == 1) ? "TTM" : "DM", grid, strk, dyn,
                         dly, shm_w, shm_w, nd->in_cmd, bms);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select active mirror");
        }
    }

    /* Section 2: Wavefront & Focal-Plane Sensors */
    if (n_sens > 0)
    {
        char sec[56];
        snprintf(sec, sizeof(sec), "WAVEFRONT & FOCAL-PLANE SENSORS (%d)", n_sens);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_stream, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-6s %-8s %-13s %-10s %-10s %-6s %-*s %s", id_w, "ID", "KIND",
                         "SIZE", "BAND/SLICE", "RATE [Hz]", "PH/FR", "RON", shm_w, "OUT SHM",
                         "IN BEAM");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_PYRWFS && nd->kind != CACAOSIM_NODE_SHWFS &&
                nd->kind != CACAOSIM_NODE_ZWFS && nd->kind != CACAOSIM_NODE_FPCAM)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            const char *kstr = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                   ? "PYRWFS"
                                   : (nd->kind == CACAOSIM_NODE_SHWFS
                                          ? "SHWFS"
                                          : (nd->kind == CACAOSIM_NODE_ZWFS ? "ZWFS" : "FPCAM"));
            uint32_t ncam = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                ? nd->pyrwfs.ncam
                                : (nd->kind == CACAOSIM_NODE_SHWFS
                                       ? (nd->shwfs.n_sub * nd->shwfs.pix_per_sub)
                                       : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.ncam
                                                                         : nd->fpcam.ncam));
            float lam = (nd->kind == CACAOSIM_NODE_PYRWFS)
                            ? nd->pyrwfs.lambda_um
                            : (nd->kind == CACAOSIM_NODE_SHWFS
                                   ? nd->shwfs.lambda_um
                                   : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.lambda_um
                                                                     : nd->fpcam.lambda_um));
            int32_t cfg_nl = (nd->kind == CACAOSIM_NODE_PYRWFS)
                                 ? nd->pyrwfs.nlambda
                                 : (nd->kind == CACAOSIM_NODE_SHWFS
                                        ? nd->shwfs.nlambda
                                        : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.nlambda
                                                                          : nd->fpcam.nlambda));
            float ron = (nd->kind == CACAOSIM_NODE_PYRWFS)
                            ? nd->pyrwfs.det.ron_e
                            : (nd->kind == CACAOSIM_NODE_SHWFS
                                   ? nd->shwfs.det.ron_e
                                   : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.det.ron_e
                                                                     : nd->fpcam.det.ron_e));
            float mhz = (app->cfg.master_hz > 0.0f) ? app->cfg.master_hz : 2000.0f;
            float hz  = (nd->rate_hz > 0.0f) ? nd->rate_hz
                                             : (mhz / (float) (nd->navg ? nd->navg : 1u));

            float    flux     = 0.0f;
            uint32_t disp_nav = nd->navg ? nd->navg : 1u;
            int32_t  eff_nlam = cacaosim_resolve_nlambda(cfg_nl, 1u, nd->bw_frac);
            if (app->dag_valid)
            {
                for (uint32_t si = 0; si < app->ctx.n_nodes; si++)
                {
                    if (strcmp(app->ctx.nodes[si].cfg.id, nd->id) == 0)
                    {
                        flux     = app->ctx.nodes[si].eff_flux_ph;
                        disp_nav = app->ctx.nodes[si].eff_navg;
                        if (app->ctx.nodes[si].eff_nlam >= 1)
                        {
                            eff_nlam = app->ctx.nodes[si].eff_nlam;
                        }
                        break;
                    }
                }
            }

            char   dets[16], band[24], rstr[16], fstr[16], rons[12];
            double lam_c = (lam >= 0.0f && lam <= 99.9f) ? (double) lam : 0.0;
            double bw_p  = (nd->bw_frac >= 0.0f && nd->bw_frac <= 9.99f) ? nd->bw_frac * 100.0
                                                                         : 0.0;
            int    nl_c  = (eff_nlam >= 1 && eff_nlam <= 99) ? eff_nlam : 1;
            snprintf(dets, sizeof(dets), "%ux%u", ncam, ncam);
            snprintf(band, sizeof(band), "%.2f/%.0f%%/%dch", lam_c, bw_p, nl_c);
            snprintf(rstr, sizeof(rstr), "%.0f(/%u)", hz, disp_nav);
            fmt_flux_v(flux, fstr, sizeof(fstr));
            snprintf(rons, sizeof(rons), "%.1fe-", ron);

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1,
                         "%-*.*s %-6s %-8s %-13s %-10s %-10s %-6s %-*.*s %s", id_w, id_w, nd->id,
                         kstr, dets, band, rstr, fstr, rons, shm_w, shm_w, nd->out_cam,
                         nd->in_beam);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select wavefront/science sensor");
        }
    }

    /* Section 3: ADC, Optics, Beamsplitters, Coronagraphs & Static WFE */
    if (n_aux > 0)
    {
        char sec[64];
        snprintf(sec, sizeof(sec), "ADC, OPTICS, SPLITTERS, CORO & WFE (%d)", n_aux);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_proc, pal);
        }
        lrow++;
        ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-*s %-8s %-23s %-*s %s", id_w, "ID", "KIND", "MODE / SPEC", bm_w,
                         "IN BEAM", "OUTPUT ARMS / DETAILS");
        }
        lrow++;

        for (uint32_t i = 0; i < app->cfg.n_nodes; i++)
        {
            const cacaosim_node_cfg_t *nd = &app->cfg.nodes[i];
            if (nd->kind != CACAOSIM_NODE_SPLITTER && nd->kind != CACAOSIM_NODE_CORO &&
                nd->kind != CACAOSIM_NODE_WFE && nd->kind != CACAOSIM_NODE_ADC &&
                nd->kind != CACAOSIM_NODE_OPTIC)
            {
                continue;
            }
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            int          sel = (app->sel_item == (int) i + 1);
            cs_tui_rgb_t bg  = sel ? pal->bg_selected : pal->bg_panel;
            cs_fill_rect(&app->scr, x + 1, ry, w - 2, 1, pal->fg_text, bg);

            const char *kstr = (nd->kind == CACAOSIM_NODE_SPLITTER)
                                   ? "SPLITTER"
                                   : (nd->kind == CACAOSIM_NODE_CORO
                                          ? "CORO"
                                          : (nd->kind == CACAOSIM_NODE_ADC
                                                 ? "ADC"
                                                 : (nd->kind == CACAOSIM_NODE_OPTIC ? "OPTIC"
                                                                                    : "WFE")));
            char mstr[36], arms[112];
            if (nd->kind == CACAOSIM_NODE_SPLITTER)
            {
                if (nd->split.mode == CACAOSIM_SPLIT_GRAY)
                {
                    snprintf(mstr, sizeof(mstr), "gray R=%.2f T=%.2f", nd->split.r_gray,
                             nd->split.t_gray);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "dichroic %.2f um", nd->split.lambda_cut);
                }
                snprintf(arms, sizeof(arms), "R:%s  T:%s", nd->out_refl, nd->out_trans);
            }
            else if (nd->kind == CACAOSIM_NODE_CORO)
            {
                static const char *const cm_names[6] = {
                    "lyot_spot", "dimple", "vortex", "4qpm", "custom_mft", "custom_fft"
                };
                const char *cm = (nd->coro.mode >= 0 && nd->coro.mode < 6) ? cm_names[nd->coro.mode]
                                                                           : "coro";
                if (nd->coro.nlambda > 1)
                {
                    snprintf(mstr, sizeof(mstr), "%s %dch %.2fu", cm, nd->coro.nlambda,
                             nd->coro.lambda_um);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "%s %.2fu", cm, nd->coro.lambda_um);
                }
                int  n_masks   = (nd->in_pup_amp[0] != '\0') + (nd->in_pup_pha[0] != '\0') +
                                 (nd->in_fpm_amp[0] != '\0') + (nd->in_fpm_pha[0] != '\0') +
                                 (nd->in_lyot[0] != '\0') + (nd->in_lyot_pha[0] != '\0');
                char ldesc[40] = "";
                if (nd->out_lowfs[0] != '\0')
                {
                    if (nd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL)
                    {
                        snprintf(ldesc, sizeof(ldesc), "lyot_refl");
                    }
                    else
                    {
                        float ap = (nd->coro.lowfs_pup_diam > 0.0f) ? nd->coro.lowfs_pup_diam
                                                                    : 1.0f;
                        snprintf(ldesc, sizeof(ldesc), "fpm_refl ap=%.2fD", ap);
                    }
                }
                if (n_masks > 0 && nd->out_lowfs[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Sci:%s  LOWFS:%s (%s) +%dm", nd->out_beam,
                             nd->out_lowfs, ldesc, n_masks);
                }
                else if (nd->out_lowfs[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Sci:%s  LOWFS:%s (%s)", nd->out_beam,
                             nd->out_lowfs, ldesc);
                }
                else if (n_masks > 0)
                {
                    snprintf(arms, sizeof(arms), "Sci:%s (+%d masks)", nd->out_beam, n_masks);
                }
                else
                {
                    snprintf(arms, sizeof(arms), "Sci:%s", nd->out_beam);
                }
            }
            else if (nd->kind == CACAOSIM_NODE_ADC)
            {
                snprintf(mstr, sizeof(mstr), "%s %s(%s)", cacaosim_adc_preset_name(nd->adc.preset),
                         cacaosim_adc_mode_name(nd->adc.mode),
                         cacaosim_adc_opt_band_name(nd->adc.opt_band));
                if (nd->out_state[0] != '\0')
                {
                    snprintf(arms, sizeof(arms), "Out:%s  State:%s", nd->out_beam, nd->out_state);
                }
                else
                {
                    snprintf(arms, sizeof(arms), "Out:%s", nd->out_beam);
                }
            }
            else if (nd->kind == CACAOSIM_NODE_OPTIC)
            {
                snprintf(mstr, sizeof(mstr), "%s [%s]",
                         cacaosim_optic_preset_name(nd->optic.preset),
                         nd->optic.enabled ? "IN" : "OUT");
                snprintf(arms, sizeof(arms), "Out:%s  %.2fmm %s @%.1fdeg", nd->out_beam,
                         nd->optic.thick1_mm, nd->optic.mat1[0] ? nd->optic.mat1 : "-",
                         nd->optic.aoi1_deg);
            }
            else
            {
                if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f && nd->wfe_rms_nm <= 1.0e-3f)
                {
                    snprintf(mstr, sizeof(mstr), "Z4=%+.0fnm x%.2f [OPD m]", nd->wfe_defocus_nm,
                             nd->wfe_gain);
                }
                else if (fabsf(nd->wfe_defocus_nm) > 1.0e-3f)
                {
                    snprintf(mstr, sizeof(mstr), "%.0f/Z4=%+.0fnm x%.2f", nd->wfe_rms_nm,
                             nd->wfe_defocus_nm, nd->wfe_gain);
                }
                else
                {
                    snprintf(mstr, sizeof(mstr), "%.0fnm x%.2f [OPD m]", nd->wfe_rms_nm,
                             nd->wfe_gain);
                }
                snprintf(arms, sizeof(arms), "Out:%s  SHM:%s", nd->out_beam, nd->in_wfe);
            }

            cs_printf_at(&app->scr, x + 2, ry, w - 4, sel ? pal->fg_bright : pal->fg_text, bg,
                         sel ? CS_ATTR_BOLD : 0u, 1, "%-*.*s %-8s %-23.23s %-*.*s %s", id_w, id_w,
                         nd->id, kstr, mstr, bm_w, bm_w, nd->in_beam, arms);
            cs_tui_add_hit(app, CS_HIT_ELEM_ROW, (int) i + 1, x + 1, ry, w - 2, 1,
                           "Click to select splitter / coronagraph / optic / ADC / static WFE");
        }
    }

    /* Section 4: Polychromatic Optical Beams & Flux Budget (fills lower viewport usefully) */
    if (n_beams > 0)
    {
        char sec[56];
        snprintf(sec, sizeof(sec), "OPTICAL BEAMS & SPECTRA (%d)", n_beams);
        int ry = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            draw_section_rule(app, x, ry, w, sec, pal->fg_title, pal);
        }
        lrow++;

        float src_tot = cacaosim_spec_total(&app->ctx.beams[0].spec);
        int   sp_w    = two_bcol ? 20 : 32;
        int   cw      = two_bcol ? ((w - 6) / 2) : (w - 4);
        ry            = top + (lrow - app->table_scroll);
        if (ry >= top && ry < bot)
        {
            for (int col = 0; col < (two_bcol ? 2 : 1); col++)
            {
                int cx = x + 2 + col * (cw + 2);
                cs_printf_at(&app->scr, cx, ry, cw, pal->fg_dim, pal->bg_panel, 0u, 1,
                             "%-14s %-*s %-5s %-8s %s", "BEAM", sp_w, "0.4..2.4 um", "LAM",
                             "FLUX/s", "TPUT");
            }
        }
        lrow++;

        for (int r = 0; r < beam_rows; r++)
        {
            ry = top + (lrow - app->table_scroll);
            lrow++;
            if (ry < top || ry >= bot)
            {
                continue;
            }
            for (int col = 0; col < (two_bcol ? 2 : 1); col++)
            {
                int bi = two_bcol ? (r + col * beam_rows) : r;
                if (bi >= n_beams)
                {
                    continue;
                }
                const cacaosim_beam_slot_t *bs = &app->ctx.beams[bi];
                int                         cx = x + 2 + col * (cw + 2);
                float                       bt = cacaosim_spec_total(&bs->spec);
                float                       pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;
                char                        fl[16];
                fmt_flux_v(bt, fl, sizeof(fl));
                cs_printf_at(&app->scr, cx, ry, 14, pal->fg_stream, pal->bg_panel, CS_ATTR_BOLD, 1,
                             "%-14.14s", bs->name);
                cs_draw_spectrum32(&app->scr, cx + 15, ry, sp_w, &bs->spec, app->opts.theme,
                                   pal->bg_panel);
                cs_printf_at(&app->scr, cx + 16 + sp_w, ry, cw - 16 - sp_w, pal->fg_text,
                             pal->bg_panel, 0u, 1, "%.2f  %-8s %5.1f%%",
                             cs_tui_spec_mean_lambda(&bs->spec), fl, pc);
            }
        }
    }
}

/* ── F5:STATUS — Live MILK_SHM_DIR Streams, FPS Units & Deployment ────────── */

void cs_render_view_status(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    /* Adapt top/bottom split to actual stream vs FPS/log row counts to minimize empty voids */
    int want_top = app->shm.n_streams + 4;
    int want_bot = ((app->shm.n_fps > app->n_logs ? app->shm.n_fps : app->n_logs) + 4);
    if (want_bot < 6)
    {
        want_bot = 6;
    }
    if (want_bot > (h * 45) / 100)
    {
        want_bot = (h * 45) / 100;
    }
    int top_h = h - want_bot;
    if (want_top < top_h && want_top >= 8)
    {
        /* Avoid excessive blank space in top pane when stream count is small */
        int spare = top_h - want_top;
        top_h     = want_top + spare / 3;
    }
    if (top_h < 7)
    {
        top_h = 7;
    }
    if (top_h > h - 6)
    {
        top_h = h - 6;
    }
    int bot_h = h - top_h;

    char sbadge[96];
    snprintf(sbadge, sizeof(sbadge), "MILK_SHM_DIR: %.78s", app->shm.shm_dir);
    cs_draw_box(&app->scr, x, y, w, top_h, 1, "LIVE SHARED-MEMORY STREAMS & DEPLOYMENT", sbadge,
                pal->fg_border_focus, pal->fg_title, pal->fg_stream, pal->bg_panel);

    /* Action buttons row directly above header (no wasted blank separator row) */
    int bx = x + 2;
    int by = y + 1;
    bx += view_btn(app, bx, by, "[f:Deploy Fused]", CS_HIT_ACT_DEPLOY_F, 0, pal->fg_active,
                   pal->bg_panel_alt, "Deploy & run single-process htsim DAG [f]") +
          1;
    bx += view_btn(app, bx, by, "[M:Deploy Modular]", CS_HIT_ACT_DEPLOY_M, 0, pal->fg_stream,
                   pal->bg_panel_alt, "Deploy separate per-element FPS units [M]") +
          1;
    bx += view_btn(app, bx, by, "[S:Stop Bench]", CS_HIT_ACT_STOP, 0, pal->fg_error,
                   pal->bg_panel_alt, "Stop running cacaosim / atmturb processes [S]") +
          1;
    bx += view_btn(app, bx, by, "[g:Init Pupil+WFE]", CS_HIT_ACT_MKPUP, 0, pal->fg_fps,
                   pal->bg_panel_alt,
                   "Initialize entrance pupil & static WFE [m] SHM maps [g]") +
          1;
    {
        char at_lbl[32];
        snprintf(at_lbl, sizeof(at_lbl), "[t:AtmTurb %s %.2f\"]",
                 app->opts.with_atmturb ? "ON" : "OFF", app->opts.seeing_arcsec);
        view_btn(app, bx, by, at_lbl, CS_HIT_ACT_ATMTURB, 0,
                 app->opts.with_atmturb ? pal->fg_accent : pal->fg_muted, pal->bg_panel_alt,
                 "Toggle atmospheric turbulence launch on next deploy [t]");
    }

    int s_rows = top_h - 4;
    if (app->status_scroll > app->shm.n_streams - s_rows)
    {
        app->status_scroll = app->shm.n_streams - s_rows;
    }
    if (app->status_scroll < 0)
    {
        app->status_scroll = 0;
    }

    cs_printf_at(&app->scr, x + 2, y + 2, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                 "%-18s %-10s %-13s %-13s %-5s %-11s %-9s %-7s %s", "STREAM", "ROLE", "OWNER",
                 "DIMENSIONS", "DTYPE", "CNT0", "RATE [Hz]", "PID", "STATE");

    /* Render expected & discovered ImageStreamIO streams color-coded by update activity */
    for (int r = 0; r < s_rows; r++)
    {
        int i = app->status_scroll + r;
        if (i >= app->shm.n_streams)
        {
            break;
        }
        const cs_mon_stream_t *s  = &app->shm.streams[i];
        int                    ry = y + 3 + r;
        if (!s->exists)
        {
            cs_printf_at(&app->scr, x + 2, ry, w - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                         "%-18.18s %-10.10s %-13.13s %-13s %-5s %-11s %-9s %-7s OFFLINE", s->name,
                         s->role, s->owner, "-", "-", "-", "-", "-");
            continue;
        }
        char dims[24], pids[16], hzs[16];
        if (s->naxis >= 3 && s->size[2] > 1u)
        {
            snprintf(dims, sizeof(dims), "%ux%ux%u", s->size[0], s->size[1], s->size[2]);
        }
        else if (s->naxis == 2)
        {
            snprintf(dims, sizeof(dims), "%ux%u", s->size[0], s->size[1]);
        }
        else
        {
            snprintf(dims, sizeof(dims), "%u", s->size[0]);
        }
        snprintf(pids, sizeof(pids), "%d", (int) s->writer_pid);
        snprintf(hzs, sizeof(hzs), "%.1f", s->hz);

        cs_tui_rgb_t sfg = (s->hz > 0.5) ? pal->fg_active
                                         : (s->alive ? pal->fg_stream : pal->fg_text);
        cs_printf_at(&app->scr, x + 2, ry, w - 4, sfg, pal->bg_panel,
                     (s->hz > 0.5) ? CS_ATTR_BOLD : 0u, 1,
                     "%-18.18s %-10.10s %-13.13s %-13s %-5s %-11llu %-9s %-7s %s", s->name,
                     s->role, s->owner, dims, shm_dtype_label(s->datatype),
                     (unsigned long long) s->cnt0, hzs, pids,
                     (s->hz > 0.5) ? "STREAMING" : (s->alive ? "READY" : "STATIC"));
    }

    /* Bottom split: Left = Active FPS Units, Right = Activity Log */
    int fy  = y + top_h;
    int fw  = (w * 46) / 100;
    int lw2 = w - fw;
    cs_draw_box(&app->scr, x, fy, fw, bot_h, 0, "ACTIVE MILK FPS UNITS", NULL, pal->fg_border,
                pal->fg_title, pal->fg_muted, pal->bg_panel);
    cs_printf_at(&app->scr, x + 2, fy + 1, fw - 4, pal->fg_dim, pal->bg_panel, 0u, 1,
                 "%-18s %-7s %-7s %-8s %s", "FPS NAME", "CONF", "RUN PID", "STATE", "TELEMETRY");

    int f_rows = bot_h - 3;
    if (app->shm.n_fps == 0 && f_rows > 0)
    {
        cs_put_str(&app->scr, x + 2, fy + 2, fw - 4, "(no csim_* / atmturb .fps.shm active)",
                   pal->fg_dim, pal->bg_panel, 0u, 1);
    }
    for (int i = 0; i < app->shm.n_fps && i < f_rows; i++)
    {
        const cs_mon_fps_t *f       = &app->shm.fps[i];
        char                tel[32] = "";
        if (f->has_strehl)
        {
            snprintf(tel, sizeof(tel), "SR=%.3f (inst %.3f)", f->strehl_ave, f->strehl_inst);
        }
        cs_printf_at(&app->scr, x + 2, fy + 2 + i, fw - 4,
                     f->run_alive ? pal->fg_active : pal->fg_muted, pal->bg_panel,
                     f->run_alive ? CS_ATTR_BOLD : 0u, 1, "%-18.18s %-7d %-7d %-8s %s", f->name,
                     (int) f->conf_pid, (int) f->run_pid, f->run_alive ? "RUNNING" : "IDLE", tel);
    }

    /* Auto-tail the most recent l_rows entries from the timestamped ring buffer */
    cs_draw_box(&app->scr, x + fw, fy, lw2, bot_h, 0, "ACTIVITY & DEPLOYMENT LOG", NULL,
                pal->fg_border, pal->fg_title, pal->fg_muted, pal->bg_panel);
    int l_rows = bot_h - 2;
    int start  = (app->n_logs > l_rows) ? (app->n_logs - l_rows) : 0;
    for (int i = 0; i < l_rows && (start + i) < app->n_logs; i++)
    {
        cs_printf_at(&app->scr, x + fw + 2, fy + 1 + i, lw2 - 4, pal->fg_text, pal->bg_panel, 0u, 1,
                     "%s", app->logs[start + i]);
    }
}

/* ── F6:SOURCE — Live Formatted .bench INI/TOML Preview ───────────────────── */

static void render_source_line(
    cs_tui_app_t       *app,
    const cs_tui_pal_t *pal,
    int                 cx,
    int                 ry,
    int                 cw,
    int                 lineno,
    const char         *line,
    size_t              llen)
{
    char lbuf[256];
    if (llen >= sizeof(lbuf))
    {
        llen = sizeof(lbuf) - 1u;
    }
    memcpy(lbuf, line, llen);
    lbuf[llen] = '\0';

    cs_printf_at(&app->scr, cx, ry, 4, pal->fg_dim, pal->bg_panel, 0u, 1, "%3d ", lineno + 1);
    int rem = cw - 4;
    if (rem <= 0)
    {
        return;
    }
    if (lbuf[0] == '#')
    {
        cs_put_str(&app->scr, cx + 4, ry, rem, lbuf, pal->fg_dim, pal->bg_panel, 0u, 1);
    }
    else if (lbuf[0] == '[')
    {
        cs_put_str(&app->scr, cx + 4, ry, rem, lbuf, pal->fg_accent, pal->bg_panel, CS_ATTR_BOLD,
                   1);
    }
    else
    {
        char *eq = strchr(lbuf, '=');
        if (eq != NULL)
        {
            *eq    = '\0';
            int kw = cs_put_str(&app->scr, cx + 4, ry, (rem < 22) ? rem : 22, lbuf, pal->fg_fps,
                                pal->bg_panel, 0u, 1);
            if (kw + 1 < rem)
            {
                cs_put_str(&app->scr, cx + 4 + kw, ry, 1, "=", pal->fg_muted, pal->bg_panel, 0u, 1);
                cs_put_str(&app->scr, cx + 5 + kw, ry, rem - kw - 1, eq + 1, pal->fg_stream,
                           pal->bg_panel, 0u, 1);
            }
        }
        else
        {
            cs_put_str(&app->scr, cx + 4, ry, rem, lbuf, pal->fg_text, pal->bg_panel, 0u, 1);
        }
    }
}

void cs_render_view_source(cs_tui_app_t *app, int x, int y, int w, int h)
{
    const cs_tui_pal_t *pal = cs_tui_get_palette(app->opts.theme);
    cs_draw_box(&app->scr, x, y, w, h, 1, ".bench SOURCE PREVIEW", "Up/Down/PgUp/PgDn",
                pal->fg_border_focus, pal->fg_title, pal->fg_muted, pal->bg_panel);

    /* Embed Save / $EDITOR pills in top border to reclaim an entire interior line */
    int bx = x + 26;
    if (bx + 26 < x + w - 20)
    {
        bx += view_btn(app, bx, y, "[s:Save]", CS_HIT_ACT_SAVE, 0, pal->fg_active,
                       pal->bg_panel_alt, "Save formatted .bench configuration to disk [s]") +
              1;
        view_btn(app, bx, y, "[e:$EDITOR]", CS_HIT_ACT_EDITOR, 0, pal->fg_accent, pal->bg_panel_alt,
                 "Save and edit .bench text directly in $VISUAL / $EDITOR [e]");
    }

    int need = cacaosim_bench_format_str(&app->cfg, NULL, 0u);
    if (need <= 0)
    {
        return;
    }
    char *src = (char *) malloc((size_t) need + 2u);
    if (src == NULL)
    {
        return;
    }
    cacaosim_bench_format_str(&app->cfg, src, (size_t) need + 2u);

    /* Index line starts for fast O(1) 1- or 2-column viewport slicing */
    int          total_lines = 0;
    const char  *ptrs[2048];
    size_t       lens[2048];
    const char  *cur = src;
    while (*cur != '\0' && total_lines < 2048)
    {
        const char *nl      = strchr(cur, '\n');
        ptrs[total_lines]   = cur;
        lens[total_lines]   = (nl != NULL) ? (size_t) (nl - cur) : strlen(cur);
        total_lines++;
        if (nl == NULL)
        {
            break;
        }
        cur = nl + 1;
    }

    int view_rows = h - 2;
    int two_col   = (w >= 116 && total_lines > view_rows);
    int page_cap  = two_col ? (view_rows * 2) : view_rows;
    if (app->source_scroll > total_lines - page_cap)
    {
        app->source_scroll = total_lines - page_cap;
    }
    if (app->source_scroll < 0)
    {
        app->source_scroll = 0;
    }

    if (two_col)
    {
        int col_w = (w - 5) / 2;
        int sep_x = x + 2 + col_w;
        const char *vt = app->scr.ascii_only ? "|" : "\xe2\x94\x82";
        for (int r = 0; r < view_rows; r++)
        {
            int ry = y + 1 + r;
            cs_put_cell(&app->scr, sep_x, ry, vt, pal->fg_border, pal->bg_panel, 0u, 1);
            int l0 = app->source_scroll + r;
            int l1 = app->source_scroll + view_rows + r;
            if (l0 < total_lines)
            {
                render_source_line(app, pal, x + 1, ry, col_w, l0, ptrs[l0], lens[l0]);
            }
            if (l1 < total_lines)
            {
                render_source_line(app, pal, sep_x + 2, ry, w - (sep_x + 2 - x) - 1, l1, ptrs[l1],
                                   lens[l1]);
            }
        }
    }
    else
    {
        for (int r = 0; r < view_rows; r++)
        {
            int li = app->source_scroll + r;
            if (li >= total_lines)
            {
                break;
            }
            render_source_line(app, pal, x + 2, y + 1 + r, w - 4, li, ptrs[li], lens[li]);
        }
    }

    free(src);
}
