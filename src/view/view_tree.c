// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_tree.c
 * @brief   Recursive optical path and beam-splitting schematic renderer for `cacaosim-bench-view`
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "view/view_internal.h"

/**
 * render_sensor_inline() - Format a terminal WFS or science camera leaf node onto @sb
 * @sb:  Target stack string buffer (non-NULL)
 * @ev:  Active rendering environment (non-NULL)
 * @ctx: Analyzed optical bench context providing master_hz (non-NULL)
 * @nd:  Sensor node instance (PYRWFS, SHWFS, ZWFS, or FPCAM; non-NULL)
 *
 * Role: Composes the compact single-line summary for leaf detector nodes at the end of optical
 * branches in Panel 2: icon + soft pill + node ID + geometry (NxNsub or NxN pix) + wavelength +
 * decimated frame rate ("Hz(/navg)") + integrated photons/frame + output SHM stream + reg badge.
 *
 * Rationale: Placing geometry, wavelength color, frame-rate decimation factor (/navg), integrated
 * photon count per exposure, and live output stream name inline at each branch tip lets the reader
 * trace an entire multi-rate photon budget directly on the 2D schematic without cross-referencing
 * Panel 3 tables.
 */
static void render_sensor_inline(
    sbuf_t                      *sb,
    const view_env_t            *ev,
    const cacaosim_bench_ctx_t  *ctx,
    const cacaosim_bench_node_t *nd)
{
    const char *sep  = ev->ascii ? " | " : " │ ";
    const char *arr  = ev->ascii ? " --> " : " ──▶ ";
    float       m_hz = (ctx->eff_master_hz > 0.1f) ? ctx->eff_master_hz : ctx->cfg.master_hz;
    float       hz   = (nd->eff_navg > 0) ? (m_hz / (float) nd->eff_navg) : 0.0f;

    /* Select sensor-class glyph and semantic accent color (green=zonal/slope WFS, purple=ZWFS,
     * gold=focal-plane science camera) */
    if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
    {
        sb_fg(sb, ev->lvl, ev->pal->fg_active);
        sb_puts(sb, ev->ascii ? "# " : "▣ ");
        sb_soft_pill(sb, ev->lvl, ev->pal->bg_panel, ev->pal->fg_active, "PYRWFS");
    }
    else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
    {
        sb_fg(sb, ev->lvl, ev->pal->fg_active);
        sb_puts(sb, ev->ascii ? "+ " : "⊞ ");
        sb_soft_pill(sb, ev->lvl, ev->pal->bg_panel, ev->pal->fg_active, "SHWFS");
    }
    else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
    {
        sb_fg(sb, ev->lvl, ev->pal->fg_proc);
        sb_puts(sb, ev->ascii ? "o " : "◉ ");
        sb_soft_pill(sb, ev->lvl, ev->pal->bg_panel, ev->pal->fg_proc, "ZWFS");
    }
    else
    {
        sb_fg(sb, ev->lvl, ev->pal->fg_accent);
        sb_puts(sb, ev->ascii ? "* " : "◆ ");
        sb_soft_pill(sb, ev->lvl, ev->pal->bg_panel, ev->pal->fg_accent, "FPCAM");
    }

    sb_puts(sb, " ");
    sb_bold(sb, ev->lvl);
    sb_fg(sb, ev->lvl, ev->pal->fg_bright);
    sb_printf(sb, "%-8s", nd->cfg.id);
    sb_rst(sb, ev->lvl);

    sb_fg(sb, ev->lvl, ev->pal->fg_text);
    if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
    {
        sb_printf(sb, " %dx%dsub", nd->cfg.shwfs.n_sub, nd->cfg.shwfs.n_sub);
    }
    else
    {
        sb_printf(sb, " %ux%u", nd->ncam, nd->ncam);
    }
    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_puts(sb, sep);
    sb_fg(sb, ev->lvl, lambda_color(ev, nd->eff_lambda_um));
    sb_printf(sb, "%.2fum", nd->eff_lambda_um);
    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_puts(sb, sep);
    sb_fg(sb, ev->lvl, ev->pal->fg_text);
    if (nd->eff_navg > 1u)
    {
        sb_printf(sb, "%.0fHz(/%u)", hz, nd->eff_navg);
    }
    else
    {
        sb_printf(sb, "%.0fHz", hz);
    }
    sb_fg(sb, ev->lvl, ev->pal->fg_dim);
    sb_puts(sb, sep);
    sb_fg(sb, ev->lvl, ev->pal->fg_muted);
    sb_printf(sb, "%.2e ph", nd->eff_flux_ph);

    sb_fg(sb, ev->lvl, ev->pal->fg_conn);
    sb_puts(sb, arr);
    sb_stream_tag(sb, ev, nd->cfg.out_cam);
    sb_reg_badge(sb, ev, &nd->cfg.reg);
}

/**
 * render_beam_subtree() - Recursively render the 2D optical path & light-splitting tree from @b_idx
 * @ev:           Active rendering environment (non-NULL)
 * @ctx:          Analyzed optical bench context containing beams[] and sorted nodes[] (non-NULL)
 * @b_idx:        Current optical beam index in ctx->beams[] ([0..ctx->n_beams-1])
 * @prefix:       Accumulated left-margin indentation and vertical tree guide bars ("|     ")
 * @src_tot:      Entrance beam integrated photon flux [ph/s] for throughput percentage scaling
 * @src_peak:     Entrance beam peak spectral bin flux [ph/s/bin] for sparkline vertical scaling
 * @visited_beam: Per-beam recursion guard bitmap [CACAOSIM_BENCH_MAX_BEAMS] preventing cycles
 * @depth:        Current recursion depth (hard-capped at 24 levels as a defensive bound)
 *
 * Role: Core layout algorithm for Panel 2 ("OPTICAL PATH & LIGHT-SPLITTING SCHEMATIC"). Discovers
 * all downstream nodes consuming @b_idx and dispatches across four optical topology idioms:
 *   - Unterminated beam (0 consumers): emits a dimmed leaf warning so dangling beams stand out.
 *   - Case 1 / 1b (Single inline DM, TTM, or static WFE): renders the element directly along the
 *     current vertical optical axis WITHOUT adding horizontal indentation, then recurses onto
 *     nd->out_idx using the unchanged @prefix.
 *   - Case 2 (Single Beamsplitter): renders the SPLITTER header, then branches laterally into
 *     reflected ("refl") and transmitted ("trans") arms with photon-share %, 24-bin spectral
 *     sparklines, and child continuation prefixes (vertical bar for non-last arms, spaces for
 *     last).
 *   - Case 3 (Single Coronagraph): renders the CORO header and optional custom FITS/SHM mask row,
 *     then branches into the optional reflective LOWFS pickoff arm ("lowfs(FPM)" or "lowfs(Lyot)")
 *     and the post-Lyot science arm ("lyot").
 *   - Case 4 (Leaf WFS/FPCAM sensors or multi-consumer fanout): emits terminal sensor summaries
 *     via render_sensor_inline() or general fanout branches.
 *
 * Rationale: Naive generic tree printers indent on every hop, causing a 4-element serial optical
 * train (TTM -> Woofer -> WFE -> Tweeter) to Stair-Step diagonally across the screen and exhaust
 * terminal width before reaching the first dichroic. Keeping 1-in/1-out pupil-plane relays
 * collinear on the vertical optical axis while indenting strictly at physical beam-splitting
 * junctions mirrors how optical engineers draw bench schematics and preserves horizontal room for
 * multi-stage cascaded AO branches.
 */
void render_beam_subtree(
    const view_env_t           *ev,
    const cacaosim_bench_ctx_t *ctx,
    int                         b_idx,
    const char                 *prefix,
    float                       src_tot,
    float                       src_peak,
    uint8_t                    *visited_beam,
    int                         depth)
{
    /* Defensive bounds & cycle guard (cacaosim_bench_analyze() enforces DAG acyclicity, but
     * guarding visited_beam[] and depth <= 24 makes the renderer safe on synthetic contexts) */
    if (b_idx < 0 || (uint32_t) b_idx >= ctx->n_beams || depth > 24 || visited_beam[b_idx])
    {
        return;
    }
    visited_beam[b_idx] = 1;

    /* Collect all optical nodes whose primary input is connected to beam @b_idx */
    int consumers[CACAOSIM_BENCH_MAX_NODES];
    int n_cons = 0;
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        if (ctx->nodes[i].in_idx == b_idx)
        {
            consumers[n_cons++] = (int) i;
        }
    }

    const char *vbar = ev->ascii ? "|" : "│";
    const char *darr = ev->ascii ? "v" : "▼";
    const char *larr = ev->ascii ? "<-- " : "◀── ";

    /* Dangling optical arm with no downstream WFS, camera, or relay element */
    if (n_cons == 0)
    {
        sbuf_t row;
        sb_init(&row);
        sb_fg(&row, ev->lvl, ev->pal->fg_conn);
        sb_puts(&row, prefix);
        sb_puts(&row, ev->ascii ? "`--> " : "└──▶ ");
        sb_fg(&row, ev->lvl, ev->pal->fg_dim);
        sb_puts(&row, "(unterminated beam)");
        panel_row(ev, ev->pal->fg_conn, row.data);
        return;
    }

    /* If a beam feeds >=1 leaf monitor sensors plus exactly ONE downstream relay/splitter/ADC/
     * coro node, render the leaf sensors as side taps and let the primary optical trunk continue
     * vertically into Cases 1..3 without losing depth or collapsing downstream branches! */
    if (n_cons > 1)
    {
        int n_non_leaf = 0;
        int main_cons  = -1;
        for (int c = 0; c < n_cons; c++)
        {
            cacaosim_node_kind_t k = ctx->nodes[consumers[c]].cfg.kind;
            if (k < CACAOSIM_NODE_PYRWFS || k > CACAOSIM_NODE_FPCAM)
            {
                n_non_leaf++;
                main_cons = consumers[c];
            }
        }
        if (n_non_leaf == 1 && main_cons >= 0)
        {
            for (int c = 0; c < n_cons; c++)
            {
                if (consumers[c] == main_cons)
                {
                    continue;
                }
                const cacaosim_bench_node_t *nd = &ctx->nodes[consumers[c]];
                sbuf_t                       line;
                sb_init(&line);
                sb_fg(&line, ev->lvl, ev->pal->fg_conn);
                sb_puts(&line, prefix);
                sb_puts(&line, ev->ascii ? "|--> " : "├──▶ ");
                render_sensor_inline(&line, ev, ctx, nd);
                panel_row(ev, ev->pal->fg_conn, line.data);
            }
            consumers[0] = main_cons;
            n_cons       = 1;
        }
    }

    /* Case 1: Single inline DM or TTM -> keep vertical optical axis unindented so serial
     * TTM + Woofer + Tweeter chains flow straight down the same column */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_DM)
    {
        const cacaosim_bench_node_t *nd    = &ctx->nodes[consumers[0]];
        int                          is_tt = (nd->cfg.dm.dm_mode == 1);
        const char                  *sep   = ev->ascii ? " | " : " │ ";
        const char                  *pm    = ev->ascii ? "+/-" : "±";

        sbuf_t line;
        sb_init(&line);
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, prefix);
        sb_puts(&line, darr);
        sb_puts(&line, " ");
        sb_soft_pill(&line, ev->lvl, ev->pal->bg_panel,
                     is_tt ? ev->pal->fg_proc : ev->pal->fg_fps, is_tt ? "TTM" : "DM");
        sb_puts(&line, " ");
        sb_bold(&line, ev->lvl);
        sb_fg(&line, ev->lvl, ev->pal->fg_bright);
        sb_printf(&line, "%-11s", nd->cfg.id);
        sb_rst(&line, ev->lvl);

        sb_fg(&line, ev->lvl, ev->pal->fg_text);
        if (is_tt)
        {
            sb_puts(&line, " 2-axis tip-tilt");
        }
        else
        {
            sb_printf(&line, " %ux%u act", nd->cfg.dm.nact_x, nd->cfg.dm.nact_y);
        }
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_text);
        sb_printf(&line, "%s%.1fum", pm, nd->cfg.dm.max_stroke);
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_muted);
        if (nd->cfg.dm.dyn_mode == 1)
        {
            sb_printf(&line, "tau=%.0fus d=%.1ffr", nd->cfg.dm.tau_sec * 1.0e6f,
                      nd->cfg.dm.delay_frames);
        }
        else if (nd->cfg.dm.dyn_mode == 2)
        {
            sb_printf(&line, "f0=%.0fHz d=%.1ffr", nd->cfg.dm.f0_hz, nd->cfg.dm.delay_frames);
        }
        else if (nd->cfg.dm.dyn_mode == 3)
        {
            sb_printf(&line, "plate %.0fHz c=%.0fm/s", nd->cfg.dm.f0_hz, nd->cfg.dm.wave_c_ms);
        }
        else
        {
            sb_printf(&line, "instant d=%.1ffr", nd->cfg.dm.delay_frames);
        }

        /* Show closed-loop actuator command stream injection from the right ("<-- dmXXdisp") */
        sb_puts(&line, "  ");
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, larr);
        sb_stream_tag(&line, ev, nd->cfg.in_cmd);
        sb_reg_badge(&line, ev, &nd->cfg.reg);
        panel_row(ev, ev->pal->fg_conn, line.data);

        if (nd->out_idx >= 0)
        {
            float bt = cacaosim_spec_total(&ctx->beams[nd->out_idx].spec);
            float pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t bl;
            sb_init(&bl);
            sb_fg(&bl, ev->lvl, ev->pal->fg_conn);
            sb_puts(&bl, prefix);
            sb_puts(&bl, vbar);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, "   beam ");
            sb_fg(&bl, ev->lvl, ev->pal->fg_accent);
            sb_puts(&bl, ctx->beams[nd->out_idx].name);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, " (%.1f%%, %.2e ph/s)", pc, bt);
            panel_row(ev, ev->pal->fg_conn, bl.data);

            render_beam_subtree(ev, ctx, nd->out_idx, prefix, src_tot, src_peak, visited_beam,
                                depth + 1);
        }
        return;
    }

    /* Case 1b: Single inline Static Wavefront Error [OPD m] -> keep vertical axis unindented */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_WFE)
    {
        const cacaosim_bench_node_t *nd  = &ctx->nodes[consumers[0]];
        const char                  *sep = ev->ascii ? " | " : " │ ";

        sbuf_t line;
        sb_init(&line);
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, prefix);
        sb_puts(&line, darr);
        sb_puts(&line, " ");
        sb_soft_pill(&line, ev->lvl, ev->pal->bg_panel, ev->pal->fg_warn, "WFE");
        sb_puts(&line, " ");
        sb_bold(&line, ev->lvl);
        sb_fg(&line, ev->lvl, ev->pal->fg_bright);
        sb_printf(&line, "%-11s", nd->cfg.id);
        sb_rst(&line, ev->lvl);

        sb_fg(&line, ev->lvl, ev->pal->fg_text);
        sb_printf(&line, " static OPD [m]");
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_text);
        if (fabsf(nd->cfg.wfe_defocus_nm) > 1.0e-3f && nd->cfg.wfe_rms_nm <= 1.0e-3f)
        {
            sb_printf(&line, "Z4=%+.0fnm", nd->cfg.wfe_defocus_nm);
        }
        else if (fabsf(nd->cfg.wfe_defocus_nm) > 1.0e-3f)
        {
            sb_printf(&line, "rms=%.0fnm Z4=%+.0fnm", nd->cfg.wfe_rms_nm, nd->cfg.wfe_defocus_nm);
        }
        else
        {
            sb_printf(&line, "rms=%.0fnm", nd->cfg.wfe_rms_nm);
        }
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_muted);
        sb_printf(&line, "gain=%.2f T=%.0f%%", nd->cfg.wfe_gain, 100.0f * nd->cfg.tput);

        sb_puts(&line, "  ");
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, larr);
        sb_stream_tag(&line, ev, nd->cfg.in_wfe);
        sb_reg_badge(&line, ev, &nd->cfg.reg);
        panel_row(ev, ev->pal->fg_conn, line.data);

        if (nd->out_idx >= 0)
        {
            float bt = cacaosim_spec_total(&ctx->beams[nd->out_idx].spec);
            float pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t bl;
            sb_init(&bl);
            sb_fg(&bl, ev->lvl, ev->pal->fg_conn);
            sb_puts(&bl, prefix);
            sb_puts(&bl, vbar);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, "   beam ");
            sb_fg(&bl, ev->lvl, ev->pal->fg_accent);
            sb_puts(&bl, ctx->beams[nd->out_idx].name);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, " (%.1f%%, %.2e ph/s)", pc, bt);
            panel_row(ev, ev->pal->fg_conn, bl.data);

            render_beam_subtree(ev, ctx, nd->out_idx, prefix, src_tot, src_peak, visited_beam,
                                depth + 1);
        }
        return;
    }

    /* Case 1c: Single inline Atmospheric Dispersion Compensator (ADC) -> keep vertical axis */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_ADC)
    {
        const cacaosim_bench_node_t *nd  = &ctx->nodes[consumers[0]];
        const char                  *sep = ev->ascii ? " | " : " │ ";

        sbuf_t line;
        sb_init(&line);
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, prefix);
        sb_puts(&line, darr);
        sb_puts(&line, " ");
        sb_soft_pill(&line, ev->lvl, ev->pal->bg_panel, ev->pal->fg_stream, "ADC");
        sb_puts(&line, " ");
        sb_bold(&line, ev->lvl);
        sb_fg(&line, ev->lvl, ev->pal->fg_bright);
        sb_printf(&line, "%-11s", nd->cfg.id);
        sb_rst(&line, ev->lvl);

        sb_fg(&line, ev->lvl, ev->pal->fg_text);
        sb_printf(&line, " %s (%s/%s)", cacaosim_adc_preset_name(nd->cfg.adc.preset),
                  cacaosim_adc_mode_name(nd->cfg.adc.mode),
                  cacaosim_adc_opt_band_name(nd->cfg.adc.opt_band));
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_muted);
        sb_printf(&line, "z=%.1fdeg psi=%.1fdeg res(H)=%.2fmas",
                  ctx->cfg.atm_disp.zenith_deg, nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_PSI],
                  nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_RES_H]);
        if (nd->cfg.out_state[0] != '\0')
        {
            sb_puts(&line, "  ");
            sb_fg(&line, ev->lvl, ev->pal->fg_conn);
            sb_puts(&line, ev->ascii ? "--> " : "──▶ ");
            sb_stream_tag(&line, ev, nd->cfg.out_state);
        }
        panel_row(ev, ev->pal->fg_conn, line.data);

        if (nd->out_idx >= 0)
        {
            float bt = cacaosim_spec_total(&ctx->beams[nd->out_idx].spec);
            float pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t bl;
            sb_init(&bl);
            sb_fg(&bl, ev->lvl, ev->pal->fg_conn);
            sb_puts(&bl, prefix);
            sb_puts(&bl, vbar);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, "   beam ");
            sb_fg(&bl, ev->lvl, ev->pal->fg_accent);
            sb_puts(&bl, ctx->beams[nd->out_idx].name);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, " (%.1f%%, %.2e ph/s)", pc, bt);
            panel_row(ev, ev->pal->fg_conn, bl.data);

            render_beam_subtree(ev, ctx, nd->out_idx, prefix, src_tot, src_peak, visited_beam,
                                depth + 1);
        }
        return;
    }

    /* Case 1d: Single inline Transmissive Optical Element (OPTIC) -> keep vertical axis */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_OPTIC)
    {
        const cacaosim_bench_node_t *nd  = &ctx->nodes[consumers[0]];
        const char                  *sep = ev->ascii ? " | " : " │ ";

        sbuf_t line;
        sb_init(&line);
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, prefix);
        sb_puts(&line, darr);
        sb_puts(&line, " ");
        sb_soft_pill(&line, ev->lvl, ev->pal->bg_panel,
                     nd->cfg.optic.enabled ? ev->pal->fg_proc : ev->pal->fg_dim, "OPTIC");
        sb_puts(&line, " ");
        sb_bold(&line, ev->lvl);
        sb_fg(&line, ev->lvl,
              nd->cfg.optic.enabled ? ev->pal->fg_bright : ev->pal->fg_dim);
        sb_printf(&line, "%-13s", nd->cfg.id);
        sb_rst(&line, ev->lvl);

        sb_fg(&line, ev->lvl, nd->cfg.optic.enabled ? ev->pal->fg_text : ev->pal->fg_dim);
        sb_printf(&line, " %s [%s]", cacaosim_optic_preset_name(nd->cfg.optic.preset),
                  nd->cfg.optic.enabled ? "IN" : "OUT");
        sb_fg(&line, ev->lvl, ev->pal->fg_dim);
        sb_puts(&line, sep);
        sb_fg(&line, ev->lvl, ev->pal->fg_muted);
        if (nd->cfg.optic.enabled)
        {
            double sp_mas =
                cacaosim_disp_band_span_mas(&nd->optic_ctx.cached_optic_disp, 0.75, 1.65);
            double z4_nm =
                cacaosim_disp_zern_span_nm(&nd->optic_ctx.cached_optic_disp, 0, 0.75, 1.65);
            double z6_nm =
                cacaosim_disp_zern_span_nm(&nd->optic_ctx.cached_optic_disp, 1, 0.75, 1.65);
            sb_printf(&line, "%.2fmm %s @%.1fdeg  0.75-1.65u: %.1fmas Z4=%.1fnm Z6=%.1fnm",
                      nd->cfg.optic.thick1_mm,
                      nd->cfg.optic.mat1[0] ? nd->cfg.optic.mat1 : "-", nd->cfg.optic.aoi1_deg,
                      sp_mas, z4_nm, z6_nm);
        }
        else
        {
            sb_printf(&line, "retracted / bypass (T=100%%, 0 disp)");
        }
        panel_row(ev, ev->pal->fg_conn, line.data);

        if (nd->out_idx >= 0)
        {
            float bt = cacaosim_spec_total(&ctx->beams[nd->out_idx].spec);
            float pc = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t bl;
            sb_init(&bl);
            sb_fg(&bl, ev->lvl, ev->pal->fg_conn);
            sb_puts(&bl, prefix);
            sb_puts(&bl, vbar);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, "   beam ");
            sb_fg(&bl, ev->lvl, ev->pal->fg_accent);
            sb_puts(&bl, ctx->beams[nd->out_idx].name);
            sb_fg(&bl, ev->lvl, ev->pal->fg_dim);
            sb_printf(&bl, " (%.1f%%, %.2e ph/s)", pc, bt);
            panel_row(ev, ev->pal->fg_conn, bl.data);

            render_beam_subtree(ev, ctx, nd->out_idx, prefix, src_tot, src_peak, visited_beam,
                                depth + 1);
        }
        return;
    }

    /* Case 2: Single Dichroic or Gray Beamsplitter -> branch into refl and trans arms */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_SPLITTER)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[consumers[0]];
        char                         sdesc[128];
        format_splitter_desc(&nd->cfg.split, ev->ascii, sdesc, sizeof(sdesc));

        sbuf_t hdr;
        sb_init(&hdr);
        sb_fg(&hdr, ev->lvl, ev->pal->fg_warn);
        sb_puts(&hdr, prefix);
        sb_puts(&hdr, ev->ascii ? "<>== " : "◈══ ");
        sb_soft_pill(&hdr, ev->lvl, ev->pal->bg_panel, ev->pal->fg_warn, "SPLITTER");
        sb_puts(&hdr, " ");
        sb_bold(&hdr, ev->lvl);
        sb_fg(&hdr, ev->lvl, ev->pal->fg_bright);
        sb_puts(&hdr, nd->cfg.id);
        sb_rst(&hdr, ev->lvl);
        sb_puts(&hdr, "  ");
        sb_fg(&hdr, ev->lvl, ev->pal->fg_muted);
        sb_puts(&hdr, sdesc);
        panel_row(ev, ev->pal->fg_conn, hdr.data);

        int         arms[2]   = { -1, -1 };
        const char *alabel[2] = { NULL, NULL };
        const cacaosim_reg_t *areg[2] = { NULL, NULL };
        int         n_arms    = 0;

        /* Render reflected arm first (typically WFS pickoff) and transmitted arm second */
        if (nd->refl_idx >= 0)
        {
            arms[n_arms]   = nd->refl_idx;
            alabel[n_arms] = "refl ";
            areg[n_arms]   = &nd->cfg.reg_refl;
            n_arms++;
        }
        if (nd->trans_idx >= 0)
        {
            arms[n_arms]   = nd->trans_idx;
            alabel[n_arms] = "trans";
            areg[n_arms]   = &nd->cfg.reg_trans;
            n_arms++;
        }

        for (int a = 0; a < n_arms; a++)
        {
            int   is_last = (a == n_arms - 1);
            int   bi      = arms[a];
            float bt      = cacaosim_spec_total(&ctx->beams[bi].spec);
            float pc      = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t arm;
            sb_init(&arm);
            sb_fg(&arm, ev->lvl, ev->pal->fg_conn);
            sb_puts(&arm, prefix);
            sb_puts(&arm, is_last ? (ev->ascii ? "`-- " : "└── ")
                                  : (ev->ascii ? "|-- " : "├── "));
            sb_fg(&arm, ev->lvl, ev->pal->fg_warn);
            sb_puts(&arm, alabel[a]);
            sb_fg(&arm, ev->lvl, ev->pal->fg_conn);
            sb_puts(&arm, ev->ascii ? " --> " : " ──▶ ");
            sb_bold(&arm, ev->lvl);
            sb_fg(&arm, ev->lvl, ev->pal->fg_accent);
            sb_printf(&arm, "%-11s", ctx->beams[bi].name);
            sb_rst(&arm, ev->lvl);
            sb_fg(&arm, ev->lvl, ev->pal->fg_muted);
            sb_printf(&arm, " (%5.1f%%) ", pc);
            sb_spectrum_bar(&arm, ev, &ctx->beams[bi].spec, src_peak, 24);
            sb_reg_badge(&arm, ev, areg[a]);
            panel_row(ev, ev->pal->fg_conn, arm.data);

            /* Propagate vertical continuation bar "│     " while sibling arm(s) remain below */
            char child_pfx[256];
            snprintf(child_pfx, sizeof(child_pfx), "%s%s", prefix,
                     is_last ? "      " : (ev->ascii ? "|     " : "│     "));
            render_beam_subtree(ev, ctx, bi, child_pfx, src_tot, src_peak, visited_beam, depth + 1);

            if (!is_last)
            {
                sbuf_t sp;
                sb_init(&sp);
                sb_fg(&sp, ev->lvl, ev->pal->fg_conn);
                sb_puts(&sp, prefix);
                sb_puts(&sp, vbar);
                panel_row(ev, ev->pal->fg_conn, sp.data);
            }
        }
        return;
    }

    /* Case 3: Single Coronagraph -> optional FPM/Lyot LOWFS pickoff + post-Lyot science beam */
    if (n_cons == 1 && ctx->nodes[consumers[0]].cfg.kind == CACAOSIM_NODE_CORO)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[consumers[0]];

        sbuf_t hdr;
        sb_init(&hdr);
        sb_fg(&hdr, ev->lvl, ev->pal->fg_proc);
        sb_puts(&hdr, prefix);
        sb_puts(&hdr, ev->ascii ? "(o)== " : "◎══ ");
        sb_soft_pill(&hdr, ev->lvl, ev->pal->bg_panel, ev->pal->fg_proc, "CORO");
        sb_puts(&hdr, " ");
        sb_bold(&hdr, ev->lvl);
        sb_fg(&hdr, ev->lvl, ev->pal->fg_bright);
        sb_puts(&hdr, nd->cfg.id);
        sb_rst(&hdr, ev->lvl);
        sb_fg(&hdr, ev->lvl, ev->pal->fg_muted);
        if (nd->cfg.coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
        {
            sb_printf(&hdr, "  %s (px=%.1f px/[l/D] @ %.2fum, Lyot %.0f%%/%.0f%%)",
                      coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.fpm_pixscale_ld,
                      nd->cfg.coro.lambda_um, 100.0f * nd->cfg.coro.lyot_outer,
                      100.0f * nd->cfg.coro.lyot_obs);
        }
        else if (nd->cfg.coro.mode == CACAOSIM_CORO_CONE_PEDESTAL)
        {
            sb_printf(&hdr, "  %s (D=%.0fum h=%.2f+%.1fum %s F/%.2f @ %.2fum, Lyot %.0f%%/%.0f%%)",
                      coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.fpm_diam_um,
                      nd->cfg.coro.fpm_cone_h_um, nd->cfg.coro.fpm_ped_h_um,
                      nd->cfg.coro.fpm_mat[0] ? nd->cfg.coro.fpm_mat : "IP-S",
                      nd->cfg.coro.fpm_f_num, nd->cfg.coro.lambda_um,
                      100.0f * nd->cfg.coro.lyot_outer, 100.0f * nd->cfg.coro.lyot_obs);
        }
        else if (nd->cfg.coro.mode == CACAOSIM_CORO_VORTEX ||
                 nd->cfg.coro.mode == CACAOSIM_CORO_4QPM ||
                 nd->cfg.coro.mode == CACAOSIM_CORO_CUSTOM_FFT)
        {
            sb_printf(&hdr, "  %s (pad=%ux @ %.2fum, Lyot %.0f%%/%.0f%%)",
                      coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.pad_factor,
                      nd->cfg.coro.lambda_um, 100.0f * nd->cfg.coro.lyot_outer,
                      100.0f * nd->cfg.coro.lyot_obs);
        }
        else
        {
            sb_printf(&hdr, "  %s (r=%.2f l/D @ %.2fum, Lyot %.0f%%/%.0f%%)",
                      coro_mode_label(nd->cfg.coro.mode), nd->cfg.coro.fpm_rad_ld,
                      nd->cfg.coro.lambda_um, 100.0f * nd->cfg.coro.lyot_outer,
                      100.0f * nd->cfg.coro.lyot_obs);
        }
        if (nd->cfg.coro.nlambda > 1)
        {
            sb_fg(&hdr, ev->lvl, ev->pal->fg_accent);
            sb_printf(&hdr, " [%dch, dL/L=%.0f%%]", nd->cfg.coro.nlambda,
                      100.0f * nd->cfg.coro.bw_frac);
        }
        panel_row(ev, ev->pal->fg_conn, hdr.data);

        /* Emit optional auxiliary mask line when custom FITS or SHM masks are attached */
        if (nd->cfg.in_pup_amp[0] != '\0' || nd->cfg.in_pup_pha[0] != '\0' ||
            nd->cfg.in_fpm_amp[0] != '\0' || nd->cfg.in_fpm_pha[0] != '\0' ||
            nd->cfg.in_lyot[0] != '\0' || nd->cfg.in_lyot_pha[0] != '\0')
        {
            sbuf_t mk;
            sb_init(&mk);
            sb_fg(&mk, ev->lvl, ev->pal->fg_conn);
            sb_puts(&mk, prefix);
            sb_puts(&mk, vbar);
            sb_fg(&mk, ev->lvl, ev->pal->fg_proc);
            sb_puts(&mk, "   masks: ");
            int n_m = 0;
            n_m += sb_mask_spec_tag(&mk, ev, "pup_amp", nd->cfg.in_pup_amp, n_m > 0);
            n_m += sb_mask_spec_tag(&mk, ev, "pup_pha", nd->cfg.in_pup_pha, n_m > 0);
            n_m += sb_mask_spec_tag(&mk, ev, "fpm_amp", nd->cfg.in_fpm_amp, n_m > 0);
            n_m += sb_mask_spec_tag(&mk, ev, "fpm_pha", nd->cfg.in_fpm_pha, n_m > 0);
            n_m += sb_mask_spec_tag(&mk, ev, "lyot_amp", nd->cfg.in_lyot, n_m > 0);
            n_m += sb_mask_spec_tag(&mk, ev, "lyot_pha", nd->cfg.in_lyot_pha, n_m > 0);
            if (nd->cfg.in_pup_pha[0] != '\0' || nd->cfg.in_fpm_pha[0] != '\0' ||
                nd->cfg.in_lyot_pha[0] != '\0')
            {
                sb_fg(&mk, ev->lvl, ev->pal->fg_muted);
                sb_printf(&mk, " [%s]",
                          (nd->cfg.coro.mask_pha_unit == 1) ? "OPD um" : "rad");
            }
            panel_row(ev, ev->pal->fg_conn, mk.data);
        }

        int         arms[2]     = { -1, -1 };
        const char *alabel[2]   = { NULL, NULL };
        int         is_lowfs[2] = { 0, 0 };
        int         n_arms      = 0;

        /* Order rejected starlight LOWFS pickoff arm ahead of post-Lyot science arm */
        if (nd->lowfs_idx >= 0)
        {
            arms[n_arms]     = nd->lowfs_idx;
            alabel[n_arms]   = (nd->cfg.coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL)
                                   ? "lowfs(Lyot)"
                                   : "lowfs(FPM) ";
            is_lowfs[n_arms] = 1;
            n_arms++;
        }
        if (nd->out_idx >= 0)
        {
            arms[n_arms]   = nd->out_idx;
            alabel[n_arms] = (nd->lowfs_idx >= 0) ? "lyot       " : "lyot ";
            n_arms++;
        }

        for (int a = 0; a < n_arms; a++)
        {
            int   is_last = (a == n_arms - 1);
            int   bi      = arms[a];
            float bt      = cacaosim_spec_total(&ctx->beams[bi].spec);
            float pc      = (src_tot > 0.0f) ? (100.0f * bt / src_tot) : 0.0f;

            sbuf_t arm;
            sb_init(&arm);
            sb_fg(&arm, ev->lvl, ev->pal->fg_conn);
            sb_puts(&arm, prefix);
            sb_puts(&arm, is_last ? (ev->ascii ? "`-- " : "└── ")
                                  : (ev->ascii ? "|-- " : "├── "));
            sb_fg(&arm, ev->lvl, ev->pal->fg_proc);
            sb_puts(&arm, alabel[a]);
            sb_fg(&arm, ev->lvl, ev->pal->fg_conn);
            sb_puts(&arm, ev->ascii ? " --> " : " ──▶ ");
            sb_bold(&arm, ev->lvl);
            sb_fg(&arm, ev->lvl, ev->pal->fg_accent);
            sb_printf(&arm, "%-11s", ctx->beams[bi].name);
            sb_rst(&arm, ev->lvl);
            sb_fg(&arm, ev->lvl, ev->pal->fg_muted);
            sb_printf(&arm, " (%5.1f%%) ", pc);
            sb_spectrum_bar(&arm, ev, &ctx->beams[bi].spec, src_peak, 24);
            if (is_lowfs[a] && nd->cfg.coro.lowfs_mode == CACAOSIM_LOWFS_FPM_REFL)
            {
                float ap = (nd->cfg.coro.lowfs_pup_diam > 0.0f) ? nd->cfg.coro.lowfs_pup_diam
                                                                : 1.0f;
                sb_fg(&arm, ev->lvl, ev->pal->fg_warn);
                sb_printf(&arm, " [ap=%.2fD]", ap);
            }
            panel_row(ev, ev->pal->fg_conn, arm.data);

            char child_pfx[256];
            snprintf(child_pfx, sizeof(child_pfx), "%s%s", prefix,
                     is_last ? "      " : (ev->ascii ? "|     " : "│     "));
            render_beam_subtree(ev, ctx, bi, child_pfx, src_tot, src_peak, visited_beam, depth + 1);

            if (!is_last)
            {
                sbuf_t sp;
                sb_init(&sp);
                sb_fg(&sp, ev->lvl, ev->pal->fg_conn);
                sb_puts(&sp, prefix);
                sb_puts(&sp, vbar);
                panel_row(ev, ev->pal->fg_conn, sp.data);
            }
        }
        return;
    }

    /* Case 4: Terminal sensor(s) or general multi-consumer fanout sharing beam @b_idx */
    for (int c = 0; c < n_cons; c++)
    {
        int                          is_last = (c == n_cons - 1);
        const cacaosim_bench_node_t *nd      = &ctx->nodes[consumers[c]];

        sbuf_t line;
        sb_init(&line);
        sb_fg(&line, ev->lvl, ev->pal->fg_conn);
        sb_puts(&line, prefix);
        sb_puts(&line, is_last ? (ev->ascii ? "`--> " : "└──▶ ")
                               : (ev->ascii ? "|--> " : "├──▶ "));

        if (nd->cfg.kind >= CACAOSIM_NODE_PYRWFS && nd->cfg.kind <= CACAOSIM_NODE_FPCAM)
        {
            render_sensor_inline(&line, ev, ctx, nd);
            panel_row(ev, ev->pal->fg_conn, line.data);
        }
        else
        {
            sb_soft_pill(&line, ev->lvl, ev->pal->bg_panel, ev->pal->fg_fps, nd->cfg.id);
            panel_row(ev, ev->pal->fg_conn, line.data);
            if (nd->out_idx >= 0)
            {
                char child_pfx[256];
                snprintf(child_pfx, sizeof(child_pfx), "%s%s", prefix,
                         is_last ? "     " : (ev->ascii ? "|    " : "│    "));
                render_beam_subtree(ev, ctx, nd->out_idx, child_pfx, src_tot, src_peak,
                                    visited_beam, depth + 1);
            }
        }
    }
}

