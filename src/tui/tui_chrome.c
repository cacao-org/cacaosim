// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_chrome.c
 * @brief   Top header/tabs, status bar, modals, hover tooltips, and master frame compositor
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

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
        cs_tui_draw_btn(app, rx_cur, 1, acts[a].lbl, acts[a].hk, 0, acts[a].fg, acts[a].bg,
                        acts[a].tip);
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
        rx += cs_tui_draw_btn(app, rx, sy, m_lbl, CS_HIT_TOOLTIP_BTN, 0,
                       app->show_tooltips ? pal->fg_active : pal->fg_dim, pal->bg_bar,
                       "Toggle mouse hover tooltips") +
              1;
        rx += cs_tui_draw_btn(app, rx, sy, t_lbl, CS_HIT_THEME_BTN, 0, pal->fg_accent, pal->bg_bar,
                       "Open color theme selector [T]") +
              1;
        rx += cs_tui_draw_btn(app, rx, sy, "[q:exit]", CS_HIT_EXIT_BTN, 0, pal->fg_error,
                              pal->bg_bar, "Quit cacaosim-CTRL [q]") +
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
        cs_tui_draw_btn(app, mx + mw - 22, my + 16, "[Enter:Insert]", CS_HIT_MODAL_OK, 0,
                        pal->fg_active, pal->bg_panel_alt, "Insert selected optical element");
        cs_tui_draw_btn(app, mx + mw - 7, my + 16, "[Esc]", CS_HIT_MODAL_CANCEL, 0, pal->fg_error,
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

            const cacaosim_spec_t *sp = cs_tui_find_beam_spec(app, beams[i]);
            char                   fstr[24] = "-";
            float                  mlam     = 0.0f;
            if (sp != NULL)
            {
                cs_tui_fmt_flux(cacaosim_spec_total(sp), fstr, sizeof(fstr));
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
        cs_tui_draw_btn(app, mx + mw - 18, my + 5, "[Enter:Confirm]", CS_HIT_MODAL_OK, 0,
                        pal->fg_active, pal->bg_panel_alt, "Confirm file operation");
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
        cs_tui_draw_btn(app, mx + 12, my + 4, "[y: Discard & Continue]", CS_HIT_MODAL_OK, 0,
                        pal->fg_error, pal->bg_panel_alt, "Proceed without saving");
        cs_tui_draw_btn(app, mx + 38, my + 4, "[n: Cancel]", CS_HIT_MODAL_CANCEL, 0, pal->fg_active,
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
            const char *fields[5] = { o->section, o->key, o->aliases, o->fps_param,
                                      o->description };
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
        cs_tui_draw_btn(app, mx + mw - 12, my + mh - 2, "[Esc:Close]", CS_HIT_MODAL_CANCEL, 0,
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
            cs_render_view_builder(app, bx, by, bw, bh);
            break;
        }
    }

    render_bottom_bars(app);
    render_modal(app);
    render_hover_tooltip(app);
}
