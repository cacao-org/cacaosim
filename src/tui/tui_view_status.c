// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_view_status.c
 * @brief   F5:STATUS live SHM/FPS monitor and F6:SOURCE two-column .bench viewer
 */

#include <ctype.h>
#include <libgen.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "bench/cacaosim_bench_schema.h"
#include "tui/tui_internal.h"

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
    bx += cs_tui_draw_btn(app, bx, by, "[f:Deploy Fused]", CS_HIT_ACT_DEPLOY_F, 0, pal->fg_active,
                   pal->bg_panel_alt, "Deploy & run single-process htsim DAG [f]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[M:Deploy Modular]", CS_HIT_ACT_DEPLOY_M, 0, pal->fg_stream,
                   pal->bg_panel_alt, "Deploy separate per-element FPS units [M]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[S:Stop Bench]", CS_HIT_ACT_STOP, 0, pal->fg_error,
                   pal->bg_panel_alt, "Stop running cacaosim / atmturb processes [S]") +
          1;
    bx += cs_tui_draw_btn(app, bx, by, "[g:Init Pupil+WFE]", CS_HIT_ACT_MKPUP, 0, pal->fg_fps,
                   pal->bg_panel_alt,
                   "Initialize entrance pupil & static WFE [m] SHM maps [g]") +
          1;
    {
        char at_lbl[32];
        snprintf(at_lbl, sizeof(at_lbl), "[t:AtmTurb %s %.2f\"]",
                 app->opts.with_atmturb ? "ON" : "OFF", app->opts.seeing_arcsec);
        cs_tui_draw_btn(app, bx, by, at_lbl, CS_HIT_ACT_ATMTURB, 0,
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
        bx += cs_tui_draw_btn(app, bx, y, "[s:Save]", CS_HIT_ACT_SAVE, 0, pal->fg_active,
                       pal->bg_panel_alt, "Save formatted .bench configuration to disk [s]") +
              1;
        cs_tui_draw_btn(app, bx, y, "[e:$EDITOR]", CS_HIT_ACT_EDITOR, 0, pal->fg_accent,
                        pal->bg_panel_alt,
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
