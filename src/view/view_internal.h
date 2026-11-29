// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_internal.h
 * @brief   Private shared types and internal helper declarations for `src/view/`
 */

#ifndef CACAOSIM_VIEW_INTERNAL_H
#define CACAOSIM_VIEW_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "common/cacaosim_term_theme.h"
#include "view/cacaosim_bench_view.h"

typedef cs_term_rgb_t     cs_rgb_t;
typedef cs_term_palette_t cs_palette_t;

/** Fixed-capacity stack line composition buffer for ANSI + UTF-8 rows. */
typedef struct
{
    char   data[4096];
    size_t len;
} sbuf_t;

/** Resolved per-render terminal, palette, geometry, and SHM probe context. */
typedef struct
{
    FILE               *fp;
    const cs_palette_t *pal;
    int                 theme_idx;
    int                 lvl;
    int                 ascii;
    int                 check_shm;
    int                 width;
    char                shm_dir[512];
} view_env_t;

/* -- Primitives & Badges (`view_primitives.c`) ------------------------------ */
int resolve_color_level(const cacaosim_view_opts_t *opts, FILE *fp);
int resolve_ascii_mode(const cacaosim_view_opts_t *opts);
int resolve_panel_width(const cacaosim_view_opts_t *opts, FILE *fp);

void sb_init(sbuf_t *sb);
void sb_puts(sbuf_t *sb, const char *s);
void sb_printf(sbuf_t *sb, const char *fmt, ...);
void sb_fg(sbuf_t *sb, int lvl, cs_rgb_t c);
void sb_bg(sbuf_t *sb, int lvl, cs_rgb_t c);
void sb_bold(sbuf_t *sb, int lvl);
void sb_rst(sbuf_t *sb, int lvl);
void sb_pill(sbuf_t *sb, int lvl, cs_rgb_t bg, const char *label);
void sb_soft_pill(sbuf_t *sb, int lvl, cs_rgb_t bg_panel, cs_rgb_t fg, const char *label);
void sb_pad_col(sbuf_t *sb, const char *s, int col_w);
int  vis_cols(const char *s);

void panel_top(const view_env_t *ev, const char *title, cs_rgb_t border_c, cs_rgb_t badge_c);
void panel_sep(const view_env_t *ev, cs_rgb_t border_c);
void panel_bot(const view_env_t *ev, cs_rgb_t border_c);
void panel_row(const view_env_t *ev, cs_rgb_t border_c, const char *line);

int         shm_stream_exists(const view_env_t *ev, const char *stream_name);
void        sb_stream_tag(sbuf_t *sb, const view_env_t *ev, const char *name);
cs_rgb_t    lambda_color(const view_env_t *ev, float lam_um);
void        sb_spectrum_bar(sbuf_t *sb, const view_env_t *ev, const cacaosim_spec_t *spec,
                            float ref_peak, int nbins);
void        sb_pupil_mini_row(sbuf_t *sb, const view_env_t *ev, const float *pup16, int row_pair);
const char *spectral_type_hint(float teff_k);
void        sb_reg_badge(sbuf_t *sb, const view_env_t *ev, const cacaosim_reg_t *reg);
void        format_splitter_desc(const cacaosim_split_cfg_t *sp, int ascii, char *out, size_t cap);
int         sb_mask_spec_tag(sbuf_t *sb, const view_env_t *ev, const char *tag,
                             const char *spec, int is_phase);
const char *coro_mode_label(int mode);

/* -- Optical Path Schematic Tree (`view_tree.c`) ---------------------------- */
void render_beam_subtree(
    const view_env_t           *ev,
    const cacaosim_bench_ctx_t *ctx,
    int                         b_idx,
    const char                 *prefix,
    float                       src_tot,
    float                       src_peak,
    uint8_t                    *visited_beam,
    int                         depth);

/* -- Watch & Starter Template (`view_watch.c`) ------------------------------ */
int  view_write_starter_template(const char *dest_path);
void view_run_watch_or_tui(
    const char           *bench_path,
    const char           *exe_dir,
    cacaosim_view_opts_t *opts,
    int                   interactive,
    int                   with_atmturb,
    float                 seeing);

#endif /* CACAOSIM_VIEW_INTERNAL_H */
