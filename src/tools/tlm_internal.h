// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_internal.h
 * @brief   Internal structures and cross-module API for native C `cacaosim-telemetry-video`
 */

#ifndef CACAOSIM_TLM_INTERNAL_H
#define CACAOSIM_TLM_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#include "bench/cacaosim_bench.h"
#include "common/cacaosim_plot.h"

#define TLM_MAX_SEGS      128
#define TLM_MAX_WF_PANELS 5
#define TLM_MAX_LAYERS    16
#define TLM_MAX_REGIMES   8
#define TLM_PATH_MAX      1024

/** Single FITS segment file inside a `streamFITSlog` stream series. */
typedef struct
{
    char   fits_path[TLM_PATH_MAX];
    char   txt_path[TLM_PATH_MAX];
    int    has_txt;
    int    start_frame;
    int    n_frames;
    int    nx;
    int    ny;
    double sort_key;
    int    has_cnt0;
} tlm_seg_t;

/** Chronologically indexed telemetry stream spanning one or more FITS cubes. */
typedef struct
{
    char       name[128];
    tlm_seg_t  segs[TLM_MAX_SEGS];
    int        n_segs;
    int        n_frames;
    int        nx;
    int        ny;
    double     rate_hz;
    int64_t   *cnt0;
    double    *t_phys_s;
} tlm_stream_t;

/** Loaded 3D float32 image cube `[n, ny, nx]`. */
typedef struct
{
    float *data;
    int    n;
    int    ny;
    int    nx;
} tlm_cube_t;

/** One Row-0 pupil wavefront / DM panel. */
typedef struct
{
    char       key[32];
    char       title[160];
    char       source[64];
    tlm_cube_t cube;     /**< Piston-removed OPD [nm], NaN outside pupil */
    double    *rms;      /**< Per-unique-frame RMS [nm] (`cube.n`) */
    double    *ptv;      /**< Per-unique-frame PTV [nm] (`cube.n`) */
    int       *map_idx;  /**< Frame map `[n_clip]` -> `[0..cube.n-1]` */
    double     vlim;
    int        is_open;
} tlm_wf_panel_t;

/** Aggregated Row-0 WF/DM panel suite and pupil geometry. */
typedef struct
{
    tlm_wf_panel_t panels[TLM_MAX_WF_PANELS];
    int            n_panels;
    double         half_m;
    char           wf_in_src[64];
    char           psol_src[64];
    char           dm1_src[64];
    char           dm2_src[64];
    char           wf_res_src[64];
} tlm_wf_suite_t;

/** Video render job parameters passed from CLI. */
typedef struct
{
    char   telem_dir[TLM_PATH_MAX];
    char   report_dir[TLM_PATH_MAX];
    char   out_mp4[TLM_PATH_MAX];
    char   poster_png[TLM_PATH_MAX];
    char   meta_json[TLM_PATH_MAX];
    double t_start_req;
    int    t_start_explicit;
    double duration_ms;
    int    fps;
    int    realtime;
} tlm_job_t;

/** Ground-truth atmospheric wind layer descriptor. */
typedef struct
{
    double alt_agl_m;
    double cn2_frac;
    double speed_mps;
    double vx_mps;
    double vy_mps;
    int    is_bl;
    char   label[16];
} tlm_wind_layer_t;

/** One scheduled non-stationary turbulence regime segment (`R0`, `R1`, `R2`, ...). */
typedef struct
{
    char   id[16];
    char   prev_id[16];
    char   label[64];
    double t_start_s;
    double t_end_s;
    double wind_spd_scale;
    double wind_rot_deg;
    double seeing_scale;
} tlm_regime_seg_t;

/** Loaded live wind, gust, regime, and non-atmospheric (petaling + vibration) context. */
typedef struct
{
    int              has_perturb;
    int              n_pert;
    double          *t_s;
    float           *wind_scale;
    float           *wind_deg;
    float           *burst_env;
    float           *cn2_scale;
    float           *vib_rms_nm;
    float           *vib_tip_nm;
    float           *vib_tilt_nm;
    float           *vib_foc_nm;
    float           *petal_rms_nm;
    float           *petal_ptv_nm;
    float           *petal_p_nm[4];

    tlm_wind_layer_t layers[TLM_MAX_LAYERS];
    int              n_layers;
    double           radar_vmax; /**< Rounded polar radar outer speed ring [m/s] */

    tlm_regime_seg_t regimes[TLM_MAX_REGIMES];
    int              n_regimes;
    double           regime_ramp_s;
    double           base_seeing_arcsec;

    /* Precomputed Non-Atm (Petaling + Vibration TTF) 2D pupil basis (binned to <= 128x128) */
    int              has_nonatm_pupil;
    int              pn_n;            /**< Pupil map side length (e.g. 128) */
    uint8_t         *pn_mask;         /**< Active pupil mask (0/1) */
    int8_t          *pn_island;       /**< Island index 0..3 (E/N/W/S) or -1 */
    float           *pn_z2;           /**< Orthonormalized Tip basis */
    float           *pn_z3;           /**< Orthonormalized Tilt basis */
    float           *pn_z4;           /**< Orthonormalized Focus basis */
    int              pn_n_islands;
    float            pn_cx[4];        /**< Island centroid x in [0, pn_n-1] */
    float            pn_cy[4];        /**< Island centroid y in [0, pn_n-1] */
    float            nonatm_vlim_nm;  /**< Display ±vlim [nm] for Non-Atm WF insert */
    int              nonatm_has_petal;
    float            vib_arrow_scale_nm; /**< Full-scale vibration TT for CO reticle [nm] */
} tlm_wind_ctx_t;

/** Instantaneous reconstructed wind-layer, atmosphere, and non-atm disturbance state at time t. */
typedef struct
{
    double vx[TLM_MAX_LAYERS];
    double vy[TLM_MAX_LAYERS];
    double spd[TLM_MAX_LAYERS];
    double cn2_live[TLM_MAX_LAYERS];
    double v_eff;
    double vx_mean;
    double vy_mean;
    double seeing_arcsec;
    double tau0_ms;
    double wind_scale;
    double wind_deg;
    double burst_env;
    double cn2_scale;
    double vib_rms_nm;
    double vib_tip_nm;
    double vib_tilt_nm;
    double vib_foc_nm;
    double petal_rms_nm;
    double petal_ptv_nm;
    double petal_p_nm[4];
    char   reg_id[16];
    char   reg_short[32];
} tlm_wind_state_t;

/** Output video statistics returned by `tlm_render_video()`. */
typedef struct
{
    double t_start_s;
    double t_end_s;
    double duration_ms;
    int    n_frames;
    double dt_step_ms;
    int    fps;
    double slowdown;
    int    width_px;
    int    height_px;
    long   size_bytes;
    double render_wall_s;
} tlm_result_t;

/* -- I/O, JSON, FITS & Stream Discovery (`tlm_io.c`) ------------------------ */

char *tlm_read_text_file(const char *path);
int   tlm_json_get_double(const char *json, const char *key, double *out);
int   tlm_json_get_str(const char *json, const char *key, char *out, size_t cap);
int   tlm_json_get_i64_array(const char *json, const char *key, int64_t **out_arr, int *out_n);

int  tlm_fits_read_2d(const char *path, float **out, int *nx, int *ny);
int  tlm_fits_read_3d(const char *path, tlm_cube_t *out);
int  tlm_fits_read_slices(
     const char *path,
     const int  *frame_indices,
     int         n_idx,
     tlm_cube_t *out);
void tlm_cube_free(tlm_cube_t *c);

int  tlm_stream_open(
     const char   *telem_dir,
     const char   *stream_name,
     double        phys_time_s,
     double        nominal_rate_hz,
     tlm_stream_t *st);
void tlm_stream_free(tlm_stream_t *st);
int  tlm_stream_slice_at_times(
     const tlm_stream_t *st,
     const double       *t_query,
     int                 n_query,
     tlm_cube_t         *out_cube,
     int               **out_map_idx,
     int               **out_abs_idx);
int  tlm_discover_and_slice(
     const char   *telem_dir,
     const char   *stream_name,
     double        phys_time_s,
     double        nominal_rate_hz,
     const double *t_query,
     int           n_query,
     tlm_cube_t   *out_cube,
     int         **out_map_idx,
     double       *out_rate_hz);

int tlm_load_wf_timeseries_csv(
    const char   *csv_path,
    const double *t_grid,
    int           n_clip,
    double       *wfe_stg1_nm,
    double       *wfe_final_nm);

double tlm_percentile_f32(const float *arr, size_t n, double pct, int nonzero_only, int use_abs);
void   tlm_fmt_rate_hz(double rate_hz, char *out, size_t cap);

/* -- Physics Panels, WFS RefSub, PSF Strehl & DM Stencil (`tlm_panels.c`) --- */

int  tlm_compute_wfs_refsub(
     const tlm_cube_t *raw,
     const char       *calib_dir,
     double            dark_adu_hint,
     tlm_cube_t       *out_sig);
void tlm_scale_wfs_refsub(
    const tlm_cube_t *sig,
    double            pct,
    tlm_cube_t       *out_disp,
    double           *out_lim,
    char             *out_exp_lbl,
    size_t            exp_cap);

int tlm_normalize_psf_to_strehl(
    const tlm_cube_t *raw,
    const char       *report_dir,
    const char       *bkey,
    const char       *skey,
    double            bias_adu,
    tlm_cube_t       *out_sr);

void tlm_load_wf_and_dm_panels(
    const char                 *telem_dir,
    const char                 *report_dir,
    const cacaosim_bench_cfg_t *bcfg,
    double                      tel_diam_m,
    double                      phys_time_s,
    double                      fs_stg1,
    double                      fs_stg2,
    const double               *t_grid,
    const int64_t              *wfs2_cnt0_clip,
    int                         n_clip,
    int                         realtime,
    tlm_wf_suite_t             *suite);
void tlm_wf_suite_free(tlm_wf_suite_t *suite);

/* -- Live Wind, Gust, Regime & Non-Atm WF (`tlm_wind.c`) -------------------- */

void tlm_wind_load(
    const char     *telem_dir,
    const char     *report_dir,
    double          base_seeing_arcsec,
    double          t0_clip,
    double          t1_clip,
    tlm_wind_ctx_t *wctx);
void tlm_wind_free(tlm_wind_ctx_t *wctx);
void tlm_wind_eval(const tlm_wind_ctx_t *wctx, double t_s, tlm_wind_state_t *out);
void tlm_wind_draw_strip_decor(
    cs_raster_t          *r,
    const cs_axes_t      *ax,
    const tlm_wind_ctx_t *wctx,
    double                t0_actual,
    double                t1_actual,
    int                   x_is_sec);
void tlm_wind_draw_col5_panels(
    cs_raster_t          *r,
    const tlm_wind_ctx_t *wctx,
    double                t_s,
    double                trail_s,
    int                   col_x,
    int                   col_w,
    int                   row1_y,
    int                   row2_y,
    int                   sq,
    const tlm_wind_state_t *st);

/* -- Main Video Renderer (`tlm_render.c`) ----------------------------------- */

int tlm_render_video(const tlm_job_t *job, tlm_result_t *res);

#endif /* CACAOSIM_TLM_INTERNAL_H */
