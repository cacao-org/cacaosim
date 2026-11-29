// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_cuda_stub.c
 * @brief   Link-time no-op fallback stubs for all CUDA entry points when built without `HAVE_CUDA`
 *
 * Eliminates `#ifdef HAVE_CUDA` sprawl across CPU physics engines: `cacaosim_cuda_available()`
 * returns 0, allocators return NULL, init routines return -1 (selecting the OpenMP/FFTW3f/OpenBLAS
 * CPU backend), and per-frame dispatch stubs are clean no-ops.
 */

#include <stddef.h>

#include "common/cacaosim_cuda.h"
#include "common/cacaosim_wfstat_core.h"
#include "coro/cacaosim_coro.h"
#include "dm/cacaosim_dm.h"
#include "fpcam/cacaosim_fpcam.h"
#include "pyrwfs/cacaosim_pyrwfs.h"
#include "shwfs/cacaosim_shwfs.h"
#include "zwfs/cacaosim_zwfs.h"

#ifndef HAVE_CUDA

/* ── Core CUDA Runtime, Memory & Beam Helpers ────────────────────────────── */

int cacaosim_cuda_available(void)
{
    return 0;
}

void *cacaosim_cuda_stream_create(void)
{
    return NULL;
}

void cacaosim_cuda_stream_destroy(void *cuda_stream)
{
    (void) cuda_stream;
}

void cacaosim_cuda_stream_sync(void *cuda_stream)
{
    (void) cuda_stream;
}

float *cacaosim_cuda_alloc_f32(uint64_t nelem)
{
    (void) nelem;
    return NULL;
}

void cacaosim_cuda_free_f32(float *d_ptr)
{
    (void) d_ptr;
}

void cacaosim_cuda_h2d_f32(
    float       *d_dst,
    const float *h_src,
    uint64_t     nelem,
    void        *cuda_stream)
{
    (void) d_dst; (void) h_src; (void) nelem; (void) cuda_stream;
}

void cacaosim_cuda_d2h_f32(
    float       *h_dst,
    const float *d_src,
    uint64_t     nelem,
    void        *cuda_stream)
{
    (void) h_dst; (void) d_src; (void) nelem; (void) cuda_stream;
}

void cacaosim_cuda_build_pupil_padded(
    const float *d_pup_amp,
    const float *d_atm_amp,
    const float *d_wf_in,
    const float *d_dm_opd,
    const float *d_ncpa_opd,
    float        wf_to_opd,
    float        opd_to_rad,
    uint32_t     nwf,
    uint32_t     nfft,
    void        *d_out_cplx,
    void        *cuda_stream)
{
    (void) d_pup_amp; (void) d_atm_amp; (void) d_wf_in; (void) d_dm_opd; (void) d_ncpa_opd;
    (void) wf_to_opd; (void) opd_to_rad; (void) nwf; (void) nfft; (void) d_out_cplx;
    (void) cuda_stream;
}

void cacaosim_cuda_detector_readout(
    const cacaosim_det_cfg_t *cfg,
    const float              *d_opt_int,
    uint64_t                  npix,
    float                     norm_total,
    uint64_t                  seed,
    uint64_t                  frame_seq,
    uint16_t                 *d_out_u16,
    float                    *d_out_f32,
    void                     *cuda_stream)
{
    (void) cfg; (void) d_opt_int; (void) npix; (void) norm_total; (void) seed; (void) frame_seq;
    (void) d_out_u16; (void) d_out_f32; (void) cuda_stream;
}

void cacaosim_cuda_beam_init_ex(
    const float *d_pup_amp,
    const float *d_atm_amp,
    float        amp_gain,
    const float *d_wf_in,
    const float *d_ncpa_opd,
    float        wf_to_opd,
    uint32_t     nwf,
    float       *d_out_opd,
    float       *d_out_amp,
    void        *cuda_stream)
{
    (void) d_pup_amp; (void) d_atm_amp; (void) amp_gain; (void) d_wf_in; (void) d_ncpa_opd;
    (void) wf_to_opd; (void) nwf; (void) d_out_opd; (void) d_out_amp; (void) cuda_stream;
}

void cacaosim_cuda_beam_init(
    const float *d_pup_amp,
    const float *d_atm_amp,
    const float *d_wf_in,
    const float *d_ncpa_opd,
    float        wf_to_opd,
    uint32_t     nwf,
    float       *d_out_opd,
    float       *d_out_amp,
    void        *cuda_stream)
{
    (void) d_pup_amp; (void) d_atm_amp; (void) d_wf_in; (void) d_ncpa_opd; (void) wf_to_opd;
    (void) nwf; (void) d_out_opd; (void) d_out_amp; (void) cuda_stream;
}

void cacaosim_cuda_beam_init_lerp_ex(
    const float *d_pup_amp,
    const float *d_amp_prev,
    const float *d_amp_curr,
    float        amp_gain,
    const float *d_wf_prev,
    const float *d_wf_curr,
    float        wf_alpha,
    const float *d_ncpa_opd,
    float        wf_to_opd,
    uint32_t     nwf,
    float       *d_out_opd,
    float       *d_out_amp,
    void        *cuda_stream)
{
    (void) d_pup_amp; (void) d_amp_prev; (void) d_amp_curr; (void) amp_gain; (void) d_wf_prev;
    (void) d_wf_curr; (void) wf_alpha; (void) d_ncpa_opd; (void) wf_to_opd; (void) nwf;
    (void) d_out_opd; (void) d_out_amp; (void) cuda_stream;
}

void cacaosim_cuda_beam_init_lerp(
    const float *d_pup_amp,
    const float *d_atm_amp,
    const float *d_wf_prev,
    const float *d_wf_curr,
    float        wf_alpha,
    const float *d_ncpa_opd,
    float        wf_to_opd,
    uint32_t     nwf,
    float       *d_out_opd,
    float       *d_out_amp,
    void        *cuda_stream)
{
    (void) d_pup_amp; (void) d_atm_amp; (void) d_wf_prev; (void) d_wf_curr; (void) wf_alpha;
    (void) d_ncpa_opd; (void) wf_to_opd; (void) nwf; (void) d_out_opd; (void) d_out_amp;
    (void) cuda_stream;
}

void cacaosim_cuda_beam_add_modes(
    float       *d_opd,
    const float *d_basis,
    const float *h_coeffs,
    uint32_t     n_modes,
    uint64_t     npix,
    void        *cuda_stream)
{
    (void) d_opd; (void) d_basis; (void) h_coeffs; (void) n_modes; (void) npix;
    (void) cuda_stream;
}

void cacaosim_cuda_beam_apply_dm(
    const float *d_in_opd,
    const float *d_in_amp,
    const float *d_dm_opd,
    uint32_t     nwf,
    float       *d_out_opd,
    float       *d_out_amp,
    void        *cuda_stream)
{
    (void) d_in_opd; (void) d_in_amp; (void) d_dm_opd; (void) nwf; (void) d_out_opd;
    (void) d_out_amp; (void) cuda_stream;
}

void cacaosim_cuda_beam_relay(
    const float          *d_in_opd,
    const float          *d_in_amp,
    const float          *d_ncpa_opd,
    const float          *d_pup_mask,
    const cacaosim_reg_t *reg,
    uint32_t              nwf,
    float                *d_out_opd,
    float                *d_out_amp,
    void                 *cuda_stream)
{
    (void) d_in_opd; (void) d_in_amp; (void) d_ncpa_opd; (void) d_pup_mask; (void) reg;
    (void) nwf; (void) d_out_opd; (void) d_out_amp; (void) cuda_stream;
}

/* ── Deformable Mirror (DM) CUDA Stubs ───────────────────────────────────── */

int cacaosim_dm_cuda_alloc(cacaosim_dm_ctx_t *ctx, void *ext_stream)
{
    (void) ctx; (void) ext_stream;
    return -1;
}

void cacaosim_dm_cuda_free(cacaosim_dm_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_dm_cuda_render(cacaosim_dm_ctx_t *ctx, float *host_opd_out)
{
    (void) ctx; (void) host_opd_out;
}

void cacaosim_dm_cuda_plate_step(cacaosim_dm_ctx_t *ctx, float tau_sec)
{
    (void) ctx; (void) tau_sec;
}

void cacaosim_dm_cuda_plate_reset(cacaosim_dm_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_dm_cuda_plate_sync_host(cacaosim_dm_ctx_t *ctx)
{
    (void) ctx;
}

/* ── Pyramid WFS CUDA Stubs ──────────────────────────────────────────────── */

int cacaosim_pyrwfs_cuda_init(
    cacaosim_pyrwfs_ctx_t *ctx,
    const float           *pup_amp,
    const float           *ncpa_opd,
    void                  *ext_stream)
{
    (void) ctx; (void) pup_amp; (void) ncpa_opd; (void) ext_stream;
    return -1;
}

void cacaosim_pyrwfs_cuda_upload_masks(cacaosim_pyrwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_pyrwfs_cuda_upload_weights(cacaosim_pyrwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_pyrwfs_cuda_accum_poly(
    cacaosim_pyrwfs_ctx_t *ctx,
    const float           *beam_opd,
    const float           *beam_amp,
    const float           *beam_lam_um,
    uint32_t               beam_nlam,
    uint64_t               chan_stride,
    const float           *d_beam_opd,
    const float           *d_beam_amp)
{
    (void) ctx; (void) beam_opd; (void) beam_amp; (void) beam_lam_um; (void) beam_nlam;
    (void) chan_stride; (void) d_beam_opd; (void) d_beam_amp;
}

void cacaosim_pyrwfs_cuda_accum_full(
    cacaosim_pyrwfs_ctx_t *ctx,
    const float           *dyn_pup_amp,
    const float           *atm_amp,
    const float           *wf_in,
    const float           *dm_opd,
    const float           *d_pup_amp_ext,
    const float           *d_wf_opd_ext,
    const float           *d_dm_opd_ext,
    float                  wf_to_opd)
{
    (void) ctx; (void) dyn_pup_amp; (void) atm_amp; (void) wf_in; (void) dm_opd;
    (void) d_pup_amp_ext; (void) d_wf_opd_ext; (void) d_dm_opd_ext; (void) wf_to_opd;
}

void cacaosim_pyrwfs_cuda_accum_poly_full(
    cacaosim_pyrwfs_ctx_t *ctx,
    const float           *beam_opd,
    const float           *beam_amp,
    const float           *beam_lam_um,
    uint32_t               beam_nlam,
    uint64_t               chan_stride,
    const float           *d_beam_opd,
    const float           *d_beam_amp)
{
    (void) ctx; (void) beam_opd; (void) beam_amp; (void) beam_lam_um; (void) beam_nlam;
    (void) chan_stride; (void) d_beam_opd; (void) d_beam_amp;
}

void cacaosim_pyrwfs_cuda_free(cacaosim_pyrwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_pyrwfs_cuda_accum(
    cacaosim_pyrwfs_ctx_t *ctx,
    const float           *dyn_pup_amp,
    const float           *atm_amp,
    const float           *wf_in,
    const float           *dm_opd,
    const float           *d_pup_amp_ext,
    const float           *d_wf_opd_ext,
    const float           *d_dm_opd_ext,
    float                  wf_to_opd)
{
    (void) ctx; (void) dyn_pup_amp; (void) atm_amp; (void) wf_in; (void) dm_opd;
    (void) d_pup_amp_ext; (void) d_wf_opd_ext; (void) d_dm_opd_ext; (void) wf_to_opd;
}

void cacaosim_pyrwfs_cuda_readout(
    cacaosim_pyrwfs_ctx_t    *ctx,
    const cacaosim_det_cfg_t *det_live,
    uint16_t                 *out_u16,
    float                    *out_f32)
{
    (void) ctx; (void) det_live; (void) out_u16; (void) out_f32;
}

void cacaosim_pyrwfs_cuda_readout_ex(
    cacaosim_pyrwfs_ctx_t    *ctx,
    const cacaosim_det_cfg_t *det_live,
    uint16_t                 *out_u16,
    float                    *out_f32,
    int                       sync_stream)
{
    (void) ctx; (void) det_live; (void) out_u16; (void) out_f32; (void) sync_stream;
}

/* ── Focal-Plane Camera (FPcam) CUDA Stubs ───────────────────────────────── */

int cacaosim_fpcam_cuda_init(
    cacaosim_fpcam_ctx_t *ctx,
    const float          *pup_amp,
    const float          *ncpa_opd,
    void                 *ext_stream)
{
    (void) ctx; (void) pup_amp; (void) ncpa_opd; (void) ext_stream;
    return -1;
}

void cacaosim_fpcam_cuda_free(cacaosim_fpcam_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_fpcam_cuda_upload_weights(cacaosim_fpcam_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_fpcam_cuda_reset_accum(cacaosim_fpcam_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_fpcam_cuda_reset_long(cacaosim_fpcam_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_fpcam_cuda_accum(
    cacaosim_fpcam_ctx_t *ctx,
    const float          *dyn_pup_amp,
    const float          *atm_amp,
    const float          *wf_in,
    const float          *dm_opd,
    const float          *d_pup_amp_ext,
    const float          *d_wf_opd_ext,
    const float          *d_dm_opd_ext,
    float                 wf_to_opd)
{
    (void) ctx; (void) dyn_pup_amp; (void) atm_amp; (void) wf_in; (void) dm_opd;
    (void) d_pup_amp_ext; (void) d_wf_opd_ext; (void) d_dm_opd_ext; (void) wf_to_opd;
}

void cacaosim_fpcam_cuda_accum_poly(
    cacaosim_fpcam_ctx_t *ctx,
    const float          *beam_opd,
    const float          *beam_amp,
    uint32_t              beam_nlam,
    uint64_t              chan_stride,
    const float          *d_beam_opd,
    const float          *d_beam_amp)
{
    (void) ctx; (void) beam_opd; (void) beam_amp; (void) beam_nlam; (void) chan_stride;
    (void) d_beam_opd; (void) d_beam_amp;
}

void cacaosim_fpcam_cuda_readout(
    cacaosim_fpcam_ctx_t     *ctx,
    const cacaosim_det_cfg_t *det_live,
    float                    *host_exp_int,
    uint16_t                 *out_u16,
    float                    *out_f32)
{
    (void) ctx; (void) det_live; (void) host_exp_int; (void) out_u16; (void) out_f32;
}

void cacaosim_fpcam_cuda_readout_full(
    cacaosim_fpcam_ctx_t     *ctx,
    const cacaosim_det_cfg_t *det_live,
    uint16_t                 *out_u16,
    float                    *out_f32,
    float                    *out_long,
    int                       sync_stream)
{
    (void) ctx; (void) det_live; (void) out_u16; (void) out_f32; (void) out_long;
    (void) sync_stream;
}

void cacaosim_fpcam_cuda_readout_finish(cacaosim_fpcam_ctx_t *ctx)
{
    (void) ctx;
}

/* ── Shack-Hartmann WFS CUDA Stubs ───────────────────────────────────────── */

int cacaosim_shwfs_cuda_init(
    cacaosim_shwfs_ctx_t *ctx,
    const float          *pup_amp,
    const float          *ncpa_opd,
    void                 *ext_stream)
{
    (void) ctx; (void) pup_amp; (void) ncpa_opd; (void) ext_stream;
    return -1;
}

void cacaosim_shwfs_cuda_free(cacaosim_shwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_shwfs_cuda_upload_weights(cacaosim_shwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_shwfs_cuda_accum_poly(
    cacaosim_shwfs_ctx_t *ctx,
    const float          *beam_opd,
    const float          *beam_amp,
    const float          *beam_lam_um,
    uint32_t              beam_nlam,
    uint64_t              chan_stride,
    const float          *d_beam_opd,
    const float          *d_beam_amp)
{
    (void) ctx; (void) beam_opd; (void) beam_amp; (void) beam_lam_um; (void) beam_nlam;
    (void) chan_stride; (void) d_beam_opd; (void) d_beam_amp;
}

void cacaosim_shwfs_cuda_accum(
    cacaosim_shwfs_ctx_t *ctx,
    const float          *dyn_pup_amp,
    const float          *atm_amp,
    const float          *wf_in,
    const float          *dm_opd,
    const float          *d_pup_amp_ext,
    const float          *d_wf_opd_ext,
    const float          *d_dm_opd_ext,
    float                 wf_to_opd)
{
    (void) ctx; (void) dyn_pup_amp; (void) atm_amp; (void) wf_in; (void) dm_opd;
    (void) d_pup_amp_ext; (void) d_wf_opd_ext; (void) d_dm_opd_ext; (void) wf_to_opd;
}

void cacaosim_shwfs_cuda_readout(
    cacaosim_shwfs_ctx_t     *ctx,
    const cacaosim_det_cfg_t *det_live,
    uint16_t                 *out_u16,
    float                    *out_f32)
{
    (void) ctx; (void) det_live; (void) out_u16; (void) out_f32;
}

/* ── Zernike WFS CUDA Stubs ──────────────────────────────────────────────── */

int cacaosim_zwfs_cuda_init(
    cacaosim_zwfs_ctx_t *ctx,
    const float         *pup_amp,
    const float         *ncpa_opd,
    void                *ext_stream)
{
    (void) ctx; (void) pup_amp; (void) ncpa_opd; (void) ext_stream;
    return -1;
}

void cacaosim_zwfs_cuda_free(cacaosim_zwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_zwfs_cuda_upload_weights(cacaosim_zwfs_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_zwfs_cuda_accum_poly(
    cacaosim_zwfs_ctx_t *ctx,
    const float         *beam_opd,
    const float         *beam_amp,
    const float         *beam_lam_um,
    uint32_t             beam_nlam,
    uint64_t             chan_stride,
    const float         *d_beam_opd,
    const float         *d_beam_amp)
{
    (void) ctx; (void) beam_opd; (void) beam_amp; (void) beam_lam_um; (void) beam_nlam;
    (void) chan_stride; (void) d_beam_opd; (void) d_beam_amp;
}

void cacaosim_zwfs_cuda_accum(
    cacaosim_zwfs_ctx_t *ctx,
    const float         *dyn_pup_amp,
    const float         *atm_amp,
    const float         *wf_in,
    const float         *dm_opd,
    const float         *d_pup_amp_ext,
    const float         *d_wf_opd_ext,
    const float         *d_dm_opd_ext,
    float                wf_to_opd)
{
    (void) ctx; (void) dyn_pup_amp; (void) atm_amp; (void) wf_in; (void) dm_opd;
    (void) d_pup_amp_ext; (void) d_wf_opd_ext; (void) d_dm_opd_ext; (void) wf_to_opd;
}

void cacaosim_zwfs_cuda_readout(
    cacaosim_zwfs_ctx_t      *ctx,
    const cacaosim_det_cfg_t *det_live,
    uint16_t                 *out_u16,
    float                    *out_f32)
{
    (void) ctx; (void) det_live; (void) out_u16; (void) out_f32;
}

/* ── Coronagraph CUDA Stubs ──────────────────────────────────────────────── */

int cacaosim_coro_cuda_init(cacaosim_coro_ctx_t *ctx, void *ext_stream)
{
    (void) ctx; (void) ext_stream;
    return -1;
}

void cacaosim_coro_cuda_free(cacaosim_coro_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_coro_cuda_step_poly(
    cacaosim_coro_ctx_t *ctx,
    const float         *h_in_opd,
    const float         *h_in_amp,
    uint32_t             in_nlam,
    uint64_t             in_stride,
    float               *h_out_opd,
    float               *h_out_amp,
    uint64_t             out_stride,
    float               *h_lowfs_opd,
    float               *h_lowfs_amp,
    const float         *d_in_opd,
    const float         *d_in_amp,
    float               *d_out_opd,
    float               *d_out_amp,
    float               *d_lowfs_opd,
    float               *d_lowfs_amp)
{
    (void) ctx; (void) h_in_opd; (void) h_in_amp; (void) in_nlam; (void) in_stride;
    (void) h_out_opd; (void) h_out_amp; (void) out_stride; (void) h_lowfs_opd;
    (void) h_lowfs_amp; (void) d_in_opd; (void) d_in_amp; (void) d_out_opd; (void) d_out_amp;
    (void) d_lowfs_opd; (void) d_lowfs_amp;
}

void cacaosim_coro_cuda_reset_long(cacaosim_coro_ctx_t *ctx)
{
    (void) ctx;
}

void cacaosim_coro_cuda_readout_telemetry(
    cacaosim_coro_ctx_t *ctx,
    float               *out_pre_lyot,
    float               *out_pre_lyot_long,
    int                  sync_stream)
{
    (void) ctx; (void) out_pre_lyot; (void) out_pre_lyot_long; (void) sync_stream;
}

void cacaosim_coro_cuda_readout_finish(cacaosim_coro_ctx_t *ctx)
{
    (void) ctx;
}

/* ── Core CUDA Runtime, Memory & Beam Helpers ────────────────────────────── */

void cacaosim_cuda_beam_apply_wfe(
    const float          *d_in_opd,
    const float          *d_in_amp,
    const float          *d_wfe_opd,
    float                 wfe_to_um,
    const cacaosim_reg_t *reg,
    uint32_t              nwf,
    float                *d_out_opd,
    float                *d_out_amp,
    void                 *cuda_stream)
{
    (void) d_in_opd; (void) d_in_amp; (void) d_wfe_opd; (void) wfe_to_um; (void) reg; (void) nwf;
    (void) d_out_opd; (void) d_out_amp; (void) cuda_stream;
}

/* ── Wavefront Statistics (wfstat) CUDA Stubs ────────────────────────────── */

void *cacaosim_wfstat_gpu_create(
    const double *h_weights,
    uint64_t      npix,
    uint32_t      nloc,
    uint64_t      ts_cap,
    void         *cuda_stream)
{
    (void) h_weights; (void) npix; (void) nloc; (void) ts_cap; (void) cuda_stream;
    return NULL;
}

void cacaosim_wfstat_gpu_free(void *gpu)
{
    (void) gpu;
}

void cacaosim_wfstat_gpu_accum(void *gpu, const float *const d_opd[])
{
    (void) gpu; (void) d_opd;
}

int cacaosim_wfstat_gpu_fetch_sample(void *gpu, float *const h_maps[], double *h_frame)
{
    (void) gpu; (void) h_maps; (void) h_frame;
    return -1;
}

int cacaosim_wfstat_gpu_fetch_sums(
    void         *gpu,
    double *const h_sum[],
    double *const h_sum2[],
    double       *h_acc,
    float *const  h_ts_rms[],
    uint64_t     *out_ts_len)
{
    (void) gpu; (void) h_sum; (void) h_sum2; (void) h_acc; (void) h_ts_rms; (void) out_ts_len;
    return -1;
}

int cacaosim_wfstat_gpu_set_ctrl_basis(
    void           *gpu,
    const uint32_t *h_act_idx,
    const float    *h_act_sw,
    uint64_t        act_pix,
    const float    *h_q_act,
    uint32_t        n_stg1,
    uint32_t        n_tot)
{
    (void) gpu; (void) h_act_idx; (void) h_act_sw; (void) act_pix; (void) h_q_act; (void) n_stg1;
    (void) n_tot;
    return -1;
}

int cacaosim_wfstat_gpu_fetch_ctrl(
    void         *gpu,
    double       *h_acc_ctrl,
    float *const  h_ts_in[],
    float *const  h_ts_out[])
{
    (void) gpu; (void) h_acc_ctrl; (void) h_ts_in; (void) h_ts_out;
    return -1;
}

#endif /* !HAVE_CUDA */
