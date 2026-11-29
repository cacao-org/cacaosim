// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_dag_step.c
 * @brief   Real-time per-tick optical DAG stepper, stream queries, and beam export binding
 */

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "bench/cacaosim_bench.h"
#include "common/cacaosim_cuda.h"
#include "common/cacaosim_disp.h"
#include "common/cacaosim_mask.h"
#include "pupil/cacaosim_pupil.h"
#include "bench/bench_dag_internal.h"

/**
 * cacaosim_bench_step() - Advance the compiled multi-rate optical bench DAG by one master tick
 * @ctx:       Initialized bench context (safe no-op if NULL)
 * @ext_wf:    Optional host 2D wavefront override [nwf x nwf] (NULL = use SHM in_wf or zero WF)
 * @ext_amp:   Optional host 2D amplitude override [nwf x nwf] (NULL = use SHM in_amp or unity)
 * @turb_gain: Live atmospheric turbulence multiplier (0.0 = flat calibration, 1.0 = nominal)
 * @procinfo:  Optional MILK PROCESSINFO pointer for output stream signaling (NULL allowed)
 *
 * Role:
 *   Executes one deterministic master clock tick (`1 / master_hz` seconds) of the entire optical
 *   bench: synthesizes the entrance `[OPD_um, Amplitude]` beam, propagates it in topological order
 *   through all active DMs, static WFE screens, dichroic splitters, and coronagraphs, accumulates
 *   diffractive subframes on every WFS and science camera, and triggers detector readout + SHM
 *   publication on each sensor whose `subframe_cnt` reaches its integer decimation `eff_navg`.
 *
 * Rationale:
 *   Designed strictly around real-time hot-loop invariants: zero `malloc`/`free`, zero FFT plan
 *   creation, and zero host/device round-trips between intermediate optical stages. When running
 *   on CUDA, every beam slot (`d_opd`, `d_amp`) and DM surface (`dm_ctx.d_opd_out`) stays on the
 *   shared `ctx->cuda_stream`, transferring only external turbulence inputs (H2D) and completed
 *   camera frames (D2H at each sensor's decimated readout rate).
 */
static inline cacaosim_det_cfg_t bench_sensor_det(const cacaosim_bench_ctx_t *ctx,
                                                  const cacaosim_det_cfg_t   *det)
{
    cacaosim_det_cfg_t out = *det;
    if (ctx->calib_fast)
    {
        /* Noise-free internal calibration source for single-frame step-and-shoot RMs */
        out.photon_noise = 0;
        out.ron_e        = 0.0f;
        out.dark_e       = 0.0f;
    }
    return out;
}

static inline uint32_t bench_sensor_subf_cnt(const cacaosim_bench_node_t *nd)
{
    if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
    {
        return nd->pyrwfs_ctx.subframe_cnt;
    }
    if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
    {
        return nd->shwfs_ctx.subframe_cnt;
    }
    if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
    {
        return nd->zwfs_ctx.subframe_cnt;
    }
    if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
    {
        return nd->fpcam_ctx.subframe_cnt;
    }
    return 0u;
}

static inline int bench_shm_has_sem_readers(const IMAGE *im)
{
    if (im == NULL || im->md == NULL || im->semReadPID == NULL)
    {
        return 0;
    }
    for (uint16_t s = 0; s < im->md->sem; s++)
    {
        if (im->semReadPID[s] > 0)
        {
            return 1;
        }
    }
    return 0;
}

MILK_HOT void cacaosim_bench_step(
    cacaosim_bench_ctx_t *ctx,
    const float          *ext_wf,
    const float          *ext_amp,
    float                 turb_gain,
    void                 *procinfo)
{
    if (ctx == NULL)
    {
        return;
    }

    const uint32_t eff_ov        = (ctx->eff_oversample >= 1u) ? ctx->eff_oversample : 1u;
    const uint32_t tel_st        = (ctx->cfg.telemetry_stride >= 1u) ? ctx->cfg.telemetry_stride
                                                                     : eff_ov;
    const int      is_static_cal = (ctx->calib_fast && !ctx->calib_temporal);
    const int      do_export     = (!ctx->calib_fast && ctx->connect_shm &&
                                    ctx->export_beams_active &&
                                    ((ctx->tick_cnt % tel_st) == 0ULL));

    /*
     * 0. Reverse DAG liveness & per-sensor fractional clock-phase evaluation:
     *    Determine which sensors accumulate and/or read out on this master tick, then walk
     *    nodes backward so upstream optical stages whose output beams are unused on this sub-tick
     *    (e.g. a coronagraph branch between strided FPCAM/LOWFS samples) are pruned cleanly.
     */
    uint8_t beam_needed[CACAOSIM_BENCH_MAX_BEAMS]    = { 0 };
    uint8_t node_live[CACAOSIM_BENCH_MAX_NODES]      = { 0 };
    uint8_t sens_accum[CACAOSIM_BENCH_MAX_NODES]     = { 0 };
    uint8_t sens_read[CACAOSIM_BENCH_MAX_NODES]      = { 0 };
    uint8_t dm_pend_d2h[CACAOSIM_BENCH_MAX_NODES]      = { 0 };
    uint8_t fp_pend_finish[CACAOSIM_BENCH_MAX_NODES]   = { 0 };
    uint8_t coro_pend_finish[CACAOSIM_BENCH_MAX_NODES] = { 0 };
    int     any_dm_d2h                                 = 0;
    int     any_async_readout                          = 0;

    if (do_export)
    {
        for (uint32_t b = 0; b < ctx->n_beams; b++)
        {
            if (ctx->beams[b].export_shm)
            {
                beam_needed[b] = 1u;
            }
        }
    }
    if (!ctx->calib_fast && ctx->wfstat_step_active)
    {
        for (int k = 0; k < 3; k++)
        {
            int32_t bi = ctx->wfstat_beam_idx[k];
            if (bi >= 0 && (uint32_t) bi < ctx->n_beams)
            {
                beam_needed[bi] = 1u;
            }
        }
    }

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        nd->ready_this_tick       = 0;

        if (nd->cfg.kind < CACAOSIM_NODE_PYRWFS || nd->cfg.kind > CACAOSIM_NODE_FPCAM)
        {
            continue;
        }
        int fpcam_is_wfs = (nd->cfg.kind == CACAOSIM_NODE_FPCAM) &&
                           (nd->cfg.is_wfs ||
                            (ctx->calib_wfs_out[0] != '\0' &&
                             strcmp(ctx->calib_wfs_out, "none") != 0 &&
                             (strcmp(nd->cfg.out_cam, ctx->calib_wfs_out) == 0 ||
                              strcmp(nd->cfg.id, ctx->calib_wfs_out) == 0)));
        if (ctx->skip_fpcam && nd->cfg.kind == CACAOSIM_NODE_FPCAM && !fpcam_is_wfs)
        {
            continue;
        }

        if (ctx->calib_fast)
        {
            if (nd->cfg.kind == CACAOSIM_NODE_FPCAM && !fpcam_is_wfs)
            {
                continue;
            }
            if (ctx->calib_wfs_out[0] != '\0' && strcmp(ctx->calib_wfs_out, "none") != 0 &&
                strcmp(nd->cfg.out_cam, ctx->calib_wfs_out) != 0 &&
                strcmp(nd->cfg.id, ctx->calib_wfs_out) != 0)
            {
                continue;
            }
            if (is_static_cal)
            {
                sens_accum[i]            = 1u;
                sens_read[i]             = 1u;
                beam_needed[nd->in_idx]  = 1u;
                continue;
            }
        }

        uint32_t cur_subf = bench_sensor_subf_cnt(nd);
        if (cur_subf == 0u && nd->prev_subframe_cnt != 0u)
        {
            /* Detect external subframe_cnt reset (e.g. live eff_navg override in tests) */
            nd->clock_phase       = nd->clock_phase_init;
            nd->prev_subframe_cnt = 0u;
        }

        uint32_t nav       = (nd->eff_navg >= 1u) ? nd->eff_navg : 1u;
        double   pstep     = (1.0 / (double) nav) *
                             (1.0 + 1.0e-6 * (double) nd->cfg.clock_drift_ppm);
        double   next_p    = nd->clock_phase + pstep;
        int      will_read = (next_p >= 1.0 - 1.0e-9);
        uint32_t st = (nd->eff_stride >= 1u) ? nd->eff_stride : 1u;
        int      do_acc;
        if (st <= 1u)
        {
            do_acc = 1;
        }
        else
        {
            /*
             * Rotate stagger phase across stride blocks (and every st^2 ticks) so strided
             * cameras sample all sub-tick lerp & 1-kHz DM-cycle phases uniformly instead of
             * phase-locking *_stg1 vs *_final to opposite sub-ticks, keeping exact load balance.
             */
            uint64_t blk = ctx->tick_cnt / (uint64_t) st;
            uint64_t rot = (blk + (blk / (uint64_t) st)) % (uint64_t) st;
            do_acc       = ((((ctx->tick_cnt + (uint64_t) nd->stagger_tick + rot) %
                              (uint64_t) st) == 0ULL) ||
                            (will_read && cur_subf == 0u));
        }

        nd->clock_phase = next_p;
        if (will_read)
        {
            nd->clock_phase -= 1.0;
            if (nd->clock_phase < 1.0e-12 || nd->clock_phase >= 1.0)
            {
                nd->clock_phase = (nd->clock_phase > 0.0) ? fmod(nd->clock_phase, 1.0) : 0.0;
            }
        }

        sens_accum[i] = (uint8_t) do_acc;
        sens_read[i]  = (uint8_t) will_read;
        if (do_acc)
        {
            beam_needed[nd->in_idx] = 1u;
        }
    }

    for (int idx = (int) ctx->n_nodes - 1; idx >= 0; idx--)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[idx];
        uint8_t live                    = 0u;
        if (nd->cfg.kind == CACAOSIM_NODE_DM || nd->cfg.kind == CACAOSIM_NODE_WFE ||
            nd->cfg.kind == CACAOSIM_NODE_ADC || nd->cfg.kind == CACAOSIM_NODE_OPTIC)
        {
            live = beam_needed[nd->out_idx];
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
        {
            live = ((nd->refl_idx >= 0 && beam_needed[nd->refl_idx]) ||
                    (nd->trans_idx >= 0 && beam_needed[nd->trans_idx]))
                       ? 1u
                       : 0u;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            live = (beam_needed[nd->out_idx] ||
                    (nd->lowfs_idx >= 0 && beam_needed[nd->lowfs_idx]))
                       ? 1u
                       : 0u;
        }
        node_live[idx] = live;
        if (live)
        {
            beam_needed[nd->in_idx] = 1u;
        }
    }

    const float *wf_ptr  = ext_wf;
    const float *amp_ptr = ext_amp;

    /*
     * Lazily attach optional SHM atmospheric phase (`in_wf`) and scintillation (`in_amp`) streams
     * so external turbulence generators started after the bench come online automatically without
     * restarting `cacaosim.htsim`.
     */
    if (ctx->connect_shm)
    {
        if (ctx->img_wf.ID == -1 && ctx->cfg.in_wf[0] != '\0')
        {
            ctx->img_wf = stream_connect(ctx->cfg.in_wf);
        }
        if (ctx->img_amp.ID == -1 && ctx->cfg.in_amp[0] != '\0')
        {
            ctx->img_amp = stream_connect(ctx->cfg.in_amp);
        }
        if (wf_ptr == NULL && ctx->img_wf.ID != -1 && ctx->img_wf.md->datatype == _DATATYPE_FLOAT &&
            ctx->img_wf.md->size[0] == ctx->nwf)
        {
            wf_ptr = ctx->img_wf.im->array.F;
        }
        if (amp_ptr == NULL && ctx->img_amp.ID != -1 &&
            ctx->img_amp.md->datatype == _DATATYPE_FLOAT && ctx->img_amp.md->size[0] == ctx->nwf)
        {
            amp_ptr = ctx->img_amp.im->array.F;
        }
    }

    /* Convert phase [rad at ref_lambda] to OPD [um] when wf_unit == 1; else scale OPD [um] */
    float wf_scale = (ctx->cfg.wf_unit == 1)
                         ? (turb_gain * ctx->cfg.ref_lambda / (2.0f * CACAOSIM_PI_F))
                         : turb_gain;

    /*
     * 1. Synthesize entrance beam [OPD_um, Amplitude] in slot 0 and update Maunakea atmospheric
     *    dispersion descriptor. When `wf_chrom_nwl >= 2` (multi-wavelength chromatic turbulence),
     *    slot 0 carries `cnwl` unwrapped `[OPD_um, Amp]` anchor slices interpolated in `1/lam^2`.
     */
    cacaosim_beam_slot_t *b0   = &ctx->beams[0];
    uint32_t              cnwl = (ctx->wf_chrom_nwl >= 2u && b0->nlam >= ctx->wf_chrom_nwl)
                                     ? ctx->wf_chrom_nwl
                                     : 1u;
    int                   wf_is_3d = 0;
    float                 slice_scale[8];
    for (uint32_t m = 0; m < cnwl && m < 8u; m++)
    {
        slice_scale[m] = wf_scale;
    }
    if (cnwl >= 2u && ext_wf == NULL && wf_ptr != NULL && ctx->connect_shm &&
        ctx->img_wf.ID != -1 && ctx->img_wf.md->naxis >= 3 && ctx->img_wf.md->size[2] >= cnwl)
    {
        uint32_t shm_nwl  = 1u;
        int32_t  shm_unit = ctx->wf_chrom_unit;
        float    shm_wls[8];
        if (cacaosim_wf_shm_read_chrom(ctx->img_wf.im, &shm_nwl, &shm_unit, shm_wls) &&
            shm_nwl >= cnwl)
        {
            wf_is_3d = 1;
            for (uint32_t m = 0; m < cnwl; m++)
            {
                b0->lam_um[m]  = shm_wls[m];
                slice_scale[m] = (shm_unit == 1)
                                     ? (turb_gain * shm_wls[m] / (2.0f * CACAOSIM_PI_F))
                                     : turb_gain;
            }
        }
    }
    else if (cnwl >= 2u && ext_wf != NULL && ctx->cfg.chrom_turb)
    {
        /* Caller explicitly enabled chrom_turb and supplied a contiguous [cnwl * npix_wf] cube */
        wf_is_3d = 1;
        for (uint32_t m = 0; m < cnwl; m++)
        {
            b0->lam_um[m]  = ctx->wf_chrom_wls[m];
            slice_scale[m] = (ctx->cfg.wf_unit == 1)
                                 ? (turb_gain * ctx->wf_chrom_wls[m] / (2.0f * CACAOSIM_PI_F))
                                 : turb_gain;
        }
    }

    if (ctx->calib_fast)
    {
        memset(&b0->disp, 0, sizeof(b0->disp));
    }
    else
    {
        if (ctx->cfg.imr_mode == 1 && fabsf(ctx->cfg.parallactic_rate_dps) > 1e-7f)
        {
            if (ctx->tick_cnt == 0ULL)
            {
                ctx->atm_disp_pa_curr_deg = (double) ctx->cfg.atm_disp.disp_pa_deg;
            }
            else
            {
                ctx->atm_disp_pa_curr_deg +=
                    (double) ctx->cfg.parallactic_rate_dps * (double) ctx->dt_master_s;
            }
        }
        else
        {
            ctx->atm_disp_pa_curr_deg = (double) ctx->cfg.atm_disp.disp_pa_deg;
        }
        bench_dag_bench_update_atm_disp(ctx);
        b0->disp = ctx->cached_atm_disp;
    }
    b0->poly_mode = (cnwl >= 2u) ? (int32_t) CACAOSIM_POLY_UNWRAPPED_OPD
                                 : (int32_t) CACAOSIM_POLY_NONE;

    int amp_is_3d = 0;
    if (cnwl >= 2u && ext_amp == NULL && amp_ptr != NULL && ctx->connect_shm &&
        ctx->img_amp.ID != -1 && ctx->img_amp.md->naxis >= 3 && ctx->img_amp.md->size[2] >= cnwl)
    {
        amp_is_3d = 1;
    }
    else if (cnwl >= 2u && ext_amp != NULL && ctx->cfg.chrom_turb)
    {
        amp_is_3d = 1;
    }

    int    amp_active   = (amp_ptr != NULL && !ctx->calib_fast && fabsf(turb_gain) > 0.0f) ? 1 : 0;
    float  amp_gain     = amp_active ? fminf(1.0f, fabsf(turb_gain)) : 0.0f;
    size_t wf_copy_pix  = (wf_is_3d ? (size_t) cnwl : 1u) * ctx->npix_wf;
    size_t amp_copy_pix = (amp_is_3d ? (size_t) cnwl : 1u) * ctx->npix_wf;
    int    do_lerp      = (ext_wf == NULL && wf_ptr != NULL && ctx->cfg.atm_interp &&
                           eff_ov > 1u && fabsf(turb_gain) > 0.0f &&
                           ((ctx->use_cuda && ctx->d_wf_curr != NULL) ||
                            (!ctx->use_cuda && ctx->h_wf_curr != NULL)));

    if (do_lerp)
    {
        uint64_t cur_cnt0 = ctx->img_wf.md->cnt0;
        if (ctx->wf_interp_primed == 0)
        {
            if (ctx->use_cuda)
            {
                cacaosim_cuda_h2d_f32(ctx->d_wf_curr, wf_ptr, wf_copy_pix, ctx->cuda_stream);
                if (amp_active && ctx->d_amp_curr != NULL)
                {
                    cacaosim_cuda_h2d_f32(ctx->d_amp_curr, amp_ptr, amp_copy_pix, ctx->cuda_stream);
                    ctx->amp_interp_primed = 1;
                }
            }
            else
            {
                memcpy(ctx->h_wf_curr, wf_ptr, wf_copy_pix * sizeof(float));
                if (amp_active && ctx->h_amp_curr != NULL)
                {
                    memcpy(ctx->h_amp_curr, amp_ptr, amp_copy_pix * sizeof(float));
                    ctx->amp_interp_primed = 1;
                }
            }
            ctx->wf_prev_cnt0     = cur_cnt0;
            ctx->wf_substep       = 0u;
            ctx->wf_interp_primed = 1;
        }
        else if (cur_cnt0 != ctx->wf_prev_cnt0)
        {
            if (ctx->use_cuda)
            {
                float *tmp     = ctx->d_wf_prev;
                ctx->d_wf_prev = ctx->d_wf_curr;
                ctx->d_wf_curr = tmp;
                cacaosim_cuda_h2d_f32(ctx->d_wf_curr, wf_ptr, wf_copy_pix, ctx->cuda_stream);
                if (amp_active && ctx->d_amp_curr != NULL && ctx->d_amp_prev != NULL)
                {
                    if (ctx->amp_interp_primed >= 1)
                    {
                        float *atmp     = ctx->d_amp_prev;
                        ctx->d_amp_prev = ctx->d_amp_curr;
                        ctx->d_amp_curr = atmp;
                        ctx->amp_interp_primed = 2;
                    }
                    else
                    {
                        ctx->amp_interp_primed = 1;
                    }
                    cacaosim_cuda_h2d_f32(ctx->d_amp_curr, amp_ptr, amp_copy_pix, ctx->cuda_stream);
                }
            }
            else
            {
                float *tmp     = ctx->h_wf_prev;
                ctx->h_wf_prev = ctx->h_wf_curr;
                ctx->h_wf_curr = tmp;
                memcpy(ctx->h_wf_curr, wf_ptr, wf_copy_pix * sizeof(float));
                if (amp_active && ctx->h_amp_curr != NULL && ctx->h_amp_prev != NULL)
                {
                    if (ctx->amp_interp_primed >= 1)
                    {
                        float *atmp     = ctx->h_amp_prev;
                        ctx->h_amp_prev = ctx->h_amp_curr;
                        ctx->h_amp_curr = atmp;
                        ctx->amp_interp_primed = 2;
                    }
                    else
                    {
                        ctx->amp_interp_primed = 1;
                    }
                    memcpy(ctx->h_amp_curr, amp_ptr, amp_copy_pix * sizeof(float));
                }
            }
            ctx->wf_prev_cnt0     = cur_cnt0;
            ctx->wf_substep       = 0u;
            ctx->wf_interp_primed = 2;
        }
        else if (amp_active && ctx->amp_interp_primed == 0)
        {
            if (ctx->use_cuda && ctx->d_amp_curr != NULL)
            {
                cacaosim_cuda_h2d_f32(ctx->d_amp_curr, amp_ptr, amp_copy_pix, ctx->cuda_stream);
                ctx->amp_interp_primed = 1;
            }
            else if (!ctx->use_cuda && ctx->h_amp_curr != NULL)
            {
                memcpy(ctx->h_amp_curr, amp_ptr, amp_copy_pix * sizeof(float));
                ctx->amp_interp_primed = 1;
            }
        }

        float alpha = (ctx->wf_interp_primed >= 2)
                          ? ((float) (ctx->wf_substep + 1u) / (float) eff_ov)
                          : 1.0f;
        if (alpha > 1.0f)
        {
            alpha = 1.0f;
        }
        if (ctx->wf_substep + 1u < eff_ov)
        {
            ctx->wf_substep++;
        }

        if (beam_needed[0])
        {
            if (ctx->use_cuda)
            {
                for (uint32_t m = 0; m < cnwl; m++)
                {
                    size_t       src_off = wf_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                    size_t       amp_off = amp_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                    size_t       dst_off = (size_t) m * ctx->npix_wf;
                    const float *d_prev  = (ctx->wf_interp_primed >= 2)
                                               ? (ctx->d_wf_prev + src_off)
                                               : NULL;
                    const float *d_aprev = (amp_active && ctx->amp_interp_primed >= 2 &&
                                            ctx->d_amp_prev != NULL)
                                               ? (ctx->d_amp_prev + amp_off)
                                               : NULL;
                    const float *d_acurr = (amp_active && ctx->amp_interp_primed >= 1 &&
                                            ctx->d_amp_curr != NULL)
                                               ? (ctx->d_amp_curr + amp_off)
                                               : NULL;
                    cacaosim_cuda_beam_init_lerp_ex(
                        ctx->d_pup_amp, d_aprev, d_acurr, amp_gain, d_prev,
                        ctx->d_wf_curr + src_off, alpha, ctx->d_ncpa_opd, slice_scale[m], ctx->nwf,
                        b0->d_opd + dst_off, b0->d_amp + dst_off, ctx->cuda_stream);
                }
            }
            else
            {
                for (uint32_t m = 0; m < cnwl; m++)
                {
                    size_t       src_off = wf_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                    size_t       amp_off = amp_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                    size_t       dst_off = (size_t) m * ctx->npix_wf;
                    const float *h_prev  = (ctx->wf_interp_primed >= 2)
                                               ? (ctx->h_wf_prev + src_off)
                                               : NULL;
                    const float *h_aprev = (amp_active && ctx->amp_interp_primed >= 2 &&
                                            ctx->h_amp_prev != NULL)
                                               ? (ctx->h_amp_prev + amp_off)
                                               : NULL;
                    const float *h_acurr = (amp_active && ctx->amp_interp_primed >= 1 &&
                                            ctx->h_amp_curr != NULL)
                                               ? (ctx->h_amp_curr + amp_off)
                                               : NULL;
                    cacaosim_beam_init_lerp_ex_cpu(
                        ctx->pup_ptr, h_aprev, h_acurr, amp_gain, h_prev,
                        ctx->h_wf_curr + src_off, alpha, ctx->ncpa_ptr, slice_scale[m], ctx->nwf,
                        b0->opd + dst_off, b0->amp + dst_off);
                }
            }
        }
    }
    else if (beam_needed[0])
    {
        if (ctx->use_cuda)
        {
            const float *d_wf  = NULL;
            const float *d_amp = NULL;
            if (wf_ptr != NULL && fabsf(turb_gain) > 0.0f)
            {
                cacaosim_cuda_h2d_f32(ctx->d_wf_in, wf_ptr, wf_copy_pix, ctx->cuda_stream);
                d_wf = ctx->d_wf_in;
            }
            if (amp_active)
            {
                cacaosim_cuda_h2d_f32(ctx->d_atm_amp, amp_ptr, amp_copy_pix, ctx->cuda_stream);
                d_amp = ctx->d_atm_amp;
            }
            for (uint32_t m = 0; m < cnwl; m++)
            {
                size_t       src_off = wf_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                size_t       amp_off = amp_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                size_t       dst_off = (size_t) m * ctx->npix_wf;
                const float *d_wfm   = (d_wf != NULL) ? (d_wf + src_off) : NULL;
                const float *d_ampm  = (d_amp != NULL) ? (d_amp + amp_off) : NULL;
                cacaosim_cuda_beam_init_ex(ctx->d_pup_amp, d_ampm, amp_gain, d_wfm, ctx->d_ncpa_opd,
                                           slice_scale[m], ctx->nwf, b0->d_opd + dst_off,
                                           b0->d_amp + dst_off, ctx->cuda_stream);
            }
        }
        else
        {
            for (uint32_t m = 0; m < cnwl; m++)
            {
                size_t       src_off = wf_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                size_t       amp_off = amp_is_3d ? ((size_t) m * ctx->npix_wf) : 0u;
                size_t       dst_off = (size_t) m * ctx->npix_wf;
                const float *h_wfm =
                    (wf_ptr != NULL && fabsf(turb_gain) > 0.0f) ? (wf_ptr + src_off) : NULL;
                const float *h_ampm = amp_active ? (amp_ptr + amp_off) : NULL;
                cacaosim_beam_init_ex_cpu(ctx->pup_ptr, h_ampm, amp_gain, h_wfm, ctx->ncpa_ptr,
                                          slice_scale[m], ctx->nwf, b0->opd + dst_off,
                                          b0->amp + dst_off);
            }
        }
    }

    if (beam_needed[0] && !ctx->calib_fast && cacaosim_perturb_any_active(&ctx->cfg.perturb))
    {
        cacaosim_perturb_step_apply(
            &ctx->perturb, &ctx->cfg.perturb, (double) ctx->dt_master_s, turb_gain, b0->opd,
            ctx->use_cuda ? b0->d_opd : NULL, ctx->cuda_stream);
        for (uint32_t m = 1u; m < cnwl; m++)
        {
            size_t dst_off = (size_t) m * ctx->npix_wf;
            cacaosim_perturb_apply_current(&ctx->perturb, b0->opd + dst_off,
                                           ctx->use_cuda ? (b0->d_opd + dst_off) : NULL,
                                           ctx->cuda_stream);
        }
    }

    /* Use primary DM command stream as lineage trigger reference for sensor SHM updates */
    IMAGE       *trig_im = (ctx->connect_shm && ctx->n_dms > 0 &&
                            ctx->nodes[ctx->dm_node_idx[0]].img_cmd.ID != -1)
                               ? ctx->nodes[ctx->dm_node_idx[0]].img_cmd.im
                               : NULL;
    PROCESSINFO *pinfo   = (PROCESSINFO *) procinfo;

    /*
     * 2. Traverse optical DAG in compiled topological order (`ctx->nodes[0..n_nodes-1]`).
     *    Topological compilation guarantees every upstream producer writes `bin` before any
     *    downstream consumer reads it within the same master clock tick.
     */
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t      *nd  = &ctx->nodes[i];
        const cacaosim_beam_slot_t *bin = &ctx->beams[nd->in_idx];

        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            /*
             * Active DM / Tip-Tilt mirror: always advance the delay FIFO and ZOH actuator state
             * on every master tick so hardware temporal memory stays exact, and render/subtract
             * the 2D OPD surface whenever downstream beams or decimated SHM telemetry require it.
             */
            cacaosim_beam_slot_t *bout = &ctx->beams[nd->out_idx];
            const float *cmd_in =
                ((int32_t) i == ctx->calib_dm_node && ctx->calib_cmd_override != NULL)
                    ? ctx->calib_cmd_override
                    : ((ctx->connect_shm && nd->img_cmd.ID != -1) ? nd->img_cmd.im->array.F
                                                                  : nd->cmd_buf);
            const float *flat_in =
                (ctx->connect_shm && nd->img_flat.ID != -1) ? nd->img_flat.im->array.F : NULL;

            int want_shm_opd = 0;
            if (!ctx->calib_fast && ctx->connect_shm && nd->img_opd.ID != -1 &&
                ((ctx->tick_cnt % tel_st) == 0ULL))
            {
                if (!ctx->use_cuda || ctx->export_beams_active || ctx->wfstat_snap_active ||
                    bench_shm_has_sem_readers(nd->img_opd.im) ||
                    (((ctx->tick_cnt / tel_st) & 63ULL) == 0ULL))
                {
                    want_shm_opd = 1;
                }
            }
            float eff_delay  = (nd->cfg.dm.delay_sec > 0.0f)
                                   ? (nd->cfg.dm.delay_sec / ctx->dt_master_s)
                                   : (nd->cfg.dm.delay_frames * (float) eff_ov);

            if (!node_live[i] && !want_shm_opd)
            {
                if (!is_static_cal)
                {
                    cacaosim_dm_step_actuators(&nd->dm_ctx, cmd_in, eff_delay, nd->cfg.dm.tau_sec,
                                               nd->cfg.dm.max_stroke);
                }
                continue;
            }

            float *host_opd = NULL;
            if (!ctx->use_cuda)
            {
                if (want_shm_opd)
                {
                    host_opd              = nd->img_opd.im->array.F;
                    nd->img_opd.md->write = 1;
                }
                else
                {
                    host_opd = nd->dm_opd_buf;
                }
            }
            else if (flat_in != NULL)
            {
                host_opd = want_shm_opd ? nd->img_opd.im->array.F : nd->dm_opd_buf;
                if (want_shm_opd)
                {
                    nd->img_opd.md->write = 1;
                }
            }

            if (is_static_cal)
            {
                if (nd->dm_ctx.cfg.dyn_mode == 3 && nd->dm_ctx.cfg.plate_drive == 1 &&
                    nd->dm_ctx.plate_mask != NULL)
                {
                    cacaosim_dm_step_static_plate(&nd->dm_ctx, cmd_in, flat_in,
                                                  nd->cfg.dm.max_stroke, host_opd);
                }
                else
                {
                    int32_t orig_dyn            = nd->dm_ctx.cfg.dyn_mode;
                    int32_t orig_nozoh          = nd->dm_ctx.cfg.no_zoh_mean;
                    nd->dm_ctx.cfg.dyn_mode     = 0;
                    nd->dm_ctx.cfg.no_zoh_mean  = 1;
                    cacaosim_dm_step(&nd->dm_ctx, cmd_in, flat_in, 0.0f, 0.0f,
                                     nd->cfg.dm.max_stroke, host_opd);
                    nd->dm_ctx.cfg.dyn_mode    = orig_dyn;
                    nd->dm_ctx.cfg.no_zoh_mean = orig_nozoh;
                }
            }
            else
            {
                cacaosim_dm_step(&nd->dm_ctx, cmd_in, flat_in, eff_delay, nd->cfg.dm.tau_sec,
                                 nd->cfg.dm.max_stroke, host_opd);
            }

            if (ctx->use_cuda && flat_in != NULL && host_opd != NULL)
            {
                cacaosim_cuda_h2d_f32(nd->dm_ctx.d_opd_out, host_opd, ctx->npix_wf,
                                      ctx->cuda_stream);
            }

            if (want_shm_opd)
            {
                if (ctx->use_cuda && flat_in == NULL)
                {
                    dm_pend_d2h[i] = 1u;
                    any_dm_d2h     = 1;
                }
                else
                {
                    processinfo_update_output_stream(pinfo, nd->img_opd.im, nd->img_cmd.im);
                }
            }

            if (node_live[i])
            {
                uint32_t nl = (bin->nlam >= 1u) ? bin->nlam : 1u;
                for (uint32_t c = 0; c < nl; c++)
                {
                    size_t off = (size_t) c * ctx->npix_wf;
                    if (ctx->use_cuda)
                    {
                        cacaosim_cuda_beam_apply_dm(bin->d_opd + off, bin->d_amp + off,
                                                    nd->dm_ctx.d_opd_out, ctx->nwf,
                                                    bout->d_opd + off, bout->d_amp + off,
                                                    ctx->cuda_stream);
                    }
                    else
                    {
                        cacaosim_beam_apply_dm_cpu(bin->opd + off, bin->amp + off, host_opd,
                                                   ctx->nwf, bout->opd + off, bout->amp + off);
                    }
                }
                bench_dag_prop_disp(&bin->disp, &nd->cfg.reg, &bout->disp);
                bout->poly_mode = bin->poly_mode;
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
        {
            /*
             * Inline Atmospheric Dispersion Compensator: pixel buffers are zero-copy aliased onto
             * `bin`, so only the 12-mode Chebyshev dispersion descriptor and mechanical stages
             * advance. During internal-source calibration (`calib_fast`), dispersion is zeroed.
             */
            cacaosim_beam_slot_t *bout = &ctx->beams[nd->out_idx];
            if (ctx->calib_fast)
            {
                memset(&bout->disp, 0, sizeof(bout->disp));
            }
            else
            {
                cacaosim_atm_disp_cfg_t atm_now = ctx->cfg.atm_disp;
                atm_now.disp_pa_deg             = (float) ctx->atm_disp_pa_curr_deg;
                if (!atm_now.enable)
                {
                    atm_now.zenith_deg = 0.0f;
                }
                const float *cmd_in =
                    (ctx->connect_shm && nd->img_cmd.ID != -1 && nd->img_cmd.im != NULL)
                        ? nd->img_cmd.im->array.F
                        : NULL;
                cacaosim_adc_step(&nd->adc_ctx, (double) ctx->dt_master_s, &atm_now, cmd_in,
                                  &bin->disp, NULL, &bout->disp, NULL);
                if (ctx->connect_shm && nd->img_state.ID != -1 && nd->img_state.im != NULL &&
                    ((ctx->tick_cnt % tel_st) == 0ULL))
                {
                    nd->img_state.md->write = 1;
                    memcpy(nd->img_state.im->array.F, nd->adc_ctx.state_vec,
                           sizeof(nd->adc_ctx.state_vec));
                    processinfo_update_output_stream(pinfo, nd->img_state.im, trig_im);
                }
            }
            bout->poly_mode = bin->poly_mode;
            if (bin->nlam > 1u && bout->nlam == bin->nlam)
            {
                memcpy(bout->lam_um, bin->lam_um, (size_t) bin->nlam * sizeof(float));
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_OPTIC)
        {
            /*
             * Inline transmissive refractive optic: pixel buffers are zero-copy aliased onto
             * `bin`; only the 12-mode Chebyshev dispersion & 6-Zernike chromatic WFE descriptor
             * composes onto `bout->disp`. During internal-source calibration (`calib_fast`),
             * chromatic dispersion is zeroed.
             */
            cacaosim_beam_slot_t *bout = &ctx->beams[nd->out_idx];
            if (ctx->calib_fast)
            {
                memset(&bout->disp, 0, sizeof(bout->disp));
            }
            else
            {
                cacaosim_optic_step(&nd->optic_ctx, (double) ctx->cfg.tel_diam_m, &bin->disp, NULL,
                                    &bout->disp, NULL);
            }
            bout->poly_mode = bin->poly_mode;
            if (bin->nlam > 1u && bout->nlam == bin->nlam)
            {
                memcpy(bout->lam_um, bin->lam_um, (size_t) bin->nlam * sizeof(float));
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
        {
            if (!node_live[i])
            {
                continue;
            }
            uint32_t nl = (bin->nlam >= 1u) ? bin->nlam : 1u;
            if (nd->refl_idx >= 0 && beam_needed[nd->refl_idx])
            {
                cacaosim_beam_slot_t *br = &ctx->beams[nd->refl_idx];
                bench_dag_prop_disp(&bin->disp, &nd->cfg.reg_refl, &br->disp);
                br->poly_mode = bin->poly_mode;
                if (bin->nlam > 1u && br->nlam == bin->nlam)
                {
                    memcpy(br->lam_um, bin->lam_um, (size_t) bin->nlam * sizeof(float));
                }
                if (!nd->alias_refl)
                {
                    for (uint32_t c = 0; c < nl; c++)
                    {
                        size_t off = (size_t) c * ctx->npix_wf;
                        if (ctx->use_cuda)
                        {
                            cacaosim_cuda_beam_relay(bin->d_opd + off, bin->d_amp + off,
                                                     nd->d_ncpa_refl, nd->d_pup_refl,
                                                     &nd->cfg.reg_refl, ctx->nwf, br->d_opd + off,
                                                     br->d_amp + off, ctx->cuda_stream);
                        }
                        else
                        {
                            cacaosim_beam_relay_cpu(bin->opd + off, bin->amp + off,
                                                    nd->h_ncpa_refl, nd->h_pup_refl,
                                                    &nd->cfg.reg_refl, ctx->nwf, br->opd + off,
                                                    br->amp + off);
                        }
                    }
                }
            }
            if (nd->trans_idx >= 0 && beam_needed[nd->trans_idx])
            {
                cacaosim_beam_slot_t *bt = &ctx->beams[nd->trans_idx];
                if (ctx->calib_fast)
                {
                    memset(&bt->disp, 0, sizeof(bt->disp));
                }
                else if (nd->cfg.trans_optic.enabled)
                {
                    cacaosim_disp_t t_disp;
                    cacaosim_optic_step(&nd->optic_ctx, (double) ctx->cfg.tel_diam_m, &bin->disp,
                                        NULL, &t_disp, NULL);
                    bench_dag_prop_disp(&t_disp, &nd->cfg.reg_trans, &bt->disp);
                }
                else
                {
                    bench_dag_prop_disp(&bin->disp, &nd->cfg.reg_trans, &bt->disp);
                }
                bt->poly_mode = bin->poly_mode;
                if (bin->nlam > 1u && bt->nlam == bin->nlam)
                {
                    memcpy(bt->lam_um, bin->lam_um, (size_t) bin->nlam * sizeof(float));
                }
                if (!nd->alias_trans)
                {
                    for (uint32_t c = 0; c < nl; c++)
                    {
                        size_t off = (size_t) c * ctx->npix_wf;
                        if (ctx->use_cuda)
                        {
                            cacaosim_cuda_beam_relay(bin->d_opd + off, bin->d_amp + off,
                                                     nd->d_ncpa_trans, nd->d_pup_trans,
                                                     &nd->cfg.reg_trans, ctx->nwf, bt->d_opd + off,
                                                     bt->d_amp + off, ctx->cuda_stream);
                        }
                        else
                        {
                            cacaosim_beam_relay_cpu(bin->opd + off, bin->amp + off,
                                                    nd->h_ncpa_trans, nd->h_pup_trans,
                                                    &nd->cfg.reg_trans, ctx->nwf, bt->opd + off,
                                                    bt->amp + off);
                        }
                    }
                }
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            if (!node_live[i])
            {
                continue;
            }
            cacaosim_beam_slot_t *bout = &ctx->beams[nd->out_idx];
            cacaosim_beam_slot_t *blow = (nd->lowfs_idx >= 0) ? &ctx->beams[nd->lowfs_idx] : NULL;
            uint32_t              nl   = (bin->nlam >= 1u) ? bin->nlam : 1u;

            if (nl > 1u)
            {
                cacaosim_coro_set_in_lambdas(&nd->coro_ctx, bin->lam_um, nl);
            }
            cacaosim_coro_set_disp(&nd->coro_ctx, &bin->disp, ctx->cfg.tel_diam_m,
                                   bin->poly_mode);
            cacaosim_coro_step_poly(&nd->coro_ctx, bin->opd, bin->amp, nl, ctx->npix_wf, bout->opd,
                                    bout->amp, ctx->npix_wf, blow ? blow->opd : NULL,
                                    blow ? blow->amp : NULL, bin->d_opd, bin->d_amp, bout->d_opd,
                                    bout->d_amp, blow ? blow->d_opd : NULL,
                                    blow ? blow->d_amp : NULL);
            cacaosim_disp_zero(&bout->disp);
            if (blow != NULL)
            {
                cacaosim_disp_zero(&blow->disp);
            }
            bout->poly_mode = (bout->nlam > 1u) ? (int32_t) CACAOSIM_POLY_COMPLEX_FIELD
                                                : (int32_t) CACAOSIM_POLY_NONE;
            if (blow != NULL)
            {
                blow->disp.active = 0;
                blow->poly_mode   = (blow->nlam > 1u) ? (int32_t) CACAOSIM_POLY_COMPLEX_FIELD
                                                      : (int32_t) CACAOSIM_POLY_NONE;
            }
            if (!ctx->connect_shm)
            {
                if (ctx->use_cuda)
                {
                    cacaosim_coro_readout_telemetry_async(
                        &nd->coro_ctx, nd->coro_ctx.cpu_pre_lyot_int, NULL, 0);
                    coro_pend_finish[i] = 1u;
                    any_async_readout   = 1;
                }
            }
            else if (!ctx->calib_fast &&
                     (nd->img_pre_lyot.ID != -1 || nd->img_pre_lyot_long.ID != -1) &&
                     (((nd->coro_ctx.long_cnt % 8ULL) == 0ULL) || ctx->wfstat_snap_active ||
                      nd->coro_ctx.long_cnt <= 2ULL))
            {
                if (nd->img_pre_lyot.ID != -1)
                {
                    nd->img_pre_lyot.md->write = 1;
                }
                if (nd->img_pre_lyot_long.ID != -1)
                {
                    nd->img_pre_lyot_long.md->write = 1;
                }
                cacaosim_coro_readout_telemetry_async(
                    &nd->coro_ctx,
                    (nd->img_pre_lyot.ID != -1) ? nd->img_pre_lyot.im->array.F : NULL,
                    (nd->img_pre_lyot_long.ID != -1) ? nd->img_pre_lyot_long.im->array.F : NULL, 0);
                coro_pend_finish[i] = 1u;
                any_async_readout   = 1;
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_WFE)
        {
            if (!node_live[i])
            {
                continue;
            }
            cacaosim_beam_slot_t *bout  = &ctx->beams[nd->out_idx];
            const float          *h_wfe = (ctx->connect_shm && nd->img_wfe.ID != -1)
                                              ? nd->img_wfe.im->array.F
                                              : nd->wfe_m_buf;
            if (ctx->use_cuda && ctx->connect_shm && nd->img_wfe.ID != -1 &&
                nd->img_wfe.md->cnt0 != nd->wfe_cnt0)
            {
                cacaosim_cuda_h2d_f32(nd->d_wfe_m, h_wfe, ctx->npix_wf, ctx->cuda_stream);
                nd->wfe_cnt0 = nd->img_wfe.md->cnt0;
            }

            float    wfe_to_um = 1.0e6f * nd->cfg.wfe_gain;
            uint32_t nl        = (bin->nlam >= 1u) ? bin->nlam : 1u;
            for (uint32_t c = 0; c < nl; c++)
            {
                size_t off = (size_t) c * ctx->npix_wf;
                if (ctx->use_cuda)
                {
                    cacaosim_cuda_beam_apply_wfe(bin->d_opd + off, bin->d_amp + off, nd->d_wfe_m,
                                                 wfe_to_um, &nd->cfg.reg, ctx->nwf,
                                                 bout->d_opd + off, bout->d_amp + off,
                                                 ctx->cuda_stream);
                }
                else
                {
                    cacaosim_beam_apply_wfe_cpu(bin->opd + off, bin->amp + off, h_wfe, wfe_to_um,
                                                &nd->cfg.reg, ctx->nwf, bout->opd + off,
                                                bout->amp + off);
                }
            }
            bench_dag_prop_disp(&bin->disp, &nd->cfg.reg, &bout->disp);
            bout->poly_mode = bin->poly_mode;
            if (bin->nlam > 1u && bout->nlam == bin->nlam)
            {
                memcpy(bout->lam_um, bin->lam_um, (size_t) bin->nlam * sizeof(float));
            }
        }
        else
        {
            if (!sens_accum[i] && !sens_read[i])
            {
                continue;
            }

            const float *h_opd = bin->opd;
            const float *h_amp = bin->amp;
            const float *d_opd = bin->d_opd;
            const float *d_amp = bin->d_amp;
            uint32_t     nl    = (bin->nlam >= 1u) ? bin->nlam : 1u;

            if (sens_accum[i] && nd->has_reg)
            {
                for (uint32_t c = 0; c < nl; c++)
                {
                    size_t off = (size_t) c * ctx->npix_wf;
                    if (ctx->use_cuda)
                    {
                        cacaosim_cuda_beam_relay(bin->d_opd + off, bin->d_amp + off, NULL, NULL,
                                                 &nd->cfg.reg, ctx->nwf, nd->d_reg_opd + off,
                                                 nd->d_reg_amp + off, ctx->cuda_stream);
                    }
                    else
                    {
                        cacaosim_beam_relay_cpu(bin->opd + off, bin->amp + off, NULL, NULL,
                                                &nd->cfg.reg, ctx->nwf, nd->reg_opd + off,
                                                nd->reg_amp + off);
                    }
                }
                if (ctx->use_cuda)
                {
                    d_opd = nd->d_reg_opd;
                    d_amp = nd->d_reg_amp;
                }
                else
                {
                    h_opd = nd->reg_opd;
                    h_amp = nd->reg_amp;
                }
            }

            uint16_t *dst_u16 = (ctx->connect_shm && nd->img_cam.ID != -1 && nd->out_dtype == 0)
                                    ? nd->img_cam.im->array.UI16
                                    : nd->cam_u16;
            float    *dst_f32 = (ctx->connect_shm && nd->img_cam.ID != -1 && nd->out_dtype != 0)
                                    ? nd->img_cam.im->array.F
                                    : nd->cam_f32;
            const float *s_ncpa =
                (ctx->connect_shm && nd->img_ncpa.ID != -1) ? nd->img_ncpa.im->array.F : NULL;

            cacaosim_disp_t        reg_disp;
            const cacaosim_disp_t *eff_disp = &bin->disp;
            if (nd->has_reg && cacaosim_disp_any_active(&bin->disp))
            {
                bench_dag_prop_disp(&bin->disp, &nd->cfg.reg, &reg_disp);
                eff_disp = &reg_disp;
            }

            if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
            {
                nd->pyrwfs_ctx.force_full_mod = is_static_cal ? 1 : 0;
                if (sens_accum[i])
                {
                    cacaosim_pyrwfs_set_disp(&nd->pyrwfs_ctx, eff_disp, ctx->cfg.tel_diam_m,
                                             bin->poly_mode);
                    cacaosim_pyrwfs_accum_beam_poly(&nd->pyrwfs_ctx, h_opd, h_amp,
                                                    (nl > 1u) ? bin->lam_um : NULL, nl,
                                                    ctx->npix_wf, s_ncpa, d_opd, d_amp,
                                                    nd->cfg.pyrwfs.mod_rad_ld);
                }
                if (sens_read[i] && nd->pyrwfs_ctx.subframe_cnt >= 1u)
                {
                    if (ctx->connect_shm && nd->img_cam.ID != -1)
                    {
                        nd->img_cam.md->write = 1;
                    }
                    cacaosim_det_cfg_t det_cfg = bench_sensor_det(ctx, &nd->cfg.pyrwfs.det);
                    cacaosim_pyrwfs_readout_async(&nd->pyrwfs_ctx, &det_cfg, dst_u16, dst_f32);
                    nd->ready_this_tick = 1;
                    any_async_readout   = 1;
                }
                nd->prev_subframe_cnt = nd->pyrwfs_ctx.subframe_cnt;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
            {
                if (sens_accum[i])
                {
                    cacaosim_shwfs_set_disp(&nd->shwfs_ctx, eff_disp, ctx->cfg.tel_diam_m,
                                            bin->poly_mode);
                    cacaosim_shwfs_accum_beam_poly(&nd->shwfs_ctx, h_opd, h_amp,
                                                   (nl > 1u) ? bin->lam_um : NULL, nl,
                                                   ctx->npix_wf, s_ncpa, d_opd, d_amp);
                }
                if (sens_read[i] && nd->shwfs_ctx.subframe_cnt >= 1u)
                {
                    if (ctx->connect_shm && nd->img_cam.ID != -1)
                    {
                        nd->img_cam.md->write = 1;
                    }
                    cacaosim_det_cfg_t det_cfg = bench_sensor_det(ctx, &nd->cfg.shwfs.det);
                    cacaosim_shwfs_readout(&nd->shwfs_ctx, &det_cfg, dst_u16, dst_f32);
                    nd->ready_this_tick = 1;
                }
                nd->prev_subframe_cnt = nd->shwfs_ctx.subframe_cnt;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
            {
                if (sens_accum[i])
                {
                    cacaosim_zwfs_set_disp(&nd->zwfs_ctx, eff_disp, ctx->cfg.tel_diam_m,
                                           bin->poly_mode);
                    cacaosim_zwfs_accum_beam_poly(&nd->zwfs_ctx, h_opd, h_amp,
                                                  (nl > 1u) ? bin->lam_um : NULL, nl,
                                                  ctx->npix_wf, s_ncpa, d_opd, d_amp);
                }
                if (sens_read[i] && nd->zwfs_ctx.subframe_cnt >= 1u)
                {
                    if (ctx->connect_shm && nd->img_cam.ID != -1)
                    {
                        nd->img_cam.md->write = 1;
                    }
                    cacaosim_det_cfg_t det_cfg = bench_sensor_det(ctx, &nd->cfg.zwfs.det);
                    cacaosim_zwfs_readout(&nd->zwfs_ctx, &det_cfg, dst_u16, dst_f32);
                    nd->ready_this_tick = 1;
                }
                nd->prev_subframe_cnt = nd->zwfs_ctx.subframe_cnt;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
            {
                if (sens_accum[i])
                {
                    if (nl > 1u)
                    {
                        uint32_t cap_in = (nl <= (uint32_t) CACAOSIM_FPCAM_MAX_LAMBDA)
                                              ? nl
                                              : (uint32_t) CACAOSIM_FPCAM_MAX_LAMBDA;
                        nd->fpcam_ctx.cfg.has_in_lam = 1;
                        memcpy(nd->fpcam_ctx.cfg.in_lam_um, bin->lam_um,
                               (size_t) cap_in * sizeof(float));
                    }
                    cacaosim_fpcam_set_disp(&nd->fpcam_ctx, eff_disp, ctx->cfg.tel_diam_m,
                                            bin->poly_mode);
                    cacaosim_fpcam_accum_beam_poly(&nd->fpcam_ctx, h_opd, h_amp, nl, ctx->npix_wf,
                                                   s_ncpa, d_opd, d_amp);
                }
                if (sens_read[i] && nd->fpcam_ctx.subframe_cnt >= 1u)
                {
                    uint64_t next_long = nd->fpcam_ctx.long_cnt + 1ULL;
                    int      copy_long = (!ctx->use_cuda || nd->eff_navg >= 4u ||
                                          next_long <= 32ULL || ((next_long & 3ULL) == 0ULL));
                    float   *dst_long  = copy_long
                                             ? ((ctx->connect_shm && nd->img_long.ID != -1)
                                                    ? nd->img_long.im->array.F
                                                    : nd->long_f32)
                                             : NULL;
                    if (ctx->connect_shm && nd->img_cam.ID != -1)
                    {
                        nd->img_cam.md->write = 1;
                    }
                    if (copy_long && ctx->connect_shm && nd->img_long.ID != -1)
                    {
                        nd->img_long.md->write = 1;
                    }
                    cacaosim_det_cfg_t det_cfg = bench_sensor_det(ctx, &nd->cfg.fpcam.det);
                    cacaosim_fpcam_readout_async(&nd->fpcam_ctx, &det_cfg, dst_u16, dst_f32,
                                                 dst_long);
                    nd->ready_this_tick = 1;
                    fp_pend_finish[i]   = 1u;
                    any_async_readout   = 1;
                }
                nd->prev_subframe_cnt = nd->fpcam_ctx.subframe_cnt;
            }
        }
    }

    /* 3. Coalesced single-sync D2H completion & SHM semaphore publication across all nodes */
    int any_d2h = 0;
    if (any_dm_d2h)
    {
        for (uint32_t i = 0; i < ctx->n_nodes; i++)
        {
            if (!dm_pend_d2h[i])
            {
                continue;
            }
            cacaosim_bench_node_t *nd = &ctx->nodes[i];
            nd->img_opd.md->write     = 1;
            cacaosim_cuda_d2h_f32(nd->img_opd.im->array.F, nd->dm_ctx.d_opd_out, ctx->npix_wf,
                                  ctx->cuda_stream);
            any_d2h = 1;
        }
    }
    if (do_export)
    {
        for (uint32_t b = 0; b < ctx->n_beams; b++)
        {
            cacaosim_beam_slot_t *bs = &ctx->beams[b];
            if (!bs->export_shm || bs->img_shm.ID == -1 || bs->img_shm.im == NULL)
            {
                continue;
            }
            bs->img_shm.md->write = 1;
            uint32_t nl           = (bs->nlam >= 1u) ? bs->nlam : 1u;
            uint32_t max_nl       = bs->img_shm.md->size[2] / 2u;
            if (nl > max_nl)
            {
                nl = max_nl;
            }
            float *dst = bs->img_shm.im->array.F;
            for (uint32_t c = 0; c < nl; c++)
            {
                size_t src_off = (size_t) c * ctx->npix_wf;
                size_t dst_opd = (size_t) (2u * c) * ctx->npix_wf;
                size_t dst_amp = (size_t) (2u * c + 1u) * ctx->npix_wf;
                if (ctx->use_cuda)
                {
                    cacaosim_cuda_d2h_f32(dst + dst_opd, bs->d_opd + src_off, ctx->npix_wf,
                                          ctx->cuda_stream);
                    cacaosim_cuda_d2h_f32(dst + dst_amp, bs->d_amp + src_off, ctx->npix_wf,
                                          ctx->cuda_stream);
                    any_d2h = 1;
                }
                else
                {
                    memcpy(dst + dst_opd, bs->opd + src_off, ctx->npix_wf * sizeof(float));
                    memcpy(dst + dst_amp, bs->amp + src_off, ctx->npix_wf * sizeof(float));
                }
            }
        }
    }

    if (ctx->use_cuda && (any_async_readout || any_d2h))
    {
        cacaosim_cuda_stream_sync(ctx->cuda_stream);
    }

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (coro_pend_finish[i])
        {
            cacaosim_coro_readout_telemetry_finish(&nd->coro_ctx);
            if (ctx->connect_shm)
            {
                if (nd->img_pre_lyot.ID != -1)
                {
                    cacaosim_coro_shm_write_kw(
                        nd->img_pre_lyot.im, nd->coro_ctx.long_frac_lowfs,
                        nd->coro_ctx.last_frac_lowfs, nd->coro_ctx.long_frac_pre_lyot,
                        nd->coro_ctx.last_frac_pre_lyot, nd->coro_ctx.long_frac_lyot_trans,
                        nd->coro_ctx.last_frac_lyot_trans, nd->coro_ctx.long_cnt);
                    processinfo_update_output_stream(pinfo, nd->img_pre_lyot.im, trig_im);
                }
                if (nd->img_pre_lyot_long.ID != -1)
                {
                    cacaosim_coro_shm_write_kw(
                        nd->img_pre_lyot_long.im, nd->coro_ctx.long_frac_lowfs,
                        nd->coro_ctx.last_frac_lowfs, nd->coro_ctx.long_frac_pre_lyot,
                        nd->coro_ctx.last_frac_pre_lyot, nd->coro_ctx.long_frac_lyot_trans,
                        nd->coro_ctx.last_frac_lyot_trans, nd->coro_ctx.long_cnt);
                    processinfo_update_output_stream(pinfo, nd->img_pre_lyot_long.im, trig_im);
                }
            }
        }
        if (!nd->ready_this_tick)
        {
            continue;
        }
        if (fp_pend_finish[i])
        {
            cacaosim_fpcam_readout_finish(&nd->fpcam_ctx);
            if (!nd->cfg.is_wfs)
            {
                ctx->last_strehl_inst = nd->fpcam_ctx.last_strehl_peak;
                ctx->last_strehl_ave  = nd->fpcam_ctx.long_strehl_peak;
            }
            if (ctx->connect_shm && nd->img_long.ID != -1)
            {
                cacaosim_fpcam_shm_write_kw(
                    nd->img_long.im, nd->fpcam_ctx.long_strehl_peak,
                    nd->fpcam_ctx.last_strehl_peak, nd->fpcam_ctx.last_strehl_axis,
                    nd->fpcam_ctx.long_cnt);
                processinfo_update_output_stream(pinfo, nd->img_long.im, trig_im);
            }
        }
        if (ctx->connect_shm && nd->img_cam.ID != -1)
        {
            processinfo_update_output_stream(pinfo, nd->img_cam.im, trig_im);
        }
    }

    if (any_dm_d2h)
    {
        for (uint32_t i = 0; i < ctx->n_nodes; i++)
        {
            if (dm_pend_d2h[i])
            {
                cacaosim_bench_node_t *nd = &ctx->nodes[i];
                processinfo_update_output_stream(pinfo, nd->img_opd.im, nd->img_cmd.im);
            }
        }
    }
    if (do_export)
    {
        for (uint32_t b = 0; b < ctx->n_beams; b++)
        {
            cacaosim_beam_slot_t *bs = &ctx->beams[b];
            if (!bs->export_shm || bs->img_shm.ID == -1 || bs->img_shm.im == NULL)
            {
                continue;
            }
            cacaosim_beam_shm_write_spec(bs->img_shm.im, &bs->spec);
            cacaosim_beam_shm_write_disp(bs->img_shm.im, &bs->disp);
            cacaosim_beam_shm_write_poly_mode(bs->img_shm.im, bs->poly_mode);
            cacaosim_beam_shm_write_diam(bs->img_shm.im, ctx->cfg.tel_diam_m);
            if (bs->nlam > 1u)
            {
                cacaosim_beam_shm_write_poly_wls(bs->img_shm.im, bs->lam_um, bs->nlam);
            }
            processinfo_update_output_stream(pinfo, bs->img_shm.im, trig_im);
        }
    }

    ctx->tick_cnt++;
}

/**
 * cacaosim_bench_find_dm() - Resolve a DM node identifier to its compact DM slot index
 * @ctx: Initialized bench context (may be NULL)
 * @id:  NUL-terminated DM node `id` (e.g. `"woofer"` or `"tweeter"`; may be NULL)
 *
 * Role:
 *   Looks up `@id` across `ctx->dm_node_idx[0..n_dms-1]` and returns the compact DM slot index
 *   accepted by `cacaosim_bench_dm_cmd_ptr()`.
 *
 * Rationale:
 *   Separates string-based lookup (performed once during test/controller setup) from O(1) slot
 *   indexing inside high-rate in-process control loops.
 *
 * Return: Compact DM slot index in `[0, n_dms - 1]` on match, or `-1` if not found / NULL args.
 */
int cacaosim_bench_find_dm(const cacaosim_bench_ctx_t *ctx, const char *id)
{
    if (ctx == NULL || id == NULL)
    {
        return -1;
    }
    for (uint32_t d = 0; d < ctx->n_dms; d++)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[ctx->dm_node_idx[d]];
        if (strcmp(nd->cfg.id, id) == 0)
        {
            return (int) d;
        }
    }
    return -1;
}

/**
 * cacaosim_bench_find_sensor() - Resolve a sensor node identifier to its compact sensor slot index
 * @ctx: Initialized bench context (may be NULL)
 * @id:  NUL-terminated sensor node `id` (e.g. `"pyr"`, `"lowfs"`, `"sci"`; may be NULL)
 *
 * Role:
 *   Looks up `@id` across `ctx->sensor_node_idx[0..n_sensors-1]` and returns the compact sensor
 *   slot index accepted by `cacaosim_bench_sensor_f32()` and `cacaosim_bench_sensor_u16()`.
 *
 * Rationale:
 *   Allows headless CTest verification suites and embedded benchmarks to bind named WFS/camera
 *   outputs once at startup without hardcoding topological node indices.
 *
 * Return: Compact sensor slot index in `[0, n_sensors - 1]`, or `-1` if not found / NULL args.
 */
int cacaosim_bench_find_sensor(const cacaosim_bench_ctx_t *ctx, const char *id)
{
    if (ctx == NULL || id == NULL)
    {
        return -1;
    }
    for (uint32_t s = 0; s < ctx->n_sensors; s++)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[ctx->sensor_node_idx[s]];
        if (strcmp(nd->cfg.id, id) == 0)
        {
            return (int) s;
        }
    }
    return -1;
}

/**
 * cacaosim_bench_dm_cmd_ptr() - Obtain a writable pointer to a DM node's actuator command buffer
 * @ctx:     Initialized bench context (may be NULL)
 * @dm_slot: Compact DM slot index returned by `cacaosim_bench_find_dm()`
 *
 * Role:
 *   Returns the `[nact_x x nact_y]` `float32` command array read by `cacaosim_bench_step()` for
 *   the specified DM, seamlessly selecting either the attached SHM `img_cmd` array (when
 *   `connect_shm != 0`) or the internal aligned host buffer `nd->cmd_buf` (headless mode).
 *
 * Rationale:
 *   Provides a single uniform zero-copy command injection API regardless of whether the bench is
 *   backed by `milk` shared memory or running standalone in unit tests and benchmarks.
 *
 * Return: Writable `float *` command array of length `nact_x * nact_y`, or `NULL` if invalid.
 */
float *cacaosim_bench_dm_cmd_ptr(cacaosim_bench_ctx_t *ctx, int dm_slot)
{
    if (ctx == NULL || dm_slot < 0 || (uint32_t) dm_slot >= ctx->n_dms)
    {
        return NULL;
    }
    cacaosim_bench_node_t *nd = &ctx->nodes[ctx->dm_node_idx[dm_slot]];
    if (ctx->connect_shm && nd->img_cmd.ID != -1)
    {
        return nd->img_cmd.im->array.F;
    }
    return nd->cmd_buf;
}

/**
 * cacaosim_bench_sensor_f32() - Obtain a read-only pointer to a sensor's float32 detector frame
 * @ctx:         Initialized bench context (may be NULL)
 * @sensor_slot: Compact sensor slot index returned by `cacaosim_bench_find_sensor()`
 *
 * Role:
 *   Returns the `[ncam x ncam]` `float32` output image buffer populated on readout ticks when the
 *   sensor's `out_dtype != 0`, resolving transparently to SHM (`img_cam.im->array.F`) or internal
 *   host memory (`nd->cam_f32`).
 *
 * Rationale:
 *   Lets headless tests, calibration loops, and benchmarks inspect calibrated `float32` detector
 *   frames directly without touching SHM files or duplicating output buffers.
 *
 * Return: Read-only `const float *` frame pointer, or `NULL` if `@ctx` or `@sensor_slot` invalid.
 */
const float *cacaosim_bench_sensor_f32(const cacaosim_bench_ctx_t *ctx, int sensor_slot)
{
    if (ctx == NULL || sensor_slot < 0 || (uint32_t) sensor_slot >= ctx->n_sensors)
    {
        return NULL;
    }
    const cacaosim_bench_node_t *nd = &ctx->nodes[ctx->sensor_node_idx[sensor_slot]];
    if (ctx->connect_shm && nd->img_cam.ID != -1 && nd->out_dtype != 0)
    {
        return nd->img_cam.im->array.F;
    }
    return nd->cam_f32;
}

/**
 * cacaosim_bench_sensor_u16() - Obtain a read-only pointer to a sensor's uint16 detector frame
 * @ctx:         Initialized bench context (may be NULL)
 * @sensor_slot: Compact sensor slot index returned by `cacaosim_bench_find_sensor()`
 *
 * Role:
 *   Returns the `[ncam x ncam]` `uint16_t` camera ADU buffer populated on readout ticks when the
 *   sensor's `out_dtype == 0`, resolving transparently to SHM (`img_cam.im->array.UI16`) or
 *   internal host memory (`nd->cam_u16`).
 *
 * Rationale:
 *   Mirrors hardware camera link / CoaXPress raw `uint16` ADU readout streams in both SHM-attached
 *   and standalone headless test environments.
 *
 * Return: Read-only `const uint16_t *` frame pointer, or `NULL` if `@ctx` / `@sensor_slot` invalid.
 */
const uint16_t *cacaosim_bench_sensor_u16(const cacaosim_bench_ctx_t *ctx, int sensor_slot)
{
    if (ctx == NULL || sensor_slot < 0 || (uint32_t) sensor_slot >= ctx->n_sensors)
    {
        return NULL;
    }
    const cacaosim_bench_node_t *nd = &ctx->nodes[ctx->sensor_node_idx[sensor_slot]];
    if (ctx->connect_shm && nd->img_cam.ID != -1 && nd->out_dtype == 0)
    {
        return nd->img_cam.im->array.UI16;
    }
    return nd->cam_u16;
}

int cacaosim_bench_find_beam(const cacaosim_bench_ctx_t *ctx, const char *name)
{
    if (ctx == NULL)
    {
        return -1;
    }
    return bench_dag_find_beam_name(ctx, name);
}

IMAGE *cacaosim_bench_find_dm_stream(const cacaosim_bench_ctx_t *ctx, const char *spec)
{
    if (ctx == NULL || !ctx->connect_shm || spec == NULL || spec[0] == '\0' ||
        strcmp(spec, "none") == 0)
    {
        return NULL;
    }
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind != CACAOSIM_NODE_DM || nd->img_cmd.ID == -1)
        {
            continue;
        }
        if (strcmp(nd->cfg.in_cmd, spec) == 0 || strcmp(nd->cfg.id, spec) == 0)
        {
            return nd->img_cmd.im;
        }
    }
    return NULL;
}

void cacaosim_bench_reset_wfs_accum(cacaosim_bench_ctx_t *ctx)
{
    if (ctx == NULL)
    {
        return;
    }
    ctx->wf_interp_primed  = 0;
    ctx->amp_interp_primed = 0;
    ctx->wf_substep        = 0u;
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind >= CACAOSIM_NODE_PYRWFS && nd->cfg.kind <= CACAOSIM_NODE_FPCAM)
        {
            nd->clock_phase       = nd->clock_phase_init;
            nd->prev_subframe_cnt = 0u;
        }
        if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs_ctx.subframe_cnt   = 0u;
            nd->pyrwfs_ctx.force_full_mod = 0;
            nd->pyrwfs_ctx.slice_cursor   =
                (nd->pyrwfs_ctx.n_slices > 1 && nd->clock_phase_init > 0.0)
                    ? (((int32_t) floor(nd->clock_phase_init *
                                        (double) nd->pyrwfs_ctx.n_slices)) %
                       nd->pyrwfs_ctx.n_slices)
                    : 0;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs_ctx.subframe_cnt = 0u;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs_ctx.subframe_cnt = 0u;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
        {
            nd->fpcam_ctx.subframe_cnt = 0u;
        }
    }
}

void cacaosim_bench_reset_fpcam_accum(cacaosim_bench_ctx_t *ctx)
{
    if (ctx == NULL)
    {
        return;
    }
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
        {
            nd->clock_phase            = nd->clock_phase_init;
            nd->prev_subframe_cnt      = 0u;
            nd->fpcam_ctx.subframe_cnt = 0u;
        }
    }
}

static int bind_single_export_beam(
    cacaosim_bench_ctx_t *ctx,
    uint32_t              bidx,
    char                 *err_buf,
    size_t                err_cap)
{
    cacaosim_beam_slot_t *bs = &ctx->beams[bidx];
    if (bs->export_shm && bs->img_shm.ID != -1)
    {
        return 0;
    }
    uint32_t nl = (bs->nlam >= 1u) ? bs->nlam : 1u;
    bs->img_shm = cacaosim_beam_shm_create(bs->name, ctx->nwf, 2u * nl);
    if (bs->img_shm.ID == -1)
    {
        bench_dag_err(err_buf, err_cap, "Failed creating export SHM stream for beam '%s'",
                      bs->name);
        return -1;
    }
    if (bs->img_shm.im != NULL && bs->img_shm.im->array.F != NULL)
    {
        float *dst = bs->img_shm.im->array.F;
        for (uint32_t c = 0; c < nl; c++)
        {
            float *dst_opd = dst + (size_t) (2u * c) * ctx->npix_wf;
            float *dst_amp = dst + (size_t) (2u * c + 1u) * ctx->npix_wf;
            memset(dst_opd, 0, ctx->npix_wf * sizeof(float));
            if (ctx->pup_ptr != NULL)
            {
                memcpy(dst_amp, ctx->pup_ptr, ctx->npix_wf * sizeof(float));
            }
        }
    }
    cacaosim_beam_shm_init_kw(bs->img_shm.im);
    cacaosim_beam_shm_write_spec(bs->img_shm.im, &bs->spec);
    cacaosim_beam_shm_write_disp(bs->img_shm.im, &bs->disp);
    cacaosim_beam_shm_write_poly_mode(bs->img_shm.im, bs->poly_mode);
    cacaosim_beam_shm_write_diam(bs->img_shm.im, ctx->cfg.tel_diam_m);
    if (nl > 1u)
    {
        cacaosim_beam_shm_write_poly_kw(bs->img_shm.im, nl, bs->lam_um[0], bs->lam_um[nl - 1u]);
        cacaosim_beam_shm_write_poly_wls(bs->img_shm.im, bs->lam_um, nl);
    }
    bs->export_shm = 1;
    return 0;
}

int cacaosim_bench_bind_export_beams(
    cacaosim_bench_ctx_t *ctx,
    const char           *csv_beams,
    char                 *err_buf,
    size_t                err_cap)
{
    if (ctx == NULL)
    {
        bench_dag_err(err_buf, err_cap, "NULL bench context");
        return -1;
    }
    if (!ctx->connect_shm || csv_beams == NULL || csv_beams[0] == '\0')
    {
        return 0;
    }

    char copy[512];
    snprintf(copy, sizeof(copy), "%s", csv_beams);
    char *p        = copy;
    int   any_bind = 0;

    while (*p != '\0')
    {
        while (*p == ' ' || *p == '\t' || *p == ',')
        {
            p++;
        }
        if (*p == '\0')
        {
            break;
        }
        char *tok = p;
        while (*p != '\0' && *p != ',')
        {
            p++;
        }
        char *end = p;
        if (*p == ',')
        {
            *p++ = '\0';
        }
        while (end > tok && (end[-1] == ' ' || end[-1] == '\t'))
        {
            *--end = '\0';
        }
        if (tok[0] == '\0')
        {
            continue;
        }
        if (strcmp(tok, "*") == 0 || strcmp(tok, "all") == 0)
        {
            for (uint32_t b = 0; b < ctx->n_beams; b++)
            {
                if (bind_single_export_beam(ctx, b, err_buf, err_cap) != 0)
                {
                    return -1;
                }
                any_bind = 1;
            }
        }
        else
        {
            int bidx = bench_dag_find_beam_name(ctx, tok);
            if (bidx < 0)
            {
                bench_dag_err(err_buf, err_cap, "Unknown beam '%s' in .export_beams", tok);
                return -1;
            }
            if (bind_single_export_beam(ctx, (uint32_t) bidx, err_buf, err_cap) != 0)
            {
                return -1;
            }
            any_bind = 1;
        }
    }

    ctx->export_beams_active = any_bind ? 1 : 0;
    return 0;
}
