// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_dag_init.c
 * @brief   Multi-stage optical bench engine allocation, teardown, and diagnostic summary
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
 * cacaosim_bench_init() - Compile, allocate, and bind a runnable multi-stage CPU/CUDA bench DAG
 * @ctx:         Destination runtime bench context zeroed and initialized (must not be NULL).
 * @cfg:         Read-only parsed bench configuration to compile (must not be NULL).
 * @ext_pup:     Optional caller-owned `[nwf * nwf]` pupil amplitude array (overrides SHM/fallback
 *               when non-NULL).
 * @connect_shm: Non-zero to bind/create `ImageStreamIO` SHM streams; 0 for standalone pure-C mode.
 * @err_buf:     Optional diagnostic buffer populated on failure (may be NULL).
 * @err_cap:     Capacity of @err_buf in bytes.
 *
 * Role:
 *   Performs end-to-end transactional setup of the optical bench:
 *     1. Compiles DAG topology via `bench_dag_topo_sort_and_wire_beams()`;
 *     2. Creates a dedicated non-blocking `cudaStream_t` when CUDA is enabled and available;
 *     3. Resolves the entrance pupil (`ext_pup` > SHM `in_pup` > anti-aliased `fallback_pup`) and
 *        uploads static entrance maps to GPU VRAM;
 *     4. Allocates `[1, nwf, nwf]` host/device `[OPD_um, Amplitude]` buffers for all named beams;
 *     5. Resolves multi-rate `eff_navg` cadences and propagates 32-bin stellar spectra;
 *     6. Initializes every node in topological order, binding SHM streams (or host buffers),
 *        loading custom coronagraph FITS/SHM masks, synthesizing missing `[m]` static WFE streams,
 *        propagating polychromatic `[nlam, nwf, nwf]` beam upgrades downstream of broadband
 *        coronagraphs, and synchronizing the CUDA stream before returning.
 *
 * Rationale:
 *   Initializing nodes strictly in topological order allows polychromatic channel counts (`nlam`)
 *   and wavelength grids (`lam_um[]`) emitted by an upstream coronagraph to cascade naturally
 *   through intermediate DMs, splitters, and WFEs into downstream `fpcam` broadband MFT/FFT plans,
 *   while calling `cacaosim_bench_free(ctx)` on any failure prevents partial resource leaks.
 *
 * Return: 0 on success, -1 on topology, memory, mask I/O, or SHM error.
 */
int cacaosim_bench_init(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
    const float                *ext_pup,
    int32_t                     connect_shm,
    char                       *err_buf,
    size_t                      err_cap)
{
    if (ctx == NULL || cfg == NULL)
    {
        bench_dag_err(err_buf, err_cap, "NULL bench context or config");
        return -1;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->img_pup.ID  = -1;
    ctx->img_ncpa.ID = -1;
    ctx->img_wf.ID   = -1;
    ctx->img_amp.ID  = -1;
    ctx->cfg         = *cfg;
    ctx->connect_shm = connect_shm;
    ctx->nwf         = cfg->nwf;
    ctx->npix_wf     = (uint64_t) cfg->nwf * cfg->nwf;

    if (bench_dag_topo_sort_and_wire_beams(ctx, cfg, err_buf, err_cap) != 0)
    {
        return -1;
    }

    bench_dag_resolve_bench_timing(ctx);

    int want_cuda = (cfg->backend == CACAOSIM_BACKEND_AUTO ||
                     cfg->backend == CACAOSIM_BACKEND_CUDA);
    if (want_cuda && cacaosim_cuda_available())
    {
        ctx->cuda_stream = cacaosim_cuda_stream_create();
        if (ctx->cuda_stream != NULL)
        {
            ctx->use_cuda = 1;
        }
    }
    int32_t eff_backend = ctx->use_cuda ? CACAOSIM_BACKEND_CUDA : CACAOSIM_BACKEND_CPU;

    /* Entrance pupil and optional entrance NCPA / atmosphere streams */
    if (ext_pup != NULL)
    {
        ctx->pup_ptr = ext_pup;
    }
    else if (connect_shm && cfg->in_pup[0] != '\0')
    {
        ctx->pup_ptr = bench_dag_connect_opt_2df32(cfg->in_pup, ctx->nwf, &ctx->img_pup);
    }

    if (ctx->pup_ptr == NULL)
    {
        ctx->fallback_pup = (float *) cacaosim_aligned_calloc(ctx->npix_wf, sizeof(float));
        if (ctx->fallback_pup == NULL)
        {
            cacaosim_bench_free(ctx);
            bench_dag_err(err_buf, err_cap, "Out of memory allocating pupil");
            return -1;
        }
        cacaosim_pupil_cfg_t pcfg = {
            .nwf           = ctx->nwf,
            .pup_diam      = cfg->pup_diam,
            .cobs          = cfg->cobs,
            .nspider       = cfg->nspider,
            .spider_w      = cfg->spider_w,
            .spider_deg    = cfg->spider_deg,
            .spider_offset = cfg->spider_offset,
        };
        cacaosim_make_pupil(&pcfg, ctx->fallback_pup);
        ctx->pup_ptr = ctx->fallback_pup;
    }

    if (connect_shm)
    {
        ctx->ncpa_ptr = bench_dag_connect_opt_2df32(cfg->in_ncpa, ctx->nwf, &ctx->img_ncpa);
        if (cfg->in_wf[0] != '\0')
        {
            ctx->img_wf = stream_connect(cfg->in_wf);
        }
        if (cfg->in_amp[0] != '\0')
        {
            ctx->img_amp = stream_connect(cfg->in_amp);
        }
    }

    /* Detect multi-wavelength chromatic turbulence cube (3D SHM or [bench] chrom_turb=1) */
    ctx->wf_chrom_nwl  = 1u;
    ctx->wf_chrom_unit = cfg->wf_unit;
    if (connect_shm && ctx->img_wf.ID != -1)
    {
        uint32_t cnwl  = 1u;
        int32_t  cunit = 1;
        float    cwls[8];
        if (cacaosim_wf_shm_read_chrom(ctx->img_wf.im, &cnwl, &cunit, cwls))
        {
            ctx->wf_chrom_nwl  = cnwl;
            ctx->wf_chrom_unit = cunit;
            memcpy(ctx->wf_chrom_wls, cwls, sizeof(cwls));
        }
    }
    if (ctx->wf_chrom_nwl < 2u && cfg->chrom_turb)
    {
        float    cwls[8];
        uint32_t cnwl = bench_dag_parse_chrom_lambdas_csv(cfg->chrom_lambdas, cwls, 8u);
        if (cnwl >= 2u)
        {
            ctx->wf_chrom_nwl  = cnwl;
            ctx->wf_chrom_unit = 0; /* Default milkatmturb chrom_opd_um = 1 -> OPD [um] */
            memcpy(ctx->wf_chrom_wls, cwls, sizeof(cwls));
        }
    }

    size_t wf_tot_pix = (size_t) ctx->wf_chrom_nwl * ctx->npix_wf;
    if (ctx->use_cuda)
    {
        ctx->d_pup_amp = cacaosim_cuda_alloc_f32(ctx->npix_wf);
        ctx->d_wf_in   = cacaosim_cuda_alloc_f32(wf_tot_pix);
        ctx->d_atm_amp = cacaosim_cuda_alloc_f32(wf_tot_pix);
        if (cfg->atm_interp && ctx->eff_oversample > 1u)
        {
            ctx->d_wf_prev  = cacaosim_cuda_alloc_f32(wf_tot_pix);
            ctx->d_wf_curr  = cacaosim_cuda_alloc_f32(wf_tot_pix);
            ctx->d_amp_prev = cacaosim_cuda_alloc_f32(wf_tot_pix);
            ctx->d_amp_curr = cacaosim_cuda_alloc_f32(wf_tot_pix);
        }
        if (!ctx->d_pup_amp || !ctx->d_wf_in || !ctx->d_atm_amp ||
            (cfg->atm_interp && ctx->eff_oversample > 1u &&
             (!ctx->d_wf_prev || !ctx->d_wf_curr || !ctx->d_amp_prev || !ctx->d_amp_curr)))
        {
            cacaosim_bench_free(ctx);
            bench_dag_err(err_buf, err_cap, "CUDA allocation failed for entrance buffers");
            return -1;
        }
        cacaosim_cuda_h2d_f32(ctx->d_pup_amp, ctx->pup_ptr, ctx->npix_wf, ctx->cuda_stream);
        if (ctx->ncpa_ptr != NULL)
        {
            ctx->d_ncpa_opd = cacaosim_cuda_alloc_f32(ctx->npix_wf);
            cacaosim_cuda_h2d_f32(ctx->d_ncpa_opd, ctx->ncpa_ptr, ctx->npix_wf, ctx->cuda_stream);
        }
    }
    else if (cfg->atm_interp && ctx->eff_oversample > 1u)
    {
        ctx->h_wf_prev  = (float *) cacaosim_aligned_calloc(wf_tot_pix, sizeof(float));
        ctx->h_wf_curr  = (float *) cacaosim_aligned_calloc(wf_tot_pix, sizeof(float));
        ctx->h_amp_prev = (float *) cacaosim_aligned_calloc(wf_tot_pix, sizeof(float));
        ctx->h_amp_curr = (float *) cacaosim_aligned_calloc(wf_tot_pix, sizeof(float));
        if (!ctx->h_wf_prev || !ctx->h_wf_curr || !ctx->h_amp_prev || !ctx->h_amp_curr)
        {
            cacaosim_bench_free(ctx);
            bench_dag_err(err_buf, err_cap, "Host allocation failed for WF/Amp lerp buffers");
            return -1;
        }
    }

    /* Allocate named optical beam buffers (initially monochromatic nlam = 1) */
    for (uint32_t b = 0; b < ctx->n_beams; b++)
    {
        ctx->beams[b].pup_diam  = cfg->pup_diam;
        ctx->beams[b].nlam      = 1u;
        ctx->beams[b].poly_mode = (int32_t) CACAOSIM_POLY_NONE;
        ctx->beams[b].owns_buf  = 1;
        ctx->beams[b].opd       = (float *) cacaosim_aligned_calloc(ctx->npix_wf, sizeof(float));
        ctx->beams[b].amp       = (float *) cacaosim_aligned_calloc(ctx->npix_wf, sizeof(float));
        if (!ctx->beams[b].opd || !ctx->beams[b].amp)
        {
            cacaosim_bench_free(ctx);
            bench_dag_err(err_buf, err_cap, "Out of memory allocating beam '%s'",
                          ctx->beams[b].name);
            return -1;
        }
        if (ctx->use_cuda)
        {
            ctx->beams[b].d_opd = cacaosim_cuda_alloc_f32(ctx->npix_wf);
            ctx->beams[b].d_amp = cacaosim_cuda_alloc_f32(ctx->npix_wf);
            if (!ctx->beams[b].d_opd || !ctx->beams[b].d_amp)
            {
                cacaosim_bench_free(ctx);
                bench_dag_err(err_buf, err_cap, "CUDA alloc failed for beam '%s'",
                              ctx->beams[b].name);
                return -1;
            }
        }
    }

    /* Promote root entrance beam to multi-wavelength unwrapped OPD cube when chrom_turb active */
    if (ctx->wf_chrom_nwl >= 2u)
    {
        if (bench_dag_upgrade_beam_poly(ctx, &ctx->beams[0], ctx->wf_chrom_nwl,
                                        ctx->wf_chrom_wls, err_buf, err_cap) != 0)
        {
            cacaosim_bench_free(ctx);
            return -1;
        }
        ctx->beams[0].poly_mode = (int32_t) CACAOSIM_POLY_UNWRAPPED_OPD;
    }

    /* Initialize cached atmospheric dispersion state & IMR parallactic tracking */
    ctx->atm_disp_pa_curr_deg = (double) cfg->atm_disp.disp_pa_deg;
    bench_dag_bench_update_atm_disp(ctx);

    /* Precompute steady-state spectral photometry & dispersion across resolved sensor cadences */
    bench_dag_propagate_spectra(ctx);
    ctx->beams[0].disp = ctx->cached_atm_disp;

    if (cacaosim_perturb_init(&ctx->perturb, ctx->nwf, cfg->pup_diam, ctx->pup_ptr, &cfg->perturb,
                              ctx->use_cuda, ctx->cuda_stream) != 0)
    {
        cacaosim_bench_free(ctx);
        bench_dag_err(err_buf, err_cap, "Failed to initialize entrance-pupil perturbation engine");
        return -1;
    }

    /* Initialize each compute unit in topological order */
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];

        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            if (ctx->n_dms >= CACAOSIM_BENCH_MAX_DMS)
            {
                cacaosim_bench_free(ctx);
                bench_dag_err(err_buf, err_cap, "Exceeded max DMs (%d)", CACAOSIM_BENCH_MAX_DMS);
                return -1;
            }
            nd->dm_slot                    = (int32_t) ctx->n_dms;
            ctx->dm_node_idx[ctx->n_dms++] = (int32_t) i;

            nd->cfg.dm.nwf     = ctx->nwf;
            nd->cfg.dm.dt_sec  = ctx->dt_master_s;
            nd->cfg.dm.backend = eff_backend;
            if (nd->cfg.dm.dm_diam <= 0.0f)
            {
                nd->cfg.dm.dm_diam = cfg->pup_diam;
            }
            if (nd->cfg.dm.dm_mode == 1)
            {
                nd->cfg.dm.nact_x = 2u;
                nd->cfg.dm.nact_y = 1u;
            }

            if (connect_shm)
            {
                nd->img_cmd = stream_connect_create_2Df32(nd->cfg.in_cmd, nd->cfg.dm.nact_x,
                                                          nd->cfg.dm.nact_y);
                if (nd->img_cmd.ID == -1)
                {
                    cacaosim_bench_free(ctx);
                    bench_dag_err(err_buf, err_cap, "Failed creating DM stream '%s'",
                                  nd->cfg.in_cmd);
                    return -1;
                }
                /* Adopt existing SHM actuator dimensions if stream was pre-created by cacao */
                nd->cfg.dm.nact_x = nd->img_cmd.md->size[0];
                nd->cfg.dm.nact_y = nd->img_cmd.md->size[1];

                if (nd->cfg.out_opd[0] != '\0')
                {
                    nd->img_opd = stream_connect_create_2Df32(nd->cfg.out_opd, ctx->nwf, ctx->nwf);
                }
                bench_dag_connect_opt_2df32(nd->cfg.in_flat, ctx->nwf, &nd->img_flat);
            }
            else
            {
                size_t nact = (size_t) nd->cfg.dm.nact_x * nd->cfg.dm.nact_y;
                nd->cmd_buf = (float *) cacaosim_aligned_calloc(nact, sizeof(float));
            }

            if (!ctx->use_cuda || nd->img_flat.ID != -1)
            {
                nd->dm_opd_buf = (float *) cacaosim_aligned_calloc(ctx->npix_wf, sizeof(float));
            }

            if (cacaosim_dm_init(&nd->dm_ctx, &nd->cfg.dm, ctx->cuda_stream) != 0)
            {
                cacaosim_bench_free(ctx);
                bench_dag_err(err_buf, err_cap, "Failed initializing DM '%s'", nd->cfg.id);
                return -1;
            }
            /* Propagate polychromatic cube width if DM sits downstream of a poly coronagraph */
            const cacaosim_beam_slot_t *bin_dm = &ctx->beams[nd->in_idx];
            if (bin_dm->nlam > 1u &&
                bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->out_idx], bin_dm->nlam,
                                            bin_dm->lam_um, err_buf, err_cap) != 0)
            {
                cacaosim_bench_free(ctx);
                return -1;
            }
            ctx->beams[nd->out_idx].poly_mode = bin_dm->poly_mode;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
        {
            cacaosim_adc_init(&nd->adc_ctx, &nd->cfg.adc, &cfg->atm_disp);
            if (connect_shm)
            {
                if (nd->cfg.in_cmd[0] != '\0')
                {
                    nd->img_cmd = stream_connect_create_2Df32(nd->cfg.in_cmd, 2u, 1u);
                }
                if (nd->cfg.out_state[0] != '\0')
                {
                    nd->img_state =
                        stream_connect_create_2Df32(nd->cfg.out_state, CACAOSIM_ADC_STATE_LEN, 1u);
                }
            }
            const cacaosim_beam_slot_t *bin_adc = &ctx->beams[nd->in_idx];
            if (bin_adc->nlam > 1u &&
                bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->out_idx], bin_adc->nlam,
                                            bin_adc->lam_um, err_buf, err_cap) != 0)
            {
                cacaosim_bench_free(ctx);
                return -1;
            }
            ctx->beams[nd->out_idx].poly_mode = bin_adc->poly_mode;
            cacaosim_adc_step(&nd->adc_ctx, 0.0, &cfg->atm_disp, NULL, &bin_adc->disp,
                              &bin_adc->spec, &ctx->beams[nd->out_idx].disp,
                              &ctx->beams[nd->out_idx].spec);
            if (connect_shm && nd->img_state.ID != -1)
            {
                nd->img_state.md->write = 1;
                memcpy(nd->img_state.im->array.F, nd->adc_ctx.state_vec,
                       sizeof(nd->adc_ctx.state_vec));
                ImageStreamIO_UpdateIm(nd->img_state.im);
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_OPTIC)
        {
            cacaosim_optic_init(&nd->optic_ctx, &nd->cfg.optic, (double) cfg->tel_diam_m);
            const cacaosim_beam_slot_t *bin_opt = &ctx->beams[nd->in_idx];
            if (bin_opt->nlam > 1u &&
                bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->out_idx], bin_opt->nlam,
                                            bin_opt->lam_um, err_buf, err_cap) != 0)
            {
                cacaosim_bench_free(ctx);
                return -1;
            }
            ctx->beams[nd->out_idx].poly_mode = bin_opt->poly_mode;
            cacaosim_optic_step(&nd->optic_ctx, (double) cfg->tel_diam_m, &bin_opt->disp,
                                &bin_opt->spec, &ctx->beams[nd->out_idx].disp,
                                &ctx->beams[nd->out_idx].spec);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
        {
            if (connect_shm)
            {
                nd->h_ncpa_refl =
                    bench_dag_connect_opt_2df32(nd->cfg.ncpa_refl, ctx->nwf, &nd->img_ncpa_refl);
                nd->h_ncpa_trans =
                    bench_dag_connect_opt_2df32(nd->cfg.ncpa_trans, ctx->nwf, &nd->img_ncpa_trans);
                nd->h_pup_refl =
                    bench_dag_connect_opt_2df32(nd->cfg.pup_refl, ctx->nwf, &nd->img_pup_refl);
                nd->h_pup_trans =
                    bench_dag_connect_opt_2df32(nd->cfg.pup_trans, ctx->nwf, &nd->img_pup_trans);
            }
            if (ctx->use_cuda)
            {
                if (nd->h_ncpa_refl)
                {
                    nd->d_ncpa_refl = cacaosim_cuda_alloc_f32(ctx->npix_wf);
                    cacaosim_cuda_h2d_f32(nd->d_ncpa_refl, nd->h_ncpa_refl, ctx->npix_wf,
                                          ctx->cuda_stream);
                }
                if (nd->h_ncpa_trans)
                {
                    nd->d_ncpa_trans = cacaosim_cuda_alloc_f32(ctx->npix_wf);
                    cacaosim_cuda_h2d_f32(nd->d_ncpa_trans, nd->h_ncpa_trans, ctx->npix_wf,
                                          ctx->cuda_stream);
                }
                if (nd->h_pup_refl)
                {
                    nd->d_pup_refl = cacaosim_cuda_alloc_f32(ctx->npix_wf);
                    cacaosim_cuda_h2d_f32(nd->d_pup_refl, nd->h_pup_refl, ctx->npix_wf,
                                          ctx->cuda_stream);
                }
                if (nd->h_pup_trans)
                {
                    nd->d_pup_trans = cacaosim_cuda_alloc_f32(ctx->npix_wf);
                    cacaosim_cuda_h2d_f32(nd->d_pup_trans, nd->h_pup_trans, ctx->npix_wf,
                                          ctx->cuda_stream);
                }
            }
            const cacaosim_beam_slot_t *bin_sp = &ctx->beams[nd->in_idx];
            if (bin_sp->nlam > 1u)
            {
                if (nd->refl_idx >= 0 &&
                    bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->refl_idx], bin_sp->nlam,
                                                bin_sp->lam_um, err_buf, err_cap) != 0)
                {
                    cacaosim_bench_free(ctx);
                    return -1;
                }
                if (nd->trans_idx >= 0 &&
                    bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->trans_idx], bin_sp->nlam,
                                                bin_sp->lam_um, err_buf, err_cap) != 0)
                {
                    cacaosim_bench_free(ctx);
                    return -1;
                }
            }
            if (nd->refl_idx >= 0)
            {
                ctx->beams[nd->refl_idx].poly_mode = bin_sp->poly_mode;
            }
            if (nd->trans_idx >= 0)
            {
                ctx->beams[nd->trans_idx].poly_mode = bin_sp->poly_mode;
                if (nd->cfg.trans_optic.enabled)
                {
                    cacaosim_optic_init(&nd->optic_ctx, &nd->cfg.trans_optic,
                                        (double) cfg->tel_diam_m);
                }
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            const cacaosim_beam_slot_t *bin_co = &ctx->beams[nd->in_idx];
            nd->cfg.coro.nwf                   = ctx->nwf;
            nd->cfg.coro.pup_diam              = cfg->pup_diam;
            nd->cfg.coro.backend               = eff_backend;
            if (bin_co->nlam > 1u && bin_co->poly_mode != CACAOSIM_POLY_UNWRAPPED_OPD &&
                nd->cfg.coro.nlambda <= 1)
            {
                nd->cfg.coro.nlambda = (int32_t) bin_co->nlam;
            }

            cacaosim_coro_masks_t masks = { 0 };
            int                   m_rc  = 0;
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_pup_amp, connect_shm,
                                                    &masks.pup_amp, err_buf, err_cap);
            }
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_pup_pha, connect_shm,
                                                    &masks.pup_pha, err_buf, err_cap);
            }
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_fpm_amp, connect_shm,
                                                    &masks.fpm_amp, err_buf, err_cap);
            }
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_fpm_pha, connect_shm,
                                                    &masks.fpm_pha, err_buf, err_cap);
            }
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_lyot, connect_shm,
                                                    &masks.lyot_amp, err_buf, err_cap);
            }
            if (m_rc == 0)
            {
                m_rc = bench_dag_load_opt_coro_mask(nd->cfg.in_lyot_pha, connect_shm,
                                                    &masks.lyot_pha, err_buf, err_cap);
            }

            int init_rc = (m_rc == 0) ? cacaosim_coro_init_masks(&nd->coro_ctx, &nd->cfg.coro,
                                                                 &masks, ctx->cuda_stream)
                                      : -1;
            cacaosim_mask_free(&masks.pup_amp);
            cacaosim_mask_free(&masks.pup_pha);
            cacaosim_mask_free(&masks.fpm_amp);
            cacaosim_mask_free(&masks.fpm_pha);
            cacaosim_mask_free(&masks.lyot_amp);
            cacaosim_mask_free(&masks.lyot_pha);

            if (init_rc != 0)
            {
                cacaosim_bench_free(ctx);
                if (m_rc == 0)
                {
                    bench_dag_err(err_buf, err_cap, "Failed initializing coronagraph '%s'",
                                  nd->cfg.id);
                }
                return -1;
            }
            /* Bind input beam wavelengths so unwrapped chromatic cubes interpolate cleanly */
            if (bin_co->nlam > 1u)
            {
                cacaosim_coro_set_in_lambdas(&nd->coro_ctx, bin_co->lam_um, bin_co->nlam);
            }
            /* Widen output science and LOWFS beams to [eff_nlam, nwf, nwf] when broadband */
            if (nd->coro_ctx.eff_nlam > 1 &&
                bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->out_idx],
                                            (uint32_t) nd->coro_ctx.eff_nlam, nd->coro_ctx.lam_um,
                                            err_buf, err_cap) != 0)
            {
                cacaosim_bench_free(ctx);
                return -1;
            }
            ctx->beams[nd->out_idx].poly_mode =
                (nd->coro_ctx.eff_nlam > 1) ? (int32_t) CACAOSIM_POLY_COMPLEX_FIELD
                                            : (int32_t) CACAOSIM_POLY_NONE;
            ctx->beams[nd->out_idx].pup_diam =
                (bin_co->pup_diam > 1e-4f) ? bin_co->pup_diam : cfg->pup_diam;
            cacaosim_disp_zero(&ctx->beams[nd->out_idx].disp);
            if (nd->lowfs_idx >= 0)
            {
                if (nd->coro_ctx.eff_nlam > 1 &&
                    bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->lowfs_idx],
                                      (uint32_t) nd->coro_ctx.eff_nlam, nd->coro_ctx.lam_um,
                                      err_buf, err_cap) != 0)
                {
                    cacaosim_bench_free(ctx);
                    return -1;
                }
                ctx->beams[nd->lowfs_idx].poly_mode =
                    (nd->coro_ctx.eff_nlam > 1) ? (int32_t) CACAOSIM_POLY_COMPLEX_FIELD
                                                : (int32_t) CACAOSIM_POLY_NONE;
                ctx->beams[nd->lowfs_idx].pup_diam = nd->coro_ctx.lowfs_out_pup_diam;
                cacaosim_disp_zero(&ctx->beams[nd->lowfs_idx].disp);
            }
            if (connect_shm)
            {
                if (nd->cfg.out_pre_lyot[0] != '\0')
                {
                    nd->img_pre_lyot =
                        stream_connect_create_2Df32(nd->cfg.out_pre_lyot, ctx->nwf, ctx->nwf);
                    if (nd->img_pre_lyot.ID != -1)
                    {
                        cacaosim_coro_shm_write_kw(nd->img_pre_lyot.im, 0.0f, 0.0f, 0.0f, 0.0f,
                                                   0.0f, 0.0f, 0ULL);
                    }
                }
                if (nd->cfg.out_pre_lyot_long[0] != '\0')
                {
                    nd->img_pre_lyot_long =
                        stream_connect_create_2Df32(nd->cfg.out_pre_lyot_long, ctx->nwf, ctx->nwf);
                    if (nd->img_pre_lyot_long.ID != -1)
                    {
                        cacaosim_coro_shm_write_kw(nd->img_pre_lyot_long.im, 0.0f, 0.0f, 0.0f,
                                                   0.0f, 0.0f, 0.0f, 0ULL);
                    }
                }
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_WFE)
        {
            /* Static WFE maps are stored in SI meters [m] in SHM; auto-synthesize if absent */
            const cacaosim_beam_slot_t *bin_wfe = &ctx->beams[nd->in_idx];
            float wfe_pdim = (bin_wfe->pup_diam > 1e-4f) ? bin_wfe->pup_diam : cfg->pup_diam;
            float rms_m    = (nd->cfg.wfe_rms_nm > 0.0f) ? (nd->cfg.wfe_rms_nm * 1.0e-9f) : 0.0f;
            float defoc_m  = nd->cfg.wfe_defocus_nm * 1.0e-9f;
            if (connect_shm)
            {
                nd->img_wfe = stream_connect(nd->cfg.in_wfe);
                if (nd->img_wfe.ID == -1 || nd->img_wfe.md->datatype != _DATATYPE_FLOAT ||
                    nd->img_wfe.md->size[0] != ctx->nwf || nd->img_wfe.md->size[1] != ctx->nwf)
                {
                    bench_dag_free_imgid_if_valid(&nd->img_wfe);
                    nd->img_wfe =
                        stream_connect_create_2Df32(nd->cfg.in_wfe, ctx->nwf, ctx->nwf);
                    if (nd->img_wfe.ID == -1)
                    {
                        cacaosim_bench_free(ctx);
                        bench_dag_err(err_buf, err_cap, "Failed creating WFE stream '%s'",
                                nd->cfg.in_wfe);
                        return -1;
                    }
                    nd->img_wfe.md->write = 1;
                    cacaosim_make_wfe_m(ctx->nwf, wfe_pdim, ctx->pup_ptr, rms_m,
                                        nd->cfg.wfe_alpha, nd->cfg.wfe_seed,
                                        nd->img_wfe.im->array.F);
                    if (fabsf(defoc_m) > 1e-15f)
                    {
                        cacaosim_add_defocus_m(ctx->nwf, wfe_pdim, defoc_m,
                                               nd->img_wfe.im->array.F);
                    }
                    if (nd->img_wfe.im->kw != NULL && nd->img_wfe.md->NBkw >= 1)
                    {
                        snprintf(nd->img_wfe.im->kw[0].name, KEYWORD_MAX_STRING, "BUNIT");
                        nd->img_wfe.im->kw[0].type = 'S';
                        snprintf(nd->img_wfe.im->kw[0].value.valstr, KEYWORD_MAX_STRING, "m");
                        snprintf(nd->img_wfe.im->kw[0].comment, KEYWORD_MAX_COMMENT,
                                 "Static wavefront error OPD [meter]");
                    }
                    ImageStreamIO_UpdateIm(nd->img_wfe.im);
                }
                nd->wfe_cnt0 = nd->img_wfe.md->cnt0;
            }
            else
            {
                nd->wfe_m_buf = (float *) cacaosim_aligned_calloc(ctx->npix_wf, sizeof(float));
                if (nd->wfe_m_buf == NULL)
                {
                    cacaosim_bench_free(ctx);
                    bench_dag_err(err_buf, err_cap, "Out of memory allocating WFE map '%s'",
                                  nd->cfg.id);
                    return -1;
                }
                cacaosim_make_wfe_m(ctx->nwf, wfe_pdim, ctx->pup_ptr, rms_m,
                                    nd->cfg.wfe_alpha, nd->cfg.wfe_seed, nd->wfe_m_buf);
                if (fabsf(defoc_m) > 1e-15f)
                {
                    cacaosim_add_defocus_m(ctx->nwf, wfe_pdim, defoc_m, nd->wfe_m_buf);
                }
            }

            if (ctx->use_cuda)
            {
                const float *src_wfe = (connect_shm && nd->img_wfe.ID != -1)
                                           ? nd->img_wfe.im->array.F
                                           : nd->wfe_m_buf;
                nd->d_wfe_m          = cacaosim_cuda_alloc_f32(ctx->npix_wf);
                if (nd->d_wfe_m == NULL)
                {
                    cacaosim_bench_free(ctx);
                    bench_dag_err(err_buf, err_cap, "CUDA alloc failed for WFE map '%s'",
                                  nd->cfg.id);
                    return -1;
                }
                cacaosim_cuda_h2d_f32(nd->d_wfe_m, src_wfe, ctx->npix_wf, ctx->cuda_stream);
            }

            if (bin_wfe->nlam > 1u &&
                bench_dag_upgrade_beam_poly(ctx, &ctx->beams[nd->out_idx], bin_wfe->nlam,
                                            bin_wfe->lam_um, err_buf, err_cap) != 0)
            {
                cacaosim_bench_free(ctx);
                return -1;
            }
            ctx->beams[nd->out_idx].poly_mode = bin_wfe->poly_mode;
            ctx->beams[nd->out_idx].pup_diam  = wfe_pdim;
        }
        else
        {
            if (ctx->n_sensors >= CACAOSIM_BENCH_MAX_SENSORS)
            {
                cacaosim_bench_free(ctx);
                bench_dag_err(err_buf, err_cap, "Exceeded max sensors (%d)",
                              CACAOSIM_BENCH_MAX_SENSORS);
                return -1;
            }
            nd->sensor_slot                        = (int32_t) ctx->n_sensors;
            ctx->sensor_node_idx[ctx->n_sensors++] = (int32_t) i;

            const float *s_ncpa = NULL;
            if (connect_shm)
            {
                s_ncpa = bench_dag_connect_opt_2df32(nd->cfg.in_ncpa, ctx->nwf, &nd->img_ncpa);
            }

            const cacaosim_beam_slot_t *bin_sens = &ctx->beams[nd->in_idx];
            uint32_t in_nlam                     = (bin_sens->nlam >= 1u) ? bin_sens->nlam : 1u;

            nd->has_reg = !cacaosim_reg_is_identity(&nd->cfg.reg);
            if (nd->has_reg)
            {
                size_t tot_reg = (size_t) in_nlam * ctx->npix_wf;
                nd->reg_opd    = (float *) cacaosim_aligned_calloc(tot_reg, sizeof(float));
                nd->reg_amp    = (float *) cacaosim_aligned_calloc(tot_reg, sizeof(float));
                if (ctx->use_cuda)
                {
                    nd->d_reg_opd = cacaosim_cuda_alloc_f32(tot_reg);
                    nd->d_reg_amp = cacaosim_cuda_alloc_f32(tot_reg);
                }
            }

            /* Re-resolve spectral slices & sub-band weights now that upstream in_nlam is known */
            float   sens_lam = 0.75f;
            int32_t cfg_nlam = 0;
            if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
            {
                sens_lam = nd->cfg.pyrwfs.lambda_um;
                cfg_nlam = nd->cfg.pyrwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
            {
                sens_lam = nd->cfg.shwfs.lambda_um;
                cfg_nlam = nd->cfg.shwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
            {
                sens_lam = nd->cfg.zwfs.lambda_um;
                cfg_nlam = nd->cfg.zwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
            {
                sens_lam = nd->cfg.fpcam.lambda_um;
                cfg_nlam = nd->cfg.fpcam.nlambda;
            }

            uint32_t res_in_nlam = (bin_sens->poly_mode == CACAOSIM_POLY_UNWRAPPED_OPD)
                                       ? 1u
                                       : in_nlam;
            float    dt_exp_s    = (float) nd->eff_navg * ctx->dt_master_s;
            nd->eff_nlam         = cacaosim_resolve_nlambda(cfg_nlam, res_in_nlam,
                                                            nd->cfg.bw_frac);
            (void) cacaosim_spec_sample_band(
                nd->cfg.use_beam_flux ? &bin_sens->spec : NULL, sens_lam, nd->cfg.bw_frac,
                nd->eff_nlam, dt_exp_s, nd->cfg.qe, nd->chan_lam_um, nd->chan_weight, NULL);

            if (in_nlam > 1u && bin_sens->poly_mode != CACAOSIM_POLY_UNWRAPPED_OPD &&
                cfg_nlam <= 0 && (int32_t) in_nlam == nd->eff_nlam)
            {
                float mid_in = 0.5f * (bin_sens->lam_um[0] + bin_sens->lam_um[in_nlam - 1u]);
                if (fabsf(sens_lam - mid_in) <= 0.05f * sens_lam)
                {
                    for (int32_t c = 0; c < nd->eff_nlam; c++)
                    {
                        nd->chan_lam_um[c] = bin_sens->lam_um[c];
                    }
                }
            }

            /* Named beams always carry OPD in microns (wf_unit = 0) and integrated eff_flux_ph */
            float sens_pdim = (bin_sens->pup_diam > 1e-4f) ? bin_sens->pup_diam : cfg->pup_diam;
            int   rc        = -1;
            if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
            {
                uint32_t eff_st = (nd->eff_stride >= 1u) ? nd->eff_stride : 1u;
                uint32_t m_subf = nd->eff_navg / eff_st;
                nd->cfg.pyrwfs.nwf           = ctx->nwf;
                nd->cfg.pyrwfs.pup_diam      = sens_pdim;
                nd->cfg.pyrwfs.wf_unit       = 0;
                nd->cfg.pyrwfs.backend       = eff_backend;
                nd->cfg.pyrwfs.bw_frac       = nd->cfg.bw_frac;
                nd->cfg.pyrwfs.nlambda       = nd->eff_nlam;
                nd->cfg.pyrwfs.has_ext_chan  = 1;
                for (int32_t c = 0; c < nd->eff_nlam; c++)
                {
                    nd->cfg.pyrwfs.ext_lam_um[c] = nd->chan_lam_um[c];
                    nd->cfg.pyrwfs.ext_weight[c] = nd->chan_weight[c];
                }
                nd->cfg.pyrwfs.mod_subframes = (m_subf >= 1u) ? m_subf : 1u;
                nd->cfg.pyrwfs.det.flux_ph   = nd->eff_flux_ph;
                nd->ncam                     = nd->cfg.pyrwfs.ncam;
                nd->out_dtype                = nd->cfg.pyrwfs.det.out_dtype;
                rc = cacaosim_pyrwfs_init(&nd->pyrwfs_ctx, &nd->cfg.pyrwfs, ctx->pup_ptr, s_ncpa,
                                          ctx->cuda_stream);
                if (rc == 0 && nd->pyrwfs_ctx.n_slices > 1 && nd->clock_phase_init > 0.0)
                {
                    nd->pyrwfs_ctx.slice_cursor =
                        ((int32_t) floor(nd->clock_phase_init *
                                         (double) nd->pyrwfs_ctx.n_slices)) %
                        nd->pyrwfs_ctx.n_slices;
                }
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
            {
                nd->cfg.shwfs.nwf          = ctx->nwf;
                nd->cfg.shwfs.pup_diam     = sens_pdim;
                nd->cfg.shwfs.wf_unit      = 0;
                nd->cfg.shwfs.backend      = eff_backend;
                nd->cfg.shwfs.bw_frac      = nd->cfg.bw_frac;
                nd->cfg.shwfs.nlambda      = nd->eff_nlam;
                nd->cfg.shwfs.has_ext_chan = 1;
                for (int32_t c = 0; c < nd->eff_nlam; c++)
                {
                    nd->cfg.shwfs.ext_lam_um[c] = nd->chan_lam_um[c];
                    nd->cfg.shwfs.ext_weight[c] = nd->chan_weight[c];
                }
                nd->cfg.shwfs.det.flux_ph = nd->eff_flux_ph;
                nd->ncam                  = nd->cfg.shwfs.n_sub * nd->cfg.shwfs.pix_per_sub;
                nd->out_dtype             = nd->cfg.shwfs.det.out_dtype;
                rc = cacaosim_shwfs_init(&nd->shwfs_ctx, &nd->cfg.shwfs, ctx->pup_ptr, s_ncpa,
                                         ctx->cuda_stream);
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
            {
                nd->cfg.zwfs.nwf          = ctx->nwf;
                nd->cfg.zwfs.pup_diam     = sens_pdim;
                nd->cfg.zwfs.wf_unit      = 0;
                nd->cfg.zwfs.backend      = eff_backend;
                nd->cfg.zwfs.bw_frac      = nd->cfg.bw_frac;
                nd->cfg.zwfs.nlambda      = nd->eff_nlam;
                nd->cfg.zwfs.has_ext_chan = 1;
                for (int32_t c = 0; c < nd->eff_nlam; c++)
                {
                    nd->cfg.zwfs.ext_lam_um[c] = nd->chan_lam_um[c];
                    nd->cfg.zwfs.ext_weight[c] = nd->chan_weight[c];
                }
                nd->cfg.zwfs.det.flux_ph = nd->eff_flux_ph;
                nd->ncam                 = nd->cfg.zwfs.ncam;
                nd->out_dtype            = nd->cfg.zwfs.det.out_dtype;
                rc = cacaosim_zwfs_init(&nd->zwfs_ctx, &nd->cfg.zwfs, ctx->pup_ptr, s_ncpa,
                                        ctx->cuda_stream);
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
            {
                nd->cfg.fpcam.nwf            = ctx->nwf;
                nd->cfg.fpcam.pup_diam       = sens_pdim;
                nd->cfg.fpcam.wf_unit        = 0;
                nd->cfg.fpcam.backend        = eff_backend;
                nd->cfg.fpcam.bw_frac        = nd->cfg.bw_frac;
                nd->cfg.fpcam.nlambda        = nd->eff_nlam;
                nd->cfg.fpcam.det.flux_ph    = nd->eff_flux_ph;
                nd->ncam                     = nd->cfg.fpcam.ncam;
                nd->out_dtype                = nd->cfg.fpcam.det.out_dtype;
                nd->cfg.fpcam.has_ext_lam    = 1;
                nd->cfg.fpcam.has_ext_weight = 1;
                for (int32_t c = 0; c < nd->eff_nlam; c++)
                {
                    nd->cfg.fpcam.ext_lam_um[c] = nd->chan_lam_um[c];
                    nd->cfg.fpcam.ext_weight[c] = nd->chan_weight[c];
                }
                nd->cfg.fpcam.has_in_lam = (in_nlam > 1u) ? 1 : 0;
                if (in_nlam > 1u)
                {
                    uint32_t cap_in = (in_nlam <= (uint32_t) CACAOSIM_FPCAM_MAX_LAMBDA)
                                          ? in_nlam
                                          : (uint32_t) CACAOSIM_FPCAM_MAX_LAMBDA;
                    for (uint32_t c = 0; c < cap_in; c++)
                    {
                        nd->cfg.fpcam.in_lam_um[c] = bin_sens->lam_um[c];
                    }
                }
                rc = cacaosim_fpcam_init(&nd->fpcam_ctx, &nd->cfg.fpcam, ctx->pup_ptr, s_ncpa,
                                         ctx->cuda_stream);
            }

            if (rc != 0)
            {
                cacaosim_bench_free(ctx);
                bench_dag_err(err_buf, err_cap, "Failed initializing sensor '%s'", nd->cfg.id);
                return -1;
            }

            size_t npix_cam = (size_t) nd->ncam * nd->ncam;
            if (connect_shm)
            {
                uint8_t dt  = (nd->out_dtype == 0) ? _DATATYPE_UINT16 : _DATATYPE_FLOAT;
                nd->img_cam = stream_connect_create_2D(nd->cfg.out_cam, nd->ncam, nd->ncam, dt);
                if (nd->img_cam.ID == -1)
                {
                    cacaosim_bench_free(ctx);
                    bench_dag_err(err_buf, err_cap, "Failed creating camera stream '%s'",
                            nd->cfg.out_cam);
                    return -1;
                }
                if (nd->cfg.kind == CACAOSIM_NODE_FPCAM && nd->cfg.out_long[0] != '\0')
                {
                    nd->img_long =
                        stream_connect_create_2Df32(nd->cfg.out_long, nd->ncam, nd->ncam);
                    if (nd->img_long.ID != -1)
                    {
                        cacaosim_fpcam_shm_write_kw(nd->img_long.im, 0.0f, 0.0f, 0.0f, 0ULL);
                    }
                }
            }
            else
            {
                nd->cam_u16 = (uint16_t *) cacaosim_aligned_calloc(npix_cam, sizeof(uint16_t));
                nd->cam_f32 = (float *) cacaosim_aligned_calloc(npix_cam, sizeof(float));
                if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
                {
                    nd->long_f32 = (float *) cacaosim_aligned_calloc(npix_cam, sizeof(float));
                }
            }
        }
    }

    /*
     * Zero-copy pointer aliasing for identity splitter arms (no NCPA, no stop mask, identity 2D
     * registration). Performed after all polychromatic `bench_dag_upgrade_beam_poly()` expansions
     * complete so downstream consumers read upstream `[OPD_um, Amplitude]` buffers directly.
     */
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if ((nd->cfg.kind == CACAOSIM_NODE_ADC || nd->cfg.kind == CACAOSIM_NODE_OPTIC) &&
            nd->out_idx >= 0)
        {
            const cacaosim_beam_slot_t *bin_inl = &ctx->beams[nd->in_idx];
            cacaosim_beam_slot_t       *bout    = &ctx->beams[nd->out_idx];
            if (bout->owns_buf)
            {
                free(bout->opd);
                free(bout->amp);
                cacaosim_cuda_free_f32(bout->d_opd);
                cacaosim_cuda_free_f32(bout->d_amp);
                bout->owns_buf = 0;
            }
            bout->opd   = bin_inl->opd;
            bout->amp   = bin_inl->amp;
            bout->d_opd = bin_inl->d_opd;
            bout->d_amp = bin_inl->d_amp;
            continue;
        }
        if (nd->cfg.kind != CACAOSIM_NODE_SPLITTER)
        {
            continue;
        }
        const cacaosim_beam_slot_t *bin_sp = &ctx->beams[nd->in_idx];
        if (nd->refl_idx >= 0 && nd->h_ncpa_refl == NULL && nd->h_pup_refl == NULL &&
            cacaosim_reg_is_identity(&nd->cfg.reg_refl))
        {
            cacaosim_beam_slot_t *br = &ctx->beams[nd->refl_idx];
            if (br->owns_buf)
            {
                free(br->opd);
                free(br->amp);
                cacaosim_cuda_free_f32(br->d_opd);
                cacaosim_cuda_free_f32(br->d_amp);
                br->owns_buf = 0;
            }
            br->opd        = bin_sp->opd;
            br->amp        = bin_sp->amp;
            br->d_opd      = bin_sp->d_opd;
            br->d_amp      = bin_sp->d_amp;
            nd->alias_refl = 1;
        }
        if (nd->trans_idx >= 0 && nd->h_ncpa_trans == NULL && nd->h_pup_trans == NULL &&
            cacaosim_reg_is_identity(&nd->cfg.reg_trans))
        {
            cacaosim_beam_slot_t *bt = &ctx->beams[nd->trans_idx];
            if (bt->owns_buf)
            {
                free(bt->opd);
                free(bt->amp);
                cacaosim_cuda_free_f32(bt->d_opd);
                cacaosim_cuda_free_f32(bt->d_amp);
                bt->owns_buf = 0;
            }
            bt->opd         = bin_sp->opd;
            bt->amp         = bin_sp->amp;
            bt->d_opd       = bin_sp->d_opd;
            bt->d_amp       = bin_sp->d_amp;
            nd->alias_trans = 1;
        }
    }

    if (ctx->use_cuda)
    {
        cacaosim_cuda_stream_sync(ctx->cuda_stream);
    }
    bench_dag_bench_warn_chromatic_sampling(ctx);
    return 0;
}

/**
 * cacaosim_bench_free() - Release all compute contexts, host/CUDA memory, and SHM handles in @ctx
 * @ctx: Runtime or analyzed bench context to tear down (safe no-op if NULL).
 *
 * Role:
 *   Frees per-node optical engines (`dm`, `coro`, `pyrwfs`, `shwfs`, `zwfs`, `fpcam`), host and
 *   device scratch/beam buffers, the shared CUDA stream, and all connected `IMGID` handles, then
 *   zeroes `*ctx`.
 *
 * Rationale:
 *   Safe to call on both fully initialized and partially initialized contexts (provided `IMGID.ID`
 *   sentinels were set to `-1`), serving as a unified error-rollback and shutdown destructor.
 */
void cacaosim_bench_free(cacaosim_bench_ctx_t *ctx)
{
    if (ctx == NULL)
    {
        return;
    }

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            cacaosim_dm_free(&nd->dm_ctx);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            cacaosim_coro_free(&nd->coro_ctx);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
        {
            cacaosim_pyrwfs_free(&nd->pyrwfs_ctx);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
        {
            cacaosim_shwfs_free(&nd->shwfs_ctx);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
        {
            cacaosim_zwfs_free(&nd->zwfs_ctx);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
        {
            cacaosim_fpcam_free(&nd->fpcam_ctx);
        }

        free(nd->reg_opd);
        free(nd->reg_amp);
        free(nd->cmd_buf);
        free(nd->dm_opd_buf);
        free(nd->wfe_m_buf);
        free(nd->cam_u16);
        free(nd->cam_f32);
        free(nd->long_f32);

        cacaosim_cuda_free_f32(nd->d_wfe_m);
        cacaosim_cuda_free_f32(nd->d_reg_opd);
        cacaosim_cuda_free_f32(nd->d_reg_amp);
        cacaosim_cuda_free_f32(nd->d_ncpa_refl);
        cacaosim_cuda_free_f32(nd->d_ncpa_trans);
        cacaosim_cuda_free_f32(nd->d_pup_refl);
        cacaosim_cuda_free_f32(nd->d_pup_trans);

        bench_dag_free_imgid_if_valid(&nd->img_cmd);
        bench_dag_free_imgid_if_valid(&nd->img_opd);
        bench_dag_free_imgid_if_valid(&nd->img_flat);
        bench_dag_free_imgid_if_valid(&nd->img_wfe);
        bench_dag_free_imgid_if_valid(&nd->img_state);
        bench_dag_free_imgid_if_valid(&nd->img_cam);
        bench_dag_free_imgid_if_valid(&nd->img_long);
        bench_dag_free_imgid_if_valid(&nd->img_ncpa);
        bench_dag_free_imgid_if_valid(&nd->img_lyot);
        bench_dag_free_imgid_if_valid(&nd->img_pre_lyot);
        bench_dag_free_imgid_if_valid(&nd->img_pre_lyot_long);
        bench_dag_free_imgid_if_valid(&nd->img_ncpa_refl);
        bench_dag_free_imgid_if_valid(&nd->img_ncpa_trans);
        bench_dag_free_imgid_if_valid(&nd->img_pup_refl);
        bench_dag_free_imgid_if_valid(&nd->img_pup_trans);
    }

    for (uint32_t b = 0; b < ctx->n_beams; b++)
    {
        if (ctx->beams[b].owns_buf)
        {
            free(ctx->beams[b].opd);
            free(ctx->beams[b].amp);
            cacaosim_cuda_free_f32(ctx->beams[b].d_opd);
            cacaosim_cuda_free_f32(ctx->beams[b].d_amp);
        }
        bench_dag_free_imgid_if_valid(&ctx->beams[b].img_shm);
    }

    cacaosim_perturb_free(&ctx->perturb);
    cacaosim_cuda_free_f32(ctx->d_pup_amp);
    cacaosim_cuda_free_f32(ctx->d_ncpa_opd);
    cacaosim_cuda_free_f32(ctx->d_wf_in);
    cacaosim_cuda_free_f32(ctx->d_wf_prev);
    cacaosim_cuda_free_f32(ctx->d_wf_curr);
    cacaosim_cuda_free_f32(ctx->d_wf_chrom_in);
    cacaosim_cuda_free_f32(ctx->d_atm_amp);
    cacaosim_cuda_free_f32(ctx->d_amp_prev);
    cacaosim_cuda_free_f32(ctx->d_amp_curr);
    cacaosim_cuda_stream_destroy(ctx->cuda_stream);

    free(ctx->h_wf_prev);
    free(ctx->h_wf_curr);
    free(ctx->h_amp_prev);
    free(ctx->h_amp_curr);
    free(ctx->fallback_pup);
    bench_dag_free_imgid_if_valid(&ctx->img_pup);
    bench_dag_free_imgid_if_valid(&ctx->img_ncpa);
    bench_dag_free_imgid_if_valid(&ctx->img_wf);
    bench_dag_free_imgid_if_valid(&ctx->img_amp);
    memset(ctx, 0, sizeof(*ctx));
}

/**
 * node_kind_str() - Return uppercase mnemonic tag for a DAG node kind in summary tables
 * @k:       Optical node kind (`cacaosim_node_kind_t`).
 * @dm_mode: DM sub-mode (`1` for 2-axis `"TTM"`, `0` for zonal `"DM"`).
 *
 * Role:
 *   Formats fixed-width type columns in `cacaosim_bench_print_summary()`.
 *
 * Rationale:
 *   Distinguishing `"TTM"` from `"DM"` makes two-corrector benches immediately clear in text logs.
 *
 * Return: Static uppercase label string.
 */
static const char *node_kind_str(cacaosim_node_kind_t k, int dm_mode)
{
    switch (k)
    {
    case CACAOSIM_NODE_DM:
        return (dm_mode == 1) ? "TTM" : "DM";
    case CACAOSIM_NODE_SPLITTER:
        return "SPLITTER";
    case CACAOSIM_NODE_CORO:
        return "CORO";
    case CACAOSIM_NODE_PYRWFS:
        return "PYRWFS";
    case CACAOSIM_NODE_SHWFS:
        return "SHWFS";
    case CACAOSIM_NODE_ZWFS:
        return "ZWFS";
    case CACAOSIM_NODE_FPCAM:
        return "FPCAM";
    case CACAOSIM_NODE_WFE:
        return "WFE";
    case CACAOSIM_NODE_ADC:
        return "ADC";
    case CACAOSIM_NODE_OPTIC:
        return "OPTIC";
    default:
        return "UNKNOWN";
    }
}

/**
 * cacaosim_bench_print_summary() - Write a human-readable topology & photometry table to @fp
 * @ctx: Analyzed or initialized bench context (ignored if NULL).
 * @fp:  Output stdio stream (ignored if NULL).
 *
 * Role:
 *   Emits the bench header (grid size, primary diameter, stellar V magnitude, master clock,
 *   CPU/CUDA backend), integrated entrance photon rate across `0.40..2.40 um`, and one summary
 *   line per topologically sorted node.
 *
 * Rationale:
 *   Used when `stdout` is redirected to log files or tmux logs where ANSI box-drawing schematics
 *   from `cacaosim_bench_render()` are undesirable.
 */
void cacaosim_bench_print_summary(const cacaosim_bench_ctx_t *ctx, FILE *fp)
{
    if (ctx == NULL || fp == NULL)
    {
        return;
    }
    if (ctx->eff_oversample > 1u)
    {
        fprintf(fp,
                "=== cacaosim Bench '%s' (%ux%u, D=%.2fm, mV=%.1f, %.0f Hz x%u [%.1f kHz], %s)"
                " ===\n",
                ctx->cfg.name, ctx->nwf, ctx->nwf, ctx->cfg.tel_diam_m, ctx->cfg.star_mag,
                ctx->cfg.master_hz, ctx->eff_oversample, ctx->eff_master_hz * 1.0e-3f,
                ctx->use_cuda ? "CUDA" : "CPU");
    }
    else
    {
        fprintf(fp, "=== cacaosim Bench '%s' (%ux%u, D=%.2fm, mV=%.1f, %.0f Hz, %s) ===\n",
                ctx->cfg.name, ctx->nwf, ctx->nwf, ctx->cfg.tel_diam_m, ctx->cfg.star_mag,
                ctx->cfg.master_hz, ctx->use_cuda ? "CUDA" : "CPU");
    }
    fprintf(fp, "  Entrance beam '%s': %.3e ph/s (0.40..2.40 um)\n", ctx->beams[0].name,
            cacaosim_spec_total(&ctx->beams[0].spec));
    if ((ctx->cfg.atm_disp.enable && ctx->cfg.atm_disp.zenith_deg > 1e-4f) || ctx->cfg.chrom_turb)
    {
        fprintf(fp,
                "  Atmosphere: z=%.1f deg, PA=%.1f deg (IMR=%s), chrom_turb=%s (%u wl)\n",
                ctx->cfg.atm_disp.zenith_deg, ctx->cfg.atm_disp.disp_pa_deg,
                (ctx->cfg.imr_mode == 1) ? "field_track" : "pupil_track",
                ctx->cfg.chrom_turb ? "ON" : "OFF",
                (ctx->wf_chrom_nwl >= 1u) ? ctx->wf_chrom_nwl : 1u);
    }

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        const cacaosim_bench_node_t *nd = &ctx->nodes[i];
        const char                  *ks = node_kind_str(nd->cfg.kind, nd->cfg.dm.dm_mode);
        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            fprintf(fp, "  [%u] %-8s %-12s : %s -> %s (%ux%u, cmd=%s)\n", i, ks, nd->cfg.id,
                    nd->cfg.in_beam, nd->cfg.out_beam, nd->cfg.dm.nact_x, nd->cfg.dm.nact_y,
                    nd->cfg.in_cmd);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
        {
            fprintf(fp,
                    "  [%u] %-8s %-12s : %s -> %s (%s, %s/%s, psi=%.1fdeg, "
                    "res Vis/J/H=%.1f/%.1f/%.1fmas)\n",
                    i, ks, nd->cfg.id, nd->cfg.in_beam, nd->cfg.out_beam,
                    cacaosim_adc_preset_name(nd->cfg.adc.preset),
                    cacaosim_adc_mode_name(nd->cfg.adc.mode),
                    cacaosim_adc_opt_band_name(nd->cfg.adc.opt_band),
                    nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_PSI],
                    nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_RES_VIS],
                    nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_RES_J],
                    nd->adc_ctx.state_vec[CACAOSIM_ADC_ST_RES_H]);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_OPTIC)
        {
            double sp_mas =
                cacaosim_disp_band_span_mas(&nd->optic_ctx.cached_optic_disp, 0.75, 1.65);
            double z4_nm =
                cacaosim_disp_zern_span_nm(&nd->optic_ctx.cached_optic_disp, 0, 0.75, 1.65);
            double z6_nm =
                cacaosim_disp_zern_span_nm(&nd->optic_ctx.cached_optic_disp, 1, 0.75, 1.65);
            fprintf(fp,
                    "  [%u] %-8s %-12s : %s -> %s (%s, %s, %.2fmm %s @%.1fdeg, "
                    "0.75-1.65um disp=%.1fmas dZ4=%.1fnm dZ6=%.1fnm)\n",
                    i, ks, nd->cfg.id, nd->cfg.in_beam, nd->cfg.out_beam,
                    cacaosim_optic_preset_name(nd->cfg.optic.preset),
                    nd->cfg.optic.enabled ? "IN" : "OUT", nd->cfg.optic.thick1_mm,
                    nd->cfg.optic.mat1[0] ? nd->cfg.optic.mat1 : "-", nd->cfg.optic.aoi1_deg,
                    sp_mas, z4_nm, z6_nm);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_WFE)
        {
            fprintf(fp, "  [%u] %-8s %-12s : %s -> %s (wfe=%s [m], rms=%.1fnm, gain=%.2f)\n",
                    i, ks, nd->cfg.id, nd->cfg.in_beam, nd->cfg.out_beam, nd->cfg.in_wfe,
                    nd->cfg.wfe_rms_nm, nd->cfg.wfe_gain);
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
        {
            fprintf(fp, "  [%u] %-8s %-12s : %s -> refl=%s, trans=%s (cut=%.2fum%s%s)\n", i, ks,
                    nd->cfg.id, nd->cfg.in_beam,
                    nd->cfg.out_refl[0] ? nd->cfg.out_refl : "-",
                    nd->cfg.out_trans[0] ? nd->cfg.out_trans : "-", nd->cfg.split.lambda_cut,
                    nd->cfg.trans_optic.enabled ? ", trans_sub=" : "",
                    nd->cfg.trans_optic.enabled
                        ? cacaosim_optic_preset_name(nd->cfg.trans_optic.preset)
                        : "");
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            fprintf(fp, "  [%u] %-8s %-12s : %s -> %s (lowfs=%s [%s], lam=%.2fum, nlam=%d)\n", i,
                    ks, nd->cfg.id, nd->cfg.in_beam, nd->cfg.out_beam,
                    nd->cfg.out_lowfs[0] ? nd->cfg.out_lowfs : "-",
                    (nd->cfg.coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL) ? "lyot_refl"
                                                                          : "fpm_refl",
                    nd->cfg.coro.lambda_um,
                    (nd->coro_ctx.eff_nlam > 1) ? nd->coro_ctx.eff_nlam : 1);
        }
        else
        {
            float   m_hz = (ctx->eff_master_hz > 0.1f) ? ctx->eff_master_hz : ctx->cfg.master_hz;
            float   hz   = m_hz / (float) nd->eff_navg;
            int32_t nch  = (nd->eff_nlam >= 1) ? nd->eff_nlam : 1;
            fprintf(fp,
                    "  [%u] %-8s %-12s : in=%s -> %s (%ux%u, %.2fum %dch, %.0fHz navg=%u,"
                    " %.2e ph/fr)\n",
                    i, ks, nd->cfg.id, nd->cfg.in_beam, nd->cfg.out_cam, nd->ncam, nd->ncam,
                    nd->eff_lambda_um, nch, hz, nd->eff_navg, nd->eff_flux_ph);
        }
    }
}

