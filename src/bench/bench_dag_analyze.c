// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_dag_analyze.c
 * @brief   Zero-FFT optical DAG topological sort, spectral propagation, and timing resolver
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
 * bench_dag_err() - Format a diagnostic message into an optional caller-supplied error buffer
 * @buf: Optional output buffer (safely ignored if NULL or @cap == 0).
 * @cap: Capacity of @buf in bytes including trailing NUL.
 * @fmt: printf-compatible format string.
 *
 * Role:
 *   Captures topology, allocation, mask-loading, or SHM-binding failure reasons for CLI/TUI logs.
 *
 * Rationale:
 *   Centralizes NULL-safe `vsnprintf` formatting without touching global error state.
 */
void bench_dag_err(char *buf, size_t cap, const char *fmt, ...)
{
    if (buf == NULL || cap == 0)
    {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

/**
 * bench_dag_find_beam_name() - Look up a registered optical beam slot index by name
 * @ctx:  Bench context whose `beams[0..n_beams-1]` table is searched (must not be NULL).
 * @name: Beam identifier string to locate (returns -1 if NULL or empty).
 *
 * Role:
 *   Resolves string `in_beam` references on consumer nodes into `O(1)` integer `beams[]` indices
 *   during DAG compilation and checks for duplicate beam producers.
 *
 * Rationale:
 *   Performed strictly once at compile/analyze time (`<= 32` beams) so `cacaosim_bench_step()`
 *   addresses beams purely by integer index.
 *
 * Return: Beam slot index in `[0 .. ctx->n_beams - 1]`, or -1 if not registered.
 */
int bench_dag_find_beam_name(const cacaosim_bench_ctx_t *ctx, const char *name)
{
    if (name == NULL || name[0] == '\0')
    {
        return -1;
    }
    for (uint32_t i = 0; i < ctx->n_beams; i++)
    {
        if (strcmp(ctx->beams[i].name, name) == 0)
        {
            return (int) i;
        }
    }
    return -1;
}

/**
 * bench_dag_register_beam_name() - Register a newly produced optical beam and enforce
 *                                  single-producer safety
 * @ctx:     Bench context being compiled (must not be NULL).
 * @name:    Non-empty beam identifier produced by the entrance aperture or an optical node.
 * @err_buf: Optional diagnostic buffer populated on duplicate producer or capacity overflow.
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Allocates the next slot in `ctx->beams[]`, rejecting any duplicate producer (`-2`) or beam
 *   table overflow (`-2`).
 *
 * Rationale:
 *   Guaranteeing at most one producer per named optical beam ensures unambiguous physical
 *   causality—every beam buffer has a single writer and arbitrarily many downstream readers.
 *
 * Return: New beam index `[0 .. CACAOSIM_BENCH_MAX_BEAMS - 1]`, -1 if empty, or -2 on error.
 */
int bench_dag_register_beam_name(
    cacaosim_bench_ctx_t *ctx,
    const char           *name,
    char                 *err_buf,
    size_t                err_cap)
{
    if (name == NULL || name[0] == '\0')
    {
        return -1;
    }
    if (bench_dag_find_beam_name(ctx, name) >= 0)
    {
        bench_dag_err(err_buf, err_cap, "Duplicate producer for optical beam '%s'", name);
        return -2;
    }
    if (ctx->n_beams >= CACAOSIM_BENCH_MAX_BEAMS)
    {
        bench_dag_err(err_buf, err_cap, "Exceeded max optical beams (%d)",
                      CACAOSIM_BENCH_MAX_BEAMS);
        return -2;
    }
    int idx = (int) ctx->n_beams++;
    snprintf(ctx->beams[idx].name, sizeof(ctx->beams[idx].name), "%s", name);
    ctx->beams[idx].img_shm.ID = -1;
    ctx->beams[idx].export_shm = 0;
    return idx;
}

/**
 * bench_dag_init_node_imgids() - Mark all ImageStreamIO `IMGID` handles on a runtime node as
 *                                disconnected
 * @nd: Runtime bench node struct whose `img_*` fields have just been zeroed (must not be NULL).
 *
 * Role:
 *   Sets every `IMGID.ID` sentinel to `-1` immediately after `memset(nd, 0, ...)`.
 *
 * Rationale:
 *   In `ImageStreamIO`, `ID == 0` is a valid slot index in the process image table (`-1` denotes
 *   unbound); initializing all `ID` fields to `-1` prevents `cacaosim_bench_free()` from
 *   accidentally closing `image[0]` during partial-init rollback or pure-C teardown.
 */
void bench_dag_init_node_imgids(cacaosim_bench_node_t *nd)
{
    nd->img_cmd.ID           = -1;
    nd->img_opd.ID           = -1;
    nd->img_state.ID         = -1;
    nd->img_flat.ID          = -1;
    nd->img_wfe.ID           = -1;
    nd->img_cam.ID           = -1;
    nd->img_long.ID          = -1;
    nd->img_ncpa.ID          = -1;
    nd->img_lyot.ID          = -1;
    nd->img_pre_lyot.ID      = -1;
    nd->img_pre_lyot_long.ID = -1;
    nd->img_ncpa_refl.ID     = -1;
    nd->img_ncpa_trans.ID    = -1;
    nd->img_pup_refl.ID      = -1;
    nd->img_pup_trans.ID     = -1;
}

/* Parse comma/space-separated chromatic anchor wavelengths [um] (returns 0..max_n) */
uint32_t bench_dag_parse_chrom_lambdas_csv(const char *csv, float *out_um, uint32_t max_n)
{
    if (csv == NULL || out_um == NULL || max_n == 0u)
    {
        return 0u;
    }
    uint32_t    cnt = 0u;
    const char *p   = csv;
    while (*p != '\0' && cnt < max_n)
    {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == ';')
        {
            p++;
        }
        if (*p == '\0')
        {
            break;
        }
        char  *end = NULL;
        double v   = strtod(p, &end);
        if (end == p)
        {
            break;
        }
        p = end;
        if (v > 20.0)
        {
            v *= 1.0e-3;
        }
        if (v >= 0.2 && v <= 20.0)
        {
            out_um[cnt++] = (float) v;
        }
    }
    return cnt;
}

/* Propagate dispersion descriptor through a static 2D registration preserving gen when steady */
void bench_dag_prop_disp(
    const cacaosim_disp_t *in,
    const cacaosim_reg_t  *reg,
    cacaosim_disp_t       *out)
{
    if (out == NULL)
    {
        return;
    }
    if (in == NULL || !in->active)
    {
        uint64_t g = (in != NULL) ? in->gen : 0ULL;
        if (out->active || out->gen != g)
        {
            memset(out, 0, sizeof(*out));
            out->active = 0;
            out->gen    = g;
        }
        return;
    }
    if (cacaosim_reg_is_identity(reg))
    {
        *out = *in;
        return;
    }
    if (!out->active || out->gen != in->gen)
    {
        cacaosim_disp_apply_reg(in, reg, out);
        out->gen = in->gen;
    }
}

/* Update cached atmospheric dispersion Chebyshev fit only when parameters actually change */
void bench_dag_bench_update_atm_disp(cacaosim_bench_ctx_t *ctx)
{
    cacaosim_atm_disp_cfg_t cur = ctx->cfg.atm_disp;
    cur.disp_pa_deg             = (float) ctx->atm_disp_pa_curr_deg;
    if (ctx->cached_atm_valid && cur.enable == ctx->cached_atm_cfg.enable &&
        fabsf(cur.zenith_deg - ctx->cached_atm_cfg.zenith_deg) <= 1e-6f &&
        fabsf(cur.disp_pa_deg - ctx->cached_atm_cfg.disp_pa_deg) <= 1e-6f &&
        fabsf(cur.pressure_hpa - ctx->cached_atm_cfg.pressure_hpa) <= 1e-4f &&
        fabsf(cur.temp_c - ctx->cached_atm_cfg.temp_c) <= 1e-4f &&
        fabsf(cur.rh_pct - ctx->cached_atm_cfg.rh_pct) <= 1e-3f &&
        fabsf(cur.ref_lam_um - ctx->cached_atm_cfg.ref_lam_um) <= 1e-5f)
    {
        return;
    }
    cacaosim_disp_set_atm(&ctx->cached_atm_disp, &cur);
    ctx->cached_atm_cfg   = cur;
    ctx->cached_atm_valid = 1;
}

/* Warn once at init if any broadband sensor has per-channel dispersion step > 0.5 lambda/D */
void bench_dag_bench_warn_chromatic_sampling(const cacaosim_bench_ctx_t *ctx)
{
    if (ctx == NULL)
    {
        return;
    }
    const double d_tel = (ctx->cfg.tel_diam_m > 0.01f) ? (double) ctx->cfg.tel_diam_m : 8.0;
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        const cacaosim_bench_node_t *nd  = &ctx->nodes[i];
        const cacaosim_beam_slot_t  *bin = &ctx->beams[nd->in_idx];
        if (!bin->disp.active)
        {
            continue;
        }
        double lam = 0.0, bw = 0.0;
        int    nch = 1;
        if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            lam = nd->cfg.coro.lambda_um;
            bw  = nd->cfg.coro.bw_frac;
            nch = (nd->coro_ctx.eff_nlam >= 1) ? nd->coro_ctx.eff_nlam : 1;
        }
        else if (nd->cfg.kind >= CACAOSIM_NODE_PYRWFS && nd->cfg.kind <= CACAOSIM_NODE_FPCAM)
        {
            lam = (nd->eff_lambda_um > 0.1f) ? (double) nd->eff_lambda_um : 1.0;
            bw  = (double) nd->cfg.bw_frac;
            nch = (nd->eff_nlam >= 1) ? nd->eff_nlam : 1;
        }
        else
        {
            continue;
        }
        if (bw <= 1e-4)
        {
            continue;
        }
        double l0       = lam * (1.0 - 0.5 * bw);
        double l1       = lam * (1.0 + 0.5 * bw);
        double span_mas = cacaosim_disp_band_span_mas(&bin->disp, l0, l1);
        double ld_mas   = (lam * 1.0e-6 / d_tel) * 206264806.24709636;
        double step_mas = (nch > 1) ? (span_mas / (double) (nch - 1)) : span_mas;
        if (step_mas > 0.5 * ld_mas)
        {
            int rec = (int) ceil(span_mas / (0.5 * ld_mas)) + 1;
            fprintf(stderr,
                    "[cacaosim] WARNING: node '%s' (%.2fum, BW=%.0f%%, nlambda=%d) has "
                    "dispersion span %.1f mas (%.2f l/D per step > 0.5 l/D); recommend "
                    "nlambda >= %d\n",
                    nd->cfg.id, lam, bw * 100.0, nch, span_mas, step_mas / ld_mas, rec);
        }
    }
}

/**
 * bench_dag_free_imgid_if_valid() - Disconnect an ImageStreamIO `IMGID` handle if bound and reset
 *                                   to `-1`
 * @img: Pointer to an `IMGID` handle (must not be NULL).
 *
 * Role:
 *   Idempotently releases a connected SHM stream mapping and restores the `-1` sentinel.
 *
 * Rationale:
 *   Allows `cacaosim_bench_free()` to safely clean up partially initialized nodes without
 *   double-freeing unbound handles.
 */
void bench_dag_free_imgid_if_valid(IMGID *img)
{
    if (img->ID != -1)
    {
        imgid_free(img);
        img->ID = -1;
    }
}

/**
 * connect_opt_2df32() - Opportunistically attach to an existing `[nwf x nwf]` float32 SHM stream
 * @name:    Optional SHM stream name (returns NULL immediately if NULL or empty).
 * @nwf:     Required 2D grid dimension `[nwf, nwf]`.
 * @out_img: Output `IMGID` handle initialized to `-1` and populated if connected.
 *
 * Role:
 *   Connects optional static calibration maps (`in_pup`, `in_ncpa`, `in_flat`, `ncpa_refl/trans`,
 *   `pup_refl/trans`) and validates that their datatype (`_DATATYPE_FLOAT`) and `[nwf x nwf]`
 *   dimensions match the bench grid before returning the raw pixel pointer.
 *
 * Rationale:
 *   Missing or mismatched optional calibration streams gracefully fall back to `NULL` (identity /
 *   zero map) rather than aborting bench startup, while still tracking `*out_img` for clean
 *   unmapping on teardown.
 *
 * Return: Read-only host `float *` array pointer if valid `[nwf x nwf]` float32, else NULL.
 */
const float *bench_dag_connect_opt_2df32(const char *name, uint32_t nwf, IMGID *out_img)
{
    out_img->ID = -1;
    if (name == NULL || name[0] == '\0')
    {
        return NULL;
    }
    *out_img = stream_connect(name);
    if (out_img->ID != -1 && out_img->md->datatype == _DATATYPE_FLOAT &&
        out_img->md->size[0] == nwf && out_img->md->size[1] == nwf)
    {
        return out_img->im->array.F;
    }
    return NULL;
}

/**
 * bench_dag_load_opt_coro_mask() - Load an optional 2D/3D coronagraph mask from a FITS file or SHM
 *                                  stream
 * @spec:        Mask specifier string (FITS path, SHM stream name, or empty `""`).
 * @connect_shm: Non-zero when SHM mask attachment is enabled; 0 in pure-C file-only mode.
 * @out:         Destination `cacaosim_mask_cube_t` zeroed on entry and populated if loaded.
 * @err_buf:     Optional diagnostic buffer populated on missing/corrupt FITS file.
 * @err_cap:     Capacity of @err_buf in bytes.
 *
 * Role:
 *   Loads custom pupil, focal-plane, or Lyot amplitude/phase masks (`[Nx, Ny]` or polychromatic
 *   `[Nx, Ny, Nlambda]`) during coronagraph node initialization.
 *
 * Rationale:
 *   Explicit FITS file paths fail hard on I/O errors (surfacing typos immediately), whereas named
 *   SHM streams are loaded best-effort when `connect_shm == 1` so analytic fallback masks remain
 *   usable before external mask generators publish streams.
 *
 * Return: 0 on success (or unused/optional skip), -1 on FITS load error.
 */
int bench_dag_load_opt_coro_mask(
    const char           *spec,
    int                   connect_shm,
    cacaosim_mask_cube_t *out,
    char                 *err_buf,
    size_t                err_cap)
{
    memset(out, 0, sizeof(*out));
    if (spec == NULL || spec[0] == '\0')
    {
        return 0;
    }
    if (cacaosim_mask_is_fits_path(spec))
    {
        return cacaosim_mask_load(spec, 0, out, err_buf, err_cap);
    }
    if (connect_shm)
    {
        (void) cacaosim_mask_load(spec, 1, out, NULL, 0);
    }
    return 0;
}

/**
 * bench_dag_upgrade_beam_poly() - Expand a beam slot from monochromatic `[1, nwf, nwf]` to
 *                                 `[nlam, nwf, nwf]`
 * @ctx:     Active bench context owning CPU/CUDA flags and `npix_wf` (must not be NULL).
 * @b:       Target beam slot to widen in place (must not be NULL).
 * @nlam:    Desired number of coherent wavelength planes (clamped to `[1..CORO_MAX_LAMBDA]`).
 * @lam_um:  Optional array `[nlam]` of channel center wavelengths `[um]` to record on @b.
 * @err_buf: Optional diagnostic buffer populated on host/CUDA allocation failure.
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Reallocates `b->opd` / `b->amp` (and `b->d_opd` / `b->d_amp` when `ctx->use_cuda == 1`) to
 *   hold `nlam * npix_wf` floats whenever an upstream broadband coronagraph (or a relay optic
 *   downstream of one) emits a multi-wavelength pupil field.
 *
 * Rationale:
 *   All beams start at `nlam = 1` to minimize memory footprint and kernel bandwidth on common
 *   achromatic pupil paths, and widen lazily along topological order only on branches downstream
 *   of polychromatic coronagraphs.
 *
 * Return: 0 on success, -1 on host or GPU out-of-memory.
 */
int bench_dag_upgrade_beam_poly(
    cacaosim_bench_ctx_t *ctx,
    cacaosim_beam_slot_t *b,
    uint32_t              nlam,
    const float          *lam_um,
    char                 *err_buf,
    size_t                err_cap)
{
    if (nlam < 1u)
    {
        nlam = 1u;
    }
    if (nlam > CACAOSIM_CORO_MAX_LAMBDA)
    {
        nlam = CACAOSIM_CORO_MAX_LAMBDA;
    }
    if (lam_um != NULL)
    {
        for (uint32_t c = 0; c < nlam; c++)
        {
            b->lam_um[c] = lam_um[c];
        }
    }
    if (nlam <= b->nlam)
    {
        return 0;
    }

    size_t tot = (size_t) nlam * ctx->npix_wf;
    if (b->owns_buf)
    {
        free(b->opd);
        free(b->amp);
    }
    b->opd      = (float *) cacaosim_aligned_calloc(tot, sizeof(float));
    b->amp      = (float *) cacaosim_aligned_calloc(tot, sizeof(float));
    b->owns_buf = 1;
    if (!b->opd || !b->amp)
    {
        bench_dag_err(err_buf, err_cap, "Out of memory allocating %u-lambda beam '%s'", nlam,
                      b->name);
        return -1;
    }
    if (ctx->use_cuda)
    {
        cacaosim_cuda_free_f32(b->d_opd);
        cacaosim_cuda_free_f32(b->d_amp);
        b->d_opd = cacaosim_cuda_alloc_f32(tot);
        b->d_amp = cacaosim_cuda_alloc_f32(tot);
        if (!b->d_opd || !b->d_amp)
        {
            bench_dag_err(err_buf, err_cap, "CUDA alloc failed for %u-lambda beam '%s'", nlam,
                          b->name);
            return -1;
        }
    }
    b->nlam = nlam;
    return 0;
}

/**
 * bench_dag_topo_sort_and_wire_beams() - Validate beam connectivity and topologically sort optical
 *                                        nodes
 * @ctx:     Destination bench context receiving `beams[]` and sorted `nodes[]` (must not be NULL).
 * @cfg:     Source parsed bench configuration (must not be NULL).
 * @err_buf: Optional diagnostic buffer populated on missing/duplicate beam or optical cycle.
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Compiles string-named `.bench` sections into an executable integer-indexed DAG in three passes:
 *     - Pass 1: Registers the root telescope beam at `beams[0]` (`beam_prod[0] = -1`) and registers
 *       every node-produced beam (`out_beam`, `out_refl`, `out_trans`, `out_lowfs`), recording its
 *       unique producer node index in `beam_prod[b]`.
 *     - Pass 2: Resolves each node's `in_beam` to `raw_in[i]` (failing on unknown/dangling names)
 *       and sets its initial dependency in-degree `in_deg[i] = 1` if produced by another node or
 *       `0` if fed directly by `beams[0]`.
 *     - Pass 3: Executes Kahn's topological sort, scanning `0 .. n_nodes-1` each step to pick the
 *       lowest-index ready node (`in_deg == 0`), copying it into `ctx->nodes[sorted_cnt]`, and
 *       decrementing `in_deg` on all direct consumers of its output beam(s); if any unvisited
 *       nodes remain with `in_deg > 0`, reports an optical cycle error.
 *
 * Rationale:
 *   Always picking the lowest-index ready node makes Kahn's sort *stable* with respect to `.bench`
 *   declaration order whenever parallel optical arms are independent, while strictly guaranteeing
 *   producer-before-consumer execution even if sections were written out-of-order in the file.
 *
 * Return: 0 on valid acyclic DAG, -1 on missing input, duplicate producer, or cycle error.
 */
int bench_dag_topo_sort_and_wire_beams(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
    char                       *err_buf,
    size_t                      err_cap)
{
    /* Pass 1: Register root entrance beam at slot 0 and all node-produced output beams */
    const char *src_name = (cfg->out_beam[0] != '\0') ? cfg->out_beam : "b_pup";
    if (bench_dag_register_beam_name(ctx, src_name, err_buf, err_cap) < 0)
    {
        return -1;
    }

    int32_t beam_prod[CACAOSIM_BENCH_MAX_BEAMS];
    for (int i = 0; i < CACAOSIM_BENCH_MAX_BEAMS; i++)
    {
        beam_prod[i] = -1;
    }

    int32_t raw_out[CACAOSIM_BENCH_MAX_NODES];
    int32_t raw_refl[CACAOSIM_BENCH_MAX_NODES];
    int32_t raw_trans[CACAOSIM_BENCH_MAX_NODES];
    int32_t raw_lowfs[CACAOSIM_BENCH_MAX_NODES];

    for (uint32_t i = 0; i < cfg->n_nodes; i++)
    {
        const cacaosim_node_cfg_t *nc = &cfg->nodes[i];
        raw_out[i]                    = -1;
        raw_refl[i]                   = -1;
        raw_trans[i]                  = -1;
        raw_lowfs[i]                  = -1;

        if (nc->in_beam[0] == '\0')
        {
            bench_dag_err(err_buf, err_cap, "Node '%s' missing input beam ('in = ...')", nc->id);
            return -1;
        }

        if (nc->kind == CACAOSIM_NODE_DM || nc->kind == CACAOSIM_NODE_CORO ||
            nc->kind == CACAOSIM_NODE_WFE || nc->kind == CACAOSIM_NODE_ADC ||
            nc->kind == CACAOSIM_NODE_OPTIC)
        {
            if (nc->out_beam[0] == '\0')
            {
                bench_dag_err(err_buf, err_cap, "Node '%s' missing output beam ('out = ...')",
                              nc->id);
                return -1;
            }
            int b = bench_dag_register_beam_name(ctx, nc->out_beam, err_buf, err_cap);
            if (b < 0)
            {
                return -1;
            }
            raw_out[i]   = b;
            beam_prod[b] = (int32_t) i;

            if (nc->kind == CACAOSIM_NODE_CORO && nc->out_lowfs[0] != '\0')
            {
                int bl = bench_dag_register_beam_name(ctx, nc->out_lowfs, err_buf, err_cap);
                if (bl < 0)
                {
                    return -1;
                }
                raw_lowfs[i]  = bl;
                beam_prod[bl] = (int32_t) i;
            }
        }
        else if (nc->kind == CACAOSIM_NODE_SPLITTER)
        {
            if (nc->out_refl[0] == '\0' && nc->out_trans[0] == '\0')
            {
                bench_dag_err(err_buf, err_cap, "Splitter '%s' needs out_refl and/or out_trans",
                              nc->id);
                return -1;
            }
            if (nc->out_refl[0] != '\0')
            {
                int br = bench_dag_register_beam_name(ctx, nc->out_refl, err_buf, err_cap);
                if (br < 0)
                {
                    return -1;
                }
                raw_refl[i]   = br;
                beam_prod[br] = (int32_t) i;
            }
            if (nc->out_trans[0] != '\0')
            {
                int bt = bench_dag_register_beam_name(ctx, nc->out_trans, err_buf, err_cap);
                if (bt < 0)
                {
                    return -1;
                }
                raw_trans[i]  = bt;
                beam_prod[bt] = (int32_t) i;
            }
        }
    }

    /* Pass 2: Resolve consumer input beams and compute upstream producer in-degrees (0 or 1) */
    int32_t raw_in[CACAOSIM_BENCH_MAX_NODES];
    int32_t in_deg[CACAOSIM_BENCH_MAX_NODES];
    for (uint32_t i = 0; i < cfg->n_nodes; i++)
    {
        int bi = bench_dag_find_beam_name(ctx, cfg->nodes[i].in_beam);
        if (bi < 0)
        {
            bench_dag_err(err_buf, err_cap, "Node '%s' references unknown beam '%s'",
                          cfg->nodes[i].id, cfg->nodes[i].in_beam);
            return -1;
        }
        raw_in[i] = bi;
        in_deg[i] = (beam_prod[bi] >= 0) ? 1 : 0;
    }

    /* Pass 3: Kahn's topological sort preserving declaration order among ready nodes */
    uint8_t visited[CACAOSIM_BENCH_MAX_NODES] = { 0 };
    uint32_t sorted_cnt                       = 0;

    while (sorted_cnt < cfg->n_nodes)
    {
        int found = -1;
        for (uint32_t i = 0; i < cfg->n_nodes; i++)
        {
            if (!visited[i] && in_deg[i] == 0)
            {
                found = (int) i;
                break;
            }
        }
        if (found < 0)
        {
            bench_dag_err(err_buf, err_cap, "Optical cycle detected in .bench beam graph");
            return -1;
        }

        visited[found]                 = 1;
        cacaosim_bench_node_t *dst     = &ctx->nodes[sorted_cnt];
        memset(dst, 0, sizeof(*dst));
        bench_dag_init_node_imgids(dst);
        dst->cfg         = cfg->nodes[found];
        dst->in_idx      = raw_in[found];
        dst->out_idx     = raw_out[found];
        dst->refl_idx    = raw_refl[found];
        dst->trans_idx   = raw_trans[found];
        dst->lowfs_idx   = raw_lowfs[found];
        dst->dm_slot     = -1;
        dst->sensor_slot = -1;
        sorted_cnt++;

        /* Unlock downstream nodes whose upstream beam producer just completed */
        for (uint32_t j = 0; j < cfg->n_nodes; j++)
        {
            if (!visited[j] && beam_prod[raw_in[j]] == found)
            {
                in_deg[j]--;
            }
        }
    }

    ctx->n_nodes = sorted_cnt;
    return 0;
}

/**
 * bench_dag_propagate_spectra() - Propagate 32-bin stellar photon rates and integrate per-sensor
 *                                 exposure flux
 * @ctx: Topologically sorted bench context with `eff_navg` already resolved (must not be NULL).
 *
 * Role:
 *   1. Populates `ctx->beams[0].spec` (`0.40..2.40 um` in 32 bins) from `[bench]` aperture area,
 *      central obscuration, V-band Vega magnitude, blackbody `star_teff`, and `tput_tel`;
 *   2. Walks `ctx->nodes[]` in topological order—multiplying by `tput` across DM/WFE surfaces,
 *      splitting bins conservatively across gray/LP/SP/BP dichroics (`cacaosim_spec_split()`),
 *      scaling coronagraph science (`tput`) and LOWFS pickoff (`tput * lowfs_refl^2`) arms, and
 *      integrating sensor passband flux over `dt_exp = eff_navg * dt_master_s` with detector `qe`.
 *
 * Rationale:
 *   Evaluating steady-state spectral photon budgets analytically over 32 wavelength bins requires
 *   zero 2D FFTs yet captures blackbody color terms, dichroic roll-off losses, multi-stage beam
 *   splitting, and sensor exposure cadences accurately for both runtime noise scaling and TUI
 *   photon-budget displays.
 */
void bench_dag_propagate_spectra(cacaosim_bench_ctx_t *ctx)
{
    for (uint32_t b = 0; b < ctx->n_beams; b++)
    {
        ctx->beams[b].pup_diam = ctx->cfg.pup_diam;
    }
    cacaosim_spec_star(&ctx->beams[0].spec, ctx->cfg.tel_diam_m, ctx->cfg.cobs, ctx->cfg.star_mag,
                       ctx->cfg.star_teff, ctx->cfg.tput_tel);
    cacaosim_disp_set_atm(&ctx->beams[0].disp, &ctx->cfg.atm_disp);

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd      = &ctx->nodes[i];
        const cacaosim_spec_t *in_spec = &ctx->beams[nd->in_idx].spec;
        const cacaosim_disp_t *in_disp = &ctx->beams[nd->in_idx].disp;
        float                  in_pdim = (ctx->beams[nd->in_idx].pup_diam > 1e-4f)
                                             ? ctx->beams[nd->in_idx].pup_diam
                                             : ctx->cfg.pup_diam;

        if (nd->cfg.kind == CACAOSIM_NODE_DM || nd->cfg.kind == CACAOSIM_NODE_WFE)
        {
            cacaosim_spec_scale(in_spec, nd->cfg.tput, &ctx->beams[nd->out_idx].spec);
            bench_dag_prop_disp(in_disp, &nd->cfg.reg, &ctx->beams[nd->out_idx].disp);
            ctx->beams[nd->out_idx].pup_diam = in_pdim;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_ADC)
        {
            cacaosim_adc_ctx_t tmp_adc;
            cacaosim_adc_init(&tmp_adc, &nd->cfg.adc, &ctx->cfg.atm_disp);
            cacaosim_adc_step(&tmp_adc, 0.0, &ctx->cfg.atm_disp, NULL, in_disp, in_spec,
                              &ctx->beams[nd->out_idx].disp, &ctx->beams[nd->out_idx].spec);
            ctx->beams[nd->out_idx].pup_diam = in_pdim;
            nd->adc_ctx = tmp_adc;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_OPTIC)
        {
            cacaosim_optic_ctx_t tmp_opt;
            cacaosim_optic_init(&tmp_opt, &nd->cfg.optic, (double) ctx->cfg.tel_diam_m);
            cacaosim_optic_step(&tmp_opt, (double) ctx->cfg.tel_diam_m, in_disp, in_spec,
                                &ctx->beams[nd->out_idx].disp, &ctx->beams[nd->out_idx].spec);
            ctx->beams[nd->out_idx].pup_diam = in_pdim;
            nd->optic_ctx = tmp_opt;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_SPLITTER)
        {
            cacaosim_spec_t *r_sp = (nd->refl_idx >= 0) ? &ctx->beams[nd->refl_idx].spec : NULL;
            cacaosim_spec_t *t_sp = (nd->trans_idx >= 0) ? &ctx->beams[nd->trans_idx].spec : NULL;
            cacaosim_spec_split(in_spec, &nd->cfg.split, r_sp, t_sp);
            if (nd->refl_idx >= 0)
            {
                bench_dag_prop_disp(in_disp, &nd->cfg.reg_refl, &ctx->beams[nd->refl_idx].disp);
                ctx->beams[nd->refl_idx].pup_diam = in_pdim;
            }
            if (nd->trans_idx >= 0)
            {
                cacaosim_disp_t t_disp = *in_disp;
                if (nd->cfg.trans_optic.enabled)
                {
                    cacaosim_optic_ctx_t tmp_opt;
                    cacaosim_optic_init(&tmp_opt, &nd->cfg.trans_optic,
                                        (double) ctx->cfg.tel_diam_m);
                    cacaosim_optic_step(&tmp_opt, (double) ctx->cfg.tel_diam_m, in_disp, NULL,
                                        &t_disp, NULL);
                    nd->optic_ctx = tmp_opt;
                }
                bench_dag_prop_disp(&t_disp, &nd->cfg.reg_trans, &ctx->beams[nd->trans_idx].disp);
                ctx->beams[nd->trans_idx].pup_diam = in_pdim;
            }
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_CORO)
        {
            cacaosim_spec_scale(in_spec, nd->cfg.tput, &ctx->beams[nd->out_idx].spec);
            cacaosim_disp_zero(&ctx->beams[nd->out_idx].disp);
            ctx->beams[nd->out_idx].pup_diam = in_pdim;
            if (nd->lowfs_idx >= 0)
            {
                /* lowfs_refl amplitude weight is applied directly inside coro lo_amp */
                cacaosim_spec_scale(in_spec, nd->cfg.tput, &ctx->beams[nd->lowfs_idx].spec);
                cacaosim_disp_zero(&ctx->beams[nd->lowfs_idx].disp);
                int is_bab = (nd->cfg.coro.mode == CACAOSIM_CORO_LYOT_SPOT ||
                              nd->cfg.coro.mode == CACAOSIM_CORO_PHASE_DIMPLE ||
                              nd->cfg.coro.mode == CACAOSIM_CORO_CUSTOM_MFT ||
                              nd->cfg.coro.mode == CACAOSIM_CORO_CONE_PEDESTAL);
                int is_wide = (is_bab && nd->cfg.coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL &&
                               nd->cfg.coro.lowfs_pup_diam > 1.001f);
                ctx->beams[nd->lowfs_idx].pup_diam =
                    is_wide ? (in_pdim / nd->cfg.coro.lowfs_pup_diam) : in_pdim;
            }
        }
        else
        {
            float   lam      = 0.75f;
            float   flx      = 100000.0f;
            int32_t cfg_nlam = 0;
            if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
            {
                lam      = nd->cfg.pyrwfs.lambda_um;
                flx      = nd->cfg.pyrwfs.det.flux_ph;
                cfg_nlam = nd->cfg.pyrwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
            {
                lam      = nd->cfg.shwfs.lambda_um;
                flx      = nd->cfg.shwfs.det.flux_ph;
                cfg_nlam = nd->cfg.shwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
            {
                lam      = nd->cfg.zwfs.lambda_um;
                flx      = nd->cfg.zwfs.det.flux_ph;
                cfg_nlam = nd->cfg.zwfs.nlambda;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
            {
                lam      = nd->cfg.fpcam.lambda_um;
                flx      = nd->cfg.fpcam.det.flux_ph;
                cfg_nlam = nd->cfg.fpcam.nlambda;
            }

            /* Exposure duration spans eff_navg master ticks; bypass when use_beam_flux == 0 */
            float dt_exp      = (float) nd->eff_navg * ctx->dt_master_s;
            nd->eff_nlam      = cacaosim_resolve_nlambda(cfg_nlam, 1u, nd->cfg.bw_frac);
            nd->eff_lambda_um = lam;
            if (nd->cfg.use_beam_flux && flx >= 0.0f)
            {
                nd->eff_flux_ph = cacaosim_spec_sample_band(
                    in_spec, lam, nd->cfg.bw_frac, nd->eff_nlam, dt_exp, nd->cfg.qe,
                    nd->chan_lam_um, nd->chan_weight, &nd->eff_lambda_um);
            }
            else
            {
                (void) cacaosim_spec_sample_band(
                    NULL, lam, nd->cfg.bw_frac, nd->eff_nlam, dt_exp, nd->cfg.qe, nd->chan_lam_um,
                    nd->chan_weight, &nd->eff_lambda_um);
                nd->eff_flux_ph = flx;
            }
        }
    }
}

/**
 * cacaosim_bench_analyze() - Compile DAG topology, multi-rate cadences, and 32-bin spectra without
 *                            allocating pixel buffers, FFT plans, or SHM streams
 * @ctx:     Destination bench context populated with static analysis metadata (must not be NULL).
 * @cfg:     Read-only parsed bench configuration to analyze (must not be NULL).
 * @err_buf: Optional diagnostic buffer populated on topology or capacity errors (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Validates graph connectivity and acyclicity, resolves `eff_navg` from `rate_hz` / `navg`,
 *   populates `dm_node_idx[]` and `sensor_node_idx[]`, derives detector pixel dimensions (`ncam`),
 *   and computes every beam's 32-bin photon spectrum and every sensor's `eff_flux_ph`.
 *
 * Rationale:
 *   Completes in `< 0.1 ms` with zero dynamic memory allocation or GPU/SHM driver calls, enabling
 *   flicker-free live topology and photometry updates inside `cacaosim-CTRL` and
 *   `cacaosim-bench-view`.
 *
 * Return: 0 on success, -1 on validation or topology failure.
 */
/**
 * bench_dag_resolve_bench_timing() - Compute effective oversampled master clock and per-node
 *                                    cadences
 * @ctx: Topologically sorted bench context (must not be NULL).
 *
 * Role:
 *   Derives `eff_oversample`, `eff_master_hz`, and `dt_master_s` from `[bench]`, resolves DM
 *   delays (`eff_delay_ticks` from `delay_sec` or `delay_frames * eff_oversample`), quantizes
 *   sensor exposure ticks (`eff_navg`), computes subframe accumulation strides (`eff_stride` +
 *   staggered offsets), and initializes fractional exposure clock phases (`clock_phase_init`) from
 *   `clock_offset_us`.
 */
void bench_dag_resolve_bench_timing(cacaosim_bench_ctx_t *ctx)
{
    ctx->eff_oversample = (ctx->cfg.oversample >= 1u) ? ctx->cfg.oversample : 1u;
    float base_hz       = (ctx->cfg.master_hz > 1.0f) ? ctx->cfg.master_hz : 2000.0f;
    ctx->eff_master_hz  = base_hz * (float) ctx->eff_oversample;
    ctx->dt_master_s    = 1.0f / ctx->eff_master_hz;
    ctx->calib_dm_node  = -1;

    uint32_t strided_idx = 0u;
    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];
        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            nd->eff_delay_ticks =
                (nd->cfg.dm.delay_sec > 0.0f)
                    ? (nd->cfg.dm.delay_sec / ctx->dt_master_s)
                    : (nd->cfg.dm.delay_frames * (float) ctx->eff_oversample);
            continue;
        }
        if (nd->cfg.kind < CACAOSIM_NODE_PYRWFS || nd->cfg.kind > CACAOSIM_NODE_FPCAM)
        {
            continue;
        }

        uint32_t base_navg = (nd->cfg.navg >= 1u) ? nd->cfg.navg : 1u;
        uint32_t navg      = base_navg * ctx->eff_oversample;
        if (nd->cfg.rate_hz > 0.1f && ctx->eff_master_hz > 0.1f)
        {
            long r = lroundf(ctx->eff_master_hz / nd->cfg.rate_hz);
            navg   = (r >= 1L) ? (uint32_t) r : 1u;
        }
        nd->eff_navg = navg;

        uint32_t stride = 1u;
        if (nd->cfg.sim_hz > 0.1f && ctx->eff_master_hz > 0.1f)
        {
            long st = lroundf(ctx->eff_master_hz / nd->cfg.sim_hz);
            stride  = (st >= 1L) ? (uint32_t) st : 1u;
        }
        else if (nd->cfg.subframe_stride >= 1u)
        {
            stride = nd->cfg.subframe_stride;
        }
        else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM && ctx->eff_oversample > 1u)
        {
            stride = ctx->eff_oversample;
        }
        if (stride > navg)
        {
            stride = navg;
        }
        if (nd->cfg.subframe_stride == 0u && nd->cfg.sim_hz <= 0.1f)
        {
            while (stride > 1u && (navg % stride) != 0u)
            {
                stride--;
            }
        }
        nd->eff_stride   = stride;
        nd->stagger_tick = (stride > 1u) ? (strided_idx++ % stride) : 0u;

        double t_exp   = (double) navg * (double) ctx->dt_master_s;
        double off_cyc = (t_exp > 1.0e-12)
                             ? -((double) nd->cfg.clock_offset_us * 1.0e-6) / t_exp
                             : 0.0;
        off_cyc        = off_cyc - floor(off_cyc);
        if (off_cyc < 1.0e-12 || off_cyc > 1.0 - 1.0e-12)
        {
            off_cyc = 0.0;
        }
        nd->clock_phase_init  = off_cyc;
        nd->clock_phase       = off_cyc;
        nd->prev_subframe_cnt = 0u;
    }
}

int cacaosim_bench_analyze(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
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
    ctx->nwf         = cfg->nwf;
    ctx->npix_wf     = (uint64_t) cfg->nwf * cfg->nwf;

    int want_cuda = (cfg->backend == CACAOSIM_BACKEND_AUTO ||
                     cfg->backend == CACAOSIM_BACKEND_CUDA);
    ctx->use_cuda = (want_cuda && cacaosim_cuda_available()) ? 1 : 0;

    if (bench_dag_topo_sort_and_wire_beams(ctx, cfg, err_buf, err_cap) != 0)
    {
        return -1;
    }

    bench_dag_resolve_bench_timing(ctx);

    for (uint32_t i = 0; i < ctx->n_nodes; i++)
    {
        cacaosim_bench_node_t *nd = &ctx->nodes[i];

        if (nd->cfg.kind == CACAOSIM_NODE_DM)
        {
            if (ctx->n_dms >= CACAOSIM_BENCH_MAX_DMS)
            {
                bench_dag_err(err_buf, err_cap, "Exceeded max DMs (%d)", CACAOSIM_BENCH_MAX_DMS);
                return -1;
            }
            nd->dm_slot                    = (int32_t) ctx->n_dms;
            ctx->dm_node_idx[ctx->n_dms++] = (int32_t) i;
            if (nd->cfg.dm.dm_diam <= 0.0f)
            {
                nd->cfg.dm.dm_diam = cfg->pup_diam;
            }
            if (nd->cfg.dm.dm_mode == 1)
            {
                nd->cfg.dm.nact_x = 2u;
                nd->cfg.dm.nact_y = 1u;
            }
        }
        else if (nd->cfg.kind >= CACAOSIM_NODE_PYRWFS && nd->cfg.kind <= CACAOSIM_NODE_FPCAM)
        {
            if (ctx->n_sensors >= CACAOSIM_BENCH_MAX_SENSORS)
            {
                bench_dag_err(err_buf, err_cap, "Exceeded max sensors (%d)",
                              CACAOSIM_BENCH_MAX_SENSORS);
                return -1;
            }
            nd->sensor_slot                        = (int32_t) ctx->n_sensors;
            ctx->sensor_node_idx[ctx->n_sensors++] = (int32_t) i;

            if (nd->cfg.kind == CACAOSIM_NODE_PYRWFS)
            {
                nd->ncam      = nd->cfg.pyrwfs.ncam;
                nd->out_dtype = nd->cfg.pyrwfs.det.out_dtype;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_SHWFS)
            {
                nd->ncam      = (uint32_t) (nd->cfg.shwfs.n_sub * nd->cfg.shwfs.pix_per_sub);
                nd->out_dtype = nd->cfg.shwfs.det.out_dtype;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_ZWFS)
            {
                nd->ncam      = nd->cfg.zwfs.ncam;
                nd->out_dtype = nd->cfg.zwfs.det.out_dtype;
            }
            else if (nd->cfg.kind == CACAOSIM_NODE_FPCAM)
            {
                nd->ncam      = nd->cfg.fpcam.ncam;
                nd->out_dtype = nd->cfg.fpcam.det.out_dtype;
            }
        }
    }

    bench_dag_propagate_spectra(ctx);
    return 0;
}

