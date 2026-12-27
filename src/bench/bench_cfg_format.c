// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_cfg_format.c
 * @brief   Lossless `.bench` INI/TOML serializer and atomic file writer
 */

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "bench/bench_cfg_internal.h"

/**
 * struct cfg_writer_t - Bounded / dry-run string-formatting cursor for .bench serialization
 * @buf: Optional caller output buffer (NULL during pass-1 length measurement).
 * @cap: Capacity of @buf in bytes including trailing NUL (0 during dry-run sizing).
 * @len: Cumulative characters formatted so far (continues advancing even if @len >= @cap).
 *
 * Rationale:
 *   Mirrors POSIX `snprintf` semantics across dozens of sequential `cw_printf()` calls so a
 *   single serialization code path handles both exact byte-length queries and bounded writes.
 */
typedef struct
{
    char  *buf;
    size_t cap;
    size_t len;
} cfg_writer_t;

/**
 * cw_printf() - Append formatted text to @w while tracking cumulative byte length
 * @w:   Active formatting cursor (must not be NULL).
 * @fmt: printf-compatible format string checked by the compiler via `format(printf, 2, 3)`.
 *
 * Role:
 *   Appends formatted key-value lines into `w->buf` up to `w->cap` while unconditionally
 *   accumulating the true formatted byte count into `w->len`.
 *
 * Rationale:
 *   Prevents buffer overruns on fixed caller buffers and eliminates manual length bookkeeping
 *   across multi-hundred-line `.bench` serializers.
 */
static void cw_printf(cfg_writer_t *w, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

static void cw_printf(cfg_writer_t *w, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    char   *dst = (w->buf != NULL && w->len < w->cap) ? (w->buf + w->len) : NULL;
    size_t  rem = (w->buf != NULL && w->len < w->cap) ? (w->cap - w->len) : 0u;
    int     n   = vsnprintf(dst, rem, fmt, ap);
    va_end(ap);
    if (n > 0)
    {
        w->len += (size_t) n;
    }
}

/**
 * split_mode_str() - Convert a beamsplitter mode code to its canonical `.bench` string token
 * @m: `cacaosim_split_mode_t` value.
 *
 * Role:
 *   Maps numeric splitter modes back to human-readable `"gray"`, `"dichroic_lp"`,
 *   `"dichroic_sp"`, or `"dichroic_bp"` tokens during serialization.
 *
 * Rationale:
 *   Guarantees round-trip symmetry with `bench_cfg_parse_split_mode()`.
 *
 * Return: Static NUL-terminated mode name string.
 */
static const char *split_mode_str(int32_t m)
{
    switch (m)
    {
    case CACAOSIM_SPLIT_GRAY:
        return "gray";
    case CACAOSIM_SPLIT_DICHROIC_LP:
        return "dichroic_lp";
    case CACAOSIM_SPLIT_DICHROIC_SP:
        return "dichroic_sp";
    case CACAOSIM_SPLIT_DICHROIC_BP:
        return "dichroic_bp";
    default:
        return "dichroic_lp";
    }
}

/**
 * coro_mode_str() - Convert a coronagraph mode code to its canonical `.bench` string token
 * @m: `cacaosim_coro_mode_t` value.
 *
 * Role:
 *   Maps numeric coronagraph mask architectures back to `"lyot_spot"`, `"phase_dimple"`,
 *   `"vortex"`, `"4qpm"`, `"custom_mft"`, `"custom_fft"`, or `"cone_pedestal"`.
 *
 * Rationale:
 *   Guarantees round-trip symmetry with `bench_cfg_parse_coro_mode()`.
 *
 * Return: Static NUL-terminated mode name string.
 */
static const char *coro_mode_str(int32_t m)
{
    switch (m)
    {
    case CACAOSIM_CORO_LYOT_SPOT:
        return "lyot_spot";
    case CACAOSIM_CORO_PHASE_DIMPLE:
        return "phase_dimple";
    case CACAOSIM_CORO_VORTEX:
        return "vortex";
    case CACAOSIM_CORO_4QPM:
        return "4qpm";
    case CACAOSIM_CORO_CUSTOM_MFT:
        return "custom_mft";
    case CACAOSIM_CORO_CUSTOM_FFT:
        return "custom_fft";
    case CACAOSIM_CORO_CONE_PEDESTAL:
        return "cone_pedestal";
    default:
        return "lyot_spot";
    }
}

/**
 * dyn_mode_str() - Convert a DM temporal dynamics code to its canonical `.bench` string token
 * @m: DM dynamics mode (0 = instant, 1 = 1st-order RC lag, 2 = 2nd-order damped oscillator).
 *
 * Role:
 *   Serializes `dm.dyn_mode` as `"instant"`, `"rc"`, or `"osc"`.
 *
 * Rationale:
 *   Self-documenting string names clarify which dynamical parameters (`tau_us` vs `f0_hz`/`zeta`)
 *   govern actuator response.
 *
 * Return: Static NUL-terminated dynamics mode string.
 */
static const char *dyn_mode_str(int32_t m)
{
    switch (m)
    {
    case 0:
        return "instant";
    case 1:
        return "rc";
    case 2:
        return "osc";
    case 3:
        return "plate";
    default:
        return "rc";
    }
}

/**
 * pyrmod_mode_str() - Convert Pyramid WFS subframe modulation mode to canonical `.bench` string
 * @m: `cacaosim_pyrmod_mode_t` value.
 *
 * Return: Static NUL-terminated mode name string.
 */
static const char *pyrmod_mode_str(int32_t m)
{
    switch (m)
    {
    case CACAOSIM_PYRMOD_FULL:
        return "full";
    case CACAOSIM_PYRMOD_INTERLEAVED:
        return "interleaved";
    case CACAOSIM_PYRMOD_SYNC_ARC:
    default:
        return "sync_arc";
    }
}

/**
 * cw_write_sensor_timing() - Emit non-default sensor clock skew, drift, and subframe stride keys
 * @w:  Active formatting cursor (must not be NULL).
 * @nd: Sensor node configuration to inspect (must not be NULL).
 */
static void cw_write_sensor_timing(cfg_writer_t *w, const cacaosim_node_cfg_t *nd)
{
    if (fabsf(nd->clock_offset_us) > 1e-5f)
    {
        cw_printf(w, "clock_offset_us = %.5g\n", nd->clock_offset_us);
    }
    if (fabsf(nd->clock_drift_ppm) > 1e-5f)
    {
        cw_printf(w, "clock_drift_ppm = %.5g\n", nd->clock_drift_ppm);
    }
    if (nd->sim_hz > 0.1f)
    {
        cw_printf(w, "sim_hz        = %.6g\n", nd->sim_hz);
    }
    else if (nd->subframe_stride > 0u)
    {
        cw_printf(w, "subframe_stride = %u\n", nd->subframe_stride);
    }
}

/**
 * cw_write_reg() - Emit non-identity 2D pupil-registration keys (`shift_x/y`, `rot_deg`, `scale`)
 * @w:   Active formatting cursor (must not be NULL).
 * @reg: 2D affine pupil registration descriptor to inspect (must not be NULL).
 *
 * Role:
 *   Writes `shift_x`, `shift_y`, `rot_deg`, and `mag_scale` lines only when their values differ
 *   from the identity transform `(0, 0, 0 deg, 1.0)`.
 *
 * Rationale:
 *   Most optical elements sit nominally registered; eliding identity registration parameters
 *   keeps `.bench` files uncluttered while faithfully preserving misalignments when configured.
 */
static void cw_write_reg(cfg_writer_t *w, const cacaosim_reg_t *reg)
{
    if (fabsf(reg->shift_x) > 1e-6f)
    {
        cw_printf(w, "shift_x       = %.4g\n", reg->shift_x);
    }
    if (fabsf(reg->shift_y) > 1e-6f)
    {
        cw_printf(w, "shift_y       = %.4g\n", reg->shift_y);
    }
    if (fabsf(reg->rot_deg) > 1e-6f)
    {
        cw_printf(w, "rot_deg       = %.4g\n", reg->rot_deg);
    }
    if (reg->scale > 0.0f && fabsf(reg->scale - 1.0f) > 1e-5f)
    {
        cw_printf(w, "mag_scale     = %.5g\n", reg->scale);
    }
}

/**
 * cw_write_det() - Emit shared detector readout keys while eliding standard electronics defaults
 * @w:             Active formatting cursor (must not be NULL).
 * @det:           Detector readout configuration to format (must not be NULL).
 * @use_beam_flux: Non-zero when flux is computed from the stellar spectrum (`flux_ph` elided).
 *
 * Role:
 *   Serializes `ron_e`, `photon_noise`, `out_dtype`, and any non-default electronics settings
 *   (`flux_ph` when manual, `dark_e`, `gain_eadu`, `bias_adu`, `sat_adu`, closed `shutter`).
 *
 * Rationale:
 *   Hiding `flux_ph` when `use_beam_flux == 1` prevents confusion over which parameter controls
 *   exposure photometry while keeping manual-flux overrides explicit when `use_beam_flux == 0`.
 */
static void cw_write_det(
    cfg_writer_t             *w,
    const cacaosim_det_cfg_t *det,
    int32_t                   use_beam_flux)
{
    if (!use_beam_flux)
    {
        cw_printf(w, "flux_ph       = %.6g\n", det->flux_ph);
    }
    cw_printf(w, "ron_e         = %.4g\n", det->ron_e);
    if (fabsf(det->dark_e) > 1e-6f)
    {
        cw_printf(w, "dark_e        = %.4g\n", det->dark_e);
    }
    if (fabsf(det->gain_eadu - 1.0f) > 1e-5f)
    {
        cw_printf(w, "gain_eadu     = %.4g\n", det->gain_eadu);
    }
    if (fabsf(det->bias_adu - 100.0f) > 1e-4f)
    {
        cw_printf(w, "bias_adu      = %.5g\n", det->bias_adu);
    }
    if (fabsf(det->sat_adu - 65535.0f) > 1e-2f)
    {
        cw_printf(w, "sat_adu       = %.6g\n", det->sat_adu);
    }
    if (det->shutter == 0)
    {
        cw_printf(w, "shutter       = 0\n");
    }
    cw_printf(w, "photon_noise  = %d\n", det->photon_noise ? 1 : 0);
    cw_printf(w, "out_dtype     = \"%s\"\n",
              (det->out_dtype == CACAOSIM_DTYPE_F32) ? "float32" : "uint16");
}

/**
 * cacaosim_bench_format_str() - Serialize a `cacaosim_bench_cfg_t` AST into canonical `.bench` INI
 * @cfg: Read-only bench configuration to format (returns -1 if NULL).
 * @buf: Optional output character buffer (NULL allowed when @cap == 0 for pass-1 sizing).
 * @cap: Capacity of @buf in bytes.
 *
 * Role:
 *   Formats the explanatory header banner, `[bench]` global block, and each `[<type>.<id>]` node
 *   section (`[ttm.*]` for 2-axis `dm_mode == 1`, mode-relevant parameters for DM dynamics,
 *   dichroics, coronagraphs, static WFEs, and multi-rate sensors).
 *
 * Rationale:
 *   Emitting only mode-active parameters (e.g. `tau_us` for RC lag vs `f0_hz`/`zeta` for 2nd-order
 *   oscillators; `rate_hz` when specified vs `navg` otherwise) produces clean configurations that
 *   round-trip identically through `cacaosim_bench_parse_str()`.
 *
 * Return: Total formatted byte length (excluding NUL), or -1 if @cfg is NULL.
 */
int cacaosim_bench_format_str(
    const cacaosim_bench_cfg_t *cfg,
    char                       *buf,
    size_t                      cap)
{
    if (cfg == NULL)
    {
        return -1;
    }

    cfg_writer_t w = { .buf = buf, .cap = cap, .len = 0u };

    cw_printf(&w,
              "# Declarative cacaosim Multi-Stage Optical Bench Configuration (.bench)\n"
              "# Interactive builder/status GUI: cacaosim-CTRL <file.bench>\n"
              "# Deploy & run:                   cacaosim-bench start --config <file.bench>\n\n");

    cw_printf(&w, "[bench]\n");
    cw_printf(&w, "name       = \"%s\"\n", cfg->name[0] ? cfg->name : "ao_bench");
    cw_printf(&w, "nwf        = %u\n", cfg->nwf);
    cw_printf(&w, "pup_diam   = %.6g\n", cfg->pup_diam);
    cw_printf(&w, "cobs       = %.4g\n", cfg->cobs);
    cw_printf(&w, "nspider    = %d\n", cfg->nspider);
    cw_printf(&w, "spider_w   = %.5g\n", cfg->spider_w);
    cw_printf(&w, "spider_deg = %.5g\n", cfg->spider_deg);
    if (fabsf(cfg->spider_offset) > 1e-6f)
    {
        cw_printf(&w, "spider_offset = %.5g\n", cfg->spider_offset);
    }
    cw_printf(&w, "tel_diam_m = %.4g\n", cfg->tel_diam_m);
    cw_printf(&w, "star_mag   = %.4g\n", cfg->star_mag);
    cw_printf(&w, "star_teff  = %.5g\n", cfg->star_teff);
    cw_printf(&w, "tput_tel   = %.4g\n", cfg->tput_tel);
    cw_printf(&w, "master_hz  = %.6g\n", cfg->master_hz);
    if (cfg->oversample > 1u)
    {
        cw_printf(&w, "oversample = %u\n", cfg->oversample);
    }
    if (cfg->atm_interp == 0)
    {
        cw_printf(&w, "atm_interp = 0\n");
    }
    if (cfg->telemetry_stride > 0u)
    {
        cw_printf(&w, "telemetry_stride = %u\n", cfg->telemetry_stride);
    }
    cw_printf(&w, "in_wf      = \"%s\"\n", cfg->in_wf);
    if (cfg->in_amp[0] != '\0')
    {
        cw_printf(&w, "in_amp     = \"%s\"\n", cfg->in_amp);
    }
    cw_printf(&w, "in_pup     = \"%s\"\n", cfg->in_pup);
    if (cfg->in_ncpa[0] != '\0')
    {
        cw_printf(&w, "in_ncpa    = \"%s\"\n", cfg->in_ncpa);
    }
    cw_printf(&w, "out_beam   = \"%s\"\n", cfg->out_beam[0] ? cfg->out_beam : "b_pup");
    if (cfg->wf_unit != CACAOSIM_WFUNIT_PHASE_RAD)
    {
        cw_printf(&w, "wf_unit    = \"um\"\n");
    }
    if (fabsf(cfg->ref_lambda - 0.50f) > 1e-5f)
    {
        cw_printf(&w, "ref_lambda = %.4g\n", cfg->ref_lambda);
    }
    if (fabsf(cfg->turb_gain - 1.0f) > 1e-5f)
    {
        cw_printf(&w, "turb_gain  = %.4g\n", cfg->turb_gain);
    }
    if (cfg->perturb.vib_enable)
    {
        cw_printf(&w, "vib_enable   = 1\n");
    }
    if (fabsf(cfg->perturb.vib_rms_nm - 45.0f) > 1e-3f)
    {
        cw_printf(&w, "vib_rms_nm   = %.4g\n", cfg->perturb.vib_rms_nm);
    }
    if (fabsf(cfg->perturb.vib_freq_scale - 1.0f) > 1e-4f)
    {
        cw_printf(&w, "vib_freq_scale = %.4g\n", cfg->perturb.vib_freq_scale);
    }
    if (cfg->perturb.vib_seed != 101ULL)
    {
        cw_printf(&w, "vib_seed     = %llu\n", (unsigned long long) cfg->perturb.vib_seed);
    }
    if (cfg->perturb.petal_enable)
    {
        cw_printf(&w, "petal_enable = 1\n");
    }
    if (fabsf(cfg->perturb.petal_rms_nm - 1000.0f) > 1e-3f)
    {
        cw_printf(&w, "petal_rms_nm = %.4g\n", cfg->perturb.petal_rms_nm);
    }
    if (fabsf(cfg->perturb.petal_tau_s - 3.0f) > 1e-3f)
    {
        cw_printf(&w, "petal_tau_s  = %.4g\n", cfg->perturb.petal_tau_s);
    }
    if (cfg->perturb.petal_seed != 202ULL)
    {
        cw_printf(&w, "petal_seed   = %llu\n", (unsigned long long) cfg->perturb.petal_seed);
    }
    if (cfg->atm_disp.zenith_deg > 1e-5f)
    {
        cw_printf(&w, "zenith_deg       = %.4g\n", cfg->atm_disp.zenith_deg);
    }
    if (fabsf(cfg->atm_disp.disp_pa_deg) > 1e-5f)
    {
        cw_printf(&w, "disp_pa_deg      = %.4g\n", cfg->atm_disp.disp_pa_deg);
    }
    if (cfg->imr_mode != 0)
    {
        cw_printf(&w, "imr_mode         = \"field_track\"\n");
    }
    if (fabsf(cfg->parallactic_rate_dps) > 1e-7f)
    {
        cw_printf(&w, "parallactic_rate_dps = %.6g\n", cfg->parallactic_rate_dps);
    }
    if (fabsf(cfg->site_alt_m - 4205.0f) > 0.5f)
    {
        cw_printf(&w, "site_alt_m       = %.6g\n", cfg->site_alt_m);
    }
    if (fabsf(cfg->atm_disp.pressure_hpa - 615.0f) > 0.1f)
    {
        cw_printf(&w, "atm_pressure_hpa = %.5g\n", cfg->atm_disp.pressure_hpa);
    }
    if (fabsf(cfg->atm_disp.temp_c - 2.0f) > 1e-3f)
    {
        cw_printf(&w, "atm_temp_c       = %.4g\n", cfg->atm_disp.temp_c);
    }
    if (fabsf(cfg->atm_disp.rh_pct - 20.0f) > 0.1f)
    {
        cw_printf(&w, "atm_rh_pct       = %.4g\n", cfg->atm_disp.rh_pct);
    }
    if (fabsf(cfg->atm_disp.ref_lam_um - 1.65f) > 1e-4f)
    {
        cw_printf(&w, "atm_disp_ref_um  = %.4g\n", cfg->atm_disp.ref_lam_um);
    }
    if (!cfg->atm_disp.enable)
    {
        cw_printf(&w, "atm_disp_enable  = 0\n");
    }
    if (cfg->chrom_turb)
    {
        cw_printf(&w, "chrom_turb       = 1\n");
        if (cfg->chrom_lambdas[0] != '\0')
        {
            cw_printf(&w, "chrom_lambdas    = \"%s\"\n", cfg->chrom_lambdas);
        }
    }
    if (cfg->atmturb_fresnel != 2 || cfg->in_amp[0] != '\0')
    {
        cw_printf(&w, "atmturb_fresnel  = %d\n", cfg->atmturb_fresnel);
    }
    if (cfg->backend == CACAOSIM_BACKEND_CPU)
    {
        cw_printf(&w, "backend    = \"cpu\"\n");
    }
    else if (cfg->backend == CACAOSIM_BACKEND_CUDA)
    {
        cw_printf(&w, "backend    = \"cuda\"\n");
    }

    for (uint32_t i = 0; i < cfg->n_nodes; i++)
    {
        const cacaosim_node_cfg_t *nd = &cfg->nodes[i];
        cw_printf(&w, "\n");

        if (nd->kind == CACAOSIM_NODE_DM)
        {
            int is_ttm = (nd->dm.dm_mode == 1);
            cw_printf(&w, "[%s.%s]\n", is_ttm ? "ttm" : "dm", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out           = \"%s\"\n", nd->out_beam);
            cw_printf(&w, "in_cmd        = \"%s\"\n", nd->in_cmd);
            if (nd->out_opd[0] != '\0')
            {
                cw_printf(&w, "out_opd       = \"%s\"\n", nd->out_opd);
            }
            if (nd->in_flat[0] != '\0')
            {
                cw_printf(&w, "in_flat       = \"%s\"\n", nd->in_flat);
            }
            if (!is_ttm)
            {
                cw_printf(&w, "nact_x        = %u\n", nd->dm.nact_x);
                cw_printf(&w, "nact_y        = %u\n", nd->dm.nact_y);
                cw_printf(&w, "if_coupling   = %.4g\n", nd->dm.if_coupling);
                if (nd->dm.dm_diam > 0.0f)
                {
                    cw_printf(&w, "dm_diam       = %.5g\n", nd->dm.dm_diam);
                }
            }
            cw_printf(&w, "tput          = %.4g\n", nd->tput);
            if (fabsf(nd->dm.refl_scale - 2.0f) > 1e-5f)
            {
                cw_printf(&w, "refl_scale    = %.4g\n", nd->dm.refl_scale);
            }
            cw_printf(&w, "max_stroke    = %.4g\n", nd->dm.max_stroke);
            cw_printf(&w, "dac_bits      = %d\n", nd->dm.dac_bits);
            if (fabsf(nd->dm.nonlin_quad) > 1e-6f)
            {
                cw_printf(&w, "nonlin_quad   = %.4g\n", nd->dm.nonlin_quad);
            }
            cw_printf(&w, "dyn_mode      = \"%s\"\n", dyn_mode_str(nd->dm.dyn_mode));
            if (nd->dm.dyn_mode == 1)
            {
                cw_printf(&w, "tau_us        = %.5g\n", nd->dm.tau_sec * 1.0e6f);
            }
            else if (nd->dm.dyn_mode == 2)
            {
                cw_printf(&w, "f0_hz         = %.5g\n", nd->dm.f0_hz);
                cw_printf(&w, "zeta          = %.4g\n", nd->dm.zeta);
            }
            else if (nd->dm.dyn_mode == 3)
            {
                cw_printf(&w, "tau_us        = %.5g\n", nd->dm.tau_sec * 1.0e6f);
                cw_printf(&w, "f0_hz         = %.5g\n", nd->dm.f0_hz);
                cw_printf(&w, "act_pitch_mm  = %.4g\n", nd->dm.act_pitch_mm);
                cw_printf(&w, "wave_c        = %.5g\n", nd->dm.wave_c_ms);
                cw_printf(&w, "bend_beta     = %.5g\n", nd->dm.bend_beta_m2s);
                cw_printf(&w, "damp_g0       = %.5g\n", nd->dm.damp_g0);
                cw_printf(&w, "damp_g2       = %.5g\n", nd->dm.damp_g2);
                if (nd->dm.plate_drive != 0)
                {
                    cw_printf(&w, "plate_drive   = \"force\"\n");
                }
                if (nd->dm.rim_bc != 0)
                {
                    cw_printf(&w, "rim_bc        = \"free\"\n");
                }
            }
            if (nd->dm.delay_sec > 0.0f)
            {
                cw_printf(&w, "delay_us      = %.5g\n", nd->dm.delay_sec * 1.0e6f);
            }
            else
            {
                cw_printf(&w, "delay_frames  = %.4g\n", nd->dm.delay_frames);
            }
            if (nd->dm.no_zoh_mean)
            {
                cw_printf(&w, "zoh_mean      = 0\n");
            }
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_SPLITTER)
        {
            cw_printf(&w, "[splitter.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            if (nd->out_refl[0] != '\0')
            {
                cw_printf(&w, "out_refl      = \"%s\"\n", nd->out_refl);
            }
            if (nd->out_trans[0] != '\0')
            {
                cw_printf(&w, "out_trans     = \"%s\"\n", nd->out_trans);
            }
            cw_printf(&w, "mode          = \"%s\"\n", split_mode_str(nd->split.mode));
            if (nd->split.mode == CACAOSIM_SPLIT_GRAY)
            {
                cw_printf(&w, "r_gray        = %.4g\n", nd->split.r_gray);
                cw_printf(&w, "t_gray        = %.4g\n", nd->split.t_gray);
            }
            else
            {
                cw_printf(&w, "lambda_cut    = %.4g\n", nd->split.lambda_cut);
                if (nd->split.mode == CACAOSIM_SPLIT_DICHROIC_BP)
                {
                    cw_printf(&w, "band_width    = %.4g\n", nd->split.band_width);
                }
                if (fabsf(nd->split.roll_um - 0.03f) > 1e-5f)
                {
                    cw_printf(&w, "roll_um       = %.4g\n", nd->split.roll_um);
                }
                cw_printf(&w, "eff_refl      = %.4g\n", nd->split.eff_refl);
                cw_printf(&w, "eff_trans     = %.4g\n", nd->split.eff_trans);
            }
            if (fabsf(nd->reg_refl.shift_x) > 1e-6f)
            {
                cw_printf(&w, "refl_dx       = %.4g\n", nd->reg_refl.shift_x);
            }
            if (fabsf(nd->reg_refl.shift_y) > 1e-6f)
            {
                cw_printf(&w, "refl_dy       = %.4g\n", nd->reg_refl.shift_y);
            }
            if (fabsf(nd->reg_refl.rot_deg) > 1e-6f)
            {
                cw_printf(&w, "refl_rot      = %.4g\n", nd->reg_refl.rot_deg);
            }
            if (nd->reg_refl.scale > 0.0f && fabsf(nd->reg_refl.scale - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "refl_scale    = %.5g\n", nd->reg_refl.scale);
            }
            if (fabsf(nd->reg_trans.shift_x) > 1e-6f)
            {
                cw_printf(&w, "trans_dx      = %.4g\n", nd->reg_trans.shift_x);
            }
            if (fabsf(nd->reg_trans.shift_y) > 1e-6f)
            {
                cw_printf(&w, "trans_dy      = %.4g\n", nd->reg_trans.shift_y);
            }
            if (fabsf(nd->reg_trans.rot_deg) > 1e-6f)
            {
                cw_printf(&w, "trans_rot     = %.4g\n", nd->reg_trans.rot_deg);
            }
            if (nd->reg_trans.scale > 0.0f && fabsf(nd->reg_trans.scale - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "trans_scale   = %.5g\n", nd->reg_trans.scale);
            }
            if (nd->ncpa_refl[0] != '\0')
            {
                cw_printf(&w, "ncpa_refl     = \"%s\"\n", nd->ncpa_refl);
            }
            if (nd->ncpa_trans[0] != '\0')
            {
                cw_printf(&w, "ncpa_trans    = \"%s\"\n", nd->ncpa_trans);
            }
            if (nd->pup_refl[0] != '\0')
            {
                cw_printf(&w, "pup_refl      = \"%s\"\n", nd->pup_refl);
            }
            if (nd->pup_trans[0] != '\0')
            {
                cw_printf(&w, "pup_trans     = \"%s\"\n", nd->pup_trans);
            }
            if (nd->trans_optic.enabled)
            {
                if (nd->trans_optic.preset > CACAOSIM_OPTIC_PRESET_CUSTOM)
                {
                    cw_printf(&w, "trans_preset  = \"%s\"\n",
                              cacaosim_optic_preset_name(nd->trans_optic.preset));
                }
                else
                {
                    cw_printf(&w, "trans_mat     = \"%s\"\n", nd->trans_optic.mat1);
                    cw_printf(&w, "trans_thick_mm = %.4g\n", nd->trans_optic.thick1_mm);
                    cw_printf(&w, "trans_aoi_deg = %.4g\n", nd->trans_optic.aoi1_deg);
                    if (fabsf(nd->trans_optic.azim1_deg) > 1e-5f)
                    {
                        cw_printf(&w, "trans_azim_deg = %.4g\n", nd->trans_optic.azim1_deg);
                    }
                    if (fabsf(nd->trans_optic.wedge1_deg) > 1e-5f)
                    {
                        cw_printf(&w, "trans_wedge_deg = %.4g\n", nd->trans_optic.wedge1_deg);
                    }
                    if (fabsf(nd->trans_optic.f_num) > 1e-5f)
                    {
                        cw_printf(&w, "trans_f_num   = %.5g\n", nd->trans_optic.f_num);
                    }
                    if (fabsf(nd->trans_optic.beam_diam_mm - 18.0f) > 1e-4f)
                    {
                        cw_printf(&w, "trans_beam_diam_mm = %.4g\n", nd->trans_optic.beam_diam_mm);
                    }
                }
                if (fabsf(nd->trans_optic.ref_lam_um - 1.65f) > 1e-4f)
                {
                    cw_printf(&w, "trans_ref_lam_um = %.4g\n", nd->trans_optic.ref_lam_um);
                }
                if (!nd->trans_optic.subtract_ref)
                {
                    cw_printf(&w, "trans_subtract_ref = 0\n");
                }
            }
        }
        else if (nd->kind == CACAOSIM_NODE_CORO)
        {
            cw_printf(&w, "[coro.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out           = \"%s\"\n", nd->out_beam);
            if (nd->out_lowfs[0] != '\0')
            {
                cw_printf(&w, "out_lowfs     = \"%s\"\n", nd->out_lowfs);
            }
            if (nd->out_pre_lyot[0] != '\0')
            {
                cw_printf(&w, "out_pre_lyot  = \"%s\"\n", nd->out_pre_lyot);
            }
            if (nd->out_pre_lyot_long[0] != '\0')
            {
                cw_printf(&w, "out_pre_lyot_long = \"%s\"\n", nd->out_pre_lyot_long);
            }
            if (nd->in_pup_amp[0] != '\0')
            {
                cw_printf(&w, "in_pup_amp    = \"%s\"\n", nd->in_pup_amp);
            }
            if (nd->in_pup_pha[0] != '\0')
            {
                cw_printf(&w, "in_pup_pha    = \"%s\"\n", nd->in_pup_pha);
            }
            if (nd->in_fpm_amp[0] != '\0')
            {
                cw_printf(&w, "in_fpm_amp    = \"%s\"\n", nd->in_fpm_amp);
            }
            if (nd->in_fpm_pha[0] != '\0')
            {
                cw_printf(&w, "in_fpm_pha    = \"%s\"\n", nd->in_fpm_pha);
            }
            if (nd->in_lyot[0] != '\0')
            {
                cw_printf(&w, "in_lyot       = \"%s\"\n", nd->in_lyot);
            }
            if (nd->in_lyot_pha[0] != '\0')
            {
                cw_printf(&w, "in_lyot_pha   = \"%s\"\n", nd->in_lyot_pha);
            }
            cw_printf(&w, "mode          = \"%s\"\n", coro_mode_str(nd->coro.mode));
            cw_printf(&w, "lambda_um     = %.4g\n", nd->coro.lambda_um);
            if (nd->coro.bw_frac > 1e-6f)
            {
                cw_printf(&w, "bw_frac       = %.4g\n", nd->coro.bw_frac);
            }
            if (nd->coro.nlambda > 0)
            {
                cw_printf(&w, "nlambda       = %d\n", nd->coro.nlambda);
            }
            if (nd->coro.mask_pha_unit != 0)
            {
                cw_printf(&w, "pha_unit      = \"um\"\n");
            }
            if (nd->coro.mode <= CACAOSIM_CORO_PHASE_DIMPLE)
            {
                cw_printf(&w, "fpm_rad_ld    = %.4g\n", nd->coro.fpm_rad_ld);
                cw_printf(&w, "fpm_amp       = %.4g\n", nd->coro.fpm_amp);
                if (nd->coro.mode == CACAOSIM_CORO_PHASE_DIMPLE)
                {
                    cw_printf(&w, "fpm_phase     = %.5g\n", nd->coro.fpm_phase_rad);
                }
                if (nd->coro.n_mft != 48u)
                {
                    cw_printf(&w, "n_mft         = %u\n", nd->coro.n_mft);
                }
            }
            else if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
            {
                cw_printf(&w, "fpm_pixscale  = %.4g\n", nd->coro.fpm_pixscale_ld);
            }
            else if (nd->coro.mode == CACAOSIM_CORO_CONE_PEDESTAL)
            {
                if (nd->coro.fpm_preset > CACAOSIM_CORO_FPM_CUSTOM)
                {
                    cw_printf(&w, "fpm_preset    = \"%s\"\n",
                              cacaosim_coro_fpm_preset_name(nd->coro.fpm_preset));
                }
                cw_printf(&w, "fpm_mat       = \"%s\"\n",
                          nd->coro.fpm_mat[0] ? nd->coro.fpm_mat : "IP-S");
                cw_printf(&w, "fpm_f_num     = %.5g\n", nd->coro.fpm_f_num);
                cw_printf(&w, "fpm_diam_um   = %.5g\n", nd->coro.fpm_diam_um);
                cw_printf(&w, "fpm_cone_h_um = %.5g\n", nd->coro.fpm_cone_h_um);
                cw_printf(&w, "fpm_ped_h_um  = %.5g\n", nd->coro.fpm_ped_h_um);
                cw_printf(&w, "fpm_apex_rad_um = %.4g\n", nd->coro.fpm_apex_rad_um);
                cw_printf(&w, "fpm_rough_nm  = %.4g\n", nd->coro.fpm_rough_nm);
                if (nd->coro.fpm_rough_seed != 0ULL)
                {
                    cw_printf(&w, "fpm_rough_seed = %llu\n",
                              (unsigned long long) nd->coro.fpm_rough_seed);
                }
                cw_printf(&w, "n_mft         = %u\n",
                          (nd->coro.n_mft >= 16u) ? nd->coro.n_mft : 96u);
            }
            else
            {
                if (nd->coro.mode == CACAOSIM_CORO_VORTEX)
                {
                    cw_printf(&w, "vortex_charge = %d\n", nd->coro.vortex_charge);
                }
                if (nd->coro.pad_factor != 4u)
                {
                    cw_printf(&w, "pad_factor    = %u\n", nd->coro.pad_factor);
                }
            }
            cw_printf(&w, "lowfs_refl    = %.4g\n", nd->coro.lowfs_refl);
            if (nd->out_lowfs[0] != '\0' || nd->coro.lowfs_mode != CACAOSIM_LOWFS_FPM_REFL)
            {
                cw_printf(&w, "lowfs_mode    = \"%s\"\n",
                          (nd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL) ? "lyot_refl"
                                                                            : "fpm_refl");
            }
            if (nd->coro.lowfs_pup_diam > 0.0f &&
                ((nd->coro.lowfs_mode == CACAOSIM_LOWFS_FPM_REFL && nd->out_lowfs[0] != '\0') ||
                 fabsf(nd->coro.lowfs_pup_diam - 1.0f) > 1e-4f))
            {
                cw_printf(&w, "lowfs_pup_diam = %.5g\n", nd->coro.lowfs_pup_diam);
            }
            cw_printf(&w, "tput          = %.4g\n", nd->tput);
            cw_printf(&w, "lyot_outer    = %.4g\n", nd->coro.lyot_outer);
            cw_printf(&w, "lyot_obs      = %.4g\n", nd->coro.lyot_obs);
            cw_printf(&w, "lyot_nspider  = %d\n", nd->coro.lyot_nspider);
            cw_printf(&w, "lyot_spider_w = %.4g\n", nd->coro.lyot_spider_w);
            if (fabsf(nd->coro.lyot_spider_deg - 45.0f) > 1e-4f)
            {
                cw_printf(&w, "lyot_spider_deg = %.5g\n", nd->coro.lyot_spider_deg);
            }
            if (fabsf(nd->coro.lyot_spider_offset) > 1e-6f)
            {
                cw_printf(&w, "lyot_spider_offset = %.5g\n", nd->coro.lyot_spider_offset);
            }
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_WFE)
        {
            cw_printf(&w, "[wfe.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out           = \"%s\"\n", nd->out_beam);
            cw_printf(&w, "in_wfe        = \"%s\"\n", nd->in_wfe);
            cw_printf(&w, "rms_nm        = %.4g\n", nd->wfe_rms_nm);
            if (fabsf(nd->wfe_defocus_nm) > 1e-6f)
            {
                cw_printf(&w, "defocus_nm    = %.4g\n", nd->wfe_defocus_nm);
            }
            if (fabsf(nd->wfe_alpha - 1.6f) > 1e-4f)
            {
                cw_printf(&w, "psd_alpha     = %.4g\n", nd->wfe_alpha);
            }
            cw_printf(&w, "wfe_gain      = %.4g\n", nd->wfe_gain);
            cw_printf(&w, "wfe_seed      = %llu\n", (unsigned long long) nd->wfe_seed);
            cw_printf(&w, "tput          = %.4g\n", nd->tput);
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_ADC)
        {
            cw_printf(&w, "[adc.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out           = \"%s\"\n", nd->out_beam);
            cw_printf(&w, "preset        = \"%s\"\n", cacaosim_adc_preset_name(nd->adc.preset));
            cw_printf(&w, "mode          = \"%s\"\n", cacaosim_adc_mode_name(nd->adc.mode));
            cw_printf(&w, "opt_band      = \"%s\"\n",
                      cacaosim_adc_opt_band_name(nd->adc.opt_band));
            if (nd->adc.opt_band == CACAOSIM_ADC_OPT_CUSTOM)
            {
                cw_printf(&w, "opt_lam1_um   = %.4g\n", nd->adc.opt_lam1_um);
                cw_printf(&w, "opt_lam2_um   = %.4g\n", nd->adc.opt_lam2_um);
            }
            if (nd->adc.mode == CACAOSIM_ADC_MODE_MANUAL)
            {
                if (nd->adc.manual_use_psi)
                {
                    cw_printf(&w, "manual_use_psi = 1\n");
                    cw_printf(&w, "manual_psi_deg = %.4g\n", nd->adc.manual_psi_deg);
                }
                else
                {
                    cw_printf(&w, "angle1_deg    = %.4g\n", nd->adc.angle1_deg);
                    cw_printf(&w, "angle2_deg    = %.4g\n", nd->adc.angle2_deg);
                }
            }
            if (nd->adc.preset == CACAOSIM_ADC_PRESET_SNELL_DOUBLET)
            {
                cw_printf(&w, "glass1        = \"%s\"\n", nd->adc.glass1);
                cw_printf(&w, "glass2        = \"%s\"\n", nd->adc.glass2);
                cw_printf(&w, "alpha1_deg    = %.5g\n", nd->adc.alpha1_deg);
                cw_printf(&w, "alpha2_deg    = %.5g\n", nd->adc.alpha2_deg);
                if (fabsf(nd->adc.alpha_mid_deg) > 1e-6f)
                {
                    cw_printf(&w, "alpha_mid_deg = %.5g\n", nd->adc.alpha_mid_deg);
                }
                cw_printf(&w, "beam_mag      = %.5g\n", nd->adc.beam_mag);
            }
            if (fabsf(nd->adc.lut_scale_err) > 1e-6f)
            {
                cw_printf(&w, "lut_scale_err = %.4g\n", nd->adc.lut_scale_err);
            }
            if (fabsf(nd->adc.lut_pa_err_deg) > 1e-6f)
            {
                cw_printf(&w, "lut_pa_err_deg = %.4g\n", nd->adc.lut_pa_err_deg);
            }
            if (fabsf(nd->adc.lut_p_err_hpa) > 1e-5f)
            {
                cw_printf(&w, "lut_p_err_hpa = %.4g\n", nd->adc.lut_p_err_hpa);
            }
            if (fabsf(nd->adc.lut_t_err_c) > 1e-5f)
            {
                cw_printf(&w, "lut_t_err_c   = %.4g\n", nd->adc.lut_t_err_c);
            }
            if (nd->adc.lut_use_nominal)
            {
                cw_printf(&w, "lut_use_nominal = 1\n");
            }
            if (!nd->adc.ideal_mech)
            {
                cw_printf(&w, "ideal_mech    = 0\n");
                cw_printf(&w, "enc_step_deg  = %.4g\n", nd->adc.enc_step_deg);
                cw_printf(&w, "max_slew_dps  = %.4g\n", nd->adc.max_slew_dps);
                cw_printf(&w, "backlash_deg  = %.4g\n", nd->adc.backlash_deg);
            }
            if (fabsf(nd->adc.prism_offset_deg) > 1e-6f)
            {
                cw_printf(&w, "prism_offset_deg = %.4g\n", nd->adc.prism_offset_deg);
            }
            if (fabsf(nd->adc.unit_rot_err_deg) > 1e-6f)
            {
                cw_printf(&w, "unit_rot_err_deg = %.4g\n", nd->adc.unit_rot_err_deg);
            }
            if (!nd->adc.tput_enable)
            {
                cw_printf(&w, "tput_enable   = 0\n");
            }
            if (fabsf(nd->adc.tput_base - 0.96f) > 1e-4f)
            {
                cw_printf(&w, "tput_base     = %.4g\n", nd->adc.tput_base);
            }
            if (nd->in_cmd[0] != '\0')
            {
                cw_printf(&w, "in_cmd        = \"%s\"\n", nd->in_cmd);
            }
            if (nd->out_state[0] != '\0')
            {
                cw_printf(&w, "out_state     = \"%s\"\n", nd->out_state);
            }
        }
        else if (nd->kind == CACAOSIM_NODE_OPTIC)
        {
            cw_printf(&w, "[optic.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out           = \"%s\"\n", nd->out_beam);
            cw_printf(&w, "preset        = \"%s\"\n",
                      cacaosim_optic_preset_name(nd->optic.preset));
            cw_printf(&w, "enabled       = %d\n", nd->optic.enabled ? 1 : 0);

            cacaosim_optic_cfg_t ref;
            cacaosim_optic_cfg_defaults(&ref);
            if (nd->optic.preset > CACAOSIM_OPTIC_PRESET_CUSTOM)
            {
                cacaosim_optic_apply_preset(&ref, nd->optic.preset, nd->optic.enabled);
            }
            if (nd->optic.preset == CACAOSIM_OPTIC_PRESET_CUSTOM ||
                strcmp(nd->optic.mat1, ref.mat1) != 0)
            {
                cw_printf(&w, "mat1          = \"%s\"\n", nd->optic.mat1);
            }
            if (nd->optic.preset == CACAOSIM_OPTIC_PRESET_CUSTOM ||
                fabsf(nd->optic.thick1_mm - ref.thick1_mm) > 1e-5f)
            {
                cw_printf(&w, "thick1_mm     = %.5g\n", nd->optic.thick1_mm);
            }
            if (nd->optic.preset == CACAOSIM_OPTIC_PRESET_CUSTOM ||
                fabsf(nd->optic.aoi1_deg - ref.aoi1_deg) > 1e-5f)
            {
                cw_printf(&w, "aoi1_deg      = %.5g\n", nd->optic.aoi1_deg);
            }
            if (fabsf(nd->optic.azim1_deg - ref.azim1_deg) > 1e-5f)
            {
                cw_printf(&w, "azim1_deg     = %.5g\n", nd->optic.azim1_deg);
            }
            if (fabsf(nd->optic.wedge1_deg - ref.wedge1_deg) > 1e-5f)
            {
                cw_printf(&w, "wedge1_deg    = %.5g\n", nd->optic.wedge1_deg);
            }
            if (fabsf(nd->optic.wedge1_azim_deg - ref.wedge1_azim_deg) > 1e-5f)
            {
                cw_printf(&w, "wedge1_azim_deg = %.5g\n", nd->optic.wedge1_azim_deg);
            }
            if (strcmp(nd->optic.mat2, ref.mat2) != 0 ||
                fabsf(nd->optic.thick2_mm - ref.thick2_mm) > 1e-5f)
            {
                if (nd->optic.mat2[0] != '\0')
                {
                    cw_printf(&w, "mat2          = \"%s\"\n", nd->optic.mat2);
                }
                cw_printf(&w, "thick2_mm     = %.5g\n", nd->optic.thick2_mm);
            }
            if (fabsf(nd->optic.aoi2_deg - ref.aoi2_deg) > 1e-5f)
            {
                cw_printf(&w, "aoi2_deg      = %.5g\n", nd->optic.aoi2_deg);
            }
            if (fabsf(nd->optic.azim2_deg - ref.azim2_deg) > 1e-5f)
            {
                cw_printf(&w, "azim2_deg     = %.5g\n", nd->optic.azim2_deg);
            }
            if (fabsf(nd->optic.wedge2_deg - ref.wedge2_deg) > 1e-5f)
            {
                cw_printf(&w, "wedge2_deg    = %.5g\n", nd->optic.wedge2_deg);
            }
            if (nd->optic.n_pass != ref.n_pass)
            {
                cw_printf(&w, "n_pass        = %d\n", nd->optic.n_pass);
            }
            if (nd->optic.preset == CACAOSIM_OPTIC_PRESET_CUSTOM ||
                fabsf(nd->optic.f_num - ref.f_num) > 1e-5f)
            {
                cw_printf(&w, "f_num         = %.5g\n", nd->optic.f_num);
            }
            if (fabsf(nd->optic.z_foc_mm - ref.z_foc_mm) > 1e-4f)
            {
                cw_printf(&w, "z_foc_mm      = %.5g\n", nd->optic.z_foc_mm);
            }
            if (fabsf(nd->optic.beam_diam_mm - ref.beam_diam_mm) > 1e-4f)
            {
                cw_printf(&w, "beam_diam_mm  = %.5g\n", nd->optic.beam_diam_mm);
            }
            if (fabsf(nd->optic.ref_lam_um - ref.ref_lam_um) > 1e-4f)
            {
                cw_printf(&w, "ref_lam_um    = %.4g\n", nd->optic.ref_lam_um);
            }
            if (nd->optic.subtract_ref != ref.subtract_ref)
            {
                cw_printf(&w, "subtract_ref  = %d\n", nd->optic.subtract_ref ? 1 : 0);
            }
            if (fabsf(nd->optic.tput - ref.tput) > 1e-4f)
            {
                cw_printf(&w, "tput          = %.4g\n", nd->optic.tput);
            }
            if (fabsf(nd->optic.lambda_cut - ref.lambda_cut) > 1e-4f)
            {
                cw_printf(&w, "lambda_cut    = %.4g\n", nd->optic.lambda_cut);
                cw_printf(&w, "roll_um       = %.4g\n", nd->optic.roll_um);
            }
        }
        else if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            cw_printf(&w, "[pyrwfs.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out_cam       = \"%s\"\n", nd->out_cam);
            if (nd->in_ncpa[0] != '\0')
            {
                cw_printf(&w, "in_ncpa       = \"%s\"\n", nd->in_ncpa);
            }
            cw_printf(&w, "ncam          = %u\n", nd->pyrwfs.ncam);
            if (nd->pyrwfs.pad_factor != 2u)
            {
                cw_printf(&w, "pad_factor    = %u\n", nd->pyrwfs.pad_factor);
            }
            cw_printf(&w, "lambda_um     = %.4g\n", nd->pyrwfs.lambda_um);
            cw_printf(&w, "mod_rad       = %.4g\n", nd->pyrwfs.mod_rad_ld);
            cw_printf(&w, "mod_npts      = %d\n", nd->pyrwfs.mod_npts);
            if (nd->pyrwfs.mod_subframe_mode != CACAOSIM_PYRMOD_SYNC_ARC)
            {
                cw_printf(&w, "mod_mode      = \"%s\"\n",
                          pyrmod_mode_str(nd->pyrwfs.mod_subframe_mode));
            }
            if (nd->pyrwfs.mod_rev > 1)
            {
                cw_printf(&w, "mod_rev       = %d\n", nd->pyrwfs.mod_rev);
            }
            if (fabsf(nd->pyrwfs.mod_phase_deg) > 1e-5f)
            {
                cw_printf(&w, "mod_phase_deg = %.4g\n", nd->pyrwfs.mod_phase_deg);
            }
            if (fabsf(nd->pyrwfs.pup_sep - 0.50f) > 1e-5f)
            {
                cw_printf(&w, "pup_sep       = %.4g\n", nd->pyrwfs.pup_sep);
            }
            if (fabsf(nd->pyrwfs.roof_ld) > 1e-5f)
            {
                cw_printf(&w, "roof_ld       = %.4g\n", nd->pyrwfs.roof_ld);
            }
            if (fabsf(nd->pyrwfs.fstop_frac - 0.45f) > 1e-5f)
            {
                cw_printf(&w, "fstop_frac    = %.4g\n", nd->pyrwfs.fstop_frac);
            }
            if (fabsf(nd->pyrwfs.chrom_sep) > 1e-5f)
            {
                cw_printf(&w, "chrom_sep     = %.4g\n", nd->pyrwfs.chrom_sep);
            }
            if (nd->pyrwfs.align_center_lam)
            {
                cw_printf(&w, "align_center_lam = 1\n");
            }
            cw_printf(&w, "bw_frac       = %.4g\n", nd->bw_frac);
            if (nd->pyrwfs.nlambda > 0)
            {
                cw_printf(&w, "nlambda       = %d\n", nd->pyrwfs.nlambda);
            }
            cw_printf(&w, "qe            = %.4g\n", nd->qe);
            cw_printf(&w, "use_beam_flux = %d\n", nd->use_beam_flux ? 1 : 0);
            if (nd->rate_hz > 0.0f)
            {
                cw_printf(&w, "rate_hz       = %.6g\n", nd->rate_hz);
            }
            else
            {
                cw_printf(&w, "navg          = %u\n", nd->navg);
            }
            if (fabsf(nd->tput - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "tput          = %.4g\n", nd->tput);
            }
            cw_write_sensor_timing(&w, nd);
            cw_write_det(&w, &nd->pyrwfs.det, nd->use_beam_flux);
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            cw_printf(&w, "[shwfs.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out_cam       = \"%s\"\n", nd->out_cam);
            if (nd->in_ncpa[0] != '\0')
            {
                cw_printf(&w, "in_ncpa       = \"%s\"\n", nd->in_ncpa);
            }
            cw_printf(&w, "n_sub         = %u\n", nd->shwfs.n_sub);
            cw_printf(&w, "pix_per_sub   = %u\n", nd->shwfs.pix_per_sub);
            if (nd->shwfs.pad_factor != 2u)
            {
                cw_printf(&w, "pad_factor    = %u\n", nd->shwfs.pad_factor);
            }
            cw_printf(&w, "lambda_um     = %.4g\n", nd->shwfs.lambda_um);
            cw_printf(&w, "bw_frac       = %.4g\n", nd->bw_frac);
            if (nd->shwfs.nlambda > 0)
            {
                cw_printf(&w, "nlambda       = %d\n", nd->shwfs.nlambda);
            }
            cw_printf(&w, "qe            = %.4g\n", nd->qe);
            cw_printf(&w, "use_beam_flux = %d\n", nd->use_beam_flux ? 1 : 0);
            if (nd->rate_hz > 0.0f)
            {
                cw_printf(&w, "rate_hz       = %.6g\n", nd->rate_hz);
            }
            else
            {
                cw_printf(&w, "navg          = %u\n", nd->navg);
            }
            if (fabsf(nd->tput - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "tput          = %.4g\n", nd->tput);
            }
            cw_write_sensor_timing(&w, nd);
            cw_write_det(&w, &nd->shwfs.det, nd->use_beam_flux);
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            cw_printf(&w, "[zwfs.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out_cam       = \"%s\"\n", nd->out_cam);
            if (nd->in_ncpa[0] != '\0')
            {
                cw_printf(&w, "in_ncpa       = \"%s\"\n", nd->in_ncpa);
            }
            cw_printf(&w, "ncam          = %u\n", nd->zwfs.ncam);
            if (nd->zwfs.n_mft != 32u)
            {
                cw_printf(&w, "n_mft         = %u\n", nd->zwfs.n_mft);
            }
            cw_printf(&w, "lambda_um     = %.4g\n", nd->zwfs.lambda_um);
            cw_printf(&w, "dimple_ld     = %.4g\n", nd->zwfs.dimple_ld);
            if (fabsf(nd->zwfs.dimple_rad - 0.5f * CACAOSIM_PI_F) > 1e-4f)
            {
                cw_printf(&w, "dimple_rad    = %.5g\n", nd->zwfs.dimple_rad);
            }
            if (fabsf(nd->zwfs.dimple_amp - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "dimple_amp    = %.4g\n", nd->zwfs.dimple_amp);
            }
            if (nd->zwfs.achrom_dimple != 0)
            {
                cw_printf(&w, "achrom_dimple = %d\n", nd->zwfs.achrom_dimple ? 1 : 0);
            }
            cw_printf(&w, "bw_frac       = %.4g\n", nd->bw_frac);
            if (nd->zwfs.nlambda > 0)
            {
                cw_printf(&w, "nlambda       = %d\n", nd->zwfs.nlambda);
            }
            cw_printf(&w, "qe            = %.4g\n", nd->qe);
            cw_printf(&w, "use_beam_flux = %d\n", nd->use_beam_flux ? 1 : 0);
            if (nd->rate_hz > 0.0f)
            {
                cw_printf(&w, "rate_hz       = %.6g\n", nd->rate_hz);
            }
            else
            {
                cw_printf(&w, "navg          = %u\n", nd->navg);
            }
            if (fabsf(nd->tput - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "tput          = %.4g\n", nd->tput);
            }
            cw_write_sensor_timing(&w, nd);
            cw_write_det(&w, &nd->zwfs.det, nd->use_beam_flux);
            cw_write_reg(&w, &nd->reg);
        }
        else if (nd->kind == CACAOSIM_NODE_FPCAM)
        {
            cw_printf(&w, "[fpcam.%s]\n", nd->id);
            cw_printf(&w, "in            = \"%s\"\n", nd->in_beam);
            cw_printf(&w, "out_cam       = \"%s\"\n", nd->out_cam);
            if (nd->out_long[0] != '\0')
            {
                cw_printf(&w, "out_long      = \"%s\"\n", nd->out_long);
            }
            if (nd->is_wfs != 0)
            {
                cw_printf(&w, "is_wfs        = 1\n");
            }
            if (nd->in_ncpa[0] != '\0')
            {
                cw_printf(&w, "in_ncpa       = \"%s\"\n", nd->in_ncpa);
            }
            cw_printf(&w, "ncam          = %u\n", nd->fpcam.ncam);
            cw_printf(&w, "prop_mode     = \"%s\"\n",
                      (nd->fpcam.prop_mode == CACAOSIM_FPCAM_PROP_FFT) ? "fft" : "mft");
            if (nd->fpcam.prop_mode == CACAOSIM_FPCAM_PROP_FFT && nd->fpcam.pad_factor != 2u)
            {
                cw_printf(&w, "pad_factor    = %u\n", nd->fpcam.pad_factor);
            }
            cw_printf(&w, "lambda_um     = %.4g\n", nd->fpcam.lambda_um);
            if (nd->fpcam.nlambda > 0)
            {
                cw_printf(&w, "nlambda       = %d\n", nd->fpcam.nlambda);
            }
            cw_printf(&w, "pixscale_ld   = %.4g\n", nd->fpcam.pixscale_ld);
            cw_printf(&w, "bw_frac       = %.4g\n", nd->bw_frac);
            cw_printf(&w, "qe            = %.4g\n", nd->qe);
            cw_printf(&w, "use_beam_flux = %d\n", nd->use_beam_flux ? 1 : 0);
            if (nd->rate_hz > 0.0f)
            {
                cw_printf(&w, "rate_hz       = %.6g\n", nd->rate_hz);
            }
            else
            {
                cw_printf(&w, "navg          = %u\n", nd->navg);
            }
            if (fabsf(nd->tput - 1.0f) > 1e-5f)
            {
                cw_printf(&w, "tput          = %.4g\n", nd->tput);
            }
            cw_write_sensor_timing(&w, nd);
            cw_write_det(&w, &nd->fpcam.det, nd->use_beam_flux);
            cw_write_reg(&w, &nd->reg);
        }
    }

    return (int) w.len;
}

/**
 * cacaosim_bench_save_file() - Format and write a `.bench` configuration cleanly to disk
 * @path:    Destination file path (must be non-NULL and non-empty).
 * @cfg:     Read-only bench configuration to serialize (must not be NULL).
 * @err_buf: Optional diagnostic buffer receiving formatting or I/O errors (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Queries the exact formatted byte count via a pass-1 dry run of `cacaosim_bench_format_str()`,
 *   allocates an exact-sized heap buffer, formats the configuration in pass 2, writes all bytes
 *   to @path, and verifies both `fwrite()` and `fclose()` completion.
 *
 * Rationale:
 *   Formatting into memory before opening the destination file ensures @path is never truncated
 *   to zero bytes if `@cfg` is invalid or memory allocation fails.
 *
 * Return: 0 on success, -1 on invalid arguments, out-of-memory, or short/failed disk write.
 */
int cacaosim_bench_save_file(
    const char                 *path,
    const cacaosim_bench_cfg_t *cfg,
    char                       *err_buf,
    size_t                      err_cap)
{
    if (path == NULL || path[0] == '\0' || cfg == NULL)
    {
        bench_cfg_set_err(err_buf, err_cap, "Invalid path or configuration pointer");
        return -1;
    }
    int need = cacaosim_bench_format_str(cfg, NULL, 0u);
    if (need <= 0)
    {
        bench_cfg_set_err(err_buf, err_cap, "Failed to format .bench configuration");
        return -1;
    }
    char *buf = (char *) malloc((size_t) need + 2u);
    if (buf == NULL)
    {
        bench_cfg_set_err(err_buf, err_cap, "Out of memory formatting '%s'", path);
        return -1;
    }
    cacaosim_bench_format_str(cfg, buf, (size_t) need + 2u);

    FILE *fp = fopen(path, "wb");
    if (fp == NULL)
    {
        bench_cfg_set_err(err_buf, err_cap, "Cannot write '%s': %s", path, strerror(errno));
        free(buf);
        return -1;
    }
    size_t nw = fwrite(buf, 1u, (size_t) need, fp);
    int    rc = fclose(fp);
    free(buf);
    if (nw != (size_t) need || rc != 0)
    {
        bench_cfg_set_err(err_buf, err_cap, "Short write saving '%s'", path);
        return -1;
    }
    return 0;
}
