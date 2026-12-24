// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_cfg_defaults.c
 * @brief   Token parsers and physical defaults for `.bench` global and node configs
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
 * bench_cfg_set_err() - Format a printf-style diagnostic message into an optional caller error
 *                       buffer
 * @buf: Destination character buffer (safely ignored when NULL or @cap == 0).
 * @cap: Capacity of @buf in bytes including NUL terminator.
 * @fmt: printf-compatible format string.
 *
 * Role:
 *   Records human-readable parse or file-I/O diagnostics at the exact failure site.
 *
 * Rationale:
 *   Centralizing NULL/zero-capacity checks lets callers pass NULL when diagnostics are unneeded
 *   (e.g. when parsing trusted built-in preset strings) without cluttering parser error paths.
 */
void bench_cfg_set_err(char *buf, size_t cap, const char *fmt, ...)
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
 * bench_cfg_copy_str() - Copy a NUL-terminated string into a fixed-capacity field with guaranteed
 *                        NUL
 * @dst: Destination character array (safely ignored when NULL or @cap == 0).
 * @cap: Capacity of @dst in bytes.
 * @src: Source string (treated as empty string "" when NULL).
 *
 * Role:
 *   Populates fixed-length identifier, stream-name, and file-path arrays inside
 *   cacaosim_bench_cfg_t and cacaosim_node_cfg_t.
 *
 * Rationale:
 *   Avoids strncpy() non-termination hazards and -Wformat-truncation warnings while gracefully
 *   handling NULL optional strings.
 */
void bench_cfg_copy_str(char *dst, size_t cap, const char *src)
{
    if (dst == NULL || cap == 0)
    {
        return;
    }
    if (src == NULL)
    {
        dst[0] = '\0';
        return;
    }
    snprintf(dst, cap, "%s", src);
}

/**
 * bench_cfg_trim_inplace() - Strip outer ASCII whitespace and matching outer quotes from a mutable
 *                            C string
 * @s: Mutable NUL-terminated token buffer to trim in place (must not be NULL).
 *
 * Role:
 *   Normalizes section headers, keys, and right-hand-side values during line-by-line INI/TOML
 *   lexing so `mode = "dichroic_lp"`, `mode = 'dichroic_lp'`, and `mode = dichroic_lp` parse
 *   identically.
 *
 * Rationale:
 *   Mutating a stack-local line copy in place avoids per-token heap allocations while supporting
 *   both bare INI tokens and TOML-quoted string literals.
 *
 * Return: Pointer inside @s to the first non-whitespace, unquoted character.
 */
char *bench_cfg_trim_inplace(char *s)
{
    while (*s != '\0' && isspace((unsigned char) *s))
    {
        s++;
    }
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char) s[len - 1]))
    {
        s[--len] = '\0';
    }
    /* Strip one layer of matching double or single quotes if surrounding the trimmed token */
    if (len >= 2 && ((s[0] == '"' && s[len - 1] == '"') || (s[0] == '\'' && s[len - 1] == '\'')))
    {
        s[len - 1] = '\0';
        s++;
    }
    return s;
}

/**
 * bench_cfg_strip_comment() - Truncate a mutable line at the first unquoted '#' or ';' comment
 *                             delimiter
 * @line: Mutable NUL-terminated input line modified in place (must not be NULL).
 *
 * Role:
 *   Removes full-line and trailing inline comments before section or `key = value` splitting
 *   while preserving '#' or ';' characters inside single- or double-quoted strings.
 *
 * Rationale:
 *   Tracking single-quote (`in_sq`) and double-quote (`in_dq`) state ensures file paths or bench
 *   names containing '#' or ';' are never prematurely truncated.
 */
void bench_cfg_strip_comment(char *line)
{
    int in_dq = 0;
    int in_sq = 0;
    for (char *p = line; *p != '\0'; p++)
    {
        if (*p == '"' && !in_sq)
        {
            in_dq = !in_dq;
        }
        else if (*p == '\'' && !in_dq)
        {
            in_sq = !in_sq;
        }
        else if (!in_dq && !in_sq && (*p == '#' || *p == ';'))
        {
            *p = '\0';
            return;
        }
    }
}

/**
 * bench_cfg_parse_bool() - Convert a case-insensitive boolean token into 1 or 0
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Parses boolean flags (`shutter`, `photon_noise`, `use_beam_flux`) across INI and TOML styles.
 *
 * Rationale:
 *   Accepting "1", "true", "on", and "yes" accommodates milk FPS conventions ("ON"/"OFF"), TOML
 *   booleans ("true"/"false"), and numeric C flags ("1"/"0").
 *
 * Return: 1 for truthy tokens, 0 otherwise.
 */
int bench_cfg_parse_bool(const char *v)
{
    if (strcasecmp(v, "1") == 0 || strcasecmp(v, "true") == 0 || strcasecmp(v, "on") == 0 ||
        strcasecmp(v, "yes") == 0)
    {
        return 1;
    }
    return 0;
}

/**
 * bench_cfg_parse_backend() - Resolve compute backend token ("auto", "cpu", "cuda"/"gpu", or
 *                             integer)
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Maps `[bench] backend = ...` values to `cacaosim_backend_t` enumerators.
 *
 * Rationale:
 *   Supports readable string identifiers in `.bench` files while preserving backward compatibility
 *   with integer FPS backend codes (`0`, `1`, `2`).
 *
 * Return: `cacaosim_backend_t` value.
 */
int bench_cfg_parse_backend(const char *v)
{
    if (strcasecmp(v, "cpu") == 0)
    {
        return CACAOSIM_BACKEND_CPU;
    }
    if (strcasecmp(v, "cuda") == 0 || strcasecmp(v, "gpu") == 0)
    {
        return CACAOSIM_BACKEND_CUDA;
    }
    if (strcasecmp(v, "auto") == 0)
    {
        return CACAOSIM_BACKEND_AUTO;
    }
    return atoi(v);
}

/**
 * bench_cfg_parse_dtype() - Resolve detector pixel datatype token ("uint16"/"u16",
 *                           "float32"/"f32", or int)
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Maps `out_dtype` sensor settings to `CACAOSIM_DTYPE_U16` (0) or `CACAOSIM_DTYPE_F32` (1).
 *
 * Rationale:
 *   Lets `.bench` authors specify self-documenting datatype names instead of opaque integers.
 *
 * Return: `cacaosim_dtype_t` value.
 */
int bench_cfg_parse_dtype(const char *v)
{
    if (strcasecmp(v, "float32") == 0 || strcasecmp(v, "f32") == 0 || strcasecmp(v, "float") == 0)
    {
        return CACAOSIM_DTYPE_F32;
    }
    if (strcasecmp(v, "uint16") == 0 || strcasecmp(v, "u16") == 0)
    {
        return CACAOSIM_DTYPE_U16;
    }
    return atoi(v);
}

/**
 * bench_cfg_parse_split_mode() - Resolve beamsplitter / dichroic spectral mode token
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Maps `[splitter.<id>] mode` strings ("gray", "dichroic_lp"/"lp"/"longpass",
 *   "dichroic_sp"/"sp"/"shortpass", "dichroic_bp"/"bp"/"band_reflect") to `cacaosim_split_mode_t`.
 *
 * Rationale:
 *   Accepts both canonical serializer tokens and common optical shorthand ("lp", "sp", "bp") with
 *   numeric fallback.
 *
 * Return: `cacaosim_split_mode_t` value.
 */
int bench_cfg_parse_split_mode(const char *v)
{
    if (strcasecmp(v, "gray") == 0)
    {
        return CACAOSIM_SPLIT_GRAY;
    }
    if (strcasecmp(v, "dichroic_lp") == 0 || strcasecmp(v, "lp") == 0 ||
        strcasecmp(v, "longpass") == 0)
    {
        return CACAOSIM_SPLIT_DICHROIC_LP;
    }
    if (strcasecmp(v, "dichroic_sp") == 0 || strcasecmp(v, "sp") == 0 ||
        strcasecmp(v, "shortpass") == 0)
    {
        return CACAOSIM_SPLIT_DICHROIC_SP;
    }
    if (strcasecmp(v, "dichroic_bp") == 0 || strcasecmp(v, "bp") == 0 ||
        strcasecmp(v, "band_reflect") == 0)
    {
        return CACAOSIM_SPLIT_DICHROIC_BP;
    }
    return atoi(v);
}

/**
 * bench_cfg_parse_coro_mode() - Resolve coronagraph focal-plane mask architecture token
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Maps `[coro.<id>] mode` strings ("lyot_spot", "phase_dimple"/"roddier", "vortex", "4qpm",
 *   "custom_mft"/"custom", "custom_fft", "cone_pedestal") to `cacaosim_coro_mode_t` enumerators.
 *
 * Rationale:
 *   Distinguishes analytic MFT/FFT coronagraphs from arbitrary FITS/SHM mask propagators using
 *   domain-familiar names.
 *
 * Return: `cacaosim_coro_mode_t` value.
 */
int bench_cfg_parse_coro_mode(const char *v)
{
    if (strcasecmp(v, "lyot_spot") == 0 || strcasecmp(v, "lyot") == 0)
    {
        return CACAOSIM_CORO_LYOT_SPOT;
    }
    if (strcasecmp(v, "phase_dimple") == 0 || strcasecmp(v, "roddier") == 0)
    {
        return CACAOSIM_CORO_PHASE_DIMPLE;
    }
    if (strcasecmp(v, "vortex") == 0)
    {
        return CACAOSIM_CORO_VORTEX;
    }
    if (strcasecmp(v, "4qpm") == 0)
    {
        return CACAOSIM_CORO_4QPM;
    }
    if (strcasecmp(v, "custom_mft") == 0 || strcasecmp(v, "custom") == 0)
    {
        return CACAOSIM_CORO_CUSTOM_MFT;
    }
    if (strcasecmp(v, "custom_fft") == 0)
    {
        return CACAOSIM_CORO_CUSTOM_FFT;
    }
    if (strcasecmp(v, "cone_pedestal") == 0 || strcasecmp(v, "cone") == 0 ||
        strcasecmp(v, "axicon") == 0)
    {
        return CACAOSIM_CORO_CONE_PEDESTAL;
    }
    return atoi(v);
}

/**
 * bench_cfg_parse_lowfs_mode() - Resolve coronagraph LOWFS pickoff plane token ("fpm_refl" vs
 *                                "lyot_refl")
 * @v: Trimmed value string (must not be NULL).
 *
 * Role:
 *   Selects whether `out_lowfs` collects starlight rejected at the focal-plane mask (`fpm_refl`,
 *   clipped to `lowfs_pup_diam`) or light reflected off the opaque region of a reflective Lyot
 *   stop (`lyot_refl`).
 *
 * Rationale:
 *   Both FPM-reflective LOWFS (SCExAO/WFIRST CGI style) and Lyot-reflective LOWFS (Lyot-stop
 *   ZWFS/SHWFS style) are widely deployed ExAO architectures; symbolic strings keep `.bench`
 *   intent explicit.
 *
 * Return: `CACAOSIM_LOWFS_FPM_REFL` or `CACAOSIM_LOWFS_LYOT_REFL`.
 */
int bench_cfg_parse_lowfs_mode(const char *v)
{
    if (strcasecmp(v, "fpm_refl") == 0 || strcasecmp(v, "fpm") == 0)
    {
        return CACAOSIM_LOWFS_FPM_REFL;
    }
    if (strcasecmp(v, "lyot_refl") == 0 || strcasecmp(v, "lyot") == 0)
    {
        return CACAOSIM_LOWFS_LYOT_REFL;
    }
    return atoi(v) ? CACAOSIM_LOWFS_LYOT_REFL : CACAOSIM_LOWFS_FPM_REFL;
}

/**
 * bench_cfg_parse_pyrmod_mode() - Resolve Pyramid WFS subframe modulation partitioning token
 * @v: Trimmed value string (must not be NULL).
 *
 * Return: `cacaosim_pyrmod_mode_t` value (`FULL`, `SYNC_ARC`, or `INTERLEAVED`).
 */
int bench_cfg_parse_pyrmod_mode(const char *v)
{
    if (strcasecmp(v, "full") == 0)
    {
        return CACAOSIM_PYRMOD_FULL;
    }
    if (strcasecmp(v, "sync_arc") == 0 || strcasecmp(v, "sync") == 0 || strcasecmp(v, "arc") == 0)
    {
        return CACAOSIM_PYRMOD_SYNC_ARC;
    }
    if (strcasecmp(v, "interleaved") == 0 || strcasecmp(v, "strided") == 0)
    {
        return CACAOSIM_PYRMOD_INTERLEAVED;
    }
    return atoi(v);
}

/**
 * bench_cfg_init_det_defaults() - Populate baseline CMOS/EMCCD/sCMOS detector readout parameters
 * @det:  Destination detector configuration struct (must not be NULL).
 * @flux: Fallback manual photon count per frame [photons] when `use_beam_flux == 0`.
 * @ron:  Gaussian readout noise [e- RMS].
 *
 * Role:
 *   Initializes shared readout electronics defaults (unity gain, 100 ADU bias pedestal, 16-bit
 *   65535 ADU saturation, open shutter, Poisson shot noise enabled, uint16 output) for WFS and
 *   science camera nodes.
 *
 * Rationale:
 *   A non-zero 100 ADU bias offset prevents negative read-noise excursions from clipping at zero
 *   in unsigned `uint16_t` camera streams, matching real astronomical camera controllers.
 */
void bench_cfg_init_det_defaults(cacaosim_det_cfg_t *det, float flux, float ron)
{
    memset(det, 0, sizeof(*det));
    det->flux_ph      = flux;
    det->dark_e       = 0.0f;
    det->ron_e        = ron;
    det->gain_eadu    = 1.0f;
    det->bias_adu     = 100.0f;
    det->sat_adu      = 65535.0f;
    det->shutter      = 1;
    det->photon_noise = 1;
    det->out_dtype    = CACAOSIM_DTYPE_U16;
}

/**
 * bench_cfg_init_node_defaults() - Populate physically realistic defaults for a newly created
 *                                  optical node
 * @nd:     Destination node configuration struct (must not be NULL).
 * @kind:   Optical element category (`cacaosim_node_kind_t`).
 * @id:     Unique section identifier string used to synthesize default SHM stream names.
 * @is_ttm: Non-zero for a 2-axis Tip-Tilt mirror (`dm_mode = 1`, `2x1`), 0 for zonal DM (`16x16`).
 * @idx:    0-based node index used to salt PRNG seeds deterministically across nodes.
 *
 * Role:
 *   Establishes complete, physically sensible parameters for every node kind so users only need
 *   to specify connectivity (`in`, `out`) and the few optical parameters they wish to customize.
 *
 * Rationale:
 *   Salting `seed_base = 10007 + 7919 * (idx + 1)` with distinct prime constants ensures multiple
 *   WFS detectors or synthesized static WFE screens in the same bench never exhibit identical
 *   correlated noise realizations, while remaining 100% reproducible across runs.
 */
void bench_cfg_init_node_defaults(
    cacaosim_node_cfg_t *nd,
    cacaosim_node_kind_t kind,
    const char          *id,
    int                  is_ttm,
    uint32_t             idx)
{
    memset(nd, 0, sizeof(*nd));
    nd->kind            = kind;
    bench_cfg_copy_str(nd->id, sizeof(nd->id), id);
    nd->tput            = 1.0f;
    nd->navg            = 1u;
    nd->rate_hz         = 0.0f;
    nd->bw_frac         = 0.20f;
    nd->qe              = 0.80f;
    nd->use_beam_flux   = 1;
    nd->reg.scale       = 1.0f;
    nd->reg_refl.scale  = 1.0f;
    nd->reg_trans.scale = 1.0f;

    /* Prime-offset deterministic PRNG seed decorrelating sibling sensors and WFE screens */
    uint64_t seed_base = 10007ULL + 7919ULL * (uint64_t) (idx + 1u);

    if (kind == CACAOSIM_NODE_DM)
    {
        /* Reflective MEMS/piezo DM or 2-axis TTM with 1-frame RTC delay and 120 us RC lag */
        snprintf(nd->in_cmd, sizeof(nd->in_cmd), "%s_cmd", id);
        nd->tput            = 0.98f;
        nd->dm.dm_mode      = is_ttm ? 1 : 0;
        nd->dm.nact_x       = is_ttm ? 2u : 16u;
        nd->dm.nact_y       = is_ttm ? 1u : 16u;
        nd->dm.dm_diam      = 0.0f;
        nd->dm.if_coupling  = 0.20f;
        nd->dm.refl_scale   = 2.0f;
        nd->dm.max_stroke   = 5.0f;
        nd->dm.dac_bits     = 16;
        nd->dm.dyn_mode     = 1;
        nd->dm.tau_sec      = 0.00012f;
        nd->dm.f0_hz         = 2500.0f;
        nd->dm.zeta          = 0.70f;
        nd->dm.act_pitch_mm  = 1.5f;
        nd->dm.wave_c_ms     = 14.0f;
        nd->dm.bend_beta_m2s = 0.0085f;
        nd->dm.damp_g0       = 195.0f;
        nd->dm.damp_g2       = 1.5f;
        nd->dm.plate_drive   = 1;
        nd->dm.rim_bc        = 1;
        nd->dm.delay_frames  = 1.0f;
        nd->dm.mag_scale    = 1.0f;
    }
    else if (kind == CACAOSIM_NODE_SPLITTER)
    {
        /* 0.95 um long-pass Vis/NIR dichroic reflecting visible to WFS and passing NIR to sci */
        nd->split.mode       = CACAOSIM_SPLIT_DICHROIC_LP;
        nd->split.r_gray     = 0.50f;
        nd->split.t_gray     = 0.50f;
        nd->split.lambda_cut = 0.95f;
        nd->split.band_width = 0.25f;
        nd->split.roll_um    = 0.03f;
        nd->split.eff_refl   = 0.95f;
        nd->split.eff_trans  = 0.95f;
        cacaosim_optic_cfg_defaults(&nd->trans_optic);
    }
    else if (kind == CACAOSIM_NODE_CORO)
    {
        /* H-band (1.65 um) classical Lyot spot coronagraph with 3 lambda/D FPM & 85% Lyot stop */
        nd->tput                 = 0.92f;
        nd->coro.mode            = CACAOSIM_CORO_LYOT_SPOT;
        nd->coro.lowfs_mode      = CACAOSIM_LOWFS_FPM_REFL;
        nd->coro.lowfs_pup_diam  = 1.0f;
        nd->coro.n_mft           = 48u;
        nd->coro.pad_factor      = 4u;
        nd->coro.lambda_um       = 1.65f;
        nd->coro.fpm_rad_ld      = 3.0f;
        nd->coro.fpm_amp         = 0.0f;
        nd->coro.fpm_phase_rad   = CACAOSIM_PI_F;
        nd->coro.vortex_charge   = 2;
        nd->coro.lowfs_refl      = 0.95f;
        nd->coro.lyot_outer      = 0.85f;
        nd->coro.lyot_obs        = 0.36f;
        nd->coro.lyot_nspider    = 4;
        nd->coro.lyot_spider_w   = 0.02f;
        nd->coro.lyot_spider_deg = 45.0f;
        nd->coro.fpm_pixscale_ld = 8.0f;
        nd->coro.bw_frac         = 0.0f;
        nd->coro.nlambda         = 0;
        nd->coro.mask_pha_unit   = 0;
        nd->coro.fpm_preset      = CACAOSIM_CORO_FPM_CUSTOM;
        nd->coro.fpm_f_num       = 28.33f;
        nd->coro.fpm_diam_um     = 170.0f;
        nd->coro.fpm_cone_h_um   = 7.37f;
        nd->coro.fpm_ped_h_um    = 6.0f;
        nd->coro.fpm_apex_rad_um = 1.0f;
        nd->coro.fpm_rough_nm    = 7.5f;
        nd->coro.fpm_rough_seed  = 0ULL;
        snprintf(nd->coro.fpm_mat, sizeof(nd->coro.fpm_mat), "IP-S");
    }
    else if (kind == CACAOSIM_NODE_WFE)
    {
        /* Static polishing/NCPA wavefront error map (50 nm RMS, f^-1.6 amplitude spectrum) */
        snprintf(nd->in_wfe, sizeof(nd->in_wfe), "%s_wfe", id);
        nd->tput       = 0.98f;
        nd->wfe_rms_nm = 50.0f;
        nd->wfe_alpha  = 1.6f;
        nd->wfe_gain   = 1.0f;
        nd->wfe_seed   = seed_base;
    }
    else if (kind == CACAOSIM_NODE_ADC)
    {
        /* Subaru AO188 calibrated doublet-prism ADC (Egner 2009 Table 11, H-band LUT) */
        cacaosim_adc_cfg_defaults(&nd->adc);
        nd->tput = nd->adc.tput_base;
    }
    else if (kind == CACAOSIM_NODE_OPTIC)
    {
        /* Inline transmissive refractive optic (HWP, beamsplitter plate, DM window) */
        cacaosim_optic_cfg_defaults(&nd->optic);
        nd->optic.enabled = 1;
        nd->tput          = nd->optic.tput;
    }
    else if (kind == CACAOSIM_NODE_PYRWFS)
    {
        /* Visible (0.75 um) 4-sided Pyramid WFS with 3 lambda/D 16-point circular modulation */
        snprintf(nd->out_cam, sizeof(nd->out_cam), "%s_cam", id);
        nd->pyrwfs.pad_factor        = 2u;
        nd->pyrwfs.ncam              = 64u;
        nd->pyrwfs.lambda_um         = 0.75f;
        nd->pyrwfs.bw_frac           = nd->bw_frac;
        nd->pyrwfs.nlambda           = 0;
        nd->pyrwfs.mod_rad_ld        = 3.0f;
        nd->pyrwfs.mod_npts          = 16;
        nd->pyrwfs.mod_subframe_mode = CACAOSIM_PYRMOD_SYNC_ARC;
        nd->pyrwfs.mod_rev           = 1;
        nd->pyrwfs.mod_phase_deg     = 0.0f;
        nd->pyrwfs.pup_sep           = 0.50f;
        nd->pyrwfs.roof_ld           = 0.0f;
        nd->pyrwfs.fstop_frac        = 0.45f;
        nd->pyrwfs.chrom_sep         = 0.0f;
        nd->pyrwfs.align_center_lam  = 0;
        nd->pyrwfs.rng_seed          = seed_base;
        bench_cfg_init_det_defaults(&nd->pyrwfs.det, 100000.0f, 0.5f);
    }
    else if (kind == CACAOSIM_NODE_SHWFS)
    {
        /* Visible (0.75 um) 16x16 diffractive Shack-Hartmann lenslet WFS (8x8 px/subaperture) */
        snprintf(nd->out_cam, sizeof(nd->out_cam), "%s_cam", id);
        nd->shwfs.n_sub       = 16u;
        nd->shwfs.pix_per_sub = 8u;
        nd->shwfs.pad_factor  = 2u;
        nd->shwfs.lambda_um   = 0.75f;
        nd->shwfs.bw_frac     = nd->bw_frac;
        nd->shwfs.nlambda     = 0;
        nd->shwfs.rng_seed    = seed_base;
        bench_cfg_init_det_defaults(&nd->shwfs.det, 100000.0f, 0.5f);
    }
    else if (kind == CACAOSIM_NODE_ZWFS)
    {
        /* Zernike phase-contrast WFS with 1.06 lambda/D pi/2 phase dimple */
        snprintf(nd->out_cam, sizeof(nd->out_cam), "%s_cam", id);
        nd->zwfs.ncam          = 64u;
        nd->zwfs.n_mft         = 32u;
        nd->zwfs.lambda_um     = 0.75f;
        nd->zwfs.bw_frac       = nd->bw_frac;
        nd->zwfs.nlambda       = 0;
        nd->zwfs.dimple_ld     = 1.06f;
        nd->zwfs.dimple_rad    = 0.5f * CACAOSIM_PI_F;
        nd->zwfs.dimple_amp    = 1.0f;
        nd->zwfs.achrom_dimple = 0;
        nd->zwfs.rng_seed      = seed_base;
        bench_cfg_init_det_defaults(&nd->zwfs.det, 100000.0f, 0.5f);
    }
    else if (kind == CACAOSIM_NODE_FPCAM)
    {
        /* H-band (1.65 um, 18% BW) Nyquist+ Soummer-MFT focal-plane science PSF camera */
        snprintf(nd->out_cam, sizeof(nd->out_cam), "%s_cam", id);
        nd->bw_frac           = 0.18f;
        nd->qe                = 0.85f;
        nd->fpcam.ncam        = 128u;
        nd->fpcam.prop_mode   = CACAOSIM_FPCAM_PROP_MFT;
        nd->fpcam.pad_factor  = 2u;
        nd->fpcam.lambda_um   = 1.65f;
        nd->fpcam.bw_frac     = nd->bw_frac;
        nd->fpcam.nlambda     = 0;
        nd->fpcam.pixscale_ld = 3.0f;
        nd->fpcam.rng_seed    = seed_base;
        bench_cfg_init_det_defaults(&nd->fpcam.det, 1000000.0f, 1.0f);
    }
}

/**
 * cacaosim_bench_node_defaults() - Public wrapper initializing one optical node's default config
 * @nd:     Caller-owned destination node configuration (no-op if NULL).
 * @kind:   Optical element kind (`cacaosim_node_kind_t`).
 * @id:     Node identifier string (defaults to "node" if NULL).
 * @is_ttm: Non-zero for 2-axis Tip-Tilt mirror when @kind == CACAOSIM_NODE_DM.
 * @idx:    0-based node slot index for PRNG seed decorrelation.
 *
 * Role:
 *   Exposes `bench_cfg_init_node_defaults()` to external callers such as `cacaosim_bench_edit.c`
 *   and TUI builders with NULL-pointer safety.
 *
 * Rationale:
 *   Avoids duplicating default parameter tables across the parser and interactive bench editor.
 */
void cacaosim_bench_node_defaults(
    cacaosim_node_cfg_t *nd,
    cacaosim_node_kind_t kind,
    const char          *id,
    int                  is_ttm,
    uint32_t             idx)
{
    if (nd == NULL)
    {
        return;
    }
    bench_cfg_init_node_defaults(nd, kind, (id != NULL) ? id : "node", is_ttm, idx);
}

/**
 * cacaosim_bench_cfg_defaults() - Reset a top-level bench configuration to 8 m-class AO defaults
 * @cfg: Caller-owned bench configuration struct (must not be NULL).
 *
 * Role:
 *   Populates `[bench]` defaults (128x128 grid, 0.9375 clear pupil fraction, 30% central
 *   obscuration, 4 spiders at 45 deg, 8.2 m Subaru/VLT aperture, V=8.0 G2V 5778 K star, 75%
 *   telescope throughput, 2 kHz master clock, `outarraypha` phase radians at 0.50 um, root beam
 *   `b_pup`, auto backend).
 *
 * Rationale:
 *   Provides a complete, physically calibrated starting state before applying `[bench]` key-value
 *   overrides so minimal `.bench` files require only a few lines.
 */
void cacaosim_bench_cfg_defaults(cacaosim_bench_cfg_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    bench_cfg_copy_str(cfg->name, sizeof(cfg->name), "ao_bench");
    cfg->nwf        = 128u;
    cfg->pup_diam   = 0.9375f;
    cfg->cobs       = 0.30f;
    cfg->nspider    = 4;
    cfg->spider_w   = 0.012f;
    cfg->spider_deg = 45.0f;
    cfg->tel_diam_m = 8.2f;
    cfg->star_mag   = 8.0f;
    cfg->star_teff  = 5778.0f;
    cfg->tput_tel         = 0.75f;
    cfg->master_hz        = 2000.0f;
    cfg->oversample       = 1u;
    cfg->atm_interp       = 1;
    cfg->telemetry_stride = 0u;
    bench_cfg_copy_str(cfg->in_wf, sizeof(cfg->in_wf), "outarraypha");
    bench_cfg_copy_str(cfg->in_pup, sizeof(cfg->in_pup), "csim_pup");
    bench_cfg_copy_str(cfg->out_beam, sizeof(cfg->out_beam), "b_pup");
    cfg->wf_unit    = 1;
    cfg->ref_lambda = 0.50f;
    cfg->turb_gain  = 1.0f;
    cacaosim_perturb_cfg_defaults(&cfg->perturb);
    cacaosim_atm_disp_cfg_defaults(&cfg->atm_disp);
    cfg->atm_disp.zenith_deg = 0.0f;
    cfg->atm_disp.enable     = 1;
    cfg->imr_mode            = 0;
    cfg->parallactic_rate_dps = 0.0f;
    cfg->site_alt_m          = 4205.0f;
    cfg->chrom_turb          = 0;
    bench_cfg_copy_str(cfg->chrom_lambdas, sizeof(cfg->chrom_lambdas),
                       "0.65,0.75,1.22,1.65,1.85");
    cfg->atmturb_fresnel     = 2;
    cfg->backend    = CACAOSIM_BACKEND_AUTO;
}

