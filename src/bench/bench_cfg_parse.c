// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_cfg_parse.c
 * @brief   INI/TOML `.bench` key-value parser and file loader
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
 * apply_det_kv() - Dispatch shared detector readout and PRNG seed key-value pairs
 * @det:  Destination detector configuration struct inside a sensor node (must not be NULL).
 * @seed: Optional destination PRNG seed pointer for `rng_seed` (may be NULL).
 * @k:    Trimmed key name.
 * @v:    Trimmed value string.
 *
 * Role:
 *   Handles the ten detector-electronics keys (`flux_ph`, `dark_e`, `ron_e`/`ron`, `gain_eadu`,
 *   `bias_adu`, `sat_adu`, `shutter`, `photon_noise`, `out_dtype`, `rng_seed`) shared across
 *   `pyrwfs`, `shwfs`, `zwfs`, and `fpcam` sections.
 *
 * Rationale:
 *   Factoring shared detector keys into one helper guarantees uniform detector syntax across all
 *   four sensor types; returning 1 when matched vs 0 when unmatched lets `apply_node_kv()` fall
 *   through cleanly to sensor-specific optical parameters.
 *
 * Return: 1 if @k was recognized and applied, 0 if @k belongs to another parameter group.
 */
static int apply_det_kv(cacaosim_det_cfg_t *det, uint64_t *seed, const char *k, const char *v)
{
    if (strcmp(k, "flux_ph") == 0)
    {
        det->flux_ph = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "dark_e") == 0)
    {
        det->dark_e = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "ron_e") == 0 || strcmp(k, "ron") == 0)
    {
        det->ron_e = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "gain_eadu") == 0)
    {
        det->gain_eadu = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "bias_adu") == 0)
    {
        det->bias_adu = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "sat_adu") == 0)
    {
        det->sat_adu = strtof(v, NULL);
        return 1;
    }
    if (strcmp(k, "shutter") == 0)
    {
        det->shutter = bench_cfg_parse_bool(v);
        return 1;
    }
    if (strcmp(k, "photon_noise") == 0)
    {
        det->photon_noise = bench_cfg_parse_bool(v);
        return 1;
    }
    if (strcmp(k, "out_dtype") == 0)
    {
        det->out_dtype = bench_cfg_parse_dtype(v);
        return 1;
    }
    if (strcmp(k, "rng_seed") == 0 && seed != NULL)
    {
        *seed = (uint64_t) strtoull(v, NULL, 10);
        return 1;
    }
    return 0;
}

/**
 * apply_bench_kv() - Apply one `key = value` assignment inside the top-level `[bench]` section
 * @cfg: Destination bench configuration struct (must not be NULL).
 * @k:   Trimmed `[bench]` key name.
 * @v:   Trimmed value string.
 *
 * Role:
 *   Updates pupil grid geometry, telescope collecting area, stellar blackbody photometry, master
 *   clock frequency, entrance SHM stream names, input wavefront unit scaling, and backend choice.
 *
 * Rationale:
 *   Supports ergonomic synonyms (`obs_frac` for `cobs`, `n_spiders` for `nspider`, `tel_tput` for
 *   `tput_tel`, `frame_rate` for `master_hz`, `source_beam` for `out_beam`) while strictly
 *   rejecting unknown keys (-1) so typos in `.bench` files are caught immediately at load time.
 *
 * Return: 0 on success, -1 if @k is not a valid `[bench]` parameter.
 */
static int apply_bench_kv(cacaosim_bench_cfg_t *cfg, const char *k, const char *v)
{
    if (strcmp(k, "name") == 0)
    {
        bench_cfg_copy_str(cfg->name, sizeof(cfg->name), v);
    }
    else if (strcmp(k, "nwf") == 0)
    {
        cfg->nwf = (uint32_t) strtoul(v, NULL, 10);
    }
    else if (strcmp(k, "pup_diam") == 0)
    {
        cfg->pup_diam = strtof(v, NULL);
    }
    else if (strcmp(k, "cobs") == 0 || strcmp(k, "obs_frac") == 0)
    {
        cfg->cobs = strtof(v, NULL);
    }
    else if (strcmp(k, "nspider") == 0 || strcmp(k, "n_spiders") == 0)
    {
        cfg->nspider = atoi(v);
    }
    else if (strcmp(k, "spider_w") == 0)
    {
        cfg->spider_w = strtof(v, NULL);
    }
    else if (strcmp(k, "spider_deg") == 0)
    {
        cfg->spider_deg = strtof(v, NULL);
    }
    else if (strcmp(k, "spider_offset") == 0)
    {
        cfg->spider_offset = strtof(v, NULL);
    }
    else if (strcmp(k, "pupil_geom") == 0)
    {
        if (strcasecmp(v, "subaru") == 0)
        {
            cfg->tel_diam_m    = 7.95f;
            cfg->cobs          = 0.307f;
            cfg->nspider       = 4;
            cfg->spider_w      = 0.02314f;
            cfg->spider_deg    = 51.75f;
            cfg->spider_offset = 0.08289f;
        }
        else if (strcasecmp(v, "radial") == 0 || strcasecmp(v, "default") == 0)
        {
            cfg->spider_offset = 0.0f;
        }
        else
        {
            return -1;
        }
    }
    else if (strcmp(k, "tel_diam_m") == 0)
    {
        cfg->tel_diam_m = strtof(v, NULL);
    }
    else if (strcmp(k, "star_mag") == 0)
    {
        cfg->star_mag = strtof(v, NULL);
    }
    else if (strcmp(k, "star_teff") == 0)
    {
        cfg->star_teff = strtof(v, NULL);
    }
    else if (strcmp(k, "tput_tel") == 0 || strcmp(k, "tel_tput") == 0)
    {
        cfg->tput_tel = strtof(v, NULL);
    }
    else if (strcmp(k, "master_hz") == 0 || strcmp(k, "frame_rate") == 0)
    {
        cfg->master_hz = strtof(v, NULL);
    }
    else if (strcmp(k, "oversample") == 0)
    {
        uint32_t ov     = (uint32_t) strtoul(v, NULL, 10);
        cfg->oversample = (ov >= 1u) ? ov : 1u;
    }
    else if (strcmp(k, "atm_interp") == 0)
    {
        cfg->atm_interp = bench_cfg_parse_bool(v);
    }
    else if (strcmp(k, "telemetry_stride") == 0)
    {
        cfg->telemetry_stride = (uint32_t) strtoul(v, NULL, 10);
    }
    else if (strcmp(k, "in_wf") == 0)
    {
        bench_cfg_copy_str(cfg->in_wf, sizeof(cfg->in_wf), v);
    }
    else if (strcmp(k, "in_amp") == 0)
    {
        bench_cfg_copy_str(cfg->in_amp, sizeof(cfg->in_amp), v);
    }
    else if (strcmp(k, "in_pup") == 0)
    {
        bench_cfg_copy_str(cfg->in_pup, sizeof(cfg->in_pup), v);
    }
    else if (strcmp(k, "in_ncpa") == 0)
    {
        bench_cfg_copy_str(cfg->in_ncpa, sizeof(cfg->in_ncpa), v);
    }
    else if (strcmp(k, "out_beam") == 0 || strcmp(k, "source_beam") == 0)
    {
        bench_cfg_copy_str(cfg->out_beam, sizeof(cfg->out_beam), v);
    }
    else if (strcmp(k, "wf_unit") == 0)
    {
        cfg->wf_unit = (strcasecmp(v, "opd") == 0 || strcasecmp(v, "um") == 0) ? 0 : atoi(v);
        if (strcasecmp(v, "rad") == 0 || strcasecmp(v, "phase") == 0)
        {
            cfg->wf_unit = 1;
        }
    }
    else if (strcmp(k, "ref_lambda") == 0)
    {
        cfg->ref_lambda = strtof(v, NULL);
    }
    else if (strcmp(k, "turb_gain") == 0)
    {
        cfg->turb_gain = strtof(v, NULL);
    }
    else if (strcmp(k, "vib_enable") == 0)
    {
        cfg->perturb.vib_enable = bench_cfg_parse_bool(v);
    }
    else if (strcmp(k, "vib_rms_nm") == 0)
    {
        cfg->perturb.vib_rms_nm = strtof(v, NULL);
    }
    else if (strcmp(k, "vib_freq_scale") == 0)
    {
        cfg->perturb.vib_freq_scale = strtof(v, NULL);
    }
    else if (strcmp(k, "vib_seed") == 0)
    {
        cfg->perturb.vib_seed = (uint64_t) strtoull(v, NULL, 10);
    }
    else if (strcmp(k, "petal_enable") == 0)
    {
        cfg->perturb.petal_enable = bench_cfg_parse_bool(v);
    }
    else if (strcmp(k, "petal_rms_nm") == 0)
    {
        cfg->perturb.petal_rms_nm = strtof(v, NULL);
    }
    else if (strcmp(k, "petal_tau_s") == 0)
    {
        cfg->perturb.petal_tau_s = strtof(v, NULL);
    }
    else if (strcmp(k, "petal_seed") == 0)
    {
        cfg->perturb.petal_seed = (uint64_t) strtoull(v, NULL, 10);
    }
    else if (strcmp(k, "zenith_deg") == 0 || strcmp(k, "zenith_angle_deg") == 0)
    {
        cfg->atm_disp.zenith_deg = strtof(v, NULL);
    }
    else if (strcmp(k, "disp_pa_deg") == 0 || strcmp(k, "parallactic_angle_deg") == 0)
    {
        cfg->atm_disp.disp_pa_deg = strtof(v, NULL);
    }
    else if (strcmp(k, "imr_mode") == 0)
    {
        if (strcasecmp(v, "pupil_track") == 0 || strcasecmp(v, "adi") == 0 ||
            strcmp(v, "0") == 0)
        {
            cfg->imr_mode = 0;
        }
        else if (strcasecmp(v, "field_track") == 0 || strcasecmp(v, "sidereal") == 0 ||
                 strcmp(v, "1") == 0)
        {
            cfg->imr_mode = 1;
        }
        else
        {
            return -1;
        }
    }
    else if (strcmp(k, "parallactic_rate_dps") == 0)
    {
        cfg->parallactic_rate_dps = strtof(v, NULL);
    }
    else if (strcmp(k, "site_alt_m") == 0)
    {
        cfg->site_alt_m = strtof(v, NULL);
    }
    else if (strcmp(k, "atm_pressure_hpa") == 0)
    {
        cfg->atm_disp.pressure_hpa = strtof(v, NULL);
    }
    else if (strcmp(k, "atm_temp_c") == 0)
    {
        cfg->atm_disp.temp_c = strtof(v, NULL);
    }
    else if (strcmp(k, "atm_rh_pct") == 0)
    {
        cfg->atm_disp.rh_pct = strtof(v, NULL);
    }
    else if (strcmp(k, "atm_disp_ref_um") == 0)
    {
        cfg->atm_disp.ref_lam_um = strtof(v, NULL);
    }
    else if (strcmp(k, "atm_disp_enable") == 0)
    {
        cfg->atm_disp.enable = bench_cfg_parse_bool(v);
    }
    else if (strcmp(k, "chrom_turb") == 0)
    {
        cfg->chrom_turb = bench_cfg_parse_bool(v);
    }
    else if (strcmp(k, "chrom_lambdas") == 0)
    {
        bench_cfg_copy_str(cfg->chrom_lambdas, sizeof(cfg->chrom_lambdas), v);
    }
    else if (strcmp(k, "atmturb_fresnel") == 0)
    {
        if (strcasecmp(v, "geom") == 0 || strcasecmp(v, "geometric") == 0)
        {
            cfg->atmturb_fresnel = 0;
        }
        else if (strcasecmp(v, "splitstep") == 0 || strcasecmp(v, "split-step") == 0 ||
                 strcasecmp(v, "fresnel") == 0)
        {
            cfg->atmturb_fresnel = 1;
        }
        else if (strcasecmp(v, "rytov") == 0)
        {
            cfg->atmturb_fresnel = 2;
        }
        else
        {
            int fv               = atoi(v);
            cfg->atmturb_fresnel = (fv < 0) ? 0 : ((fv > 2) ? 2 : fv);
        }
    }
    else if (strcmp(k, "backend") == 0)
    {
        cfg->backend = bench_cfg_parse_backend(v);
    }
    else
    {
        return -1;
    }
    return 0;
}

/**
 * apply_node_kv() - Apply one `key = value` assignment inside an optical node `[<type>.<id>]`
 * @nd: Destination node configuration struct (must not be NULL; `nd->kind` already set).
 * @k:  Trimmed node parameter key name.
 * @v:  Trimmed parameter value string.
 *
 * Role:
 *   Processes common connectivity (`in`, `out`), throughput (`tput`), and 2D registration
 *   (`shift_x`, `shift_y`, `rot_deg`, `mag_scale`) keys first, then dispatches to the active
 *   `nd->kind` schema (`dm`/`ttm`, `splitter`, `coro`, `wfe`, or shared + specific sensor keys),
 *   performing unit normalizations (`tau_us -> tau_sec`, `rms_m -> wfe_rms_nm`) on the fly.
 *
 * Rationale:
 *   Mirroring 2D registration fields into both `nd->reg` (used by generic WFE/sensor relays and
 *   the canonical serializer) and `nd->dm` (used directly by influence-function synthesis in
 *   `cacaosim_dm_init()`) keeps DM misregistration zero-copy at runtime without special-casing
 *   serialization.
 *
 * Return: 0 on success, -1 if @k is invalid for `nd->kind`.
 */
static int apply_node_kv(cacaosim_node_cfg_t *nd, const char *k, const char *v)
{
    /* Universal beam-wiring, throughput, and 2D pupil-registration keys */
    if (strcmp(k, "in") == 0 || strcmp(k, "in_beam") == 0)
    {
        bench_cfg_copy_str(nd->in_beam, sizeof(nd->in_beam), v);
        return 0;
    }
    if (strcmp(k, "out") == 0 || strcmp(k, "out_beam") == 0)
    {
        bench_cfg_copy_str(nd->out_beam, sizeof(nd->out_beam), v);
        return 0;
    }
    if (strcmp(k, "tput") == 0)
    {
        nd->tput = strtof(v, NULL);
        if (nd->kind == CACAOSIM_NODE_OPTIC)
        {
            nd->optic.tput = nd->tput;
        }
        return 0;
    }
    if (strcmp(k, "shift_x") == 0)
    {
        nd->reg.shift_x = strtof(v, NULL);
        nd->dm.shift_x  = nd->reg.shift_x;
        return 0;
    }
    if (strcmp(k, "shift_y") == 0)
    {
        nd->reg.shift_y = strtof(v, NULL);
        nd->dm.shift_y  = nd->reg.shift_y;
        return 0;
    }
    if (strcmp(k, "rot_deg") == 0)
    {
        nd->reg.rot_deg = strtof(v, NULL);
        nd->dm.rot_deg  = nd->reg.rot_deg;
        return 0;
    }
    if (strcmp(k, "mag_scale") == 0)
    {
        nd->reg.scale    = strtof(v, NULL);
        nd->dm.mag_scale = nd->reg.scale;
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_DM)
    {
        if (strcmp(k, "in_cmd") == 0)
        {
            bench_cfg_copy_str(nd->in_cmd, sizeof(nd->in_cmd), v);
        }
        else if (strcmp(k, "out_opd") == 0)
        {
            bench_cfg_copy_str(nd->out_opd, sizeof(nd->out_opd), v);
        }
        else if (strcmp(k, "in_flat") == 0)
        {
            bench_cfg_copy_str(nd->in_flat, sizeof(nd->in_flat), v);
        }
        else if (strcmp(k, "dm_mode") == 0)
        {
            nd->dm.dm_mode = atoi(v);
        }
        else if (strcmp(k, "nact_x") == 0)
        {
            nd->dm.nact_x = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "nact_y") == 0)
        {
            nd->dm.nact_y = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "nact") == 0)
        {
            nd->dm.nact_x = (uint32_t) strtoul(v, NULL, 10);
            nd->dm.nact_y = nd->dm.nact_x;
        }
        else if (strcmp(k, "dm_diam") == 0)
        {
            nd->dm.dm_diam = strtof(v, NULL);
        }
        else if (strcmp(k, "if_coupling") == 0)
        {
            nd->dm.if_coupling = strtof(v, NULL);
        }
        else if (strcmp(k, "refl_scale") == 0)
        {
            nd->dm.refl_scale = strtof(v, NULL);
        }
        else if (strcmp(k, "max_stroke") == 0)
        {
            nd->dm.max_stroke = strtof(v, NULL);
        }
        else if (strcmp(k, "dac_bits") == 0)
        {
            nd->dm.dac_bits = atoi(v);
        }
        else if (strcmp(k, "nonlin_quad") == 0)
        {
            nd->dm.nonlin_quad = strtof(v, NULL);
        }
        else if (strcmp(k, "dyn_mode") == 0)
        {
            if (strcasecmp(v, "instant") == 0)
            {
                nd->dm.dyn_mode = 0;
            }
            else if (strcasecmp(v, "rc") == 0)
            {
                nd->dm.dyn_mode = 1;
            }
            else if (strcasecmp(v, "osc") == 0)
            {
                nd->dm.dyn_mode = 2;
            }
            else if (strcasecmp(v, "plate") == 0)
            {
                nd->dm.dyn_mode = 3;
            }
            else
            {
                nd->dm.dyn_mode = atoi(v);
            }
        }
        else if (strcmp(k, "tau_sec") == 0)
        {
            nd->dm.tau_sec = strtof(v, NULL);
        }
        else if (strcmp(k, "tau_us") == 0)
        {
            /* Convert ergonomic microsecond time constant into SI seconds */
            nd->dm.tau_sec = strtof(v, NULL) * 1.0e-6f;
        }
        else if (strcmp(k, "f0_hz") == 0)
        {
            nd->dm.f0_hz = strtof(v, NULL);
        }
        else if (strcmp(k, "zeta") == 0)
        {
            nd->dm.zeta = strtof(v, NULL);
        }
        else if (strcmp(k, "act_pitch_mm") == 0)
        {
            nd->dm.act_pitch_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "wave_c") == 0 || strcmp(k, "wave_c_ms") == 0)
        {
            nd->dm.wave_c_ms = strtof(v, NULL);
        }
        else if (strcmp(k, "bend_beta") == 0 || strcmp(k, "bend_beta_m2s") == 0)
        {
            nd->dm.bend_beta_m2s = strtof(v, NULL);
        }
        else if (strcmp(k, "damp_g0") == 0)
        {
            nd->dm.damp_g0 = strtof(v, NULL);
        }
        else if (strcmp(k, "damp_g2") == 0)
        {
            nd->dm.damp_g2 = strtof(v, NULL);
        }
        else if (strcmp(k, "plate_drive") == 0)
        {
            if (strcasecmp(v, "force") == 0)
            {
                nd->dm.plate_drive = 1;
            }
            else if (strcasecmp(v, "disp") == 0)
            {
                nd->dm.plate_drive = 0;
            }
            else
            {
                nd->dm.plate_drive = atoi(v) ? 1 : 0;
            }
        }
        else if (strcmp(k, "rim_bc") == 0)
        {
            if (strcasecmp(v, "free") == 0 || strcasecmp(v, "neumann") == 0)
            {
                nd->dm.rim_bc = 1;
            }
            else if (strcasecmp(v, "clamped") == 0 || strcasecmp(v, "dirichlet") == 0)
            {
                nd->dm.rim_bc = 0;
            }
            else
            {
                nd->dm.rim_bc = atoi(v) ? 1 : 0;
            }
        }
        else if (strcmp(k, "delay_frames") == 0)
        {
            nd->dm.delay_frames = strtof(v, NULL);
            nd->dm.delay_sec    = 0.0f;
        }
        else if (strcmp(k, "delay_us") == 0)
        {
            nd->dm.delay_sec = strtof(v, NULL) * 1.0e-6f;
        }
        else if (strcmp(k, "delay_sec") == 0)
        {
            nd->dm.delay_sec = strtof(v, NULL);
        }
        else if (strcmp(k, "zoh_mean") == 0)
        {
            nd->dm.no_zoh_mean = bench_cfg_parse_bool(v) ? 0 : 1;
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_SPLITTER)
    {
        if (strcmp(k, "out_refl") == 0)
        {
            bench_cfg_copy_str(nd->out_refl, sizeof(nd->out_refl), v);
        }
        else if (strcmp(k, "out_trans") == 0)
        {
            bench_cfg_copy_str(nd->out_trans, sizeof(nd->out_trans), v);
        }
        else if (strcmp(k, "mode") == 0 || strcmp(k, "split_mode") == 0)
        {
            nd->split.mode = bench_cfg_parse_split_mode(v);
        }
        else if (strcmp(k, "r_gray") == 0)
        {
            nd->split.r_gray = strtof(v, NULL);
        }
        else if (strcmp(k, "t_gray") == 0)
        {
            nd->split.t_gray = strtof(v, NULL);
        }
        else if (strcmp(k, "lambda_cut") == 0)
        {
            nd->split.lambda_cut = strtof(v, NULL);
        }
        else if (strcmp(k, "band_width") == 0)
        {
            nd->split.band_width = strtof(v, NULL);
        }
        else if (strcmp(k, "roll_um") == 0)
        {
            nd->split.roll_um = strtof(v, NULL);
        }
        else if (strcmp(k, "eff_refl") == 0)
        {
            nd->split.eff_refl = strtof(v, NULL);
        }
        else if (strcmp(k, "eff_trans") == 0)
        {
            nd->split.eff_trans = strtof(v, NULL);
        }
        else if (strcmp(k, "refl_dx") == 0)
        {
            nd->reg_refl.shift_x = strtof(v, NULL);
        }
        else if (strcmp(k, "refl_dy") == 0)
        {
            nd->reg_refl.shift_y = strtof(v, NULL);
        }
        else if (strcmp(k, "refl_rot") == 0)
        {
            nd->reg_refl.rot_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "refl_scale") == 0)
        {
            nd->reg_refl.scale = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_dx") == 0)
        {
            nd->reg_trans.shift_x = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_dy") == 0)
        {
            nd->reg_trans.shift_y = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_rot") == 0)
        {
            nd->reg_trans.rot_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_scale") == 0)
        {
            nd->reg_trans.scale = strtof(v, NULL);
        }
        else if (strcmp(k, "ncpa_refl") == 0)
        {
            bench_cfg_copy_str(nd->ncpa_refl, sizeof(nd->ncpa_refl), v);
        }
        else if (strcmp(k, "ncpa_trans") == 0)
        {
            bench_cfg_copy_str(nd->ncpa_trans, sizeof(nd->ncpa_trans), v);
        }
        else if (strcmp(k, "pup_refl") == 0)
        {
            bench_cfg_copy_str(nd->pup_refl, sizeof(nd->pup_refl), v);
        }
        else if (strcmp(k, "pup_trans") == 0)
        {
            bench_cfg_copy_str(nd->pup_trans, sizeof(nd->pup_trans), v);
        }
        else if (strcmp(k, "trans_enabled") == 0)
        {
            nd->trans_optic.enabled = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "trans_preset") == 0)
        {
            if (v[0] == '\0' || strcasecmp(v, "none") == 0 || strcasecmp(v, "off") == 0)
            {
                cacaosim_optic_cfg_defaults(&nd->trans_optic);
                nd->trans_optic.enabled = 0;
            }
            else
            {
                int32_t p = cacaosim_optic_parse_preset(v);
                if (p < 0)
                {
                    return -1;
                }
                cacaosim_optic_apply_preset(&nd->trans_optic, p, 1);
                nd->trans_optic.tput = 1.0f;
            }
        }
        else if (strcmp(k, "trans_mat") == 0)
        {
            bench_cfg_copy_str(nd->trans_optic.mat1, sizeof(nd->trans_optic.mat1), v);
        }
        else if (strcmp(k, "trans_thick_mm") == 0)
        {
            nd->trans_optic.thick1_mm = strtof(v, NULL);
            if (nd->trans_optic.thick1_mm > 0.0f)
            {
                nd->trans_optic.enabled = 1;
            }
        }
        else if (strcmp(k, "trans_aoi_deg") == 0)
        {
            nd->trans_optic.aoi1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_azim_deg") == 0)
        {
            nd->trans_optic.azim1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_wedge_deg") == 0)
        {
            nd->trans_optic.wedge1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_wedge_azim_deg") == 0)
        {
            nd->trans_optic.wedge1_azim_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_f_num") == 0)
        {
            nd->trans_optic.f_num = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_z_foc_mm") == 0)
        {
            nd->trans_optic.z_foc_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_beam_diam_mm") == 0)
        {
            nd->trans_optic.beam_diam_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_ref_lam_um") == 0)
        {
            nd->trans_optic.ref_lam_um = strtof(v, NULL);
        }
        else if (strcmp(k, "trans_subtract_ref") == 0)
        {
            nd->trans_optic.subtract_ref = bench_cfg_parse_bool(v);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_CORO)
    {
        if (strcmp(k, "out_lowfs") == 0)
        {
            bench_cfg_copy_str(nd->out_lowfs, sizeof(nd->out_lowfs), v);
        }
        else if (strcmp(k, "out_pre_lyot") == 0)
        {
            bench_cfg_copy_str(nd->out_pre_lyot, sizeof(nd->out_pre_lyot), v);
        }
        else if (strcmp(k, "out_pre_lyot_long") == 0)
        {
            bench_cfg_copy_str(nd->out_pre_lyot_long, sizeof(nd->out_pre_lyot_long), v);
        }
        else if (strcmp(k, "in_pup_amp") == 0)
        {
            bench_cfg_copy_str(nd->in_pup_amp, sizeof(nd->in_pup_amp), v);
        }
        else if (strcmp(k, "in_pup_pha") == 0)
        {
            bench_cfg_copy_str(nd->in_pup_pha, sizeof(nd->in_pup_pha), v);
        }
        else if (strcmp(k, "in_fpm_amp") == 0)
        {
            bench_cfg_copy_str(nd->in_fpm_amp, sizeof(nd->in_fpm_amp), v);
        }
        else if (strcmp(k, "in_fpm_pha") == 0)
        {
            bench_cfg_copy_str(nd->in_fpm_pha, sizeof(nd->in_fpm_pha), v);
        }
        else if (strcmp(k, "in_lyot") == 0 || strcmp(k, "in_lyot_amp") == 0)
        {
            bench_cfg_copy_str(nd->in_lyot, sizeof(nd->in_lyot), v);
        }
        else if (strcmp(k, "in_lyot_pha") == 0)
        {
            bench_cfg_copy_str(nd->in_lyot_pha, sizeof(nd->in_lyot_pha), v);
        }
        else if (strcmp(k, "mode") == 0 || strcmp(k, "coro_mode") == 0)
        {
            nd->coro.mode = bench_cfg_parse_coro_mode(v);
        }
        else if (strcmp(k, "n_mft") == 0)
        {
            nd->coro.n_mft = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "pad_factor") == 0)
        {
            nd->coro.pad_factor = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "lambda_um") == 0)
        {
            nd->coro.lambda_um = strtof(v, NULL);
        }
        else if (strcmp(k, "bw_frac") == 0)
        {
            nd->coro.bw_frac = strtof(v, NULL);
            nd->bw_frac      = nd->coro.bw_frac;
        }
        else if (strcmp(k, "dlambda_um") == 0)
        {
            float dl         = strtof(v, NULL);
            float l0         = (nd->coro.lambda_um > 0.05f) ? nd->coro.lambda_um : 1.65f;
            nd->coro.bw_frac = (dl > 0.0f) ? (dl / l0) : 0.0f;
            nd->bw_frac      = nd->coro.bw_frac;
        }
        else if (strcmp(k, "nlambda") == 0)
        {
            nd->coro.nlambda = atoi(v);
        }
        else if (strcmp(k, "fpm_pixscale") == 0 || strcmp(k, "fpm_pixscale_ld") == 0)
        {
            nd->coro.fpm_pixscale_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "pha_unit") == 0 || strcmp(k, "mask_pha_unit") == 0)
        {
            if (strcasecmp(v, "opd") == 0 || strcasecmp(v, "um") == 0)
            {
                nd->coro.mask_pha_unit = 1;
            }
            else if (strcasecmp(v, "rad") == 0 || strcasecmp(v, "phase") == 0)
            {
                nd->coro.mask_pha_unit = 0;
            }
            else
            {
                nd->coro.mask_pha_unit = atoi(v);
            }
        }
        else if (strcmp(k, "fpm_rad_ld") == 0)
        {
            nd->coro.fpm_rad_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_amp") == 0)
        {
            nd->coro.fpm_amp = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_phase") == 0)
        {
            nd->coro.fpm_phase_rad = strtof(v, NULL);
        }
        else if (strcmp(k, "vortex_charge") == 0)
        {
            nd->coro.vortex_charge = atoi(v);
        }
        else if (strcmp(k, "fpm_preset") == 0)
        {
            int32_t pr = cacaosim_coro_parse_fpm_preset(v);
            if (pr >= 0)
            {
                cacaosim_coro_apply_fpm_preset(&nd->coro, pr);
            }
        }
        else if (strcmp(k, "fpm_mat") == 0 || strcmp(k, "fpm_material") == 0)
        {
            bench_cfg_copy_str(nd->coro.fpm_mat, sizeof(nd->coro.fpm_mat), v);
        }
        else if (strcmp(k, "fpm_f_num") == 0)
        {
            nd->coro.fpm_f_num = strtof(v, NULL);
            if (nd->coro.mode == CACAOSIM_CORO_CONE_PEDESTAL && nd->coro.fpm_f_num > 0.5f &&
                nd->coro.fpm_diam_um > 1.0f)
            {
                float l0            = (nd->coro.lambda_um > 0.05f) ? nd->coro.lambda_um : 1.65f;
                nd->coro.fpm_rad_ld = (0.5f * nd->coro.fpm_diam_um) / (nd->coro.fpm_f_num * l0);
            }
        }
        else if (strcmp(k, "fpm_diam_um") == 0)
        {
            nd->coro.fpm_diam_um = strtof(v, NULL);
            if (nd->coro.mode == CACAOSIM_CORO_CONE_PEDESTAL && nd->coro.fpm_f_num > 0.5f &&
                nd->coro.fpm_diam_um > 1.0f)
            {
                float l0            = (nd->coro.lambda_um > 0.05f) ? nd->coro.lambda_um : 1.65f;
                nd->coro.fpm_rad_ld = (0.5f * nd->coro.fpm_diam_um) / (nd->coro.fpm_f_num * l0);
            }
        }
        else if (strcmp(k, "fpm_cone_h_um") == 0)
        {
            nd->coro.fpm_cone_h_um = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_ped_h_um") == 0)
        {
            nd->coro.fpm_ped_h_um = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_apex_rad_um") == 0)
        {
            nd->coro.fpm_apex_rad_um = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_rough_nm") == 0)
        {
            nd->coro.fpm_rough_nm = strtof(v, NULL);
        }
        else if (strcmp(k, "fpm_rough_seed") == 0)
        {
            nd->coro.fpm_rough_seed = strtoull(v, NULL, 10);
        }
        else if (strcmp(k, "lowfs_refl") == 0)
        {
            nd->coro.lowfs_refl = strtof(v, NULL);
        }
        else if (strcmp(k, "lowfs_mode") == 0)
        {
            nd->coro.lowfs_mode = bench_cfg_parse_lowfs_mode(v);
        }
        else if (strcmp(k, "lowfs_pup_diam") == 0 || strcmp(k, "lowfs_pup") == 0)
        {
            nd->coro.lowfs_pup_diam = strtof(v, NULL);
        }
        else if (strcmp(k, "lyot_outer") == 0)
        {
            nd->coro.lyot_outer = strtof(v, NULL);
        }
        else if (strcmp(k, "lyot_obs") == 0)
        {
            nd->coro.lyot_obs = strtof(v, NULL);
        }
        else if (strcmp(k, "lyot_nspider") == 0)
        {
            nd->coro.lyot_nspider = atoi(v);
        }
        else if (strcmp(k, "lyot_spider_w") == 0)
        {
            nd->coro.lyot_spider_w = strtof(v, NULL);
        }
        else if (strcmp(k, "lyot_spider_deg") == 0)
        {
            nd->coro.lyot_spider_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "lyot_spider_offset") == 0)
        {
            nd->coro.lyot_spider_offset = strtof(v, NULL);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_WFE)
    {
        if (strcmp(k, "in_wfe") == 0 || strcmp(k, "stream") == 0)
        {
            bench_cfg_copy_str(nd->in_wfe, sizeof(nd->in_wfe), v);
        }
        else if (strcmp(k, "rms_nm") == 0)
        {
            nd->wfe_rms_nm = strtof(v, NULL);
        }
        else if (strcmp(k, "rms_m") == 0)
        {
            /* Normalize meter RMS specification into nanometers for internal storage */
            nd->wfe_rms_nm = strtof(v, NULL) * 1.0e9f;
        }
        else if (strcmp(k, "defocus_nm") == 0)
        {
            nd->wfe_defocus_nm = strtof(v, NULL);
        }
        else if (strcmp(k, "defocus_m") == 0)
        {
            nd->wfe_defocus_nm = strtof(v, NULL) * 1.0e9f;
        }
        else if (strcmp(k, "psd_alpha") == 0 || strcmp(k, "alpha") == 0)
        {
            nd->wfe_alpha = strtof(v, NULL);
        }
        else if (strcmp(k, "wfe_gain") == 0 || strcmp(k, "gain") == 0)
        {
            nd->wfe_gain = strtof(v, NULL);
        }
        else if (strcmp(k, "wfe_seed") == 0 || strcmp(k, "seed") == 0)
        {
            nd->wfe_seed = (uint64_t) strtoull(v, NULL, 10);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_ADC)
    {
        if (strcmp(k, "preset") == 0)
        {
            int32_t p = cacaosim_adc_parse_preset(v);
            if (p < 0)
            {
                return -1;
            }
            nd->adc.preset = p;
        }
        else if (strcmp(k, "mode") == 0)
        {
            int32_t m = cacaosim_adc_parse_mode(v);
            if (m < 0)
            {
                return -1;
            }
            nd->adc.mode = m;
        }
        else if (strcmp(k, "opt_band") == 0)
        {
            int32_t b = cacaosim_adc_parse_opt_band(v);
            if (b < 0)
            {
                return -1;
            }
            nd->adc.opt_band = b;
        }
        else if (strcmp(k, "opt_lam1_um") == 0)
        {
            nd->adc.opt_lam1_um = strtof(v, NULL);
        }
        else if (strcmp(k, "opt_lam2_um") == 0)
        {
            nd->adc.opt_lam2_um = strtof(v, NULL);
        }
        else if (strcmp(k, "angle1_deg") == 0)
        {
            nd->adc.angle1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "angle2_deg") == 0)
        {
            nd->adc.angle2_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "manual_use_psi") == 0)
        {
            nd->adc.manual_use_psi = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "manual_psi_deg") == 0)
        {
            nd->adc.manual_psi_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "glass1") == 0)
        {
            bench_cfg_copy_str(nd->adc.glass1, sizeof(nd->adc.glass1), v);
        }
        else if (strcmp(k, "glass2") == 0)
        {
            bench_cfg_copy_str(nd->adc.glass2, sizeof(nd->adc.glass2), v);
        }
        else if (strcmp(k, "alpha1_deg") == 0)
        {
            nd->adc.alpha1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "alpha2_deg") == 0)
        {
            nd->adc.alpha2_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "alpha_mid_deg") == 0)
        {
            nd->adc.alpha_mid_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "beam_mag") == 0)
        {
            nd->adc.beam_mag = strtof(v, NULL);
        }
        else if (strcmp(k, "thick1_mm") == 0)
        {
            nd->adc.thick1_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "thick2_mm") == 0)
        {
            nd->adc.thick2_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "gap_mm") == 0)
        {
            nd->adc.gap_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "lut_scale_err") == 0)
        {
            nd->adc.lut_scale_err = strtof(v, NULL);
        }
        else if (strcmp(k, "lut_pa_err_deg") == 0)
        {
            nd->adc.lut_pa_err_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "lut_p_err_hpa") == 0)
        {
            nd->adc.lut_p_err_hpa = strtof(v, NULL);
        }
        else if (strcmp(k, "lut_t_err_c") == 0)
        {
            nd->adc.lut_t_err_c = strtof(v, NULL);
        }
        else if (strcmp(k, "lut_use_nominal") == 0)
        {
            nd->adc.lut_use_nominal = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "ideal_mech") == 0)
        {
            nd->adc.ideal_mech = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "enc_step_deg") == 0)
        {
            nd->adc.enc_step_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "max_slew_dps") == 0)
        {
            nd->adc.max_slew_dps = strtof(v, NULL);
        }
        else if (strcmp(k, "backlash_deg") == 0)
        {
            nd->adc.backlash_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "prism_offset_deg") == 0)
        {
            nd->adc.prism_offset_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "unit_rot_err_deg") == 0)
        {
            nd->adc.unit_rot_err_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "tput_enable") == 0)
        {
            nd->adc.tput_enable = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "tput_base") == 0)
        {
            nd->adc.tput_base = strtof(v, NULL);
            nd->tput          = nd->adc.tput_base;
        }
        else if (strcmp(k, "in_cmd") == 0)
        {
            bench_cfg_copy_str(nd->in_cmd, sizeof(nd->in_cmd), v);
        }
        else if (strcmp(k, "out_state") == 0)
        {
            bench_cfg_copy_str(nd->out_state, sizeof(nd->out_state), v);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_OPTIC)
    {
        if (strcmp(k, "enabled") == 0)
        {
            nd->optic.enabled = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "preset") == 0)
        {
            int32_t p = cacaosim_optic_parse_preset(v);
            if (p < 0)
            {
                return -1;
            }
            cacaosim_optic_apply_preset(&nd->optic, p, -1);
            nd->tput = nd->optic.tput;
        }
        else if (strcmp(k, "mat1") == 0 || strcmp(k, "mat") == 0)
        {
            bench_cfg_copy_str(nd->optic.mat1, sizeof(nd->optic.mat1), v);
        }
        else if (strcmp(k, "thick1_mm") == 0 || strcmp(k, "thick_mm") == 0)
        {
            nd->optic.thick1_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "aoi1_deg") == 0 || strcmp(k, "aoi_deg") == 0)
        {
            nd->optic.aoi1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "azim1_deg") == 0 || strcmp(k, "azim_deg") == 0)
        {
            nd->optic.azim1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "wedge1_deg") == 0 || strcmp(k, "wedge_deg") == 0)
        {
            nd->optic.wedge1_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "wedge1_azim_deg") == 0 || strcmp(k, "wedge_azim_deg") == 0)
        {
            nd->optic.wedge1_azim_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "mat2") == 0)
        {
            bench_cfg_copy_str(nd->optic.mat2, sizeof(nd->optic.mat2), v);
        }
        else if (strcmp(k, "thick2_mm") == 0)
        {
            nd->optic.thick2_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "aoi2_deg") == 0)
        {
            nd->optic.aoi2_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "azim2_deg") == 0)
        {
            nd->optic.azim2_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "wedge2_deg") == 0)
        {
            nd->optic.wedge2_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "wedge2_azim_deg") == 0)
        {
            nd->optic.wedge2_azim_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "n_pass") == 0)
        {
            nd->optic.n_pass = atoi(v);
        }
        else if (strcmp(k, "f_num") == 0)
        {
            nd->optic.f_num = strtof(v, NULL);
        }
        else if (strcmp(k, "z_foc_mm") == 0)
        {
            nd->optic.z_foc_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "beam_diam_mm") == 0)
        {
            nd->optic.beam_diam_mm = strtof(v, NULL);
        }
        else if (strcmp(k, "ref_lam_um") == 0)
        {
            nd->optic.ref_lam_um = strtof(v, NULL);
        }
        else if (strcmp(k, "subtract_ref") == 0)
        {
            nd->optic.subtract_ref = bench_cfg_parse_bool(v);
        }
        else if (strcmp(k, "lambda_cut") == 0)
        {
            nd->optic.lambda_cut = strtof(v, NULL);
        }
        else if (strcmp(k, "roll_um") == 0)
        {
            nd->optic.roll_um = strtof(v, NULL);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    /* Sensor common parameters (shared by pyrwfs, shwfs, zwfs, and fpcam) */
    if (strcmp(k, "out_cam") == 0)
    {
        bench_cfg_copy_str(nd->out_cam, sizeof(nd->out_cam), v);
        return 0;
    }
    if (strcmp(k, "in_ncpa") == 0)
    {
        bench_cfg_copy_str(nd->in_ncpa, sizeof(nd->in_ncpa), v);
        return 0;
    }
    if (strcmp(k, "navg") == 0)
    {
        nd->navg = (uint32_t) strtoul(v, NULL, 10);
        return 0;
    }
    if (strcmp(k, "rate_hz") == 0)
    {
        nd->rate_hz = strtof(v, NULL);
        return 0;
    }
    if (strcmp(k, "clock_offset_us") == 0)
    {
        nd->clock_offset_us = strtof(v, NULL);
        return 0;
    }
    if (strcmp(k, "clock_drift_ppm") == 0)
    {
        nd->clock_drift_ppm = strtof(v, NULL);
        return 0;
    }
    if (strcmp(k, "subframe_stride") == 0)
    {
        nd->subframe_stride = (uint32_t) strtoul(v, NULL, 10);
        return 0;
    }
    if (strcmp(k, "sim_hz") == 0)
    {
        nd->sim_hz = strtof(v, NULL);
        return 0;
    }
    if (strcmp(k, "bw_frac") == 0)
    {
        nd->bw_frac        = strtof(v, NULL);
        nd->pyrwfs.bw_frac = nd->bw_frac;
        nd->shwfs.bw_frac  = nd->bw_frac;
        nd->zwfs.bw_frac   = nd->bw_frac;
        nd->fpcam.bw_frac  = nd->bw_frac;
        return 0;
    }
    if (strcmp(k, "dlambda_um") == 0)
    {
        float dl = strtof(v, NULL);
        float l0 = 0.75f;
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            l0 = nd->pyrwfs.lambda_um;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            l0 = nd->shwfs.lambda_um;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            l0 = nd->zwfs.lambda_um;
        }
        else if (nd->kind == CACAOSIM_NODE_FPCAM)
        {
            l0 = nd->fpcam.lambda_um;
        }
        nd->bw_frac        = (l0 > 0.05f && dl > 0.0f) ? (dl / l0) : 0.0f;
        nd->pyrwfs.bw_frac = nd->bw_frac;
        nd->shwfs.bw_frac  = nd->bw_frac;
        nd->zwfs.bw_frac   = nd->bw_frac;
        nd->fpcam.bw_frac  = nd->bw_frac;
        return 0;
    }
    if (strcmp(k, "nlambda") == 0)
    {
        int32_t nl = atoi(v);
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.nlambda = nl;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs.nlambda = nl;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs.nlambda = nl;
        }
        else if (nd->kind == CACAOSIM_NODE_FPCAM)
        {
            nd->fpcam.nlambda = nl;
        }
        else
        {
            return -1;
        }
        return 0;
    }
    if (strcmp(k, "qe") == 0)
    {
        nd->qe = strtof(v, NULL);
        return 0;
    }
    if (strcmp(k, "use_beam_flux") == 0)
    {
        nd->use_beam_flux = bench_cfg_parse_bool(v);
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_PYRWFS)
    {
        if (apply_det_kv(&nd->pyrwfs.det, &nd->pyrwfs.rng_seed, k, v))
        {
            return 0;
        }
        if (strcmp(k, "ncam") == 0)
        {
            nd->pyrwfs.ncam = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "pad_factor") == 0)
        {
            nd->pyrwfs.pad_factor = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "lambda_um") == 0)
        {
            nd->pyrwfs.lambda_um = strtof(v, NULL);
        }
        else if (strcmp(k, "mod_rad") == 0 || strcmp(k, "mod_rad_ld") == 0)
        {
            nd->pyrwfs.mod_rad_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "mod_npts") == 0)
        {
            nd->pyrwfs.mod_npts = atoi(v);
        }
        else if (strcmp(k, "mod_mode") == 0 || strcmp(k, "mod_subframe_mode") == 0)
        {
            nd->pyrwfs.mod_subframe_mode = bench_cfg_parse_pyrmod_mode(v);
        }
        else if (strcmp(k, "mod_rev") == 0)
        {
            nd->pyrwfs.mod_rev = atoi(v);
        }
        else if (strcmp(k, "mod_phase_deg") == 0)
        {
            nd->pyrwfs.mod_phase_deg = strtof(v, NULL);
        }
        else if (strcmp(k, "pup_sep") == 0)
        {
            nd->pyrwfs.pup_sep = strtof(v, NULL);
        }
        else if (strcmp(k, "roof_ld") == 0)
        {
            nd->pyrwfs.roof_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "fstop_frac") == 0)
        {
            nd->pyrwfs.fstop_frac = strtof(v, NULL);
        }
        else if (strcmp(k, "chrom_sep") == 0)
        {
            nd->pyrwfs.chrom_sep = strtof(v, NULL);
        }
        else if (strcmp(k, "align_center_lam") == 0)
        {
            nd->pyrwfs.align_center_lam = bench_cfg_parse_bool(v);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_SHWFS)
    {
        if (apply_det_kv(&nd->shwfs.det, &nd->shwfs.rng_seed, k, v))
        {
            return 0;
        }
        if (strcmp(k, "n_sub") == 0)
        {
            nd->shwfs.n_sub = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "pix_per_sub") == 0)
        {
            nd->shwfs.pix_per_sub = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "pad_factor") == 0)
        {
            nd->shwfs.pad_factor = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "lambda_um") == 0)
        {
            nd->shwfs.lambda_um = strtof(v, NULL);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_ZWFS)
    {
        if (apply_det_kv(&nd->zwfs.det, &nd->zwfs.rng_seed, k, v))
        {
            return 0;
        }
        if (strcmp(k, "ncam") == 0)
        {
            nd->zwfs.ncam = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "n_mft") == 0)
        {
            nd->zwfs.n_mft = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "lambda_um") == 0)
        {
            nd->zwfs.lambda_um = strtof(v, NULL);
        }
        else if (strcmp(k, "dimple_ld") == 0)
        {
            nd->zwfs.dimple_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "dimple_rad") == 0)
        {
            nd->zwfs.dimple_rad = strtof(v, NULL);
        }
        else if (strcmp(k, "dimple_amp") == 0)
        {
            nd->zwfs.dimple_amp = strtof(v, NULL);
        }
        else if (strcmp(k, "achrom_dimple") == 0)
        {
            nd->zwfs.achrom_dimple = bench_cfg_parse_bool(v);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    if (nd->kind == CACAOSIM_NODE_FPCAM)
    {
        if (apply_det_kv(&nd->fpcam.det, &nd->fpcam.rng_seed, k, v))
        {
            return 0;
        }
        if (strcmp(k, "out_long") == 0)
        {
            bench_cfg_copy_str(nd->out_long, sizeof(nd->out_long), v);
        }
        else if (strcmp(k, "ncam") == 0)
        {
            nd->fpcam.ncam = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "prop_mode") == 0)
        {
            nd->fpcam.prop_mode =
                (strcasecmp(v, "fft") == 0) ? CACAOSIM_FPCAM_PROP_FFT : atoi(v);
        }
        else if (strcmp(k, "pad_factor") == 0)
        {
            nd->fpcam.pad_factor = (uint32_t) strtoul(v, NULL, 10);
        }
        else if (strcmp(k, "lambda_um") == 0)
        {
            nd->fpcam.lambda_um = strtof(v, NULL);
        }
        else if (strcmp(k, "pixscale_ld") == 0 || strcmp(k, "pixscale") == 0)
        {
            nd->fpcam.pixscale_ld = strtof(v, NULL);
        }
        else if (strcmp(k, "is_wfs") == 0)
        {
            nd->is_wfs = bench_cfg_parse_bool(v);
        }
        else
        {
            return -1;
        }
        return 0;
    }

    return -1;
}

/**
 * cacaosim_bench_parse_str() - Parse a complete .bench INI/TOML-subset document from memory
 * @text:    NUL-terminated source document string (must not be NULL).
 * @cfg:     Destination configuration struct reset and populated in place (must not be NULL).
 * @err_buf: Optional diagnostic buffer receiving line-numbered error messages (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Scans @text line by line without modifying @text, strips quote-aware comments, transitions
 *   across `[bench]` and `[<type>.<id>]` section headers, initializes per-node defaults upon
 *   entering each node section, enforces node-ID uniqueness, applies `key = value` pairs, and
 *   validates minimum grid size (`nwf >= 8`) and non-empty node count (`n_nodes >= 1`).
 *
 * Rationale:
 *   Copying each line into a fixed 512-byte stack buffer avoids heap allocation and keeps @text
 *   strictly read-only (essential when parsing compile-time `const char *` preset literals in
 *   rodata).
 *
 * Return: 0 on success, -1 on syntax, unknown key, capacity, or validation error.
 */
int cacaosim_bench_parse_str(
    const char           *text,
    cacaosim_bench_cfg_t *cfg,
    char                 *err_buf,
    size_t                err_cap)
{
    if (text == NULL || cfg == NULL)
    {
        bench_cfg_set_err(err_buf, err_cap, "NULL configuration pointer");
        return -1;
    }
    cacaosim_bench_cfg_defaults(cfg);

    enum
    {
        SEC_NONE  = 0,
        SEC_BENCH = 1,
        SEC_NODE  = 2
    } cur_sec = SEC_NONE;

    cacaosim_node_cfg_t *cur_nd  = NULL;
    uint32_t             line_no = 0;
    const char          *p       = text;

    /* Scan line-by-line without mutating the read-only input buffer */
    while (*p != '\0')
    {
        const char *nl  = strchr(p, '\n');
        size_t      len = (nl != NULL) ? (size_t) (nl - p) : strlen(p);
        char        line[512];

        line_no++;
        if (len >= sizeof(line))
        {
            bench_cfg_set_err(err_buf, err_cap, "Line %u exceeds %zu chars", line_no,
                              sizeof(line) - 1u);
            return -1;
        }
        memcpy(line, p, len);
        line[len] = '\0';
        p         = (nl != NULL) ? (nl + 1) : (p + len);

        bench_cfg_strip_comment(line);
        char *s = bench_cfg_trim_inplace(line);
        if (*s == '\0')
        {
            continue;
        }

        /* Section header: either [bench] or [<type>.<id>] */
        if (s[0] == '[')
        {
            char *rb = strchr(s, ']');
            if (rb == NULL)
            {
                bench_cfg_set_err(err_buf, err_cap, "Line %u: unclosed section header", line_no);
                return -1;
            }
            *rb        = '\0';
            char *sec  = bench_cfg_trim_inplace(s + 1);
            if (strcasecmp(sec, "bench") == 0)
            {
                cur_sec = SEC_BENCH;
                cur_nd  = NULL;
                continue;
            }

            char *dot = strchr(sec, '.');
            if (dot == NULL || dot[1] == '\0')
            {
                bench_cfg_set_err(err_buf, err_cap,
                                  "Line %u: expected [<type>.<id>], got '[%s]'", line_no, sec);
                return -1;
            }
            *dot           = '\0';
            char *type_str = bench_cfg_trim_inplace(sec);
            char *id_str   = bench_cfg_trim_inplace(dot + 1);

            if (cfg->n_nodes >= CACAOSIM_BENCH_MAX_NODES)
            {
                bench_cfg_set_err(err_buf, err_cap, "Line %u: exceeded max nodes (%d)", line_no,
                        CACAOSIM_BENCH_MAX_NODES);
                return -1;
            }

            /* Map section type prefix (including [ttm.*] and [static_wfe.*] aliases) to kind */
            cacaosim_node_kind_t kind;
            int                  is_ttm    = 0;
            int                  is_fpwfs  = 0;
            if (strcasecmp(type_str, "dm") == 0)
            {
                kind = CACAOSIM_NODE_DM;
            }
            else if (strcasecmp(type_str, "ttm") == 0)
            {
                kind   = CACAOSIM_NODE_DM;
                is_ttm = 1;
            }
            else if (strcasecmp(type_str, "splitter") == 0)
            {
                kind = CACAOSIM_NODE_SPLITTER;
            }
            else if (strcasecmp(type_str, "coro") == 0)
            {
                kind = CACAOSIM_NODE_CORO;
            }
            else if (strcasecmp(type_str, "pyrwfs") == 0)
            {
                kind = CACAOSIM_NODE_PYRWFS;
            }
            else if (strcasecmp(type_str, "shwfs") == 0)
            {
                kind = CACAOSIM_NODE_SHWFS;
            }
            else if (strcasecmp(type_str, "zwfs") == 0)
            {
                kind = CACAOSIM_NODE_ZWFS;
            }
            else if (strcasecmp(type_str, "fpcam") == 0)
            {
                kind = CACAOSIM_NODE_FPCAM;
            }
            else if (strcasecmp(type_str, "fpwfs") == 0)
            {
                kind     = CACAOSIM_NODE_FPCAM;
                is_fpwfs = 1;
            }
            else if (strcasecmp(type_str, "wfe") == 0 || strcasecmp(type_str, "static_wfe") == 0)
            {
                kind = CACAOSIM_NODE_WFE;
            }
            else if (strcasecmp(type_str, "adc") == 0)
            {
                kind = CACAOSIM_NODE_ADC;
            }
            else if (strcasecmp(type_str, "optic") == 0)
            {
                kind = CACAOSIM_NODE_OPTIC;
            }
            else
            {
                bench_cfg_set_err(err_buf, err_cap, "Line %u: unknown node type '%s'", line_no,
                                  type_str);
                return -1;
            }

            /* Enforce bench-wide node ID uniqueness across all node kinds */
            for (uint32_t i = 0; i < cfg->n_nodes; i++)
            {
                if (strcmp(cfg->nodes[i].id, id_str) == 0)
                {
                    bench_cfg_set_err(err_buf, err_cap, "Line %u: duplicate node id '%s'",
                                      line_no, id_str);
                    return -1;
                }
            }

            cur_nd = &cfg->nodes[cfg->n_nodes];
            bench_cfg_init_node_defaults(cur_nd, kind, id_str, is_ttm, cfg->n_nodes);
            if (is_fpwfs)
            {
                cur_nd->is_wfs = 1;
            }
            cfg->n_nodes++;
            cur_sec = SEC_NODE;
            continue;
        }

        /* Key-value assignment inside the active section */
        char *eq = strchr(s, '=');
        if (eq == NULL)
        {
            bench_cfg_set_err(err_buf, err_cap, "Line %u: expected 'key = value'", line_no);
            return -1;
        }
        *eq     = '\0';
        char *k = bench_cfg_trim_inplace(s);
        char *v = bench_cfg_trim_inplace(eq + 1);

        if (cur_sec == SEC_BENCH)
        {
            if (apply_bench_kv(cfg, k, v) != 0)
            {
                bench_cfg_set_err(err_buf, err_cap, "Line %u: unknown [bench] key '%s'", line_no,
                                  k);
                return -1;
            }
        }
        else if (cur_sec == SEC_NODE && cur_nd != NULL)
        {
            if (apply_node_kv(cur_nd, k, v) != 0)
            {
                bench_cfg_set_err(err_buf, err_cap, "Line %u: unknown key '%s' in node '%s'",
                                  line_no, k, cur_nd->id);
                return -1;
            }
        }
        else
        {
            bench_cfg_set_err(err_buf, err_cap, "Line %u: key '%s' outside any section", line_no,
                              k);
            return -1;
        }
    }

    if (cfg->nwf < 8u)
    {
        bench_cfg_set_err(err_buf, err_cap, "Invalid [bench] nwf = %u (must be >= 8)", cfg->nwf);
        return -1;
    }
    if (cfg->n_nodes == 0u)
    {
        bench_cfg_set_err(err_buf, err_cap, "Configuration defines zero optical nodes");
        return -1;
    }
    return 0;
}

/**
 * cacaosim_bench_load_file() - Read a .bench file from disk and parse it into @cfg
 * @path:    Filesystem path to the .bench file (must be non-NULL and non-empty).
 * @cfg:     Destination bench configuration struct (must not be NULL).
 * @err_buf: Optional diagnostic buffer receiving I/O or syntax error messages (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Opens @path in binary mode, verifies that its size lies in `[0 .. 1 MiB]`, reads the entire
 *   contents into a NUL-terminated buffer, and delegates parsing to `cacaosim_bench_parse_str()`.
 *
 * Rationale:
 *   Capping input size at 1 MiB protects callers against inadvertently pointing `.bench_file` at
 *   multi-gigabyte FITS cubes or device files while keeping disk reads single-syscall fast.
 *
 * Return: 0 on success, -1 on file open, size, memory, or parse failure.
 */
int cacaosim_bench_load_file(
    const char           *path,
    cacaosim_bench_cfg_t *cfg,
    char                 *err_buf,
    size_t                err_cap)
{
    if (path == NULL || path[0] == '\0')
    {
        bench_cfg_set_err(err_buf, err_cap, "Empty .bench file path");
        return -1;
    }
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        bench_cfg_set_err(err_buf, err_cap, "Cannot open '%s'", path);
        return -1;
    }
    if (fseek(fp, 0, SEEK_END) != 0)
    {
        fclose(fp);
        bench_cfg_set_err(err_buf, err_cap, "fseek failed on '%s'", path);
        return -1;
    }
    long fsz = ftell(fp);
    if (fsz < 0 || fsz > 1024L * 1024L)
    {
        fclose(fp);
        bench_cfg_set_err(err_buf, err_cap, "Invalid .bench file size (%ld bytes)", fsz);
        return -1;
    }
    rewind(fp);

    char *buf = (char *) malloc((size_t) fsz + 1u);
    if (buf == NULL)
    {
        fclose(fp);
        bench_cfg_set_err(err_buf, err_cap, "Out of memory reading '%s'", path);
        return -1;
    }
    size_t nread = fread(buf, 1u, (size_t) fsz, fp);
    fclose(fp);
    buf[nread] = '\0';

    int rc = cacaosim_bench_parse_str(buf, cfg, err_buf, err_cap);
    free(buf);
    return rc;
}

