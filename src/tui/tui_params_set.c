// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_params_set.c
 * @brief   Parameter validation, mutation, and stepping (`cs_param_set_str`, `cs_param_step`)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "tui/tui_params_internal.h"

/**
 * node_det_rw() - Obtain a writable pointer to the embedded detector config of a sensor node
 * @nd: Mutable sensor node (`PYRWFS`, `SHWFS`, `ZWFS`, or `FPCAM`)
 *
 * Role:
 *   Mutable counterpart to `node_det_ro()` used by `cs_param_set_str()` when updating detector
 *   readout noise, shot noise, manual flux, or output datatype.
 *
 * Rationale:
 *   Keeps `const`-correctness strict in `cs_param_format_val()` while sharing unified `PID_S_*`
 *   detector parameter IDs across all WFS and science camera node kinds.
 *
 * Return: Non-NULL writable pointer to the active `cacaosim_det_cfg_t` sub-struct.
 */
static cacaosim_det_cfg_t *node_det_rw(cacaosim_node_cfg_t *nd)
{
    if (nd->kind == CACAOSIM_NODE_PYRWFS)
    {
        return &nd->pyrwfs.det;
    }
    if (nd->kind == CACAOSIM_NODE_SHWFS)
    {
        return &nd->shwfs.det;
    }
    if (nd->kind == CACAOSIM_NODE_ZWFS)
    {
        return &nd->zwfs.det;
    }
    return &nd->fpcam.det;
}


/**
 * clamp_d() - Clamp a double-precision scalar to the closed interval [@lo, @hi]
 * @v:  Input scalar value.
 * @lo: Inclusive lower bound.
 * @hi: Inclusive upper bound.
 *
 * Role: Numeric sanitizer applied to every user-entered or incrementally stepped scalar
 * before casting into target configuration struct fields.
 *
 * Rationale: Clamping in `double` precision prior to integer rounding (`llround()`) or
 * `float` narrowing avoids signed integer overflow and prevents out-of-domain physical
 * values (such as negative aperture sizes, zero FFT grid dimensions, or unphysical filter
 * roll-offs) from reaching downstream simulation kernels.
 *
 * Return: @v clamped to `[@lo, @hi]`.
 */
static double clamp_d(double v, double lo, double hi)
{
    if (v < lo)
    {
        return lo;
    }
    if (v > hi)
    {
        return hi;
    }
    return v;
}

/**
 * cs_param_set_str() - Parse, validate, clamp, and apply a string edit to @cfg
 * @cfg:      Optical bench configuration to mutate in place (must be non-NULL).
 * @sel_item: Selected topology item (`0` for `[bench]` globals, `1..n_nodes` for a node).
 * @pd:       Descriptor supplying type, `[min_v, max_v]` bounds, and enum vocabulary.
 * @val_str:  NUL-terminated user input string to parse and commit.
 * @err_buf:  Optional buffer receiving a human-readable diagnostic on parse/rename error.
 * @err_cap:  Capacity of @err_buf in bytes (`0` if @err_buf is NULL).
 *
 * Role: Write-side reflection mutator committing inline text edits, enum selections,
 * boolean toggles, and numeric step updates into `cacaosim_bench_cfg_t` while maintaining
 * cross-field and topological invariants.
 *
 * Rationale: Funneling all parameter mutations through a single string-accepting entry
 * point guarantees identical validation whether a change originates from keyboard text
 * entry, left/right arrow stepping, or mouse wheel scrolling. Beyond basic range clamping,
 * this mutator enforces structural bench invariants: unique node renaming via
 * `cacaosim_bench_rename_node()`, cascading downstream `in_beam` rewires when an output
 * stream name changes (`cacaosim_bench_rewire_beam_out()`), even-integer parity for FFT
 * grids and vortex charges, DM/TTM actuator geometry resets, and dual-field mirroring for
 * 2D registration and spectral bandwidth fields.
 *
 * Return: `0` on success, or `-1` if validation fails (leaving @cfg unmodified).
 */
int cs_param_set_str(
    cacaosim_bench_cfg_t  *cfg,
    int                    sel_item,
    const cs_param_desc_t *pd,
    const char            *val_str,
    char                  *err_buf,
    size_t                 err_cap)
{
    if (cfg == NULL || pd == NULL || val_str == NULL)
    {
        return -1;
    }

    /*
     * Node ID edits require collision checking against existing nodes and must preserve
     * valid INI section identifier characters; delegate to the bench topology helper.
     */
    if (pd->type == CS_PTYPE_ID)
    {
        if (sel_item <= 0 || (uint32_t) (sel_item - 1) >= cfg->n_nodes)
        {
            return -1;
        }
        return cacaosim_bench_rename_node(cfg, (uint32_t) (sel_item - 1), val_str, err_buf,
                                          err_cap);
    }

    /*
     * Parse numeric, boolean, and enumerated inputs upfront before touching @cfg so
     * malformed strings fail atomically without partially mutating bench state.
     */
    double dv = 0.0;
    int    iv = 0;
    if (pd->type == CS_PTYPE_FLOAT || pd->type == CS_PTYPE_INT || pd->type == CS_PTYPE_UINT)
    {
        char *endp = NULL;
        dv         = strtod(val_str, &endp);
        if (endp == val_str)
        {
            if (err_buf != NULL && err_cap > 0u)
            {
                snprintf(err_buf, err_cap, "Expected numeric value for '%s'", pd->key);
            }
            return -1;
        }
        dv = clamp_d(dv, pd->min_v, pd->max_v);
        iv = (int) llround(dv);
    }
    else if (pd->type == CS_PTYPE_BOOL)
    {
        /* Accept standard INI/CLI truthy synonyms case-insensitively */
        iv = (strcasecmp(val_str, "1") == 0 || strcasecmp(val_str, "on") == 0 ||
              strcasecmp(val_str, "true") == 0 || strcasecmp(val_str, "yes") == 0)
                 ? 1
                 : 0;
    }
    else if (pd->type == CS_PTYPE_ENUM)
    {
        iv = -1;
        for (int e = 0; e < pd->n_enum; e++)
        {
            if (pd->enum_names[e] != NULL && strcasecmp(val_str, pd->enum_names[e]) == 0)
            {
                iv = e;
                break;
            }
        }
        /* Allow numeric enum ordinal fallback (0..n_enum-1) for power-user quick entry */
        if (iv < 0)
        {
            char *endp = NULL;
            long  lv   = strtol(val_str, &endp, 10);
            if (endp != val_str && lv >= 0 && lv < pd->n_enum)
            {
                iv = (int) lv;
            }
            else
            {
                if (err_buf != NULL && err_cap > 0u)
                {
                    snprintf(err_buf, err_cap, "Unknown option '%s' for '%s'", val_str, pd->key);
                }
                return -1;
            }
        }
    }

    if (sel_item <= 0 || (uint32_t) (sel_item - 1) >= cfg->n_nodes)
    {
        switch (pd->id)
        {
        case PID_B_NAME:
            snprintf(cfg->name, sizeof(cfg->name), "%s", val_str);
            break;
        case PID_B_NWF:
            /* Round up to an even pixel count so pupil/FFT quadrants split symmetrically */
            cfg->nwf = (uint32_t) ((iv + 1) & ~1);
            break;
        case PID_B_PUP_DIAM:
            cfg->pup_diam = (float) dv;
            break;
        case PID_B_COBS:
            cfg->cobs = (float) dv;
            break;
        case PID_B_NSPIDER:
            cfg->nspider = iv;
            break;
        case PID_B_SPIDER_W:
            cfg->spider_w = (float) dv;
            break;
        case PID_B_SPIDER_DEG:
            cfg->spider_deg = (float) dv;
            break;
        case PID_B_SPIDER_OFF:
            cfg->spider_offset = (float) dv;
            break;
        case PID_B_TEL_DIAM:
            cfg->tel_diam_m = (float) dv;
            break;
        case PID_B_STAR_MAG:
            cfg->star_mag = (float) dv;
            break;
        case PID_B_STAR_TEFF:
            cfg->star_teff = (float) dv;
            break;
        case PID_B_TPUT_TEL:
            cfg->tput_tel = (float) dv;
            break;
        case PID_B_MASTER_HZ:
            cfg->master_hz = (float) dv;
            break;
        case PID_B_OVERSAMPLE:
            cfg->oversample = (iv >= 1) ? (uint32_t) iv : 1u;
            break;
        case PID_B_ATM_INTERP:
            cfg->atm_interp = iv ? 1 : 0;
            break;
        case PID_B_TELEM_STRIDE:
            cfg->telemetry_stride = (iv >= 0) ? (uint32_t) iv : 0u;
            break;
        case PID_B_WF_UNIT:
            cfg->wf_unit = (iv == 1) ? CACAOSIM_WFUNIT_PHASE_RAD : CACAOSIM_WFUNIT_OPD_UM;
            break;
        case PID_B_REF_LAMBDA:
            cfg->ref_lambda = (float) dv;
            break;
        case PID_B_TURB_GAIN:
            cfg->turb_gain = (float) dv;
            break;
        case PID_B_VIB_ENABLE:
            cfg->perturb.vib_enable = iv ? 1 : 0;
            break;
        case PID_B_VIB_RMS:
            cfg->perturb.vib_rms_nm = (float) dv;
            break;
        case PID_B_VIB_SEED:
            cfg->perturb.vib_seed = (iv > 0) ? (uint64_t) iv : 101ULL;
            break;
        case PID_B_PETAL_ENABLE:
            cfg->perturb.petal_enable = iv ? 1 : 0;
            break;
        case PID_B_PETAL_RMS:
            cfg->perturb.petal_rms_nm = (float) dv;
            break;
        case PID_B_PETAL_TAU:
            cfg->perturb.petal_tau_s = (float) dv;
            break;
        case PID_B_PETAL_SEED:
            cfg->perturb.petal_seed = (iv > 0) ? (uint64_t) iv : 202ULL;
            break;
        case PID_B_ATM_DISP_EN:
            cfg->atm_disp.enable = iv ? 1 : 0;
            break;
        case PID_B_ZENITH_DEG:
            cfg->atm_disp.zenith_deg = (float) dv;
            break;
        case PID_B_DISP_PA_DEG:
            cfg->atm_disp.disp_pa_deg = (float) dv;
            break;
        case PID_B_IMR_MODE:
            cfg->imr_mode = (iv == 1) ? 1 : 0;
            break;
        case PID_B_PAR_RATE:
            cfg->parallactic_rate_dps = (float) dv;
            break;
        case PID_B_SITE_ALT:
            cfg->site_alt_m          = (float) dv;
            cfg->atm_disp.site_alt_m = (float) dv;
            break;
        case PID_B_ATM_PRES:
            cfg->atm_disp.pressure_hpa = (float) dv;
            break;
        case PID_B_ATM_TEMP:
            cfg->atm_disp.temp_c = (float) dv;
            break;
        case PID_B_ATM_RH:
            cfg->atm_disp.rh_pct = (float) dv;
            break;
        case PID_B_ATM_REF_UM:
            cfg->atm_disp.ref_lam_um = (float) dv;
            break;
        case PID_B_CHROM_TURB:
            cfg->chrom_turb = iv ? 1 : 0;
            break;
        case PID_B_CHROM_LAMS:
            snprintf(cfg->chrom_lambdas, sizeof(cfg->chrom_lambdas), "%s", val_str);
            break;
        case PID_B_ATMTURB_FRESNEL:
            cfg->atmturb_fresnel = (iv < 0) ? 0 : ((iv > 2) ? 2 : iv);
            break;
        case PID_B_BACKEND:
            cfg->backend = iv;
            break;
        case PID_B_OUT_BEAM:
            if (val_str[0] != '\0')
            {
                /* Rewire downstream consumers attached to the old source beam stream */
                cacaosim_bench_rewire_beam_out(cfg, cfg->out_beam, val_str);
                snprintf(cfg->out_beam, sizeof(cfg->out_beam), "%s", val_str);
            }
            break;
        case PID_B_IN_WF:
            snprintf(cfg->in_wf, sizeof(cfg->in_wf), "%s", val_str);
            break;
        case PID_B_IN_PUP:
            snprintf(cfg->in_pup, sizeof(cfg->in_pup), "%s", val_str);
            break;
        case PID_B_IN_AMP:
            snprintf(cfg->in_amp, sizeof(cfg->in_amp), "%s", val_str);
            break;
        case PID_B_IN_NCPA:
            snprintf(cfg->in_ncpa, sizeof(cfg->in_ncpa), "%s", val_str);
            break;
        default:
            break;
        }
        return 0;
    }

    cacaosim_node_cfg_t *nd  = &cfg->nodes[sel_item - 1];
    cacaosim_det_cfg_t  *det = node_det_rw(nd);

    switch (pd->id)
    {
    case PID_N_IN_BEAM:
        if (val_str[0] != '\0')
        {
            snprintf(nd->in_beam, sizeof(nd->in_beam), "%s", val_str);
        }
        break;
    /*
     * Renaming any outgoing optical beam stream cascades automatically to downstream
     * nodes currently wired to that stream so inline optical chains remain intact.
     */
    case PID_N_OUT_BEAM:
        if (val_str[0] != '\0')
        {
            cacaosim_bench_rewire_beam_out(cfg, nd->out_beam, val_str);
            snprintf(nd->out_beam, sizeof(nd->out_beam), "%s", val_str);
        }
        break;
    case PID_N_OUT_REFL:
        if (val_str[0] != '\0')
        {
            cacaosim_bench_rewire_beam_out(cfg, nd->out_refl, val_str);
            snprintf(nd->out_refl, sizeof(nd->out_refl), "%s", val_str);
        }
        break;
    case PID_N_OUT_TRANS:
        if (val_str[0] != '\0')
        {
            cacaosim_bench_rewire_beam_out(cfg, nd->out_trans, val_str);
            snprintf(nd->out_trans, sizeof(nd->out_trans), "%s", val_str);
        }
        break;
    case PID_N_OUT_LOWFS:
        if (val_str[0] != '\0')
        {
            cacaosim_bench_rewire_beam_out(cfg, nd->out_lowfs, val_str);
        }
        snprintf(nd->out_lowfs, sizeof(nd->out_lowfs), "%s", val_str);
        break;
    case PID_N_IN_CMD:
        snprintf(nd->in_cmd, sizeof(nd->in_cmd), "%s", val_str);
        break;
    case PID_N_OUT_OPD:
        snprintf(nd->out_opd, sizeof(nd->out_opd), "%s", val_str);
        break;
    case PID_N_IN_FLAT:
        snprintf(nd->in_flat, sizeof(nd->in_flat), "%s", val_str);
        break;
    case PID_N_OUT_CAM:
        snprintf(nd->out_cam, sizeof(nd->out_cam), "%s", val_str);
        break;
    case PID_N_OUT_LONG:
        snprintf(nd->out_long, sizeof(nd->out_long), "%s", val_str);
        break;
    case PID_N_IN_NCPA:
        snprintf(nd->in_ncpa, sizeof(nd->in_ncpa), "%s", val_str);
        break;
    case PID_N_IN_LYOT:
        snprintf(nd->in_lyot, sizeof(nd->in_lyot), "%s", val_str);
        break;
    case PID_N_IN_WFE:
        snprintf(nd->in_wfe, sizeof(nd->in_wfe), "%s", val_str);
        break;
    case PID_N_OUT_STATE:
        snprintf(nd->out_state, sizeof(nd->out_state), "%s", val_str);
        break;
    case PID_N_TPUT:
        nd->tput = (float) dv;
        break;
    /*
     * Keep generic 2D pupil registration (`nd->reg.*`) synchronized with the DM-specific
     * registration fields (`nd->dm.*`) used by standalone `cacaosim.dmsim` instances.
     */
    case PID_N_SHIFT_X:
        nd->reg.shift_x = (float) dv;
        nd->dm.shift_x  = nd->reg.shift_x;
        break;
    case PID_N_SHIFT_Y:
        nd->reg.shift_y = (float) dv;
        nd->dm.shift_y  = nd->reg.shift_y;
        break;
    case PID_N_ROT_DEG:
        nd->reg.rot_deg = (float) dv;
        nd->dm.rot_deg  = nd->reg.rot_deg;
        break;
    case PID_N_MAG_SCALE:
        nd->reg.scale    = (float) dv;
        nd->dm.mag_scale = nd->reg.scale;
        break;

    case PID_DM_MODE:
        nd->dm.dm_mode = iv;
        /* Switch between 2x1 tip-tilt channels and a default 16x16 zonal grid cleanly */
        if (iv == 1)
        {
            nd->dm.nact_x = 2u;
            nd->dm.nact_y = 1u;
        }
        else if (nd->dm.nact_x <= 2u && nd->dm.nact_y <= 1u)
        {
            nd->dm.nact_x = 16u;
            nd->dm.nact_y = 16u;
        }
        break;
    case PID_DM_NACT_X:
        nd->dm.nact_x = (uint32_t) iv;
        break;
    case PID_DM_NACT_Y:
        nd->dm.nact_y = (uint32_t) iv;
        break;
    case PID_DM_DIAM:
        nd->dm.dm_diam = (float) dv;
        break;
    case PID_DM_IF_COUPLING:
        nd->dm.if_coupling = (float) dv;
        break;
    case PID_DM_MAX_STROKE:
        nd->dm.max_stroke = (float) dv;
        break;
    case PID_DM_REFL_SCALE:
        nd->dm.refl_scale = (float) dv;
        break;
    case PID_DM_DYN_MODE:
        nd->dm.dyn_mode = iv;
        break;
    case PID_DM_TAU_US:
        /* Inspector displays microseconds for ergonomics; runtime kernel stores seconds */
        nd->dm.tau_sec = (float) dv * 1.0e-6f;
        break;
    case PID_DM_F0_HZ:
        nd->dm.f0_hz = (float) dv;
        break;
    case PID_DM_ZETA:
        nd->dm.zeta = (float) dv;
        break;
    case PID_DM_PITCH_MM:
        nd->dm.act_pitch_mm = (float) dv;
        break;
    case PID_DM_WAVE_C:
        nd->dm.wave_c_ms = (float) dv;
        break;
    case PID_DM_BEND_BETA:
        nd->dm.bend_beta_m2s = (float) dv;
        break;
    case PID_DM_DAMP_G0:
        nd->dm.damp_g0 = (float) dv;
        break;
    case PID_DM_DAMP_G2:
        nd->dm.damp_g2 = (float) dv;
        break;
    case PID_DM_PLATE_DRIVE:
        nd->dm.plate_drive = iv ? 1 : 0;
        break;
    case PID_DM_RIM_BC:
        nd->dm.rim_bc = iv ? 1 : 0;
        break;
    case PID_DM_DELAY:
        nd->dm.delay_frames = (float) dv;
        nd->dm.delay_sec    = 0.0f;
        break;
    case PID_DM_DELAY_US:
        nd->dm.delay_sec = (float) dv * 1.0e-6f;
        break;
    case PID_DM_ZOH_MEAN:
        nd->dm.no_zoh_mean = iv ? 0 : 1;
        break;
    case PID_DM_DAC_BITS:
        nd->dm.dac_bits = iv;
        break;
    case PID_DM_NONLIN:
        nd->dm.nonlin_quad = (float) dv;
        break;

    case PID_BS_MODE:
        nd->split.mode = iv;
        break;
    case PID_BS_LAMBDA_CUT:
        nd->split.lambda_cut = (float) dv;
        break;
    case PID_BS_BAND_WIDTH:
        nd->split.band_width = (float) dv;
        break;
    case PID_BS_ROLL_UM:
        nd->split.roll_um = (float) dv;
        break;
    case PID_BS_R_GRAY:
        nd->split.r_gray = (float) dv;
        break;
    case PID_BS_T_GRAY:
        nd->split.t_gray = (float) dv;
        break;
    case PID_BS_EFF_REFL:
        nd->split.eff_refl = (float) dv;
        break;
    case PID_BS_EFF_TRANS:
        nd->split.eff_trans = (float) dv;
        break;
    case PID_BS_NCPA_REFL:
        snprintf(nd->ncpa_refl, sizeof(nd->ncpa_refl), "%s", val_str);
        break;
    case PID_BS_NCPA_TRANS:
        snprintf(nd->ncpa_trans, sizeof(nd->ncpa_trans), "%s", val_str);
        break;
    case PID_BS_PUP_REFL:
        snprintf(nd->pup_refl, sizeof(nd->pup_refl), "%s", val_str);
        break;
    case PID_BS_PUP_TRANS:
        snprintf(nd->pup_trans, sizeof(nd->pup_trans), "%s", val_str);
        break;
    case PID_BS_REFL_DX:
        nd->reg_refl.shift_x = (float) dv;
        break;
    case PID_BS_REFL_DY:
        nd->reg_refl.shift_y = (float) dv;
        break;
    case PID_BS_REFL_ROT:
        nd->reg_refl.rot_deg = (float) dv;
        break;
    case PID_BS_REFL_SCALE:
        nd->reg_refl.scale = (float) dv;
        break;
    case PID_BS_TRANS_DX:
        nd->reg_trans.shift_x = (float) dv;
        break;
    case PID_BS_TRANS_DY:
        nd->reg_trans.shift_y = (float) dv;
        break;
    case PID_BS_TRANS_ROT:
        nd->reg_trans.rot_deg = (float) dv;
        break;
    case PID_BS_TRANS_SCALE:
        nd->reg_trans.scale = (float) dv;
        break;

    case PID_CO_MODE:
        nd->coro.mode = iv;
        break;
    case PID_CO_LAMBDA:
        nd->coro.lambda_um = (float) dv;
        break;
    case PID_CO_BW_FRAC:
        /* Mirror coronagraph fractional bandwidth into the generic node photometry field */
        nd->coro.bw_frac = (float) dv;
        nd->bw_frac      = nd->coro.bw_frac;
        break;
    case PID_CO_NLAMBDA:
        nd->coro.nlambda = iv;
        break;
    case PID_CO_PHA_UNIT:
        nd->coro.mask_pha_unit = iv;
        break;
    case PID_CO_FPM_RAD:
        nd->coro.fpm_rad_ld = (float) dv;
        break;
    case PID_CO_FPM_AMP:
        nd->coro.fpm_amp = (float) dv;
        break;
    case PID_CO_FPM_PHASE:
        nd->coro.fpm_phase_rad = (float) dv;
        break;
    case PID_CO_NMFT:
        nd->coro.n_mft = (uint32_t) iv;
        break;
    case PID_CO_FPM_PIXSCALE:
        nd->coro.fpm_pixscale_ld = (float) dv;
        break;
    case PID_CO_PAD_FACTOR:
        nd->coro.pad_factor = (uint32_t) iv;
        break;
    case PID_CO_VORTEX_Q:
        /* Enforce even topological charge (`2, 4, 6, ...`) for on-axis vortex nulling */
        nd->coro.vortex_charge = (iv + 1) & ~1;
        break;
    case PID_CO_FPM_PRESET:
        cacaosim_coro_apply_fpm_preset(&nd->coro, iv);
        break;
    case PID_CO_FPM_MAT:
        snprintf(nd->coro.fpm_mat, sizeof(nd->coro.fpm_mat), "%s", val_str);
        break;
    case PID_CO_FPM_FNUM:
        nd->coro.fpm_f_num = (float) dv;
        if (nd->coro.fpm_f_num > 0.5f && nd->coro.fpm_diam_um > 1.0f)
        {
            float l0            = (nd->coro.lambda_um > 0.05f) ? nd->coro.lambda_um : 1.65f;
            nd->coro.fpm_rad_ld = (0.5f * nd->coro.fpm_diam_um) / (nd->coro.fpm_f_num * l0);
        }
        break;
    case PID_CO_FPM_DIAM:
        nd->coro.fpm_diam_um = (float) dv;
        nd->coro.fpm_preset  = CACAOSIM_CORO_FPM_CUSTOM;
        if (nd->coro.fpm_f_num > 0.5f && nd->coro.fpm_diam_um > 1.0f)
        {
            float l0            = (nd->coro.lambda_um > 0.05f) ? nd->coro.lambda_um : 1.65f;
            nd->coro.fpm_rad_ld = (0.5f * nd->coro.fpm_diam_um) / (nd->coro.fpm_f_num * l0);
        }
        break;
    case PID_CO_FPM_CONEH:
        nd->coro.fpm_cone_h_um = (float) dv;
        nd->coro.fpm_preset    = CACAOSIM_CORO_FPM_CUSTOM;
        break;
    case PID_CO_FPM_PEDH:
        nd->coro.fpm_ped_h_um = (float) dv;
        nd->coro.fpm_preset   = CACAOSIM_CORO_FPM_CUSTOM;
        break;
    case PID_CO_FPM_APEX:
        nd->coro.fpm_apex_rad_um = (float) dv;
        break;
    case PID_CO_FPM_ROUGH:
        nd->coro.fpm_rough_nm = (float) dv;
        break;
    case PID_CO_FPM_ROUGH_SEED:
        nd->coro.fpm_rough_seed = (uint64_t) llround(dv);
        break;
    case PID_CO_LOWFS_MODE:
        nd->coro.lowfs_mode =
            (iv == 1) ? CACAOSIM_LOWFS_LYOT_REFL : CACAOSIM_LOWFS_FPM_REFL;
        break;
    case PID_CO_LOWFS_PUP:
        nd->coro.lowfs_pup_diam = (float) dv;
        break;
    case PID_CO_LOWFS_REFL:
        nd->coro.lowfs_refl = (float) dv;
        break;
    case PID_CO_LYOT_OUTER:
        nd->coro.lyot_outer = (float) dv;
        break;
    case PID_CO_LYOT_OBS:
        nd->coro.lyot_obs = (float) dv;
        break;
    case PID_CO_LYOT_NSP:
        nd->coro.lyot_nspider = iv;
        break;
    case PID_CO_LYOT_SPW:
        nd->coro.lyot_spider_w = (float) dv;
        break;
    case PID_CO_LYOT_SPDEG:
        nd->coro.lyot_spider_deg = (float) dv;
        break;
    case PID_CO_LYOT_SPOFF:
        nd->coro.lyot_spider_offset = (float) dv;
        break;
    case PID_CO_OUT_PRE_LYOT:
        snprintf(nd->out_pre_lyot, sizeof(nd->out_pre_lyot), "%s", val_str);
        break;
    case PID_CO_OUT_PRE_LYOT_LONG:
        snprintf(nd->out_pre_lyot_long, sizeof(nd->out_pre_lyot_long), "%s", val_str);
        break;
    case PID_CO_IN_PUP_AMP:
        snprintf(nd->in_pup_amp, sizeof(nd->in_pup_amp), "%s", val_str);
        break;
    case PID_CO_IN_PUP_PHA:
        snprintf(nd->in_pup_pha, sizeof(nd->in_pup_pha), "%s", val_str);
        break;
    case PID_CO_IN_FPM_AMP:
        snprintf(nd->in_fpm_amp, sizeof(nd->in_fpm_amp), "%s", val_str);
        break;
    case PID_CO_IN_FPM_PHA:
        snprintf(nd->in_fpm_pha, sizeof(nd->in_fpm_pha), "%s", val_str);
        break;
    case PID_CO_IN_LYOT_PHA:
        snprintf(nd->in_lyot_pha, sizeof(nd->in_lyot_pha), "%s", val_str);
        break;

    case PID_S_NCAM:
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.ncam = (uint32_t) iv;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs.ncam = (uint32_t) iv;
        }
        else
        {
            nd->fpcam.ncam = (uint32_t) iv;
        }
        break;
    case PID_S_LAMBDA:
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.lambda_um = (float) dv;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs.lambda_um = (float) dv;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs.lambda_um = (float) dv;
        }
        else
        {
            nd->fpcam.lambda_um = (float) dv;
        }
        break;
    case PID_S_BW_FRAC:
        /* Mirror sensor photometric bandpass into per-sensor polychromatic optical configs */
        nd->bw_frac        = (float) dv;
        nd->pyrwfs.bw_frac = nd->bw_frac;
        nd->shwfs.bw_frac  = nd->bw_frac;
        nd->zwfs.bw_frac   = nd->bw_frac;
        nd->fpcam.bw_frac  = nd->bw_frac;
        break;
    case PID_S_NLAMBDA:
    case PID_FP_NLAMBDA:
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.nlambda = iv;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs.nlambda = iv;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs.nlambda = iv;
        }
        else
        {
            nd->fpcam.nlambda = iv;
        }
        break;
    case PID_S_NAVG:
        nd->navg = (uint32_t) iv;
        break;
    case PID_S_RATE_HZ:
        nd->rate_hz = (float) dv;
        break;
    case PID_S_CLOCK_OFF:
        nd->clock_offset_us = (float) dv;
        break;
    case PID_S_CLOCK_DRIFT:
        nd->clock_drift_ppm = (float) dv;
        break;
    case PID_S_SUB_STRIDE:
        nd->subframe_stride = (uint32_t) iv;
        break;
    case PID_S_SIM_HZ:
        nd->sim_hz = (float) dv;
        break;
    case PID_S_QE:
        nd->qe = (float) dv;
        break;
    case PID_S_USE_BFLUX:
        nd->use_beam_flux = iv;
        break;
    case PID_S_FLUX_PH:
        det->flux_ph = (float) dv;
        break;
    case PID_S_RON_E:
        det->ron_e = (float) dv;
        break;
    case PID_S_DARK_E:
        det->dark_e = (float) dv;
        break;
    case PID_S_GAIN_EADU:
        det->gain_eadu = (float) dv;
        break;
    case PID_S_BIAS_ADU:
        det->bias_adu = (float) dv;
        break;
    case PID_S_SAT_ADU:
        det->sat_adu = (float) dv;
        break;
    case PID_S_SHUTTER:
        det->shutter = iv ? 1 : 0;
        break;
    case PID_S_PHOT_NOISE:
        det->photon_noise = iv;
        break;
    case PID_S_OUT_DTYPE:
        det->out_dtype = (iv == 1) ? CACAOSIM_DTYPE_F32 : CACAOSIM_DTYPE_U16;
        break;
    case PID_S_RNG_SEED:
    {
        uint64_t sd = (uint64_t) llround(dv);
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.rng_seed = sd;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs.rng_seed = sd;
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            nd->zwfs.rng_seed = sd;
        }
        else
        {
            nd->fpcam.rng_seed = sd;
        }
        break;
    }
    case PID_S_PAD_FACTOR:
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            nd->pyrwfs.pad_factor = (uint32_t) iv;
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            nd->shwfs.pad_factor = (uint32_t) iv;
        }
        else
        {
            nd->fpcam.pad_factor = (uint32_t) iv;
        }
        break;
    case PID_PYR_MOD_RAD:
        nd->pyrwfs.mod_rad_ld = (float) dv;
        break;
    case PID_PYR_MOD_NPTS:
        nd->pyrwfs.mod_npts = iv;
        break;
    case PID_PYR_MOD_MODE:
        nd->pyrwfs.mod_subframe_mode = (iv == 0)
                                           ? CACAOSIM_PYRMOD_FULL
                                           : (iv == 2 ? CACAOSIM_PYRMOD_INTERLEAVED
                                                      : CACAOSIM_PYRMOD_SYNC_ARC);
        break;
    case PID_PYR_MOD_REV:
        nd->pyrwfs.mod_rev = iv;
        break;
    case PID_PYR_MOD_PHASE:
        nd->pyrwfs.mod_phase_deg = (float) dv;
        break;
    case PID_PYR_PUP_SEP:
        nd->pyrwfs.pup_sep = (float) dv;
        break;
    case PID_PYR_ROOF_LD:
        nd->pyrwfs.roof_ld = (float) dv;
        break;
    case PID_PYR_FSTOP:
        nd->pyrwfs.fstop_frac = (float) dv;
        break;
    case PID_PYR_CHROM_SEP:
        nd->pyrwfs.chrom_sep = (float) dv;
        break;
    case PID_PYR_ALIGN_CTR:
        nd->pyrwfs.align_center_lam = iv ? 1 : 0;
        break;
    case PID_SH_NSUB:
        nd->shwfs.n_sub = (uint32_t) iv;
        break;
    case PID_SH_PIX_SUB:
        nd->shwfs.pix_per_sub = (uint32_t) iv;
        break;
    case PID_ZW_DIMPLE_LD:
        nd->zwfs.dimple_ld = (float) dv;
        break;
    case PID_ZW_DIMPLE_RAD:
        nd->zwfs.dimple_rad = (float) dv;
        break;
    case PID_ZW_DIMPLE_AMP:
        nd->zwfs.dimple_amp = (float) dv;
        break;
    case PID_ZW_ACHROM:
        nd->zwfs.achrom_dimple = iv ? 1 : 0;
        break;
    case PID_ZW_NMFT:
        nd->zwfs.n_mft = (uint32_t) iv;
        break;
    case PID_FP_PROP_MODE:
        nd->fpcam.prop_mode = iv;
        break;
    case PID_FP_PIXSCALE:
        nd->fpcam.pixscale_ld = (float) dv;
        break;
    case PID_FP_IS_WFS:
        nd->is_wfs = iv ? 1 : 0;
        break;
    case PID_WFE_RMS_NM:
        nd->wfe_rms_nm = (float) dv;
        break;
    case PID_WFE_DEFOCUS_NM:
        nd->wfe_defocus_nm = (float) dv;
        break;
    case PID_WFE_ALPHA:
        nd->wfe_alpha = (float) dv;
        break;
    case PID_WFE_GAIN:
        nd->wfe_gain = (float) dv;
        break;
    case PID_WFE_SEED:
        nd->wfe_seed = (uint64_t) llround(dv);
        break;
    case PID_ADC_PRESET:
        nd->adc.preset = iv;
        break;
    case PID_ADC_MODE:
        nd->adc.mode = iv;
        break;
    case PID_ADC_OPT_BAND:
        nd->adc.opt_band = iv;
        break;
    case PID_ADC_OPT_LAM1:
        nd->adc.opt_lam1_um = (float) dv;
        break;
    case PID_ADC_OPT_LAM2:
        nd->adc.opt_lam2_um = (float) dv;
        break;
    case PID_ADC_ANG1:
        nd->adc.angle1_deg = (float) dv;
        break;
    case PID_ADC_ANG2:
        nd->adc.angle2_deg = (float) dv;
        break;
    case PID_ADC_MAN_USE_PSI:
        nd->adc.manual_use_psi = iv ? 1 : 0;
        break;
    case PID_ADC_MAN_PSI:
        nd->adc.manual_psi_deg = (float) dv;
        break;
    case PID_ADC_LUT_SC_ERR:
        nd->adc.lut_scale_err = (float) dv;
        break;
    case PID_ADC_LUT_PA_ERR:
        nd->adc.lut_pa_err_deg = (float) dv;
        break;
    case PID_ADC_IDEAL_MECH:
        nd->adc.ideal_mech = iv ? 1 : 0;
        break;
    case PID_ADC_TPUT_EN:
        nd->adc.tput_enable = iv ? 1 : 0;
        break;
    case PID_ADC_TPUT_BASE:
        nd->adc.tput_base = (float) dv;
        break;
    case PID_OPT_ENABLED:
        nd->optic.enabled = iv ? 1 : 0;
        break;
    case PID_OPT_PRESET:
        cacaosim_optic_apply_preset(&nd->optic, iv, -1);
        nd->tput = nd->optic.tput;
        break;
    case PID_OPT_MAT1:
        snprintf(nd->optic.mat1, sizeof(nd->optic.mat1), "%s", val_str);
        break;
    case PID_OPT_THICK1:
        nd->optic.thick1_mm = (float) dv;
        break;
    case PID_OPT_AOI1:
        nd->optic.aoi1_deg = (float) dv;
        break;
    case PID_OPT_AZIM1:
        nd->optic.azim1_deg = (float) dv;
        break;
    case PID_OPT_WEDGE1:
        nd->optic.wedge1_deg = (float) dv;
        break;
    case PID_OPT_NPASS:
        nd->optic.n_pass = (iv >= 2) ? 2 : 1;
        break;
    case PID_OPT_FNUM:
        nd->optic.f_num = (float) dv;
        break;
    case PID_OPT_BDIAM:
        nd->optic.beam_diam_mm = (float) dv;
        break;
    case PID_OPT_REFLAM:
        nd->optic.ref_lam_um = (float) dv;
        break;
    case PID_OPT_SUBREF:
        nd->optic.subtract_ref = iv ? 1 : 0;
        break;
    case PID_OPT_TPUT:
        nd->optic.tput = (float) dv;
        nd->tput       = nd->optic.tput;
        break;
    default:
        break;
    }
    return 0;
}

/**
 * cs_param_step() - Increment, decrement, toggle, or cycle a parameter in @cfg
 * @cfg:      Optical bench configuration to mutate in place (must be non-NULL).
 * @sel_item: Selected topology item (`0` for `[bench]` globals, `1..n_nodes` for a node).
 * @pd:       Parameter descriptor specifying type, `step_v`, `[min_v, max_v]`, and enums.
 * @dir:      Step direction (`+1` to increment/next, `-1` to decrement/previous).
 * @coarse:   Non-zero to multiply numeric `step_v` by `5.0` (e.g., Shift+Arrow / `[` `]`).
 * @err_buf:  Optional diagnostic buffer forwarded to `cs_param_set_str()`.
 * @err_cap:  Capacity of @err_buf in bytes.
 *
 * Role: Interactive jog controller driving Left/Right arrow adjustments, `[`/`]` coarse
 * steps, Spacebar toggles, and mouse-wheel tweaks in the inspector pane without opening a
 * modal text-entry dialog.
 *
 * Rationale: Reading the formatted current value via `cs_param_format_val()` and committing
 * the stepped value back through `cs_param_set_str()` avoids duplicating per-field read/write
 * switch tables while automatically inheriting every range clamp, even-parity rounding rule
 * (`nwf`, `vortex_charge`), DM/TTM mode geometry reset, and dual-field mirror invariant.
 * String (`CS_PTYPE_STR`) and node ID (`CS_PTYPE_ID`) rows intentionally return `-1`
 * because arbitrary identifiers cannot be meaningfully stepped.
 *
 * Return: `0` if @cfg was updated, or `-1` if @pd is non-steppable or arguments are invalid.
 */
int cs_param_step(
    cacaosim_bench_cfg_t  *cfg,
    int                    sel_item,
    const cs_param_desc_t *pd,
    int                    dir,
    int                    coarse,
    char                  *err_buf,
    size_t                 err_cap)
{
    if (cfg == NULL || pd == NULL || dir == 0)
    {
        return -1;
    }
    char cur[128];
    cs_param_format_val(cfg, sel_item, pd, cur, sizeof(cur));

    /* Booleans invert regardless of step direction */
    if (pd->type == CS_PTYPE_BOOL)
    {
        int on = (strcasecmp(cur, "ON") == 0) ? 0 : 1;
        return cs_param_set_str(cfg, sel_item, pd, on ? "ON" : "OFF", err_buf, err_cap);
    }
    /* Enumerations wrap cyclically modulo `n_enum` in either direction */
    if (pd->type == CS_PTYPE_ENUM && pd->n_enum > 0)
    {
        int idx = 0;
        for (int e = 0; e < pd->n_enum; e++)
        {
            if (pd->enum_names[e] != NULL && strcasecmp(cur, pd->enum_names[e]) == 0)
            {
                idx = e;
                break;
            }
        }
        idx = (idx + (dir > 0 ? 1 : pd->n_enum - 1)) % pd->n_enum;
        return cs_param_set_str(cfg, sel_item, pd, pd->enum_names[idx], err_buf, err_cap);
    }
    /* Numeric types apply `dir * step_v * (coarse ? 5 : 1)` and route through clamping */
    if (pd->type == CS_PTYPE_FLOAT || pd->type == CS_PTYPE_INT || pd->type == CS_PTYPE_UINT)
    {
        double v    = strtod(cur, NULL);
        double mult = coarse ? 5.0 : 1.0;
        double nv   = clamp_d(v + (double) dir * pd->step_v * mult, pd->min_v, pd->max_v);
        char   nbuf[64];
        if (pd->type == CS_PTYPE_FLOAT)
        {
            snprintf(nbuf, sizeof(nbuf), "%.8g", nv);
        }
        else
        {
            snprintf(nbuf, sizeof(nbuf), "%lld", (long long) llround(nv));
        }
        return cs_param_set_str(cfg, sel_item, pd, nbuf, err_buf, err_cap);
    }
    return -1;
}
