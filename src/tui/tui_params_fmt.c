// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_params_fmt.c
 * @brief   Parameter read-side formatting (`cs_param_format_val`)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "tui/tui_params_internal.h"

/**
 * node_det_ro() - Obtain a const pointer to the embedded detector config of a sensor node
 * @nd: Sensor node (`PYRWFS`, `SHWFS`, `ZWFS`, or `FPCAM`)
 *
 * Role:
 *   Unifies read access to `flux_ph`, `ron_e`, `photon_noise`, and `out_dtype` across all four
 *   sensor structs inside `cs_param_format_val()`.
 *
 * Rationale:
 *   Each sensor compute unit embeds its own `cacaosim_det_cfg_t det` sub-struct; factoring out
 *   pointer resolution avoids duplicating four identical detector `switch` branches.
 *
 * Return: Non-NULL const pointer to the active `cacaosim_det_cfg_t` sub-struct.
 */
static const cacaosim_det_cfg_t *node_det_ro(const cacaosim_node_cfg_t *nd)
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
 * cs_param_format_val() - Format a parameter's current value in @cfg as a UI string
 * @cfg:      Optical bench configuration to inspect (ignored if NULL).
 * @sel_item: Selected topology item (`0` for `[bench]` globals, `1..n_nodes` for a node).
 * @pd:       Parameter descriptor identifying which field (`pd->id`) to read.
 * @buf:      Destination character buffer receiving the NUL-terminated formatted text.
 * @cap:      Capacity of @buf in bytes.
 *
 * Role: Read-side reflection projector converting typed fields in `cacaosim_bench_cfg_t`
 * or `cacaosim_node_cfg_t` into human-readable inspector cell strings and initial text
 * buffers for inline modal editing and incremental stepping (`cs_param_step()`).
 *
 * Rationale: Centralizing field-to-string formatting by `pd->id` ensures consistent
 * decimal precision across physical units (e.g., `%.4f` for pupil fractions, `%.1f` after
 * `1e6` scaling from `tau_sec` to microseconds, `ON`/`OFF` badges for booleans, and safe
 * fallback defaults when optional parameters such as `mag_scale` or `fpm_pixscale_ld`
 * hold zero sentinel values).
 */
void cs_param_format_val(
    const cacaosim_bench_cfg_t *cfg,
    int                         sel_item,
    const cs_param_desc_t      *pd,
    char                       *buf,
    size_t                      cap)
{
    if (cfg == NULL || pd == NULL || buf == NULL || cap == 0u)
    {
        return;
    }
    buf[0] = '\0';

    if (sel_item <= 0 || (uint32_t) (sel_item - 1) >= cfg->n_nodes)
    {
        switch (pd->id)
        {
        case PID_B_NAME:
            snprintf(buf, cap, "%s", cfg->name);
            break;
        case PID_B_NWF:
            snprintf(buf, cap, "%u", cfg->nwf);
            break;
        case PID_B_PUP_DIAM:
            snprintf(buf, cap, "%.4f", cfg->pup_diam);
            break;
        case PID_B_COBS:
            snprintf(buf, cap, "%.3f", cfg->cobs);
            break;
        case PID_B_NSPIDER:
            snprintf(buf, cap, "%d", cfg->nspider);
            break;
        case PID_B_SPIDER_W:
            snprintf(buf, cap, "%.4f", cfg->spider_w);
            break;
        case PID_B_SPIDER_DEG:
            snprintf(buf, cap, "%.2f", cfg->spider_deg);
            break;
        case PID_B_SPIDER_OFF:
            snprintf(buf, cap, "%.5f", cfg->spider_offset);
            break;
        case PID_B_TEL_DIAM:
            snprintf(buf, cap, "%.2f", cfg->tel_diam_m);
            break;
        case PID_B_STAR_MAG:
            snprintf(buf, cap, "%.2f", cfg->star_mag);
            break;
        case PID_B_STAR_TEFF:
            snprintf(buf, cap, "%.0f", cfg->star_teff);
            break;
        case PID_B_TPUT_TEL:
            snprintf(buf, cap, "%.3f", cfg->tput_tel);
            break;
        case PID_B_MASTER_HZ:
            snprintf(buf, cap, "%.1f", cfg->master_hz);
            break;
        case PID_B_OVERSAMPLE:
            snprintf(buf, cap, "%u", (cfg->oversample >= 1u) ? cfg->oversample : 1u);
            break;
        case PID_B_ATM_INTERP:
            snprintf(buf, cap, "%s", cfg->atm_interp ? "ON" : "OFF");
            break;
        case PID_B_TELEM_STRIDE:
            snprintf(buf, cap, "%u", cfg->telemetry_stride);
            break;
        case PID_B_WF_UNIT:
            snprintf(buf, cap, "%s", (cfg->wf_unit == CACAOSIM_WFUNIT_PHASE_RAD) ? "rad" : "um");
            break;
        case PID_B_REF_LAMBDA:
            snprintf(buf, cap, "%.3f", cfg->ref_lambda);
            break;
        case PID_B_TURB_GAIN:
            snprintf(buf, cap, "%.2f", cfg->turb_gain);
            break;
        case PID_B_VIB_ENABLE:
            snprintf(buf, cap, "%s", cfg->perturb.vib_enable ? "ON" : "OFF");
            break;
        case PID_B_VIB_RMS:
            snprintf(buf, cap, "%.1f", cfg->perturb.vib_rms_nm);
            break;
        case PID_B_VIB_SEED:
            snprintf(buf, cap, "%llu", (unsigned long long) cfg->perturb.vib_seed);
            break;
        case PID_B_PETAL_ENABLE:
            snprintf(buf, cap, "%s", cfg->perturb.petal_enable ? "ON" : "OFF");
            break;
        case PID_B_PETAL_RMS:
            snprintf(buf, cap, "%.1f", cfg->perturb.petal_rms_nm);
            break;
        case PID_B_PETAL_TAU:
            snprintf(buf, cap, "%.2f", cfg->perturb.petal_tau_s);
            break;
        case PID_B_PETAL_SEED:
            snprintf(buf, cap, "%llu", (unsigned long long) cfg->perturb.petal_seed);
            break;
        case PID_B_ATM_DISP_EN:
            snprintf(buf, cap, "%s", cfg->atm_disp.enable ? "ON" : "OFF");
            break;
        case PID_B_ZENITH_DEG:
            snprintf(buf, cap, "%.1f", cfg->atm_disp.zenith_deg);
            break;
        case PID_B_DISP_PA_DEG:
            snprintf(buf, cap, "%.1f", cfg->atm_disp.disp_pa_deg);
            break;
        case PID_B_IMR_MODE:
            snprintf(buf, cap, "%s", (cfg->imr_mode == 1) ? "field_track" : "pupil_track");
            break;
        case PID_B_PAR_RATE:
            snprintf(buf, cap, "%.4f", cfg->parallactic_rate_dps);
            break;
        case PID_B_SITE_ALT:
            snprintf(buf, cap, "%.1f", cfg->site_alt_m);
            break;
        case PID_B_ATM_PRES:
            snprintf(buf, cap, "%.1f", cfg->atm_disp.pressure_hpa);
            break;
        case PID_B_ATM_TEMP:
            snprintf(buf, cap, "%.1f", cfg->atm_disp.temp_c);
            break;
        case PID_B_ATM_RH:
            snprintf(buf, cap, "%.1f", cfg->atm_disp.rh_pct);
            break;
        case PID_B_ATM_REF_UM:
            snprintf(buf, cap, "%.3f", cfg->atm_disp.ref_lam_um);
            break;
        case PID_B_CHROM_TURB:
            snprintf(buf, cap, "%s", cfg->chrom_turb ? "ON" : "OFF");
            break;
        case PID_B_CHROM_LAMS:
            snprintf(buf, cap, "%s", cfg->chrom_lambdas);
            break;
        case PID_B_ATMTURB_FRESNEL:
            snprintf(buf, cap, "%s",
                     (cfg->atmturb_fresnel == 0)
                         ? "geom"
                         : ((cfg->atmturb_fresnel == 1) ? "splitstep" : "rytov"));
            break;
        case PID_B_BACKEND:
            snprintf(buf, cap, "%s",
                     (cfg->backend == 1) ? "cpu" : (cfg->backend == 2 ? "cuda" : "auto"));
            break;
        case PID_B_OUT_BEAM:
            snprintf(buf, cap, "%s", cfg->out_beam);
            break;
        case PID_B_IN_WF:
            snprintf(buf, cap, "%s", cfg->in_wf);
            break;
        case PID_B_IN_PUP:
            snprintf(buf, cap, "%s", cfg->in_pup);
            break;
        case PID_B_IN_AMP:
            snprintf(buf, cap, "%s", cfg->in_amp);
            break;
        case PID_B_IN_NCPA:
            snprintf(buf, cap, "%s", cfg->in_ncpa);
            break;
        default:
            break;
        }
        return;
    }

    const cacaosim_node_cfg_t *nd  = &cfg->nodes[sel_item - 1];
    const cacaosim_det_cfg_t  *det = node_det_ro(nd);

    switch (pd->id)
    {
    case PID_N_ID:
        snprintf(buf, cap, "%s", nd->id);
        break;
    case PID_N_IN_BEAM:
        snprintf(buf, cap, "%s", nd->in_beam);
        break;
    case PID_N_OUT_BEAM:
        snprintf(buf, cap, "%s", nd->out_beam);
        break;
    case PID_N_OUT_REFL:
        snprintf(buf, cap, "%s", nd->out_refl);
        break;
    case PID_N_OUT_TRANS:
        snprintf(buf, cap, "%s", nd->out_trans);
        break;
    case PID_N_OUT_LOWFS:
        snprintf(buf, cap, "%s", nd->out_lowfs);
        break;
    case PID_N_IN_CMD:
        snprintf(buf, cap, "%s", nd->in_cmd);
        break;
    case PID_N_OUT_OPD:
        snprintf(buf, cap, "%s", nd->out_opd);
        break;
    case PID_N_IN_FLAT:
        snprintf(buf, cap, "%s", nd->in_flat);
        break;
    case PID_N_OUT_CAM:
        snprintf(buf, cap, "%s", nd->out_cam);
        break;
    case PID_N_OUT_LONG:
        snprintf(buf, cap, "%s", nd->out_long);
        break;
    case PID_N_IN_NCPA:
        snprintf(buf, cap, "%s", nd->in_ncpa);
        break;
    case PID_N_IN_LYOT:
        snprintf(buf, cap, "%s", nd->in_lyot);
        break;
    case PID_N_IN_WFE:
        snprintf(buf, cap, "%s", nd->in_wfe);
        break;
    case PID_N_OUT_STATE:
        snprintf(buf, cap, "%s", nd->out_state);
        break;
    case PID_N_TPUT:
        snprintf(buf, cap, "%.3f", nd->tput);
        break;
    case PID_N_SHIFT_X:
        snprintf(buf, cap, "%.2f", nd->reg.shift_x);
        break;
    case PID_N_SHIFT_Y:
        snprintf(buf, cap, "%.2f", nd->reg.shift_y);
        break;
    case PID_N_ROT_DEG:
        snprintf(buf, cap, "%.2f", nd->reg.rot_deg);
        break;
    case PID_N_MAG_SCALE:
        snprintf(buf, cap, "%.4f", (nd->reg.scale > 0.0f) ? nd->reg.scale : 1.0f);
        break;

    case PID_DM_MODE:
        snprintf(buf, cap, "%s", (nd->dm.dm_mode == 1) ? "2-Axis TTM" : "Zonal DM");
        break;
    case PID_DM_NACT_X:
        snprintf(buf, cap, "%u", nd->dm.nact_x);
        break;
    case PID_DM_NACT_Y:
        snprintf(buf, cap, "%u", nd->dm.nact_y);
        break;
    case PID_DM_DIAM:
        snprintf(buf, cap, "%.2f", nd->dm.dm_diam);
        break;
    case PID_DM_IF_COUPLING:
        snprintf(buf, cap, "%.3f", nd->dm.if_coupling);
        break;
    case PID_DM_MAX_STROKE:
        snprintf(buf, cap, "%.2f", nd->dm.max_stroke);
        break;
    case PID_DM_REFL_SCALE:
        snprintf(buf, cap, "%.2f", nd->dm.refl_scale);
        break;
    case PID_DM_DYN_MODE:
        snprintf(buf, cap, "%s",
                 (nd->dm.dyn_mode == 0)
                     ? "instant"
                     : ((nd->dm.dyn_mode == 2) ? "osc"
                                               : ((nd->dm.dyn_mode == 3) ? "plate" : "rc")));
        break;
    case PID_DM_TAU_US:
        snprintf(buf, cap, "%.1f", nd->dm.tau_sec * 1.0e6f);
        break;
    case PID_DM_F0_HZ:
        snprintf(buf, cap, "%.0f", nd->dm.f0_hz);
        break;
    case PID_DM_ZETA:
        snprintf(buf, cap, "%.2f", nd->dm.zeta);
        break;
    case PID_DM_PITCH_MM:
        snprintf(buf, cap, "%.2f", nd->dm.act_pitch_mm);
        break;
    case PID_DM_WAVE_C:
        snprintf(buf, cap, "%.1f", nd->dm.wave_c_ms);
        break;
    case PID_DM_BEND_BETA:
        snprintf(buf, cap, "%.4f", nd->dm.bend_beta_m2s);
        break;
    case PID_DM_DAMP_G0:
        snprintf(buf, cap, "%.1f", nd->dm.damp_g0);
        break;
    case PID_DM_DAMP_G2:
        snprintf(buf, cap, "%.1f", nd->dm.damp_g2);
        break;
    case PID_DM_PLATE_DRIVE:
        snprintf(buf, cap, "%s", (nd->dm.plate_drive == 1) ? "force" : "disp");
        break;
    case PID_DM_RIM_BC:
        snprintf(buf, cap, "%s", (nd->dm.rim_bc == 1) ? "free" : "clamped");
        break;
    case PID_DM_DELAY:
        snprintf(buf, cap, "%.2f", nd->dm.delay_frames);
        break;
    case PID_DM_DELAY_US:
        snprintf(buf, cap, "%.1f", nd->dm.delay_sec * 1.0e6f);
        break;
    case PID_DM_ZOH_MEAN:
        snprintf(buf, cap, "%s", nd->dm.no_zoh_mean ? "OFF" : "ON");
        break;
    case PID_DM_DAC_BITS:
        snprintf(buf, cap, "%d", nd->dm.dac_bits);
        break;
    case PID_DM_NONLIN:
        snprintf(buf, cap, "%.3f", nd->dm.nonlin_quad);
        break;

    case PID_BS_MODE:
        snprintf(buf, cap, "%s",
                 pd->enum_names[(nd->split.mode >= 0 && nd->split.mode < 4) ? nd->split.mode : 1]);
        break;
    case PID_BS_LAMBDA_CUT:
        snprintf(buf, cap, "%.3f", nd->split.lambda_cut);
        break;
    case PID_BS_BAND_WIDTH:
        snprintf(buf, cap, "%.3f", nd->split.band_width);
        break;
    case PID_BS_ROLL_UM:
        snprintf(buf, cap, "%.3f", nd->split.roll_um);
        break;
    case PID_BS_R_GRAY:
        snprintf(buf, cap, "%.3f", nd->split.r_gray);
        break;
    case PID_BS_T_GRAY:
        snprintf(buf, cap, "%.3f", nd->split.t_gray);
        break;
    case PID_BS_EFF_REFL:
        snprintf(buf, cap, "%.3f", nd->split.eff_refl);
        break;
    case PID_BS_EFF_TRANS:
        snprintf(buf, cap, "%.3f", nd->split.eff_trans);
        break;
    case PID_BS_NCPA_REFL:
        snprintf(buf, cap, "%s", nd->ncpa_refl);
        break;
    case PID_BS_NCPA_TRANS:
        snprintf(buf, cap, "%s", nd->ncpa_trans);
        break;
    case PID_BS_PUP_REFL:
        snprintf(buf, cap, "%s", nd->pup_refl);
        break;
    case PID_BS_PUP_TRANS:
        snprintf(buf, cap, "%s", nd->pup_trans);
        break;
    case PID_BS_REFL_DX:
        snprintf(buf, cap, "%.2f", nd->reg_refl.shift_x);
        break;
    case PID_BS_REFL_DY:
        snprintf(buf, cap, "%.2f", nd->reg_refl.shift_y);
        break;
    case PID_BS_REFL_ROT:
        snprintf(buf, cap, "%.2f", nd->reg_refl.rot_deg);
        break;
    case PID_BS_REFL_SCALE:
        snprintf(buf, cap, "%.4f", (nd->reg_refl.scale > 0.0f) ? nd->reg_refl.scale : 1.0f);
        break;
    case PID_BS_TRANS_DX:
        snprintf(buf, cap, "%.2f", nd->reg_trans.shift_x);
        break;
    case PID_BS_TRANS_DY:
        snprintf(buf, cap, "%.2f", nd->reg_trans.shift_y);
        break;
    case PID_BS_TRANS_ROT:
        snprintf(buf, cap, "%.2f", nd->reg_trans.rot_deg);
        break;
    case PID_BS_TRANS_SCALE:
        snprintf(buf, cap, "%.4f", (nd->reg_trans.scale > 0.0f) ? nd->reg_trans.scale : 1.0f);
        break;

    case PID_CO_MODE:
        snprintf(buf, cap, "%s",
                 pd->enum_names[(nd->coro.mode >= 0 && nd->coro.mode < 7) ? nd->coro.mode : 0]);
        break;
    case PID_CO_LAMBDA:
        snprintf(buf, cap, "%.3f", nd->coro.lambda_um);
        break;
    case PID_CO_BW_FRAC:
        snprintf(buf, cap, "%.3f", nd->coro.bw_frac);
        break;
    case PID_CO_NLAMBDA:
        snprintf(buf, cap, "%d", (nd->coro.nlambda >= 0) ? nd->coro.nlambda : 0);
        break;
    case PID_CO_PHA_UNIT:
        snprintf(buf, cap, "%s", (nd->coro.mask_pha_unit == 1) ? "um" : "rad");
        break;
    case PID_CO_FPM_RAD:
        snprintf(buf, cap, "%.2f", nd->coro.fpm_rad_ld);
        break;
    case PID_CO_FPM_AMP:
        snprintf(buf, cap, "%.3f", nd->coro.fpm_amp);
        break;
    case PID_CO_FPM_PHASE:
        snprintf(buf, cap, "%.3f", nd->coro.fpm_phase_rad);
        break;
    case PID_CO_NMFT:
        snprintf(buf, cap, "%u", (nd->coro.n_mft >= 16u) ? nd->coro.n_mft : 48u);
        break;
    case PID_CO_FPM_PIXSCALE:
        snprintf(buf, cap, "%.2f",
                 (nd->coro.fpm_pixscale_ld > 0.0f) ? nd->coro.fpm_pixscale_ld : 8.0f);
        break;
    case PID_CO_PAD_FACTOR:
        snprintf(buf, cap, "%u", (nd->coro.pad_factor >= 2u) ? nd->coro.pad_factor : 4u);
        break;
    case PID_CO_VORTEX_Q:
        snprintf(buf, cap, "%d", nd->coro.vortex_charge);
        break;
    case PID_CO_FPM_PRESET:
        snprintf(buf, cap, "%s", cacaosim_coro_fpm_preset_name(nd->coro.fpm_preset));
        break;
    case PID_CO_FPM_MAT:
        snprintf(buf, cap, "%s", nd->coro.fpm_mat[0] ? nd->coro.fpm_mat : "IP-S");
        break;
    case PID_CO_FPM_FNUM:
        snprintf(buf, cap, "%.2f", nd->coro.fpm_f_num);
        break;
    case PID_CO_FPM_DIAM:
        snprintf(buf, cap, "%.1f", nd->coro.fpm_diam_um);
        break;
    case PID_CO_FPM_CONEH:
        snprintf(buf, cap, "%.2f", nd->coro.fpm_cone_h_um);
        break;
    case PID_CO_FPM_PEDH:
        snprintf(buf, cap, "%.2f", nd->coro.fpm_ped_h_um);
        break;
    case PID_CO_FPM_APEX:
        snprintf(buf, cap, "%.2f", nd->coro.fpm_apex_rad_um);
        break;
    case PID_CO_FPM_ROUGH:
        snprintf(buf, cap, "%.1f", nd->coro.fpm_rough_nm);
        break;
    case PID_CO_FPM_ROUGH_SEED:
        snprintf(buf, cap, "%llu", (unsigned long long) nd->coro.fpm_rough_seed);
        break;
    case PID_CO_LOWFS_MODE:
        snprintf(buf, cap, "%s",
                 (nd->coro.lowfs_mode == CACAOSIM_LOWFS_LYOT_REFL) ? "lyot_refl" : "fpm_refl");
        break;
    case PID_CO_LOWFS_PUP:
        snprintf(buf, cap, "%.3f",
                 (nd->coro.lowfs_pup_diam > 0.0f) ? nd->coro.lowfs_pup_diam : 1.0f);
        break;
    case PID_CO_LOWFS_REFL:
        snprintf(buf, cap, "%.3f", nd->coro.lowfs_refl);
        break;
    case PID_CO_LYOT_OUTER:
        snprintf(buf, cap, "%.3f", nd->coro.lyot_outer);
        break;
    case PID_CO_LYOT_OBS:
        snprintf(buf, cap, "%.3f", nd->coro.lyot_obs);
        break;
    case PID_CO_LYOT_NSP:
        snprintf(buf, cap, "%d", nd->coro.lyot_nspider);
        break;
    case PID_CO_LYOT_SPW:
        snprintf(buf, cap, "%.4f", nd->coro.lyot_spider_w);
        break;
    case PID_CO_LYOT_SPDEG:
        snprintf(buf, cap, "%.2f", nd->coro.lyot_spider_deg);
        break;
    case PID_CO_LYOT_SPOFF:
        snprintf(buf, cap, "%.5f", nd->coro.lyot_spider_offset);
        break;
    case PID_CO_OUT_PRE_LYOT:
        snprintf(buf, cap, "%s", nd->out_pre_lyot);
        break;
    case PID_CO_OUT_PRE_LYOT_LONG:
        snprintf(buf, cap, "%s", nd->out_pre_lyot_long);
        break;
    case PID_CO_IN_PUP_AMP:
        snprintf(buf, cap, "%s", nd->in_pup_amp);
        break;
    case PID_CO_IN_PUP_PHA:
        snprintf(buf, cap, "%s", nd->in_pup_pha);
        break;
    case PID_CO_IN_FPM_AMP:
        snprintf(buf, cap, "%s", nd->in_fpm_amp);
        break;
    case PID_CO_IN_FPM_PHA:
        snprintf(buf, cap, "%s", nd->in_fpm_pha);
        break;
    case PID_CO_IN_LYOT_PHA:
        snprintf(buf, cap, "%s", nd->in_lyot_pha);
        break;

    case PID_S_NCAM:
        snprintf(buf, cap, "%u",
                 (nd->kind == CACAOSIM_NODE_PYRWFS)
                     ? nd->pyrwfs.ncam
                     : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.ncam : nd->fpcam.ncam));
        break;
    case PID_S_LAMBDA:
        snprintf(buf, cap, "%.3f",
                 (nd->kind == CACAOSIM_NODE_PYRWFS)
                     ? nd->pyrwfs.lambda_um
                     : (nd->kind == CACAOSIM_NODE_SHWFS
                            ? nd->shwfs.lambda_um
                            : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.lambda_um
                                                              : nd->fpcam.lambda_um)));
        break;
    case PID_S_BW_FRAC:
        snprintf(buf, cap, "%.3f", nd->bw_frac);
        break;
    case PID_S_NLAMBDA:
    case PID_FP_NLAMBDA:
        snprintf(buf, cap, "%d",
                 (nd->kind == CACAOSIM_NODE_PYRWFS)
                     ? nd->pyrwfs.nlambda
                     : (nd->kind == CACAOSIM_NODE_SHWFS
                            ? nd->shwfs.nlambda
                            : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.nlambda
                                                              : nd->fpcam.nlambda)));
        break;
    case PID_S_NAVG:
        snprintf(buf, cap, "%u", nd->navg);
        break;
    case PID_S_RATE_HZ:
        snprintf(buf, cap, "%.1f", nd->rate_hz);
        break;
    case PID_S_CLOCK_OFF:
        snprintf(buf, cap, "%.2f", nd->clock_offset_us);
        break;
    case PID_S_CLOCK_DRIFT:
        snprintf(buf, cap, "%.2f", nd->clock_drift_ppm);
        break;
    case PID_S_SUB_STRIDE:
        snprintf(buf, cap, "%u", nd->subframe_stride);
        break;
    case PID_S_SIM_HZ:
        snprintf(buf, cap, "%.1f", nd->sim_hz);
        break;
    case PID_S_QE:
        snprintf(buf, cap, "%.3f", nd->qe);
        break;
    case PID_S_USE_BFLUX:
        snprintf(buf, cap, "%s", nd->use_beam_flux ? "ON" : "OFF");
        break;
    case PID_S_FLUX_PH:
        snprintf(buf, cap, "%.4g", det->flux_ph);
        break;
    case PID_S_RON_E:
        snprintf(buf, cap, "%.2f", det->ron_e);
        break;
    case PID_S_DARK_E:
        snprintf(buf, cap, "%.2f", det->dark_e);
        break;
    case PID_S_GAIN_EADU:
        snprintf(buf, cap, "%.3f", det->gain_eadu);
        break;
    case PID_S_BIAS_ADU:
        snprintf(buf, cap, "%.1f", det->bias_adu);
        break;
    case PID_S_SAT_ADU:
        snprintf(buf, cap, "%.0f", det->sat_adu);
        break;
    case PID_S_SHUTTER:
        snprintf(buf, cap, "%s", det->shutter ? "ON" : "OFF");
        break;
    case PID_S_PHOT_NOISE:
        snprintf(buf, cap, "%s", det->photon_noise ? "ON" : "OFF");
        break;
    case PID_S_OUT_DTYPE:
        snprintf(buf, cap, "%s", (det->out_dtype == CACAOSIM_DTYPE_F32) ? "float32" : "uint16");
        break;
    case PID_S_RNG_SEED:
    {
        uint64_t sd = (nd->kind == CACAOSIM_NODE_PYRWFS)
                          ? nd->pyrwfs.rng_seed
                          : (nd->kind == CACAOSIM_NODE_SHWFS
                                 ? nd->shwfs.rng_seed
                                 : (nd->kind == CACAOSIM_NODE_ZWFS ? nd->zwfs.rng_seed
                                                                   : nd->fpcam.rng_seed));
        snprintf(buf, cap, "%llu", (unsigned long long) sd);
        break;
    }
    case PID_S_PAD_FACTOR:
        snprintf(buf, cap, "%u",
                 (nd->kind == CACAOSIM_NODE_PYRWFS)
                     ? nd->pyrwfs.pad_factor
                     : (nd->kind == CACAOSIM_NODE_SHWFS ? nd->shwfs.pad_factor
                                                        : nd->fpcam.pad_factor));
        break;
    case PID_PYR_MOD_RAD:
        snprintf(buf, cap, "%.2f", nd->pyrwfs.mod_rad_ld);
        break;
    case PID_PYR_MOD_NPTS:
        snprintf(buf, cap, "%d", nd->pyrwfs.mod_npts);
        break;
    case PID_PYR_MOD_MODE:
        snprintf(buf, cap, "%s",
                 (nd->pyrwfs.mod_subframe_mode == CACAOSIM_PYRMOD_FULL)
                     ? "full"
                     : (nd->pyrwfs.mod_subframe_mode == CACAOSIM_PYRMOD_INTERLEAVED ? "interleaved"
                                                                                    : "sync_arc"));
        break;
    case PID_PYR_MOD_REV:
        snprintf(buf, cap, "%d", (nd->pyrwfs.mod_rev >= 1) ? nd->pyrwfs.mod_rev : 1);
        break;
    case PID_PYR_MOD_PHASE:
        snprintf(buf, cap, "%.1f", nd->pyrwfs.mod_phase_deg);
        break;
    case PID_PYR_PUP_SEP:
        snprintf(buf, cap, "%.3f", nd->pyrwfs.pup_sep);
        break;
    case PID_PYR_ROOF_LD:
        snprintf(buf, cap, "%.3f", nd->pyrwfs.roof_ld);
        break;
    case PID_PYR_FSTOP:
        snprintf(buf, cap, "%.3f", nd->pyrwfs.fstop_frac);
        break;
    case PID_PYR_CHROM_SEP:
        snprintf(buf, cap, "%.3f", nd->pyrwfs.chrom_sep);
        break;
    case PID_PYR_ALIGN_CTR:
        snprintf(buf, cap, "%s", nd->pyrwfs.align_center_lam ? "ON" : "OFF");
        break;
    case PID_SH_NSUB:
        snprintf(buf, cap, "%u", nd->shwfs.n_sub);
        break;
    case PID_SH_PIX_SUB:
        snprintf(buf, cap, "%u", nd->shwfs.pix_per_sub);
        break;
    case PID_ZW_DIMPLE_LD:
        snprintf(buf, cap, "%.3f", nd->zwfs.dimple_ld);
        break;
    case PID_ZW_DIMPLE_RAD:
        snprintf(buf, cap, "%.4f", nd->zwfs.dimple_rad);
        break;
    case PID_ZW_DIMPLE_AMP:
        snprintf(buf, cap, "%.3f", nd->zwfs.dimple_amp);
        break;
    case PID_ZW_ACHROM:
        snprintf(buf, cap, "%s", nd->zwfs.achrom_dimple ? "ON" : "OFF");
        break;
    case PID_ZW_NMFT:
        snprintf(buf, cap, "%u", nd->zwfs.n_mft);
        break;
    case PID_FP_PROP_MODE:
        snprintf(buf, cap, "%s", (nd->fpcam.prop_mode == CACAOSIM_FPCAM_PROP_FFT) ? "fft" : "mft");
        break;
    case PID_FP_PIXSCALE:
        snprintf(buf, cap, "%.2f", nd->fpcam.pixscale_ld);
        break;
    case PID_FP_IS_WFS:
        snprintf(buf, cap, "%s", nd->is_wfs ? "ON" : "OFF");
        break;
    case PID_WFE_RMS_NM:
        snprintf(buf, cap, "%.1f", nd->wfe_rms_nm);
        break;
    case PID_WFE_DEFOCUS_NM:
        snprintf(buf, cap, "%.1f", nd->wfe_defocus_nm);
        break;
    case PID_WFE_ALPHA:
        snprintf(buf, cap, "%.2f", nd->wfe_alpha);
        break;
    case PID_WFE_GAIN:
        snprintf(buf, cap, "%.3f", nd->wfe_gain);
        break;
    case PID_WFE_SEED:
        snprintf(buf, cap, "%llu", (unsigned long long) nd->wfe_seed);
        break;
    case PID_ADC_PRESET:
        snprintf(buf, cap, "%s", cacaosim_adc_preset_name(nd->adc.preset));
        break;
    case PID_ADC_MODE:
        snprintf(buf, cap, "%s", cacaosim_adc_mode_name(nd->adc.mode));
        break;
    case PID_ADC_OPT_BAND:
        snprintf(buf, cap, "%s", cacaosim_adc_opt_band_name(nd->adc.opt_band));
        break;
    case PID_ADC_OPT_LAM1:
        snprintf(buf, cap, "%.3f", nd->adc.opt_lam1_um);
        break;
    case PID_ADC_OPT_LAM2:
        snprintf(buf, cap, "%.3f", nd->adc.opt_lam2_um);
        break;
    case PID_ADC_ANG1:
        snprintf(buf, cap, "%.2f", nd->adc.angle1_deg);
        break;
    case PID_ADC_ANG2:
        snprintf(buf, cap, "%.2f", nd->adc.angle2_deg);
        break;
    case PID_ADC_MAN_USE_PSI:
        snprintf(buf, cap, "%s", nd->adc.manual_use_psi ? "ON" : "OFF");
        break;
    case PID_ADC_MAN_PSI:
        snprintf(buf, cap, "%.2f", nd->adc.manual_psi_deg);
        break;
    case PID_ADC_LUT_SC_ERR:
        snprintf(buf, cap, "%.3f", nd->adc.lut_scale_err);
        break;
    case PID_ADC_LUT_PA_ERR:
        snprintf(buf, cap, "%.2f", nd->adc.lut_pa_err_deg);
        break;
    case PID_ADC_IDEAL_MECH:
        snprintf(buf, cap, "%s", nd->adc.ideal_mech ? "ON" : "OFF");
        break;
    case PID_ADC_TPUT_EN:
        snprintf(buf, cap, "%s", nd->adc.tput_enable ? "ON" : "OFF");
        break;
    case PID_ADC_TPUT_BASE:
        snprintf(buf, cap, "%.3f", nd->adc.tput_base);
        break;
    case PID_OPT_ENABLED:
        snprintf(buf, cap, "%s", nd->optic.enabled ? "ON" : "OFF");
        break;
    case PID_OPT_PRESET:
        snprintf(buf, cap, "%s", cacaosim_optic_preset_name(nd->optic.preset));
        break;
    case PID_OPT_MAT1:
        snprintf(buf, cap, "%s", nd->optic.mat1);
        break;
    case PID_OPT_THICK1:
        snprintf(buf, cap, "%.3f", nd->optic.thick1_mm);
        break;
    case PID_OPT_AOI1:
        snprintf(buf, cap, "%.2f", nd->optic.aoi1_deg);
        break;
    case PID_OPT_AZIM1:
        snprintf(buf, cap, "%.1f", nd->optic.azim1_deg);
        break;
    case PID_OPT_WEDGE1:
        snprintf(buf, cap, "%.3f", nd->optic.wedge1_deg);
        break;
    case PID_OPT_NPASS:
        snprintf(buf, cap, "%d", nd->optic.n_pass);
        break;
    case PID_OPT_FNUM:
        snprintf(buf, cap, "%.2f", nd->optic.f_num);
        break;
    case PID_OPT_BDIAM:
        snprintf(buf, cap, "%.1f", nd->optic.beam_diam_mm);
        break;
    case PID_OPT_REFLAM:
        snprintf(buf, cap, "%.3f", nd->optic.ref_lam_um);
        break;
    case PID_OPT_SUBREF:
        snprintf(buf, cap, "%s", nd->optic.subtract_ref ? "ON" : "OFF");
        break;
    case PID_OPT_TPUT:
        snprintf(buf, cap, "%.3f", nd->optic.tput);
        break;
    default:
        break;
    }
}

