# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Optical bench chromaticity, 32-bin photon budget, and AO188 ADC dispersion analysis."""

import json
import math
import os
import re

import numpy as np
from astropy.io import fits

from ao_report.constants import (
    RAD2MAS,
    SPEC_DL_UM,
    SPEC_MAX_UM,
    SPEC_MIN_UM,
    SPEC_NSPEC,
    TEL_DIAM_M,
)

def _spec_bin_lambda(b):
    return SPEC_MIN_UM + (b + 0.5) * SPEC_DL_UM


def _smooth_step_lo(lam, cut, roll):
    w = roll if roll > 1e-4 else 0.02
    z = 4.0 * (lam - cut) / w
    if z > 40.0:
        return 0.0
    if z < -40.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


def _spec_integrate_interval(spec, l_lo, l_hi):
    if l_hi <= l_lo:
        return 0.0, 0.5 * (l_lo + l_hi)
    if spec is None:
        dl = l_hi - l_lo
        return dl, 0.5 * dl * (l_lo + l_hi)
    knots = [SPEC_MIN_UM + k * SPEC_DL_UM for k in range(SPEC_NSPEC + 1)]
    inv_dl = 1.0 / SPEC_DL_UM
    d = [p * inv_dl for p in spec]
    f_knots = [0.0] * (SPEC_NSPEC + 1)
    f_knots[0] = max(0.0, 1.5 * d[0] - 0.5 * d[1])
    for k in range(1, SPEC_NSPEC):
        f_knots[k] = 0.5 * (d[k - 1] + d[k])
    f_knots[SPEC_NSPEC] = max(0.0, 1.5 * d[SPEC_NSPEC - 1] - 0.5 * d[SPEC_NSPEC - 2])
    tot_ph = 0.0
    tot_mom = 0.0
    if l_lo < knots[0]:
        b = min(l_hi, knots[0])
        seg = b - l_lo
        ph = f_knots[0] * seg
        tot_ph += ph
        tot_mom += ph * 0.5 * (l_lo + b)
    for k in range(SPEC_NSPEC):
        a = max(l_lo, knots[k])
        b = min(l_hi, knots[k + 1])
        if b <= a:
            continue
        inv_seg = 1.0 / (knots[k + 1] - knots[k])
        fa = f_knots[k] + (f_knots[k + 1] - f_knots[k]) * ((a - knots[k]) * inv_seg)
        fb = f_knots[k] + (f_knots[k + 1] - f_knots[k]) * ((b - knots[k]) * inv_seg)
        seg = b - a
        ph = 0.5 * (fa + fb) * seg
        tot_ph += ph
        tot_mom += seg * (a * (2.0 * fa + fb) + b * (fa + 2.0 * fb)) / 6.0
    if l_hi > knots[SPEC_NSPEC]:
        a = max(l_lo, knots[SPEC_NSPEC])
        seg = l_hi - a
        ph = f_knots[SPEC_NSPEC] * seg
        tot_ph += ph
        tot_mom += ph * 0.5 * (a + l_hi)
    return tot_ph, tot_mom


def _sample_band_exact(spec, lam0, bw_frac, nlam, dt_s, qe):
    n = max(1, min(32, int(nlam)))
    bw = max(0.0, min(1.5, float(bw_frac)))
    scale = max(0.0, float(dt_s)) * max(0.0, min(1.0, float(qe)))
    if bw <= 1e-7:
        return 0.0, [lam0] * n, [1.0 / n] * n, lam0
    dlam = lam0 * bw
    l_min = max(0.05, lam0 - 0.5 * dlam)
    l_max = lam0 + 0.5 * dlam
    if l_max <= l_min + 1e-8:
        return 0.0, [lam0] * n, [1.0 / n] * n, lam0
    sub_dl = (l_max - l_min) / n
    raw_ph = []
    lam_c = []
    tot_ph = 0.0
    tot_mom = 0.0
    for c in range(n):
        a = l_min + c * sub_dl
        b = l_max if c == n - 1 else (a + sub_dl)
        ph_c, mom_c = _spec_integrate_interval(spec, a, b)
        raw_ph.append(ph_c)
        lam_c.append((mom_c / ph_c) if ph_c > 1e-30 else 0.5 * (a + b))
        tot_ph += ph_c
        tot_mom += mom_c
    if tot_ph > 1e-30:
        weights = [p / tot_ph for p in raw_ph]
        eff_lam = tot_mom / tot_ph
    else:
        weights = [1.0 / n] * n
        eff_lam = lam0
    return tot_ph * scale, lam_c, weights, eff_lam


def analyze_bench_chromaticity(bench_path):
    if not bench_path or not os.path.isfile(bench_path):
        return None
    bench = {
        "nwf": 256,
        "pup_diam": 0.9375,
        "pupil_geom": "",
        "tel_diam_m": 8.2,
        "cobs": 0.30,
        "nspider": 4,
        "spider_w": 0.012,
        "spider_deg": 45.0,
        "spider_offset": 0.0,
        "star_mag": 8.0,
        "star_teff": 9600.0,
        "tput_tel": 0.75,
        "master_hz": 2000.0,
        "out_beam": "b_pup",
        "atm_disp_enable": 0,
        "zenith_deg": 0.0,
        "disp_pa_deg": 0.0,
        "imr_mode": "pupil_track",
        "parallactic_rate_dps": 0.0,
        "site_alt_m": 4205.0,
        "atm_pressure_hpa": 615.0,
        "atm_temp_c": 2.0,
        "atm_rh_pct": 20.0,
        "atm_disp_ref_um": 1.65,
        "chrom_turb": 0,
        "chrom_lambdas": "0.65,0.75,1.22,1.65,1.85",
    }
    raw_bench_keys = set()
    nodes = []
    cur = None
    with open(bench_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                sec = line[1:-1].strip()
                if sec.lower() == "bench":
                    cur = ("bench", bench)
                elif "." in sec:
                    kind, nid = [t.strip() for t in sec.split(".", 1)]
                    nd = {"kind": kind.lower(), "id": nid}
                    nodes.append(nd)
                    cur = ("node", nd)
                else:
                    cur = None
                continue
            if cur is None or "=" not in line:
                continue
            k, v = [t.strip() for t in line.split("=", 1)]
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            cur[1][k] = v
            if cur[0] == "bench":
                raw_bench_keys.add(k)

    pgeom = str(bench.get("pupil_geom", "")).strip().lower()
    if pgeom == "subaru":
        subaru_defs = {
            "tel_diam_m": 7.95,
            "cobs": 0.307,
            "nspider": 4,
            "spider_w": 0.02314,
            "spider_deg": 51.75,
            "spider_offset": 0.08289,
        }
        for dk, dv in subaru_defs.items():
            if dk not in raw_bench_keys:
                bench[dk] = dv

    nwf_b = max(16, int(float(bench.get("nwf", 256))))
    pup_diam_b = float(bench.get("pup_diam", 0.9375))
    diam = float(bench.get("tel_diam_m", 8.2))
    obs = float(bench.get("cobs", bench.get("obs_frac", 0.30)))
    nspider = int(float(bench.get("nspider", 4)))
    spider_w = float(bench.get("spider_w", 0.012))
    spider_deg = float(bench.get("spider_deg", 45.0))
    spider_offset = float(bench.get("spider_offset", 0.0))
    mag = float(bench.get("star_mag", 8.0))
    teff = max(500.0, float(bench.get("star_teff", 9600.0)))
    tput = float(bench.get("tput_tel", bench.get("tel_tput", 0.75)))
    master_hz = max(1.0, float(bench.get("master_hz", bench.get("frame_rate", 2000.0))))
    oversample = max(1, int(float(bench.get("oversample", 1))))
    eff_master_hz = master_hz * oversample
    dt_outer_ms = 1000.0 / master_hz
    dt_sub_ms = 1000.0 / eff_master_hz
    dt_sub_us = 1.0e6 / eff_master_hz
    atm_interp = str(bench.get("atm_interp", "1")).lower() not in ("0", "off", "false")
    area = 0.25 * math.pi * diam * diam * (1.0 - obs * obs)
    f0_v = 1.0e11 * (10.0 ** (-0.4 * mag))
    base_flx = f0_v * area * tput * SPEC_DL_UM
    hc_k = 14387.77
    n_v = 1.0 / ((0.55**4) * math.expm1(hc_k / (0.55 * teff)))

    root_spec = []
    lam_bins = [_spec_bin_lambda(b) for b in range(SPEC_NSPEC)]
    for lam in lam_bins:
        x = hc_k / (lam * teff)
        rel = 0.0 if x > 80.0 else (1.0 / ((lam**4) * math.expm1(x))) / n_v
        root_spec.append(base_flx * rel)

    beams = {bench.get("out_beam", "b_pup"): root_spec}
    beam_nlam = {bench.get("out_beam", "b_pup"): 1}
    sensors = []
    dms = []
    adcs = []
    coros = []
    wfes = []

    for nd in nodes:
        kind = nd["kind"]
        in_b = nd.get("in", nd.get("in_beam", ""))
        sp_in = beams.get(in_b, root_spec)
        in_nl = beam_nlam.get(in_b, 1)
        if kind == "adc":
            adc_mode = str(nd.get("mode", "lut")).strip()
            deployed = adc_mode.lower() not in ("retracted", "off", "bypass", "0")
            tp_en = str(nd.get("tput_enable", "1")).strip().lower() not in ("0", "off", "false")
            tp_base = float(nd.get("tput_base", 0.96))
            out_b = nd.get("out", nd.get("out_beam", ""))
            if out_b:
                if deployed and tp_en:
                    sp_out = []
                    for b_i, lam in enumerate(lam_bins):
                        t_b = tp_base
                        if lam < 0.50:
                            f_r = (0.50 - lam) / 0.10
                            t_b *= 1.0 - 0.08 * f_r * f_r
                        elif lam > 2.10:
                            f_r = (lam - 2.10) / 0.30
                            t_b *= 1.0 - 0.06 * f_r * f_r
                        t_b = max(0.0, min(1.0, t_b))
                        sp_out.append(sp_in[b_i] * t_b)
                    beams[out_b] = sp_out
                else:
                    beams[out_b] = list(sp_in)
                beam_nlam[out_b] = in_nl
            adcs.append(
                {
                    "id": nd["id"],
                    "in_beam": in_b,
                    "out_beam": out_b,
                    "preset": str(nd.get("preset", "ao188")).strip(),
                    "mode": adc_mode,
                    "opt_band": str(nd.get("opt_band", "whole")).strip(),
                    "deployed": deployed,
                    "ideal_mech": str(nd.get("ideal_mech", "1")).strip().lower()
                    not in ("0", "off", "false"),
                    "tput_enable": tp_en,
                    "tput_base": tp_base,
                    "lut_scale_err": float(nd.get("lut_scale_err", 0.0)),
                    "lut_pa_err_deg": float(nd.get("lut_pa_err_deg", 0.0)),
                    "lut_p_err_hpa": float(nd.get("lut_p_err_hpa", 0.0)),
                    "lut_t_err_c": float(nd.get("lut_t_err_c", 0.0)),
                    "lut_use_nominal": str(nd.get("lut_use_nominal", "0")).strip().lower()
                    not in ("0", "off", "false"),
                    "angle1_deg": float(nd.get("angle1_deg", -90.0)),
                    "angle2_deg": float(nd.get("angle2_deg", 90.0)),
                    "manual_use_psi": str(nd.get("manual_use_psi", "0")).strip().lower()
                    not in ("0", "off", "false"),
                    "manual_psi_deg": float(nd.get("manual_psi_deg", 0.0)),
                    "in_cmd": str(nd.get("in_cmd", "")).strip(),
                    "out_state": str(nd.get("out_state", "")).strip(),
                }
            )
        elif kind in ("dm", "ttm", "wfe", "static_wfe"):
            tp = float(nd.get("tput", 0.98))
            out_b = nd.get("out", nd.get("out_beam", ""))
            if out_b:
                beams[out_b] = [p * tp for p in sp_in]
                beam_nlam[out_b] = in_nl
            if kind in ("dm", "ttm"):
                del_us = float(nd.get("delay_us", 0.0))
                tau_us = float(nd.get("tau_us", 0.0))
                _dm_map = {"instant": 0, "rc": 1, "osc": 2, "plate": 3}
                _raw_dm = str(nd.get("dyn_mode", 0)).strip().strip('"').lower()
                _dyn_m = _dm_map.get(_raw_dm, int(_raw_dm) if _raw_dm.isdigit() else 0)
                dms.append(
                    {
                        "id": nd["id"],
                        "kind": kind,
                        "nact_x": int(nd.get("nact_x", 1)),
                        "nact_y": int(nd.get("nact_y", 1)),
                        "delay_us": del_us,
                        "delay_subticks": del_us / dt_sub_us if dt_sub_us > 0 else 0.0,
                        "tau_us": tau_us,
                        "dyn_mode": _dyn_m,
                    }
                )
            else:
                defoc_nm = float(
                    nd.get("defocus_nm", float(nd.get("defocus_m", 0.0)) * 1.0e9)
                )
                wfes.append(
                    {
                        "id": nd["id"],
                        "in_beam": in_b,
                        "out_beam": out_b,
                        "rms_nm": float(nd.get("rms_nm", 0.0)),
                        "defocus_nm": defoc_nm,
                        "tput": tp,
                    }
                )
        elif kind == "splitter":
            mode = nd.get("mode", "dichroic_lp").lower()
            cut = float(nd.get("lambda_cut", 0.95))
            bw_sp = float(nd.get("band_width", 0.25))
            roll = float(nd.get("roll_um", 0.03))
            er = float(nd.get("eff_refl", 0.95))
            et = float(nd.get("eff_trans", 0.95))
            rg = float(nd.get("r_gray", 0.50))
            tg = float(nd.get("t_gray", 0.50))
            sp_r, sp_t = [], []
            for b, lam in enumerate(lam_bins):
                if mode in ("gray", "0"):
                    r, t = max(0.0, rg), max(0.0, tg)
                elif mode in ("dichroic_lp", "lp", "1"):
                    s = _smooth_step_lo(lam, cut, roll)
                    r, t = er * s, et * (1.0 - s)
                elif mode in ("dichroic_sp", "sp", "2"):
                    s = _smooth_step_lo(lam, cut, roll)
                    r, t = er * (1.0 - s), et * s
                else:
                    hw = 0.5 * max(0.01, bw_sp)
                    bp = (1.0 - _smooth_step_lo(lam, cut - hw, roll)) * _smooth_step_lo(
                        lam, cut + hw, roll
                    )
                    r, t = er * bp, et * (1.0 - bp)
                if r + t > 1.0:
                    r, t = r / (r + t), t / (r + t)
                sp_r.append(r * sp_in[b])
                sp_t.append(t * sp_in[b])
            if nd.get("out_refl"):
                beams[nd["out_refl"]] = sp_r
                beam_nlam[nd["out_refl"]] = in_nl
            if nd.get("out_trans"):
                beams[nd["out_trans"]] = sp_t
                beam_nlam[nd["out_trans"]] = in_nl
        elif kind == "coro":
            tp = float(nd.get("tput", 0.92))
            bw_c = float(nd.get("bw_frac", 0.0))
            nl_c = int(nd.get("nlambda", 0))
            eff_c = nl_c if nl_c >= 1 else (in_nl if in_nl > 1 else (2 if bw_c > 1e-6 else 1))
            out_b = nd.get("out", nd.get("out_beam", ""))
            if out_b:
                beams[out_b] = [p * tp for p in sp_in]
                beam_nlam[out_b] = eff_c
            lo_b = nd.get("out_lowfs", "")
            refl = float(nd.get("lowfs_refl", 0.95))
            if lo_b:
                beams[lo_b] = [p * tp for p in sp_in]
                beam_nlam[lo_b] = eff_c
            coro_mode = str(nd.get("mode", nd.get("type", "lyot_spot"))).strip().lower()
            lam_c_val = float(nd.get("lambda_um", 1.65))
            fpm_preset = str(nd.get("fpm_preset", "")).strip().lower()
            _ips_presets = {
                "scexao_ips_170": (170.0, 7.37),
                "scexao_ips_200": (200.0, 8.14),
                "scexao_ips_240": (240.0, 10.14),
                "scexao_ips_290": (290.0, 12.06),
            }
            def_diam, def_ch = _ips_presets.get(fpm_preset, (170.0, 7.37))
            fpm_f_num = float(nd.get("fpm_f_num", 28.33))
            fpm_diam_um = float(nd.get("fpm_diam_um", def_diam))
            fpm_cone_h_um = float(nd.get("fpm_cone_h_um", def_ch))
            fpm_ped_h_um = float(nd.get("fpm_ped_h_um", 6.0))
            fpm_apex_rad_um = float(nd.get("fpm_apex_rad_um", 1.0))
            fpm_rough_nm = float(nd.get("fpm_rough_nm", 7.5))
            fpm_mat = str(nd.get("fpm_mat", "IP-S")).strip()
            if coro_mode in ("cone_pedestal", "cone", "axicon", "6"):
                coro_mode = "cone_pedestal"
                spot_r_ld = (0.5 * fpm_diam_um) / max(fpm_f_num * lam_c_val, 1e-6)
            else:
                spot_r_ld = float(nd.get("fpm_rad_ld", nd.get("spot_radius_ld", 3.0)))
            coros.append(
                {
                    "id": nd["id"],
                    "type": coro_mode,
                    "in_beam": in_b,
                    "out_beam": out_b,
                    "out_lowfs": lo_b,
                    "out_pre_lyot": nd.get("out_pre_lyot", ""),
                    "out_pre_lyot_long": nd.get("out_pre_lyot_long", ""),
                    "lambda_um": lam_c_val,
                    "bw_frac": bw_c,
                    "nlambda": eff_c,
                    "spot_radius_ld": spot_r_ld,
                    "spot_trans": float(nd.get("fpm_amp", nd.get("spot_trans", 0.0))),
                    "fpm_preset": fpm_preset,
                    "fpm_mat": fpm_mat,
                    "fpm_f_num": fpm_f_num,
                    "fpm_diam_um": fpm_diam_um,
                    "fpm_cone_h_um": fpm_cone_h_um,
                    "fpm_ped_h_um": fpm_ped_h_um,
                    "fpm_apex_rad_um": fpm_apex_rad_um,
                    "fpm_rough_nm": fpm_rough_nm,
                    "lyot_outer": float(nd.get("lyot_outer", 0.85)),
                    "lyot_obs": float(nd.get("lyot_obs", 0.36)),
                    "lyot_nspider": int(float(nd.get("lyot_nspider", nspider))),
                    "lyot_spider_w": float(nd.get("lyot_spider_w", 0.025)),
                    "lyot_spider_deg": float(nd.get("lyot_spider_deg", spider_deg)),
                    "lyot_spider_offset": float(
                        nd.get("lyot_spider_offset", spider_offset)
                    ),
                    "lowfs_mode": nd.get("lowfs_mode", "none"),
                    "lowfs_pup_diam": float(nd.get("lowfs_pup_diam", 1.0)),
                    "lowfs_refl": refl,
                    "tput": tp,
                }
            )
        elif kind in ("pyrwfs", "shwfs", "zwfs", "fpcam", "fpwfs"):
            is_fpcam_like = kind in ("fpcam", "fpwfs")
            is_wfs = (kind != "fpcam") or (
                str(nd.get("is_wfs", "0")).lower() not in ("0", "off", "false")
            )
            def_lam = 1.65 if is_fpcam_like else 0.75
            def_bw = 0.18 if is_fpcam_like else 0.20
            def_qe = 0.85 if is_fpcam_like else 0.80
            lam0 = float(nd.get("lambda_um", def_lam))
            if "dlambda_um" in nd:
                bw_f = max(0.0, float(nd["dlambda_um"])) / max(0.05, lam0)
            else:
                bw_f = float(nd.get("bw_frac", def_bw))
            cfg_nl = int(nd.get("nlambda", 0))
            eff_nl = (
                max(1, min(32, cfg_nl))
                if cfg_nl >= 1
                else (2 if bw_f > 1e-6 else 1)
            )
            qe = float(nd.get("qe", def_qe))
            rate_hz = float(nd.get("rate_hz", 0.0))
            navg = max(1, int(nd.get("navg", 1)))
            eff_hz = rate_hz if rate_hz > 0.1 else (master_hz / navg)
            navg_sub = (
                max(1, int(round(eff_master_hz / eff_hz)))
                if rate_hz > 0.1
                else (navg * oversample)
            )
            sim_hz_cfg = float(nd.get("sim_hz", 0.0))
            sub_stride_cfg = int(nd.get("subframe_stride", 0))
            if sim_hz_cfg > 0.1:
                stride_sub = max(1, int(round(eff_master_hz / sim_hz_cfg)))
            elif sub_stride_cfg >= 1:
                stride_sub = sub_stride_cfg
            elif is_fpcam_like and (not is_wfs) and oversample > 1:
                stride_sub = oversample
            else:
                stride_sub = 1
            stride_sub = min(stride_sub, navg_sub)
            if sub_stride_cfg == 0 and sim_hz_cfg <= 0.1:
                while stride_sub > 1 and (navg_sub % stride_sub) != 0:
                    stride_sub -= 1
            evals_per_fr = max(1, navg_sub // stride_sub)
            dt_exp = 1.0 / eff_hz
            use_bf = str(nd.get("use_beam_flux", "1")).lower() not in ("0", "off", "false")
            flx, c_lam, c_w, eff_lam = _sample_band_exact(
                sp_in if use_bf else None, lam0, bw_f, eff_nl, dt_exp, qe
            )
            if not use_bf:
                flx = float(nd.get("flux_ph", 1.0e5))
            dlam = lam0 * bw_f
            ncam = (
                int(nd.get("n_sub", 16)) * int(nd.get("pix_per_sub", 8))
                if kind == "shwfs"
                else int(nd.get("ncam", 128 if is_fpcam_like else 64))
            )
            s_entry = {
                    "id": nd["id"],
                    "kind": "fpwfs" if (is_fpcam_like and is_wfs) else kind,
                    "is_wfs": is_wfs,
                    "in_beam": in_b,
                    "out_cam": nd.get("out_cam", ""),
                    "ncam": ncam,
                    "pixscale_ld": float(nd.get("pixscale_ld", 2.5)),
                    "lambda0_um": lam0,
                    "bw_frac": bw_f,
                    "dlambda_um": dlam,
                    "lambda_min_um": max(0.05, lam0 - 0.5 * dlam),
                    "lambda_max_um": lam0 + 0.5 * dlam,
                    "eff_nlam": eff_nl,
                    "eff_lambda_um": eff_lam,
                    "chan_lam_um": c_lam,
                    "chan_weight": c_w,
                    "focal_scale_lam0_over_lam": [lam0 / lc for lc in c_lam],
                    "rate_hz": eff_hz,
                    "navg_subticks": navg_sub,
                    "stride_subticks": stride_sub,
                    "evals_per_frame": evals_per_fr,
                    "qe": qe,
                    "flux_ph_per_frame": flx,
                }
            if kind == "pyrwfs":
                s_entry["mod_rad"] = float(nd.get("mod_rad", 0.0))
                s_entry["chrom_sep"] = float(nd.get("chrom_sep", 0.0))
            sensors.append(s_entry)

    beam_out = {}
    for bname, sp in beams.items():
        tot = float(sum(sp))
        mean_l = (
            float(sum(p * lam_bins[i] for i, p in enumerate(sp)) / tot) if tot > 0.0 else 0.0
        )
        beam_out[bname] = {
            "total_ph_s": tot,
            "mean_lambda_um": mean_l,
            "ph_s_per_um": [p / SPEC_DL_UM for p in sp],
        }

    pup_diam_pix = pup_diam_b * nwf_b
    atm_disp_en = str(bench.get("atm_disp_enable", "0")).strip().lower() not in (
        "0",
        "off",
        "false",
    )
    zen_deg = float(bench.get("zenith_deg", bench.get("zenith_angle_deg", 0.0)))
    if "atm_disp_enable" not in raw_bench_keys and zen_deg > 1e-6:
        atm_disp_en = True
    chrom_turb_en = str(bench.get("chrom_turb", "0")).strip().lower() not in (
        "0",
        "off",
        "false",
    )
    atm_info = {
        "atm_disp_enable": atm_disp_en,
        "zenith_deg": zen_deg,
        "disp_pa_deg": float(
            bench.get("disp_pa_deg", bench.get("parallactic_angle_deg", 0.0))
        ),
        "imr_mode": str(bench.get("imr_mode", "pupil_track")).strip(),
        "parallactic_rate_dps": float(bench.get("parallactic_rate_dps", 0.0)),
        "site_alt_m": float(bench.get("site_alt_m", 4205.0)),
        "pressure_hpa": float(bench.get("atm_pressure_hpa", 615.0)),
        "temp_c": float(bench.get("atm_temp_c", 2.0)),
        "rh_pct": float(bench.get("atm_rh_pct", 20.0)),
        "ref_lam_um": float(bench.get("atm_disp_ref_um", 1.65)),
        "chrom_turb": chrom_turb_en,
        "chrom_lambdas": str(bench.get("chrom_lambdas", "0.65,0.75,1.22,1.65,1.85")).strip(),
    }
    return {
        "bench": {
            "name": str(bench.get("name", "")),
            "pupil_geom": pgeom or "circular",
            "nwf": nwf_b,
            "pup_diam": pup_diam_b,
            "pup_diam_pix": pup_diam_pix,
            "tel_diam_m": diam,
            "cobs": obs,
            "nspider": nspider,
            "spider_w": spider_w,
            "spider_deg": spider_deg,
            "spider_offset": spider_offset,
            "tput_tel": tput,
            "star_mag": mag,
            "star_teff": teff,
            "pupil_scale_m_pix": diam / max(pup_diam_pix, 1.0),
        },
        "atmosphere": atm_info,
        "adcs": adcs,
        "coros": coros,
        "wfes": wfes,
        "lambda_bins_um": lam_bins,
        "spec_dl_um": SPEC_DL_UM,
        "timing": {
            "outer_master_hz": master_hz,
            "outer_dt_ms": dt_outer_ms,
            "oversample": oversample,
            "internal_bench_hz": eff_master_hz,
            "internal_dt_ms": dt_sub_ms,
            "internal_dt_us": dt_sub_us,
            "atm_interp": atm_interp,
            "dms": dms,
        },
        "beams": beam_out,
        "sensors": sensors,
    }


def _air_n_minus_1_ciddor(lam_um, pressure_hpa=615.0, temp_c=2.0, rh_pct=20.0):
    """Ciddor (1996, Appl. Opt. 35, 1566) moist-air refractivity matching cacaosim_disp.c."""
    lam = max(0.20, float(lam_um))
    if pressure_hpa <= 0.0:
        return 0.0
    sigma2 = 1.0 / (lam * lam)
    t_k = max(150.0, float(temp_c) + 273.15)
    p_pa = float(pressure_hpa) * 100.0
    xc = 415.0
    n_as_m1 = (5792105.0 / (238.0185 - sigma2) + 167917.0 / (57.362 - sigma2)) * 1.0e-8
    n_ax_m1 = n_as_m1 * (1.0 + 0.534e-6 * (xc - 450.0))
    n_ws_m1 = (
        1.022
        * (295.235 + sigma2 * (2.6422 + sigma2 * (-0.032380 + sigma2 * 0.004028)))
        * 1.0e-8
    )
    rh = max(0.0, min(100.0, float(rh_pct)))
    svp = math.exp(
        1.2378847e-5 * t_k * t_k - 1.9121316e-2 * t_k + 33.93711047 - 6.3431645e3 / t_k
    )
    f_enh = 1.00062 + 3.14e-8 * p_pa + 5.6e-7 * temp_c * temp_c
    p_v = min(p_pa, (rh * 0.01) * f_enh * svp)
    x_w = p_v / p_pa
    pt = p_pa / t_k
    z_c = (
        1.0
        - pt
        * (
            1.58123e-6
            - 2.9331e-8 * temp_c
            + 1.1043e-10 * temp_c * temp_c
            + (5.707e-6 - 2.051e-8 * temp_c) * x_w
            + (1.9898e-4 - 2.376e-6 * temp_c) * x_w * x_w
        )
        + pt * pt * (1.83e-11 - 0.765e-8 * x_w * x_w)
    )
    r_gas = 8.314510
    m_a = 1.0e-3 * (28.9635 + 12.011e-6 * (xc - 400.0))
    m_w = 0.018015
    rho_axs = (101325.0 * m_a) / (0.9995922115 * r_gas * 288.15)
    rho_ws = (1333.0 * m_w) / (0.999621 * r_gas * 293.15)
    rho_a = ((p_pa * m_a) / (z_c * r_gas * t_k)) * (1.0 - x_w)
    rho_w = ((p_pa * m_w) / (z_c * r_gas * t_k)) * x_w
    return (rho_a / rho_axs) * n_ax_m1 + (rho_w / rho_ws) * n_ws_m1


def _atm_disp_mas(
    lam_um, z_deg, pressure_hpa=615.0, temp_c=2.0, rh_pct=20.0, ref_lam_um=1.65
):
    """Maunakea spherical-atmosphere differential dispersion [mas] relative to ref_lam_um."""
    if z_deg <= 1e-6:
        return 0.0
    tz = math.tan(math.radians(min(80.0, float(z_deg))))
    fac = tz * (1.0 - 0.001254 * (1.0 + tz * tz))
    dn = _air_n_minus_1_ciddor(lam_um, pressure_hpa, temp_c, rh_pct) - _air_n_minus_1_ciddor(
        ref_lam_um, pressure_hpa, temp_c, rh_pct
    )
    return dn * fac * RAD2MAS


def _egner_dmax_mas(lam_um, preset="ao188"):
    """AO188 ADC max differential dispersion D_max(lam)-D_max(0.70) [mas] (Egner 2009)."""
    lam = max(0.40, min(2.40, float(lam_um)))
    if str(preset).lower() in ("ao188_nominal", "nominal"):
        c = (336.8307, 13.2420, 2.9890, -2.1854)
    else:
        c = (317.5423, 15.9328, -2.6620, -1.8637)
    l2 = lam * lam
    l02 = 0.49
    il2 = 1.0 / l2
    il02 = 1.0 / l02
    return (
        c[0] * (il2 - il02)
        + c[1] * (il2 * il2 - il02 * il02)
        + c[2] * (l2 - l02)
        + c[3] * (l2 * l2 - l02 * l02)
    )


def _solve_ao188_lut_angles(
    z_deg,
    pa_deg,
    p_hpa,
    t_c,
    rh_pct,
    ref_lam_um,
    preset="ao188",
    opt_band="whole",
    lut_scale_err=0.0,
    lut_pa_err_deg=0.0,
    lut_p_err_hpa=0.0,
    lut_t_err_c=0.0,
    lut_use_nominal=False,
):
    """Solve optimal Egner (2009) 5-wavelength [1,1,2,1,1] RMS LUT angles (th1, th2, psi)."""
    eff_pa = float(pa_deg) + float(lut_pa_err_deg)
    if z_deg <= 1e-6:
        return eff_pa - 90.0, eff_pa + 90.0, 0.0
    w5 = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)
    ob = str(opt_band).strip().lower()
    if ob in ("whole", "broadband", "all"):
        band_grids = [
            (0.997, 1.015, 1.033, 1.051, 1.070),
            (1.170, 1.210, 1.250, 1.290, 1.330),
            (1.480, 1.555, 1.630, 1.705, 1.780),
            (1.480, 1.685, 1.890, 2.095, 2.300),
            (1.945, 2.033, 2.120, 2.208, 2.295),
            (2.030, 2.115, 2.200, 2.285, 2.370),
            (0.450, 0.563, 0.700, 0.813, 0.900),
        ]
    elif ob in ("vis", "apd", "apds"):
        band_grids = [(0.450, 0.563, 0.700, 0.813, 0.900)]
    else:
        rng_map = {
            "h": (1.500, 1.780),
            "h-band": (1.500, 1.780),
            "j": (1.175, 1.345),
            "j-band": (1.175, 1.345),
            "z": (0.970, 1.070),
            "kp": (1.985, 2.295),
            "k'": (1.985, 2.295),
            "k": (2.030, 2.370),
        }
        l0, l1 = rng_map.get(ob, (1.500, 1.780))
        band_grids = [tuple(l0 + (l1 - l0) * (i / 4.0) for i in range(5))]

    lut_preset = "ao188_nominal" if (lut_use_nominal and preset == "ao188") else preset
    num_cov = 0.0
    den_var = 0.0
    for grid in band_grids:
        a_v = [
            _atm_disp_mas(
                l_u, z_deg, p_hpa + lut_p_err_hpa, t_c + lut_t_err_c, rh_pct, ref_lam_um
            )
            for l_u in grid
        ]
        d_v = [_egner_dmax_mas(l_u, lut_preset) for l_u in grid]
        ma = sum(w * a for w, a in zip(w5, a_v))
        md = sum(w * d for w, d in zip(w5, d_v))
        for w, a, d in zip(w5, a_v, d_v):
            num_cov += w * (a - ma) * (d - md)
            den_var += w * (d - md) * (d - md)
    s_opt = (num_cov / den_var) if den_var > 1e-30 else 0.0
    s_opt = max(-1.0, min(1.0, s_opt * (1.0 + float(lut_scale_err))))
    psi = math.degrees(math.asin(s_opt))
    return eff_pa - 90.0 + psi, eff_pa + 90.0 - psi, psi


def analyze_adc_and_dispersion(out_dir, chrom_info, tel_diam_m=TEL_DIAM_M):
    """Compile Maunakea atmospheric dispersion, chromatic shear, and AO188 ADC telemetry."""
    atm_c = (chrom_info or {}).get("atmosphere") or {}
    adcs = (chrom_info or {}).get("adcs") or []
    adc0 = adcs[0] if adcs else None

    meta_p = os.path.join(out_dir, "adc_meta.json")
    meta = None
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            meta = None

    z_deg = float(
        (meta or {}).get("zenith_deg", atm_c.get("zenith_deg", 0.0))
    )
    atm_en = bool(atm_c.get("atm_disp_enable", z_deg > 1e-6))
    if meta is None and adc0 is None and (not atm_en or z_deg <= 1e-6):
        return None

    pa_deg = float((meta or {}).get("disp_pa_deg", atm_c.get("disp_pa_deg", 0.0)))
    imr_mode = str((meta or {}).get("imr_mode", atm_c.get("imr_mode", "pupil_track")))
    prate = float(
        (meta or {}).get("parallactic_rate_dps", atm_c.get("parallactic_rate_dps", 0.0))
    )
    site_alt = float(atm_c.get("site_alt_m", 4205.0))
    p_hpa = float(atm_c.get("pressure_hpa", 615.0))
    t_c = float(atm_c.get("temp_c", 2.0))
    rh_pct = float(atm_c.get("rh_pct", 20.0))
    ref_lam = float(atm_c.get("ref_lam_um", 1.65))
    chrom_turb = bool(
        int((meta or {}).get("chrom_turb", 1 if atm_c.get("chrom_turb") else 0))
    )
    chrom_lams = str(
        (meta or {}).get("chrom_lambdas", atm_c.get("chrom_lambdas", "0.65,0.75,1.22,1.65,1.85"))
    )

    adc_id = adc0["id"] if adc0 else "ao188"
    preset = str((meta or {}).get("preset", (adc0 or {}).get("preset", "ao188")))
    mode = str((meta or {}).get("mode", (adc0 or {}).get("mode", "retracted")))
    opt_band = str((meta or {}).get("opt_band", (adc0 or {}).get("opt_band", "whole")))
    mech = str(
        (meta or {}).get(
            "mech", "ideal" if (adc0 or {}).get("ideal_mech", True) else "realistic"
        )
    )
    lut_sc_err = float(
        (meta or {}).get("lut_scale_err", (adc0 or {}).get("lut_scale_err", 0.0))
    )
    lut_pa_err = float(
        (meta or {}).get("lut_pa_err_deg", (adc0 or {}).get("lut_pa_err_deg", 0.0))
    )
    lut_p_err = float((adc0 or {}).get("lut_p_err_hpa", 0.0))
    lut_t_err = float((adc0 or {}).get("lut_t_err_c", 0.0))
    lut_nom = bool((adc0 or {}).get("lut_use_nominal", False))
    tput_base = float((adc0 or {}).get("tput_base", 0.96))

    st_raw = (meta or {}).get("state") if isinstance((meta or {}).get("state"), dict) else None
    if st_raw is not None:
        th1 = float(st_raw.get("theta1_deg", -90.0))
        th2 = float(st_raw.get("theta2_deg", 90.0))
        psi = float(st_raw.get("psi_deg", 0.0))
        pa_live = float(st_raw.get("pa_deg", pa_deg))
        z_live = float(st_raw.get("zenith_deg", z_deg))
        deployed = bool(int(st_raw.get("deployed", 0)))
    else:
        deployed = (adc0 is not None) and (
            mode.lower() not in ("retracted", "off", "bypass", "0")
        )
        pa_live = pa_deg
        z_live = z_deg
        if not deployed:
            th1, th2, psi = pa_deg - 90.0, pa_deg + 90.0, 0.0
        elif mode.lower() == "manual":
            if (adc0 or {}).get("manual_use_psi", False):
                psi = float((adc0 or {}).get("manual_psi_deg", 0.0))
                th1 = pa_deg - 90.0 + psi
                th2 = pa_deg + 90.0 - psi
            else:
                th1 = float((adc0 or {}).get("angle1_deg", -90.0))
                th2 = float((adc0 or {}).get("angle2_deg", 90.0))
                psi = 0.5 * (((th1 - th2 + 180.0) + 180.0) % 360.0 - 180.0)
        else:
            th1, th2, psi = _solve_ao188_lut_angles(
                z_deg,
                pa_deg,
                p_hpa,
                t_c,
                rh_pct,
                ref_lam,
                preset=preset,
                opt_band=opt_band,
                lut_scale_err=lut_sc_err,
                lut_pa_err_deg=lut_pa_err,
                lut_p_err_hpa=lut_p_err,
                lut_t_err_c=lut_t_err,
                lut_use_nominal=lut_nom,
            )

    r_pa = math.radians(pa_live)
    ex, ey = math.sin(r_pa), math.cos(r_pa)
    px, py = math.cos(r_pa), -math.sin(r_pa)
    r1, r2 = math.radians(th1), math.radians(th2)
    vx = 0.5 * (math.sin(r1) + math.sin(r2))
    vy = 0.5 * (math.cos(r1) + math.cos(r2))

    def _eval_vec(lam_u):
        a_m = _atm_disp_mas(lam_u, z_live, p_hpa, t_c, rh_pct, ref_lam) if atm_en else 0.0
        ax, ay = a_m * ex, a_m * ey
        if deployed:
            dm = _egner_dmax_mas(lam_u, preset)
            dx, dy = -dm * vx, -dm * vy
        else:
            dx, dy = 0.0, 0.0
        return ax, ay, dx, dy

    # Anchor ADC display curve at ref_lam_um so differential residual crosses 0 at ref_lam_um
    _, _, dx0, dy0 = _eval_vec(ref_lam)
    lam_grid = np.linspace(0.45, 2.40, 80)
    c_atm, c_adc, c_res_par, c_res_perp = [], [], [], []
    for l_u in lam_grid:
        ax, ay, dx, dy = _eval_vec(float(l_u))
        dx_r, dy_r = dx - dx0, dy - dy0
        rx, ry = ax + dx_r, ay + dy_r
        c_atm.append(round(ax * ex + ay * ey, 4))
        c_adc.append(round(dx_r * ex + dy_r * ey, 4))
        c_res_par.append(round(rx * ex + ry * ey, 4))
        c_res_perp.append(round(rx * px + ry * py, 4))

    def _span_2d(l0, l1, use_adc=True):
        pts = []
        for k in range(33):
            lu = l0 + (l1 - l0) * (k / 32.0)
            ax, ay, dx, dy = _eval_vec(lu)
            pts.append((ax + (dx if use_adc else 0.0), ay + (dy if use_adc else 0.0)))
        mx = 0.0
        for i in range(len(pts)):
            xi, yi = pts[i]
            for j in range(i + 1, len(pts)):
                d = math.hypot(xi - pts[j][0], yi - pts[j][1])
                if d > mx:
                    mx = d
        return mx

    def _shift_2d(l0, l1, use_adc=True):
        ax0, ay0, dx0_, dy0_ = _eval_vec(l0)
        ax1, ay1, dx1_, dy1_ = _eval_vec(l1)
        x0 = ax0 + (dx0_ if use_adc else 0.0)
        y0 = ay0 + (dy0_ if use_adc else 0.0)
        x1 = ax1 + (dx1_ if use_adc else 0.0)
        y1 = ay1 + (dy1_ if use_adc else 0.0)
        return math.hypot(x0 - x1, y0 - y1)

    band_specs = [
        ("vis", "Visible I (0.675-0.825 um)", 0.675, 0.825, 0.75, False),
        ("j", "NIR J (1.130-1.310 um)", 1.130, 1.310, 1.22, False),
        ("h", "NIR H (1.500-1.780 um)", 1.500, 1.780, 1.65, False),
        ("k", "NIR K (2.030-2.370 um)", 2.030, 2.370, 2.20, False),
        ("broadband", "Broadband (0.500-2.200 um)", 0.500, 2.200, 1.22, False),
        ("vis_to_h", "Vis-H Shift (0.75 vs 1.65 um)", 0.750, 1.650, 0.75, True),
    ]
    bands_out = {}
    for bk, blab, l0, l1, lref, is_shift in band_specs:
        atm_v = _shift_2d(l0, l1, False) if is_shift else _span_2d(l0, l1, False)
        res_v = _shift_2d(l0, l1, True) if is_shift else _span_2d(l0, l1, True)
        ld_mas = (lref * 1.0e-6 / max(tel_diam_m, 0.1)) * RAD2MAS
        supp = (atm_v / res_v) if res_v > 1e-4 else (float("inf") if atm_v > 1e-4 else 1.0)
        bands_out[bk] = {
            "label": blab,
            "lam_min_um": l0,
            "lam_max_um": l1,
            "ld_mas": round(ld_mas, 3),
            "atm_mas": round(atm_v, 3),
            "res_mas": round(res_v, 3),
            "atm_ld": round(atm_v / ld_mas, 3),
            "res_ld": round(res_v / ld_mas, 3),
            "suppression_factor": round(min(supp, 9999.0), 2),
        }

    # Maunakea 7-layer chromatic atmospheric turbulence ray shear between 0.75 um and 1.65 um
    dn_vh = abs(
        _air_n_minus_1_ciddor(0.75, p_hpa, t_c, rh_pct)
        - _air_n_minus_1_ciddor(1.65, p_hpa, t_c, rh_pct)
    )
    zr = math.radians(min(80.0, z_live))
    geom_z = math.tan(zr) / max(math.cos(zr), 0.1)
    mk_h_km = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
    mk_w = [0.52, 0.15, 0.08, 0.06, 0.08, 0.07, 0.04]
    shear_cm = [round(h * 1.0e5 * dn_vh * geom_z, 3) for h in mk_h_km]
    h_eff_cm = round(sum(w * s for w, s in zip(mk_w, shear_cm)), 3)

    return {
        "config": {
            "atm_disp_enable": atm_en,
            "zenith_deg": round(z_live, 3),
            "disp_pa_deg": round(pa_live, 3),
            "imr_mode": imr_mode,
            "parallactic_rate_dps": round(prate, 5),
            "site_alt_m": round(site_alt, 1),
            "pressure_hpa": round(p_hpa, 2),
            "temp_c": round(t_c, 2),
            "rh_pct": round(rh_pct, 1),
            "ref_lam_um": round(ref_lam, 3),
            "chrom_turb": chrom_turb,
            "chrom_lambdas": chrom_lams,
            "adc_id": adc_id,
            "preset": preset,
            "mode": mode,
            "opt_band": opt_band,
            "mech": mech,
            "lut_scale_err": round(lut_sc_err, 5),
            "lut_pa_err_deg": round(lut_pa_err, 4),
            "tput_base": round(tput_base, 4),
            "deployed": deployed,
        },
        "state": {
            "theta1_deg": round(th1, 3),
            "theta2_deg": round(th2, 3),
            "psi_deg": round(psi, 3),
            "pa_deg": round(pa_live, 3),
            "zenith_deg": round(z_live, 3),
            "deployed": int(deployed),
            "res_vis_mas": round(
                float(st_raw["res_vis_mas"]) if st_raw else bands_out["vis"]["res_mas"], 3
            ),
            "res_j_mas": round(
                float(st_raw["res_j_mas"]) if st_raw else bands_out["j"]["res_mas"], 3
            ),
            "res_h_mas": round(
                float(st_raw["res_h_mas"]) if st_raw else bands_out["h"]["res_mas"], 3
            ),
            "res_vis_h_mas": round(
                float(st_raw.get("res_vis_h_mas", st_raw.get("atm_vis_h_mas", 0.0)))
                if st_raw
                else bands_out["vis_to_h"]["res_mas"],
                3,
            ),
        },
        "bands": bands_out,
        "chrom_shear": {
            "enabled": chrom_turb,
            "lambdas_um": chrom_lams,
            "dn_075_165": round(dn_vh, 9),
            "layers_km": mk_h_km,
            "shear_075_165_cm": shear_cm,
            "max_layer_shear_cm": max(shear_cm) if shear_cm else 0.0,
            "cn2_weighted_shear_cm": h_eff_cm,
        },
        "curves": {
            "lambda_um": [round(float(x), 4) for x in lam_grid],
            "atm_mas": c_atm,
            "adc_mas": c_adc,
            "res_par_mas": c_res_par,
            "res_perp_mas": c_res_perp,
        },
        "vis_pyrwfs_ttm": (meta or {}).get("vis_pyrwfs_ttm"),
    }


