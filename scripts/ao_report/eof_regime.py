# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""EOF/MEM (exponential Gram memory) & EOF/REG (multi-regime cluster library) analysis and plotting."""

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from astropy.io import fits

CLUSTER_PALETTE = [
    "#2563eb",  # k=0 blue
    "#ea580c",  # k=1 orange
    "#16a34a",  # k=2 green
    "#9333ea",  # k=3 purple
    "#0891b2",  # k=4 cyan
    "#dc2626",  # k=5 red
    "#ca8a04",  # k=6 amber
    "#db2777",  # k=7 pink
    "#4f46e5",  # k=8 indigo
    "#0d9488",  # k=9 teal
    "#65a30d",  # k=10 lime
    "#c026d3",  # k=11 fuchsia
    "#0284c7",  # k=12 sky
    "#e11d48",  # k=13 rose
    "#d97706",  # k=14 yellow-orange
    "#64748b",  # k=15 slate
]

REGIME_COLORS = {
    "R0": "#2563eb",
    "R1": "#ea580c",
    "R2": "#16a34a",
    "R3": "#9333ea",
    "R4": "#0891b2",
    "R5": "#dc2626",
}

REGIME_TINTS = {
    "R0": "#dbeafe",
    "R1": "#ffedd5",
    "R2": "#dcfce7",
    "R3": "#f3e8ff",
    "R4": "#cffafe",
    "R5": "#fee2e2",
}

DESC_META_ACT = {
    "mode": "wind_act_shift",
    "label": "Actuator-Crossing Wind Shift (v·τ/d_act) + 0.1·ln(RMS_mid)",
    "dims": [
        {"key": "d0", "name": "dx_act", "label": "Wind Shift Δx_act", "unit": "act"},
        {"key": "d1", "name": "dy_act", "label": "Wind Shift Δy_act", "unit": "act"},
        {"key": "d2", "name": "dstd_act", "label": "Shear Shift σ_act", "unit": "act"},
        {"key": "d3", "name": "log_rms_mid", "label": "0.1·ln(RMS_mid)", "unit": "log"},
    ],
}

DESC_META = {
    1: {
        "mode": "wind_seeing",
        "label": "Wind Vector + Shear + Mid-Order Seeing Proxy",
        "dims": [
            {"key": "d0", "name": "vbar_x", "label": "Mean Wind Vx", "unit": "m/s"},
            {"key": "d1", "name": "vbar_y", "label": "Mean Wind Vy", "unit": "m/s"},
            {"key": "d2", "name": "v_std", "label": "Wind Shear σ_v", "unit": "m/s"},
            {"key": "d3", "name": "log_rms_mid", "label": "1.5·ln(RMS_mid)", "unit": "log"},
        ],
    },
    2: {
        "mode": "external",
        "label": "External Regime Descriptor Stream",
        "dims": [
            {"key": "d0", "name": "ext_0", "label": "Descriptor 0", "unit": ""},
            {"key": "d1", "name": "ext_1", "label": "Descriptor 1", "unit": ""},
            {"key": "d2", "name": "ext_2", "label": "Descriptor 2", "unit": ""},
            {"key": "d3", "name": "ext_3", "label": "Descriptor 3", "unit": ""},
        ],
    },
    0: {
        "mode": "modal",
        "label": "Modal Autocorrelation + Band Log-RMS",
        "dims": [
            {"key": "d0", "name": "ac1_x10", "label": "10·AC(1) Low-Order", "unit": ""},
            {"key": "d1", "name": "log_rms_lo", "label": "ln(RMS_lo)", "unit": "log"},
            {"key": "d2", "name": "log_rms_mid", "label": "ln(RMS_mid)", "unit": "log"},
            {"key": "d3", "name": "log_rms_hi", "label": "ln(RMS_hi)", "unit": "log"},
        ],
    },
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _r(val: Any, nd: int = 4) -> float:
    return round(_safe_float(val, 0.0), nd)


def _load_fits_2d(path: str, expected_cols: int) -> Optional[np.ndarray]:
    if not os.path.isfile(path):
        return None
    try:
        arr = np.asarray(fits.getdata(path), dtype=np.float64)
    except Exception:
        return None
    if arr.ndim != 2:
        return None
    if arr.shape[1] == expected_cols:
        return arr
    if arr.shape[0] == expected_cols:
        return arr.T
    return arr


def _load_regime_schedule(out_dir: str, ts_metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if isinstance(ts_metrics, dict) and isinstance(ts_metrics.get("regimes"), dict):
        return ts_metrics["regimes"]
    reg_p = os.path.join(out_dir, "regime_schedule.json")
    if os.path.isfile(reg_p):
        try:
            with open(reg_p, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return None


def _build_timeline_segments(
    reg_sched: Optional[Dict[str, Any]],
    t_min_s: float,
    t_max_s: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], List[str]]:
    """Return unified physical-time segments covering warmup (t<0) and science (t>=0)."""
    segs: List[Dict[str, Any]] = []
    labels: Dict[str, str] = {}
    order: List[str] = []

    if isinstance(reg_sched, dict):
        w_sec = _safe_float(reg_sched.get("warmup_sec"), 0.0)
        for seg in reg_sched.get("warmup_segments") or []:
            if not isinstance(seg, dict):
                continue
            rid = str(seg.get("id", "R0"))
            lbl = str(seg.get("label", rid))
            t0 = _safe_float(seg.get("t_start_s"), 0.0) - w_sec
            t1 = _safe_float(seg.get("t_end_s"), 0.0) - w_sec
            segs.append(
                {
                    "phase": "warmup",
                    "id": rid,
                    "label": lbl,
                    "t_start_s": round(t0, 3),
                    "t_end_s": round(t1, 3),
                    "seeing_arcsec": _safe_float(seg.get("seeing_arcsec"), 0.8),
                    "wind_spd_scale": _safe_float(seg.get("wind_spd_scale"), 1.0),
                    "wind_rot_deg": _safe_float(seg.get("wind_rot_deg"), 0.0),
                }
            )
            labels.setdefault(rid, lbl)
            if rid not in order:
                order.append(rid)

        for seg in reg_sched.get("science_segments") or []:
            if not isinstance(seg, dict):
                continue
            rid = str(seg.get("id", "R0"))
            lbl = str(seg.get("label", rid))
            t0 = _safe_float(seg.get("t_start_s"), 0.0)
            t1 = _safe_float(seg.get("t_end_s"), 0.0)
            rec = {
                "phase": "science",
                "id": rid,
                "label": lbl,
                "t_start_s": round(t0, 3),
                "t_end_s": round(t1, 3),
                "seeing_arcsec": _safe_float(seg.get("seeing_arcsec"), 0.8),
                "wind_spd_scale": _safe_float(seg.get("wind_spd_scale"), 1.0),
                "wind_rot_deg": _safe_float(seg.get("wind_rot_deg"), 0.0),
            }
            for mk in (
                "wfe_raw_rms_nm",
                "wfe_stg1_rms_nm",
                "wfe_final_rms_nm",
                "trans_2s_stg1_rms_nm",
                "trans_2s_final_rms_nm",
                "steady_stg1_rms_nm",
                "steady_final_rms_nm",
                "vis_stg1_sr_mean",
                "vis_final_sr_mean",
                "nir_stg1_sr_mean",
                "nir_final_sr_mean",
                "trans_2s_vis_final_sr",
                "trans_2s_nir_final_sr",
            ):
                if seg.get(mk) is not None:
                    rec[mk] = _safe_float(seg.get(mk))
            segs.append(rec)
            labels[rid] = lbl
            if rid not in order:
                order.append(rid)

    if not segs:
        if t_min_s < -0.1:
            segs.append(
                {
                    "phase": "warmup",
                    "id": "R0",
                    "label": "Stationary",
                    "t_start_s": round(t_min_s, 3),
                    "t_end_s": 0.0,
                }
            )
        segs.append(
            {
                "phase": "science",
                "id": "R0",
                "label": "Stationary",
                "t_start_s": 0.0,
                "t_end_s": round(max(t_max_s, 1.0), 3),
            }
        )
        labels["R0"] = "Stationary"
        order = ["R0"]

    return segs, labels, order


def _classify_time_regime(t_s: float, segs: List[Dict[str, Any]]) -> Tuple[str, str]:
    phase = "warmup" if t_s < 0.0 else "science"
    phase_segs = [s for s in segs if s["phase"] == phase]
    if not phase_segs:
        phase_segs = segs
    for s in phase_segs:
        if s["t_start_s"] - 1e-6 <= t_s < s["t_end_s"] + 1e-6:
            return phase, s["id"]
    if t_s < phase_segs[0]["t_start_s"]:
        return phase, phase_segs[0]["id"]
    return phase, phase_segs[-1]["id"]


def _analyze_stage(
    out_dir: str,
    stg_idx: int,
    stg_key: str,
    pred_info: Dict[str, Any],
    reg_sched: Optional[Dict[str, Any]],
    phys_time: float,
) -> Optional[Dict[str, Any]]:
    st_pf = pred_info.get(stg_key) or {}
    if not isinstance(st_pf, dict):
        st_pf = {}

    regtbl_p = os.path.join(out_dir, f"aol{stg_idx}_eofPFmat_regtbl.fits")
    reghist_p = os.path.join(out_dir, f"aol{stg_idx}_eofPFmat_reghist.fits")
    regtbl = _load_fits_2d(regtbl_p, 13)
    reghist_raw = _load_fits_2d(reghist_p, 48)
    if regtbl is None and reghist_raw is None:
        return None

    frate_hz = _safe_float(
        st_pf.get("frate_hz") or st_pf.get("loop_rate_hz"),
        1000.0 if stg_idx == 1 else 2000.0,
    )
    if frate_hz <= 0.0:
        frate_hz = 1000.0 if stg_idx == 1 else 2000.0

    nbtrain_fr = int(round(_safe_float(st_pf.get("nbtrain"), 0.0)))
    if nbtrain_fr <= 0:
        nbtrain_fr = int(round(_safe_float(st_pf.get("n_samples"), 0.0)))
    if nbtrain_fr <= 0:
        nbtrain_fr = 12000 if stg_idx == 1 else 24000

    hl_key = "pf_gram_halflife" if stg_idx == 1 else "pf_gram_halflife2"
    gram_hl_fr = int(round(_safe_float(pred_info.get(hl_key, pred_info.get("pf_gram_halflife", 0)), 0.0)))
    kmax_cfg = int(round(_safe_float(pred_info.get("pf_regime_kmax", 0), 0.0)))
    kappa_cfg = _safe_float(pred_info.get("pf_regime_kappa", 0.03), 0.03)
    bw_cfg = _safe_float(pred_info.get("pf_regime_bw", 3.5), 3.5)
    rlim_cfg = _safe_float(pred_info.get("pf_regime_rlim", 4.5), 4.5)
    act_scale_cfg = int(round(_safe_float(pred_info.get("pf_regime_act_scale", 0), 0.0)))
    merge_cfg = int(round(_safe_float(pred_info.get("pf_regime_merge", 0), 0.0)))
    bw_adapt_cfg = int(round(_safe_float(pred_info.get("pf_regime_bw_adapt", 0), 0.0)))
    metric_adapt_cfg = int(round(_safe_float(pred_info.get("pf_regime_metric_adapt", 0), 0.0)))
    merge_thresh_cfg = _safe_float(pred_info.get("pf_regime_merge_thresh", 1.25), 1.25)
    n_prior_cfg = _safe_float(pred_info.get("pf_n_prior", 0.0), 0.0)
    wl_decay_cfg = _safe_float(pred_info.get("pf_wl_switch_decay", 0.0), 0.0)
    dm_dx_m = _safe_float(st_pf.get("dm_dx_m"), 0.1325 if stg_idx == 1 else 0.1656)
    lat_fr = _safe_float(st_pf.get("pflatency_fr"), 2.5)
    act_shift_fac = (lat_fr / frate_hz) / max(dm_dx_m, 1e-4) if act_scale_cfg else 1.0

    # Slice valid reghist rows
    reghist = None
    if reghist_raw is not None and reghist_raw.shape[1] >= 48:
        n_decl = int(round(_safe_float(st_pf.get("reghist_rows", 0), 0.0)))
        if 0 < n_decl <= reghist_raw.shape[0]:
            sub = reghist_raw[:n_decl]
        else:
            sub = reghist_raw
        valid_mask = np.isfinite(sub[:, 0]) & (sub[:, 0] > 0.5)
        if np.any(valid_mask):
            reghist = sub[valid_mask]

    if reghist is None or reghist.shape[0] == 0:
        return None

    n_rows = int(reghist.shape[0])
    tot_fr = reghist[:, 0]
    sci_sec_ref = (
        _safe_float(reg_sched.get("science_sec"), phys_time)
        if isinstance(reg_sched, dict)
        else phys_time
    )
    sci_start_fr = _safe_float(st_pf.get("science_start_frames", 0.0), 0.0)
    if sci_start_fr <= 0.0:
        end_fr = max(float(tot_fr[-1]), _safe_float(st_pf.get("total_frames", 0.0), 0.0))
        sci_start_fr = max(0.0, end_fr - sci_sec_ref * frate_hz)

    t_phys = (tot_fr - sci_start_fr) / frate_hz
    t_min_s = float(np.min(t_phys))
    t_max_s = float(np.max(t_phys))

    segs, reg_labels, reg_order = _build_timeline_segments(reg_sched, t_min_s, t_max_s)

    phases: List[str] = []
    gt_regs: List[str] = []
    for ts in t_phys:
        ph, rid = _classify_time_regime(float(ts), segs)
        phases.append(ph)
        gt_regs.append(rid)

    # Determine K (active clusters)
    k_tbl = int(np.sum(regtbl[:, 0] > 0.5)) if (regtbl is not None and regtbl.shape[1] >= 13) else 0
    k_hist = int(round(float(np.max(reghist[:, 2])))) if n_rows > 0 else 0
    k_pf = int(round(_safe_float(st_pf.get("regime_k", 0), 0.0)))
    k_used = max(k_tbl, k_hist, k_pf)
    k_used = min(max(k_used, 0), 16)

    # Descriptor mode (take majority over rows, default 1 if wind-like)
    dmodes = [int(round(float(x))) for x in reghist[:, 8] if np.isfinite(x)]
    desc_mode_int = max(set(dmodes), key=dmodes.count) if dmodes else 0
    if desc_mode_int not in DESC_META:
        desc_mode_int = 0
    desc_meta = DESC_META_ACT if (desc_mode_int == 1 and act_scale_cfg) else DESC_META[desc_mode_int]

    # Extract history vectors
    eof_active = reghist[:, 1]
    k_used_arr = reghist[:, 2]
    cur_k_arr = np.rint(reghist[:, 3]).astype(np.int32)
    desc_mat = reghist[:, 4:8]
    w_emp_arr = reghist[:, 9]
    w_pri_arr = reghist[:, 10]
    w_mem_arr = reghist[:, 11]
    vr_in_arr = reghist[:, 12]
    vr_oos_arr = reghist[:, 13]
    overfit_arr = reghist[:, 14]
    wl_sw_arr = np.rint(reghist[:, 15]).astype(np.int32)

    shares_mat = np.zeros((n_rows, k_used), dtype=np.float64)
    weff_mat = np.zeros((n_rows, k_used), dtype=np.float64)
    if k_used > 0:
        shares_mat = np.clip(reghist[:, 16 : 16 + k_used], 0.0, 1.0)
        weff_mat = np.maximum(reghist[:, 32 : 32 + k_used], 0.0)
        # Normalize rows with positive sum so stacked areas always sum cleanly to 1.0
        row_s = np.sum(shares_mat, axis=1)
        for ri in range(n_rows):
            if row_s[ri] > 1e-6:
                shares_mat[ri, :] /= row_s[ri]
            elif 0 <= cur_k_arr[ri] < k_used:
                shares_mat[ri, cur_k_arr[ri]] = 1.0

    # Export CSV trace
    csv_name = f"eof_regime_trace_stg{stg_idx}.csv"
    csv_path = os.path.join(out_dir, csv_name)
    try:
        hdr = [
            "row",
            "t_phys_s",
            "total_in_frames",
            "phase",
            "gt_regime",
            "eof_active",
            "k_used",
            "cur_k",
            "desc_0",
            "desc_1",
            "desc_2",
            "desc_3",
            "desc_mode",
            "w_emp",
            "w_prior",
            "w_mem_total",
            "var_red_in_pct",
            "var_red_oos_pct",
            "overfit_ratio",
            "wl_switches",
        ]
        for k in range(k_used):
            hdr.append(f"share_k{k}")
        for k in range(k_used):
            hdr.append(f"weff_k{k}")
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow(hdr)
            for ri in range(n_rows):
                row_out = [
                    ri,
                    f"{t_phys[ri]:.3f}",
                    f"{tot_fr[ri]:.0f}",
                    phases[ri],
                    gt_regs[ri],
                    int(round(eof_active[ri])),
                    int(round(k_used_arr[ri])),
                    int(cur_k_arr[ri]),
                    f"{desc_mat[ri, 0]:.4f}",
                    f"{desc_mat[ri, 1]:.4f}",
                    f"{desc_mat[ri, 2]:.4f}",
                    f"{desc_mat[ri, 3]:.4f}",
                    int(round(float(reghist[ri, 8]))) if np.isfinite(reghist[ri, 8]) else desc_mode_int,
                    f"{w_emp_arr[ri]:.2f}",
                    f"{w_pri_arr[ri]:.2f}",
                    f"{w_mem_arr[ri]:.2f}",
                    f"{vr_in_arr[ri]:.3f}",
                    f"{vr_oos_arr[ri]:.3f}",
                    f"{overfit_arr[ri]:.4f}",
                    int(wl_sw_arr[ri]),
                ]
                for k in range(k_used):
                    row_out.append(f"{shares_mat[ri, k]:.5f}")
                for k in range(k_used):
                    row_out.append(f"{weff_mat[ri, k]:.2f}")
                w.writerow(row_out)
    except Exception:
        csv_name = ""

    # Masks
    m_all = np.ones(n_rows, dtype=bool)
    m_warm = np.array([p == "warmup" for p in phases], dtype=bool)
    m_sci = np.array([p == "science" for p in phases], dtype=bool)
    gt_arr = np.array(gt_regs, dtype=object)

    # Wind-layer switch timestamps
    wl_switch_times: List[float] = []
    for ri in range(1, n_rows):
        if wl_sw_arr[ri] > wl_sw_arr[ri - 1]:
            wl_switch_times.append(round(float(t_phys[ri]), 3))
    n_wl_warm = int(sum(1 for t in wl_switch_times if t < 0.0))
    n_wl_sci = int(sum(1 for t in wl_switch_times if t >= 0.0))

    # Build per-cluster anchor anatomy (use active k_tbl rows when regtbl is available
    # so merged/evicted historical slots with w_eff=0 are not listed as live anchors)
    k_anc_count = k_tbl if (regtbl is not None and k_tbl > 0) else k_used
    anchors: List[Dict[str, Any]] = []
    for k in range(k_anc_count):
        if regtbl is not None and k < regtbl.shape[0] and regtbl[k, 0] > 0.5:
            d_vec = [float(regtbl[k, 1 + i]) for i in range(4)]
            w_eff_fin = float(regtbl[k, 5])
            cum_fr = float(regtbl[k, 6])
            last_wk = float(regtbl[k, 7])
            last_sh = float(regtbl[k, 8])
            rms_ol_k = float(regtbl[k, 9])
            rms_zoh_k = float(regtbl[k, 10])
            n_ass = int(round(float(regtbl[k, 11])))
            first_fr = float(regtbl[k, 12])
        else:
            # Fallback from reghist
            mk = cur_k_arr == k
            d_vec = [float(np.mean(desc_mat[mk, i])) if np.any(mk) else 0.0 for i in range(4)]
            w_eff_fin = float(weff_mat[-1, k]) if n_rows > 0 else 0.0
            cum_fr = w_eff_fin
            last_wk = 0.0
            last_sh = float(shares_mat[-1, k]) if n_rows > 0 else 0.0
            rms_ol_k = 0.0
            rms_zoh_k = 0.0
            n_ass = int(np.sum(mk))
            idx_first = np.where((weff_mat[:, k] > 0.5) | mk)[0]
            first_fr = float(tot_fr[idx_first[0]]) if idx_first.size > 0 else float(tot_fr[0])

        first_t_s = (first_fr - sci_start_fr) / frate_hz
        first_phase, first_gt = _classify_time_regime(first_t_s, segs)

        sh_k = shares_mat[:, k]
        hk = cur_k_arr == k
        # Detect whether this anchor was trained in modal fallback mode before windlayers came online
        dmode_k_rows = [int(round(float(reghist[ri, 8]))) for ri in np.where(hk)[0] if np.isfinite(reghist[ri, 8])]
        anc_desc_mode = max(set(dmode_k_rows), key=dmode_k_rows.count) if dmode_k_rows else desc_mode_int
        is_modal_bootstrap = bool(desc_mode_int == 1 and anc_desc_mode == 0)
        mean_sh_all = float(np.mean(sh_k)) * 100.0 if n_rows > 0 else 0.0
        mean_sh_warm = float(np.mean(sh_k[m_warm])) * 100.0 if np.any(m_warm) else 0.0
        mean_sh_sci = float(np.mean(sh_k[m_sci])) * 100.0 if np.any(m_sci) else 0.0
        peak_sh_all = float(np.max(sh_k)) * 100.0 if n_rows > 0 else 0.0
        peak_sh_sci = float(np.max(sh_k[m_sci])) * 100.0 if np.any(m_sci) else 0.0
        hard_all = float(np.mean(hk)) * 100.0 if n_rows > 0 else 0.0
        hard_warm = float(np.mean(hk[m_warm])) * 100.0 if np.any(m_warm) else 0.0
        hard_sci = float(np.mean(hk[m_sci])) * 100.0 if np.any(m_sci) else 0.0
        act10_sci = float(np.mean(sh_k[m_sci] >= 0.10)) * 100.0 if np.any(m_sci) else 0.0

        # Conditional mean share per regime & posterior P(R = r | cluster k)
        reg_sh_sci: Dict[str, float] = {}
        reg_sh_warm: Dict[str, float] = {}
        reg_sh_all: Dict[str, float] = {}
        post_sci_raw: Dict[str, float] = {}
        post_all_raw: Dict[str, float] = {}
        for rid in reg_order:
            ms_r = m_sci & (gt_arr == rid)
            mw_r = m_warm & (gt_arr == rid)
            ma_r = gt_arr == rid
            reg_sh_sci[rid] = round(float(np.mean(sh_k[ms_r])) * 100.0, 2) if np.any(ms_r) else 0.0
            reg_sh_warm[rid] = round(float(np.mean(sh_k[mw_r])) * 100.0, 2) if np.any(mw_r) else 0.0
            reg_sh_all[rid] = round(float(np.mean(sh_k[ma_r])) * 100.0, 2) if np.any(ma_r) else 0.0
            post_sci_raw[rid] = float(np.sum(sh_k[ms_r])) if np.any(ms_r) else 0.0
            post_all_raw[rid] = float(np.sum(sh_k[ma_r])) if np.any(ma_r) else 0.0

        sum_post_sci = sum(post_sci_raw.values())
        sum_post_all = sum(post_all_raw.values())
        if sum_post_sci > 1e-6:
            post_norm = {rid: round(100.0 * v / sum_post_sci, 2) for rid, v in post_sci_raw.items()}
            mapped_reg = max(post_sci_raw.items(), key=lambda kv: kv[1])[0]
            mapped_purity = 100.0 * post_sci_raw[mapped_reg] / sum_post_sci
            mapped_basis = "science"
        elif sum_post_all > 1e-6:
            post_norm = {rid: round(100.0 * v / sum_post_all, 2) for rid, v in post_all_raw.items()}
            mapped_reg = max(post_all_raw.items(), key=lambda kv: kv[1])[0]
            mapped_purity = 100.0 * post_all_raw[mapped_reg] / sum_post_all
            mapped_basis = "warmup"
        else:
            post_norm = {rid: 0.0 for rid in reg_order}
            mapped_reg = first_gt
            mapped_purity = 0.0
            mapped_basis = "spawn"

        anc: Dict[str, Any] = {
            "k": k,
            "color": CLUSTER_PALETTE[k % len(CLUSTER_PALETTE)],
            "desc": [_r(x, 4) for x in d_vec],
            "w_eff_final": _r(w_eff_fin, 1),
            "cum_frames": int(round(cum_fr)),
            "cum_time_s": _r(cum_fr / frate_hz, 2),
            "n_assigns": n_ass,
            "first_frame": int(round(first_fr)),
            "first_t_s": _r(first_t_s, 2),
            "first_phase": first_phase,
            "first_gt_regime": first_gt,
            "rms_ol": _r(rms_ol_k, 4),
            "rms_zoh": _r(rms_zoh_k, 4),
            "last_wk": _r(last_wk, 4),
            "last_share_pct": _r(last_sh * 100.0, 2),
            "mean_share_all_pct": _r(mean_sh_all, 2),
            "mean_share_warmup_pct": _r(mean_sh_warm, 2),
            "mean_share_science_pct": _r(mean_sh_sci, 2),
            "peak_share_all_pct": _r(peak_sh_all, 2),
            "peak_share_science_pct": _r(peak_sh_sci, 2),
            "hard_frac_all_pct": _r(hard_all, 2),
            "hard_frac_warmup_pct": _r(hard_warm, 2),
            "hard_frac_science_pct": _r(hard_sci, 2),
            "active_gt10_science_pct": _r(act10_sci, 2),
            "regime_share_science_pct": reg_sh_sci,
            "regime_share_warmup_pct": reg_sh_warm,
            "regime_share_all_pct": reg_sh_all,
            "regime_posterior_pct": post_norm,
            "mapped_regime": mapped_reg,
            "mapped_label": reg_labels.get(mapped_reg, mapped_reg),
            "mapped_purity_pct": _r(mapped_purity, 1),
            "mapped_basis": mapped_basis,
            "desc_mode": anc_desc_mode,
            "is_modal_bootstrap": is_modal_bootstrap,
        }
        if desc_mode_int == 1 and not is_modal_bootstrap:
            vx_raw, vy_raw, vstd_raw, lmid_s = d_vec
            inv_af = (1.0 / act_shift_fac) if (act_scale_cfg and act_shift_fac > 1e-9) else 1.0
            vx, vy, vstd = vx_raw * inv_af, vy_raw * inv_af, vstd_raw * inv_af
            wspd = math.hypot(vx, vy)
            wdir = (math.degrees(math.atan2(vy, vx))) % 360.0
            lmid_true = (lmid_s / 0.10) if act_scale_cfg else (lmid_s / 1.5)
            anc.update(
                {
                    "vx_mps": _r(vx, 3),
                    "vy_mps": _r(vy, 3),
                    "wind_speed_mps": _r(wspd, 3),
                    "wind_dir_deg": _r(wdir, 1),
                    "v_std_mps": _r(vstd, 3),
                    "seeing_log_rms": _r(lmid_s, 3),
                    "mid_rms": _r(math.exp(max(min(lmid_true, 20.0), -20.0)), 4),
                }
            )
        anchors.append(anc)

    # Regime mapping matrices across phases
    matrices: Dict[str, Any] = {}
    for ph_name, ph_mask in (("all", m_all), ("warmup", m_warm), ("science", m_sci)):
        sh_mat: List[List[float]] = []
        ha_mat: List[List[float]] = []
        counts: List[int] = []
        for rid in reg_order:
            mr = ph_mask & (gt_arr == rid)
            cnt = int(np.sum(mr))
            counts.append(cnt)
            if cnt > 0 and k_used > 0:
                sh_row = [round(float(np.mean(shares_mat[mr, k])) * 100.0, 2) for k in range(k_used)]
                ha_row = [round(float(np.mean(cur_k_arr[mr] == k)) * 100.0, 2) for k in range(k_used)]
            else:
                sh_row = [0.0] * k_used
                ha_row = [0.0] * k_used
            sh_mat.append(sh_row)
            ha_mat.append(ha_row)
        matrices[ph_name] = {
            "regimes": list(reg_order),
            "regime_labels": [reg_labels.get(r, r) for r in reg_order],
            "n_chunks": counts,
            "mean_share_pct": sh_mat,
            "hard_assign_pct": ha_mat,
        }

    # Per-regime science summary (recall, retrieval composition, OOS gain, closed-loop WFE)
    warm_born_ks = [a["k"] for a in anchors if a["first_phase"] == "warmup"]
    sci_segs = [s for s in segs if s["phase"] == "science"]
    per_regime: List[Dict[str, Any]] = []
    for seg in sci_segs:
        rid = seg["id"]
        t0, t1 = float(seg["t_start_s"]), float(seg["t_end_s"])
        mr = m_sci & (t_phys >= t0 - 1e-6) & (t_phys < t1 + 1e-6)
        n_c = int(np.sum(mr))
        if n_c > 0 and k_used > 0:
            m_sh = [float(np.mean(shares_mat[mr, k])) * 100.0 for k in range(k_used)]
            m_ha = [float(np.mean(cur_k_arr[mr] == k)) * 100.0 for k in range(k_used)]
            ranked = sorted(range(k_used), key=lambda kk: m_sh[kk], reverse=True)
            top_c = [
                {
                    "k": kk,
                    "share_pct": round(m_sh[kk], 1),
                    "hard_pct": round(m_ha[kk], 1),
                    "warmup_born": kk in warm_born_ks,
                }
                for kk in ranked
                if m_sh[kk] >= 1.0
            ][:4]
            dom_k = ranked[0]
            dom_sh = round(m_sh[dom_k], 1)
            dom_ha = round(m_ha[dom_k], 1)
            warm_rec_pct = round(sum(m_sh[kk] for kk in warm_born_ks), 1)
            mean_d = [round(float(np.mean(desc_mat[mr, i])), 3) for i in range(4)]
            mean_wemp = round(float(np.mean(w_emp_arr[mr])), 1)
            mean_wmem = round(float(np.mean(w_mem_arr[mr])), 1)
            m_oos = mr & (eof_active >= 1.5) & np.isfinite(vr_oos_arr)
            mean_oos_vr = round(float(np.mean(vr_oos_arr[m_oos])), 2) if np.any(m_oos) else None
            mean_in_vr = round(float(np.mean(vr_in_arr[m_oos])), 2) if np.any(m_oos) else None
            mean_ovf = round(float(np.mean(overfit_arr[m_oos])), 3) if np.any(m_oos) else None
        else:
            top_c = []
            dom_k = -1
            dom_sh = 0.0
            dom_ha = 0.0
            warm_rec_pct = 0.0
            mean_d = [0.0, 0.0, 0.0, 0.0]
            mean_wemp = 0.0
            mean_wmem = 0.0
            mean_oos_vr = None
            mean_in_vr = None
            mean_ovf = None

        rec_r: Dict[str, Any] = {
            **seg,
            "n_chunks": n_c,
            "dominant_k": dom_k,
            "dominant_share_pct": dom_sh,
            "dominant_hard_pct": dom_ha,
            "top_clusters": top_c,
            "warmup_recalled_share_pct": warm_rec_pct,
            "mean_desc": mean_d,
            "science_mean_w_emp": mean_wemp,
            "science_mean_w_mem_total": mean_wmem,
            "science_mean_oos_vr_pct": mean_oos_vr,
            "science_mean_in_vr_pct": mean_in_vr,
            "science_mean_overfit_ratio": mean_ovf,
        }
        if desc_mode_int == 1:
            rec_r["mean_wind_speed_mps"] = _r(math.hypot(mean_d[0], mean_d[1]), 2)
            rec_r["mean_wind_dir_deg"] = _r(math.degrees(math.atan2(mean_d[1], mean_d[0])) % 360.0, 1)
        per_regime.append(rec_r)

    # EOF/MEM aggregate memory & recall stats
    n_anc_live = len(anchors)
    n_warm_anc = len(warm_born_ks)
    n_sci_anc = max(0, n_anc_live - n_warm_anc)
    if np.any(m_sci) and k_used > 0 and warm_born_ks:
        warm_recall_all = float(np.mean(np.sum(shares_mat[m_sci][:, warm_born_ks], axis=1))) * 100.0
    else:
        warm_recall_all = 0.0

    m_sci_eof = m_sci & (eof_active >= 1.5)
    mean_w_emp_sci = float(np.mean(w_emp_arr[m_sci])) if np.any(m_sci) else float(np.mean(w_emp_arr))
    peak_w_emp_sci = float(np.max(w_emp_arr[m_sci])) if np.any(m_sci) else float(np.max(w_emp_arr))
    peak_w_mem = float(np.max(w_mem_arr))
    final_w_mem = float(w_mem_arr[-1])
    final_w_emp = float(w_emp_arr[-1])

    # Pairwise Euclidean descriptor distance between active anchors (useful diagnostic for rlim/bw)
    min_pair_dist = None
    if n_anc_live >= 2:
        dists = []
        for i in range(n_anc_live):
            for j in range(i + 1, n_anc_live):
                di = np.array(anchors[i]["desc"], dtype=np.float64)
                dj = np.array(anchors[j]["desc"], dtype=np.float64)
                dists.append(float(np.linalg.norm(di - dj)))
        if dists:
            min_pair_dist = round(min(dists), 3)

    memory_stats = {
        "frate_hz": frate_hz,
        "gram_halflife_fr": gram_hl_fr,
        "gram_halflife_s": _r(gram_hl_fr / frate_hz, 2) if gram_hl_fr > 0 else 0.0,
        "nbtrain_fr": nbtrain_fr,
        "nbtrain_s": _r(nbtrain_fr / frate_hz, 2),
        "n_prior": _r(n_prior_cfg, 1),
        "wl_switch_decay": _r(wl_decay_cfg, 3),
        "k_max": kmax_cfg,
        "k_used": n_anc_live,
        "k_peak_history": k_used,
        "cur_k_final": int(cur_k_arr[-1]) if n_rows > 0 else -1,
        "kappa": _r(kappa_cfg, 4),
        "bw": _r(bw_cfg, 3),
        "rlim": _r(rlim_cfg, 3),
        "min_cluster_dist": min_pair_dist,
        "n_warmup_anchors": n_warm_anc,
        "n_science_new_anchors": n_sci_anc,
        "warmup_recall_share_pct": _r(warm_recall_all, 1),
        "n_chunks_total": n_rows,
        "n_chunks_warmup": int(np.sum(m_warm)),
        "n_chunks_science": int(np.sum(m_sci)),
        "t_min_s": _r(t_min_s, 2),
        "t_max_s": _r(t_max_s, 2),
        "science_start_frames": int(round(sci_start_fr)),
        "total_frames_final": int(round(float(tot_fr[-1]))),
        "peak_w_mem_total": _r(peak_w_mem, 1),
        "final_w_mem_total": _r(final_w_mem, 1),
        "mean_w_emp_science": _r(mean_w_emp_sci, 1),
        "peak_w_emp_science": _r(peak_w_emp_sci, 1),
        "final_w_emp": _r(final_w_emp, 1),
        "mem_gain_vs_nbtrain_total": _r(peak_w_mem / max(nbtrain_fr, 1), 2),
        "mem_gain_vs_nbtrain_active": _r(mean_w_emp_sci / max(nbtrain_fr, 1), 2),
        "mean_oos_vr_science_pct": _r(float(np.mean(vr_oos_arr[m_sci_eof])), 2) if np.any(m_sci_eof) else None,
        "mean_in_vr_science_pct": _r(float(np.mean(vr_in_arr[m_sci_eof])), 2) if np.any(m_sci_eof) else None,
        "mean_overfit_science": _r(float(np.mean(overfit_arr[m_sci_eof])), 3) if np.any(m_sci_eof) else None,
        "n_wl_switches_warmup": n_wl_warm,
        "n_wl_switches_science": n_wl_sci,
        "n_wl_switches_total": int(wl_sw_arr[-1]) if n_rows > 0 else 0,
        "wl_switch_times_s": wl_switch_times,
    }

    trace = {
        "n_rows": n_rows,
        "t_phys_s": [round(float(x), 3) for x in t_phys],
        "total_frames": [int(round(float(x))) for x in tot_fr],
        "phase": phases,
        "gt_regime": gt_regs,
        "eof_active": [int(round(float(x))) for x in eof_active],
        "k_used": [int(round(float(x))) for x in k_used_arr],
        "cur_k": [int(x) for x in cur_k_arr],
        "desc_0": [round(float(x), 3) for x in desc_mat[:, 0]],
        "desc_1": [round(float(x), 3) for x in desc_mat[:, 1]],
        "desc_2": [round(float(x), 3) for x in desc_mat[:, 2]],
        "desc_3": [round(float(x), 3) for x in desc_mat[:, 3]],
        "w_emp": [round(float(x), 1) for x in w_emp_arr],
        "w_prior": [round(float(x), 1) for x in w_pri_arr],
        "w_mem_total": [round(float(x), 1) for x in w_mem_arr],
        "var_red_in_pct": [round(float(x), 2) for x in vr_in_arr],
        "var_red_oos_pct": [round(float(x), 2) for x in vr_oos_arr],
        "overfit_ratio": [round(float(x), 3) for x in overfit_arr],
        "wl_switches": [int(x) for x in wl_sw_arr],
        "shares": [
            [round(float(shares_mat[ri, k]), 4) for ri in range(n_rows)]
            for k in range(k_used)
        ],
        "w_eff": [
            [round(float(weff_mat[ri, k]), 1) for ri in range(n_rows)]
            for k in range(k_used)
        ],
    }

    # Load live K x K Gram transfer-loss matrix if exported by mkEOFPF
    k_active = k_tbl if k_tbl > 0 else k_pf
    xfer_p = os.path.join(out_dir, f"aol{stg_idx}_eofPFmat_xfer.fits")
    xfer_arr = _load_fits_2d(xfer_p, 16)
    xfer_pct: List[List[float]] = []
    if xfer_arr is not None and k_active > 0:
        ka = min(k_active, int(xfer_arr.shape[0]), int(xfer_arr.shape[1]))
        xfer_pct = [
            [_r(float(xfer_arr[i, j]) * 100.0, 2) for j in range(ka)]
            for i in range(ka)
        ]

    validity = {
        "act_scale": bool(act_scale_cfg),
        "merge_on": bool(merge_cfg),
        "bw_adapt": bool(bw_adapt_cfg),
        "metric_adapt": bool(metric_adapt_cfg),
        "merge_thresh": _r(merge_thresh_cfg, 3),
        "act_shift_fac": _r(act_shift_fac, 5),
        "k_active": int(k_active),
        "merges_done": int(round(_safe_float(st_pf.get("regime_merges", 0), 0.0))),
        "eff_bw": _r(_safe_float(st_pf.get("regime_eff_bw", bw_cfg), bw_cfg), 4),
        "best_merge_ratio": _r(_safe_float(st_pf.get("regime_best_mr", -1.0), -1.0), 3),
        "intrinsic_k5": int(round(_safe_float(st_pf.get("regime_k5", 0), 0.0))),
        "xfer_asym_pct": xfer_pct,
    }

    return {
        "stage": stg_idx,
        "key": stg_key,
        "label": "Stage 1 — AO3k (1 kHz)" if stg_idx == 1 else "Stage 2 — SCExAO (2 kHz)",
        "short_label": "Stage 1 (AO3k)" if stg_idx == 1 else "Stage 2 (SCExAO)",
        "csv_file": csv_name,
        "descriptor": desc_meta,
        "segments": segs,
        "memory": memory_stats,
        "validity": validity,
        "anchors": anchors,
        "regime_mapping": {
            "matrices": matrices,
            "per_regime": per_regime,
        },
        "trace": trace,
    }


def analyze_eof_regimes(
    out_dir: str,
    pred_info: Optional[Dict[str, Any]],
    ts_metrics: Optional[Dict[str, Any]] = None,
    phys_time: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """Analyze EOF/MEM + EOF/REG SHM tables/histories, write JSON + CSVs, return compact summary."""
    if not isinstance(pred_info, dict) or str(pred_info.get("pf_mode", "")).lower() != "eof":
        return None

    reg_sched = _load_regime_schedule(out_dir, ts_metrics)
    stages_full: Dict[str, Any] = {}
    for stg_idx, stg_key in ((1, "stage1"), (2, "stage2")):
        st_res = _analyze_stage(out_dir, stg_idx, stg_key, pred_info, reg_sched, phys_time)
        if st_res is not None:
            stages_full[stg_key] = st_res

    if not stages_full:
        return None

    full_payload = {
        "schema_version": 1,
        "has_telemetry": True,
        "regime_profile": str(reg_sched.get("profile", "stationary")) if isinstance(reg_sched, dict) else "stationary",
        "warmup_sec": _safe_float(
            reg_sched.get("warmup_sec") if isinstance(reg_sched, dict) else pred_info.get("pf_warmup_sec"),
            0.0,
        ),
        "science_sec": _safe_float(
            reg_sched.get("science_sec") if isinstance(reg_sched, dict) else phys_time,
            phys_time,
        ),
        "config": {
            "pf_blocksize": pred_info.get("pf_blocksize"),
            "pf_order": pred_info.get("pf_order"),
            "pf_mix": pred_info.get("pf_mix"),
            "pf_mix2": pred_info.get("pf_mix2"),
            "pf_reg": pred_info.get("pf_reg"),
            "pf_reg2": pred_info.get("pf_reg2"),
            "pf_zoh_ridge": pred_info.get("pf_zoh_ridge"),
            "pf_zoh_ridge2": pred_info.get("pf_zoh_ridge2"),
            "pf_gram_halflife": pred_info.get("pf_gram_halflife"),
            "pf_gram_halflife2": pred_info.get("pf_gram_halflife2"),
            "pf_regime_kmax": pred_info.get("pf_regime_kmax"),
            "pf_regime_kappa": pred_info.get("pf_regime_kappa"),
            "pf_regime_bw": pred_info.get("pf_regime_bw"),
            "pf_regime_rlim": pred_info.get("pf_regime_rlim"),
            "pf_regime_act_scale": pred_info.get("pf_regime_act_scale"),
            "pf_regime_merge": pred_info.get("pf_regime_merge"),
            "pf_regime_bw_adapt": pred_info.get("pf_regime_bw_adapt"),
            "pf_regime_metric_adapt": pred_info.get("pf_regime_metric_adapt"),
            "pf_regime_merge_thresh": pred_info.get("pf_regime_merge_thresh"),
            "pf_n_prior": pred_info.get("pf_n_prior"),
            "pf_wl_switch_decay": pred_info.get("pf_wl_switch_decay"),
            "pf_diff_nmode": pred_info.get("pf_diff_nmode"),
            "pf_diff_order": pred_info.get("pf_diff_order"),
        },
        "stages": stages_full,
    }

    json_path = os.path.join(out_dir, "eof_regime_summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(full_payload, fh, indent=2)
        fh.write("\n")

    # Compact metrics summary stored inside ao3k_scexao_metrics.json (without bulk trace arrays)
    compact_stages: Dict[str, Any] = {}
    for sk, sv in stages_full.items():
        compact_stages[sk] = {
            "stage": sv["stage"],
            "label": sv["label"],
            "csv_file": sv["csv_file"],
            "descriptor": sv["descriptor"],
            "memory": sv["memory"],
            "validity": sv.get("validity"),
            "anchors": sv["anchors"],
            "regime_mapping": sv["regime_mapping"],
        }
    return {
        "schema_version": 1,
        "has_telemetry": True,
        "summary_file": "eof_regime_summary.json",
        "regime_profile": full_payload["regime_profile"],
        "warmup_sec": full_payload["warmup_sec"],
        "science_sec": full_payload["science_sec"],
        "stages": compact_stages,
    }


def _draw_regime_backdrop(ax, segs: List[Dict[str, Any]], t_min: float, t_max: float, label_top: bool = True):
    """Shade regime spans with subtle tints and annotate R0/R1/R2 bands + Warmup/Science t=0 boundary."""
    for seg in segs:
        t0 = max(float(seg["t_start_s"]), t_min)
        t1 = min(float(seg["t_end_s"]), t_max)
        if t1 <= t0 + 1e-3:
            continue
        rid = str(seg["id"])
        tint = REGIME_TINTS.get(rid, "#f1f5f9")
        col = REGIME_COLORS.get(rid, "#475569")
        ax.axvspan(t0, t1, color=tint, alpha=0.35 if seg["phase"] == "science" else 0.22, zorder=0)
        if t0 > t_min + 0.2 and abs(t0) > 0.2:
            ax.axvline(t0, color="#94a3b8", ls=":", lw=0.8, alpha=0.8, zorder=2)
        if label_top and (t1 - t0) >= 2.0:
            tmid = 0.5 * (t0 + t1)
            tag = f"{rid}" if seg["phase"] == "science" else f"W:{rid}"
            ax.text(
                tmid,
                1.015,
                tag,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
            )
    if t_min < -0.2 and t_max > 0.2:
        ax.axvline(0.0, color="#0f172a", ls="--", lw=1.25, alpha=0.85, zorder=5)


def plot_eof_mem_reg_summary(out_dir: str, data: Dict[str, Any]) -> bool:
    """Render 3x2 high-resolution EOF/MEM + EOF/REG diagnostic figure (eof_mem_reg_summary_3x2.png)."""
    summary_p = os.path.join(out_dir, "eof_regime_summary.json")
    if not os.path.isfile(summary_p):
        return False
    try:
        with open(summary_p, "r", encoding="utf-8") as fh:
            full = json.load(fh)
    except Exception:
        return False

    stages = full.get("stages") or {}
    if not stages:
        return False

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    st1 = stages.get("stage1")
    st2 = stages.get("stage2")
    primary = st1 or st2
    if primary is None:
        return False

    fig, axes = plt.subplots(3, 2, figsize=(15.4, 13.2), constrained_layout=True)
    fig.patch.set_facecolor("#ffffff")

    cfg = full.get("config") or {}
    kmax_s = cfg.get("pf_regime_kmax", "?")
    bw_s = cfg.get("pf_regime_bw", "?")
    rlim_s = cfg.get("pf_regime_rlim", "?")
    kap_s = cfg.get("pf_regime_kappa", "?")
    hl1_s = cfg.get("pf_gram_halflife", 0)
    hl2_s = cfg.get("pf_gram_halflife2", 0)
    fig.suptitle(
        f"EOF/MEM & EOF/REG Multi-Regime Predictive Control Diagnostics  "
        f"(K_max={kmax_s}, bw={bw_s}, rlim={rlim_s}, κ={kap_s}, HL={hl1_s}/{hl2_s} fr)",
        fontsize=12.4,
        fontweight="bold",
        color="#0f172a",
    )

    def _plot_retrieval_panel(ax, st: Dict[str, Any], panel_title: str):
        tr = st["trace"]
        t = np.asarray(tr["t_phys_s"], dtype=np.float64)
        ancs = st["anchors"]
        k_u = len(ancs)
        segs = st["segments"]
        mem = st["memory"]
        t_min, t_max = float(np.min(t)), float(np.max(t))

        _draw_regime_backdrop(ax, segs, t_min, t_max, label_top=True)
        if k_u > 0 and tr.get("shares"):
            ys = [np.asarray(tr["shares"][k], dtype=np.float64) * 100.0 for k in range(k_u)]
            cols = [ancs[k]["color"] for k in range(k_u)]
            lbls = []
            for a in ancs:
                wtag = "W" if a["first_phase"] == "warmup" else "S"
                lbls.append(f"k={a['k']}→{a['mapped_regime']} ({a['mapped_purity_pct']:.0f}%, {wtag})")
            ax.stackplot(t, ys, colors=cols, labels=lbls, alpha=0.82, edgecolor="#ffffff", linewidth=0.35, zorder=3)

        # Wind-layer switch ticks along bottom
        sw_t = mem.get("wl_switch_times_s") or []
        if sw_t:
            ax.plot(
                sw_t,
                [2.5] * len(sw_t),
                marker="^",
                linestyle="none",
                markersize=4.5,
                color="#0f172a",
                alpha=0.75,
                zorder=6,
                label=f"WL switch ({len(sw_t)})",
            )

        if t_min < -0.2 and t_max > 0.2:
            ax.text(
                0.0,
                96.0,
                " Science t=0 ",
                ha="left",
                va="top",
                fontsize=7.4,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="#334155", alpha=0.88),
                zorder=7,
            )

        ax.set_xlim(t_min, t_max)
        ax.set_ylim(0.0, 100.0)
        ax.set_xlabel("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", fontsize=8.8)
        ax.set_ylabel("Cluster Retrieval Share π_k(t) [%]", fontsize=8.8)
        ax.set_title(
            f"{panel_title}  (K={k_u}, Warmup Recall {mem.get('warmup_recall_share_pct', 0):.0f}%)",
            fontsize=9.6,
            fontweight="bold",
            pad=15,
        )
        ax.grid(True, axis="y", alpha=0.25, zorder=1)
        ncol = 2 if k_u <= 4 else 3
        ax.legend(loc="lower left", fontsize=7.0, ncol=ncol, framealpha=0.90)

    # (0,0) Stage 1 Retrieval Proportions
    _plot_retrieval_panel(axes[0, 0], primary, f"{primary['short_label']}: Cluster Retrieval Proportions π_k(t)")

    # (0,1) Stage 2 Retrieval Proportions (or Stage 1 descriptor time-series if Stage 2 absent)
    if st1 is not None and st2 is not None:
        _plot_retrieval_panel(axes[0, 1], st2, f"{st2['short_label']}: Cluster Retrieval Proportions π_k(t)")
    else:
        ax_d = axes[0, 1]
        tr = primary["trace"]
        t = np.asarray(tr["t_phys_s"], dtype=np.float64)
        _draw_regime_backdrop(ax_d, primary["segments"], float(np.min(t)), float(np.max(t)), label_top=True)
        dims = primary["descriptor"]["dims"]
        dcols = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"]
        for di in range(4):
            ax_d.plot(t, tr[f"desc_{di}"], color=dcols[di], lw=1.4, label=dims[di]["label"])
        ax_d.set_xlim(float(np.min(t)), float(np.max(t)))
        ax_d.set_xlabel("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", fontsize=8.8)
        ax_d.set_ylabel("Descriptor Value", fontsize=8.8)
        ax_d.set_title(f"{primary['short_label']}: Live 4D Regime Descriptor Evolution", fontsize=9.6, fontweight="bold", pad=15)
        ax_d.grid(True, alpha=0.25)
        ax_d.legend(loc="upper right", fontsize=7.4, ncol=2, framealpha=0.90)

    # (1,0) Descriptor Space Cluster Map (Stage 1 primary)
    ax_m = axes[1, 0]
    tr1 = primary["trace"]
    anc1 = primary["anchors"]
    mem1 = primary["memory"]
    is_wind = primary["descriptor"]["mode"] == "wind_seeing"
    d0 = np.asarray(tr1["desc_0"], dtype=np.float64)
    d1 = np.asarray(tr1["desc_1"], dtype=np.float64)
    gt1 = tr1["gt_regime"]
    ph1 = tr1["phase"]
    reg_list = primary["regime_mapping"]["matrices"]["all"]["regimes"]

    # Faint trajectory line (exclude pre-windlayers modal-bootstrap rows from wind-plane scatter)
    dmode_arr = np.rint(np.array([0 if a.get("is_modal_bootstrap") else 1 for a in anc1])) if anc1 else np.array([])
    row_is_boot = np.zeros(len(d0), dtype=bool)
    if is_wind and anc1:
        boot_ks = {a["k"] for a in anc1 if a.get("is_modal_bootstrap")}
        if boot_ks:
            cur_k_tr = tr1.get("cur_k") or []
            row_is_boot = np.array([int(cur_k_tr[i]) in boot_ks for i in range(len(d0))], dtype=bool)
    m_plot = ~row_is_boot
    if np.any(m_plot):
        ax_m.plot(d0[m_plot], d1[m_plot], color="#94a3b8", lw=0.7, alpha=0.45, zorder=1)
    for rid in reg_list:
        rcol = REGIME_COLORS.get(rid, "#475569")
        mw = m_plot & np.array([gt1[i] == rid and ph1[i] == "warmup" for i in range(len(gt1))], dtype=bool)
        ms = m_plot & np.array([gt1[i] == rid and ph1[i] == "science" for i in range(len(gt1))], dtype=bool)
        if np.any(mw):
            ax_m.scatter(d0[mw], d1[mw], s=18, marker="o", facecolors="none", edgecolors=rcol, linewidths=0.9, alpha=0.65, label=f"{rid} warmup", zorder=2)
        if np.any(ms):
            ax_m.scatter(d0[ms], d1[ms], s=22, marker="o", color=rcol, alpha=0.72, edgecolors="#ffffff", linewidths=0.3, label=f"{rid} science", zorder=3)

    rlim_v = float(mem1.get("rlim") or 0.0)
    max_fr = max([a["cum_frames"] for a in anc1] + [1])
    for a in anc1:
        if is_wind and a.get("is_modal_bootstrap"):
            continue
        cx, cy = float(a["desc"][0]), float(a["desc"][1])
        sz = 90.0 + 220.0 * (float(a["cum_frames"]) / max_fr)
        if rlim_v > 0.05:
            circ = Circle((cx, cy), rlim_v, fill=False, ls="--", lw=0.85, edgecolor=a["color"], alpha=0.38, zorder=2)
            ax_m.add_patch(circ)
        if is_wind:
            ax_m.annotate(
                "",
                xy=(cx, cy),
                xytext=(0.0, 0.0),
                arrowprops=dict(arrowstyle="->", color=a["color"], lw=1.1, alpha=0.45),
                zorder=3,
            )
        ax_m.scatter(
            [cx], [cy], s=sz, marker="D", color=a["color"], edgecolors="#0f172a", linewidths=1.2, zorder=5
        )
        # Offset text slightly radially away from origin to avoid overlap
        ang = math.atan2(cy, cx) if math.hypot(cx, cy) > 0.2 else (a["k"] * 1.1)
        ox = 10.0 * math.cos(ang)
        oy = 10.0 * math.sin(ang)
        ha = "left" if ox >= 0 else "right"
        va = "bottom" if oy >= 0 else "top"
        w_lbl = f"k={a['k']}→{a['mapped_regime']}"
        if is_wind:
            w_lbl += f"\n{a.get('wind_speed_mps', 0):.1f}m/s"
        ax_m.annotate(
            w_lbl,
            (cx, cy),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.3,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor=a["color"], alpha=0.86),
            zorder=6,
        )

    if is_wind:
        ax_m.axhline(0.0, color="#cbd5e1", lw=0.8, zorder=0)
        ax_m.axvline(0.0, color="#cbd5e1", lw=0.8, zorder=0)
        ax_m.set_aspect("equal", adjustable="datalim")
        ax_m.set_xlabel("Mean Wind Velocity Vx [m/s]  (desc[0])", fontsize=8.8)
        ax_m.set_ylabel("Mean Wind Velocity Vy [m/s]  (desc[1])", fontsize=8.8)
        ax_m.set_title(
            f"{primary['short_label']}: Wind-Plane Cluster Library (dashed = rlim={rlim_v:g})",
            fontsize=9.6,
            fontweight="bold",
        )
    else:
        dmeta = primary["descriptor"]["dims"]
        ax_m.set_xlabel(f"{dmeta[0]['label']} (desc[0])", fontsize=8.8)
        ax_m.set_ylabel(f"{dmeta[1]['label']} (desc[1])", fontsize=8.8)
        ax_m.set_title(f"{primary['short_label']}: Descriptor-Space Cluster Map", fontsize=9.6, fontweight="bold")
    ax_m.grid(True, alpha=0.25)
    ax_m.legend(loc="best", fontsize=6.9, ncol=2, framealpha=0.88)

    # (1,1) Regime x Cluster Mapping Matrix (Science Retrieval Share % + Hard Assign %)
    ax_h = axes[1, 1]
    mat_sci = primary["regime_mapping"]["matrices"]["science"]
    mat_use = mat_sci if sum(mat_sci["n_chunks"]) > 0 else primary["regime_mapping"]["matrices"]["all"]
    sh_arr = np.asarray(mat_use["mean_share_pct"], dtype=np.float64)
    ha_arr = np.asarray(mat_use["hard_assign_pct"], dtype=np.float64)
    n_r, n_k = sh_arr.shape if sh_arr.ndim == 2 else (0, 0)
    if n_r > 0 and n_k > 0:
        im = ax_h.imshow(sh_arr, aspect="auto", cmap="Blues", vmin=0.0, vmax=100.0)
        cb = fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.03)
        cb.set_label("Mean Retrieval Share [%]", fontsize=8.2)
        for ri in range(n_r):
            for ki in range(n_k):
                sv = sh_arr[ri, ki]
                hv = ha_arr[ri, ki]
                tcol = "#ffffff" if sv >= 52.0 else "#0f172a"
                txt = f"{sv:.1f}%\n({hv:.0f}%)" if (sv >= 0.5 or hv >= 0.5) else "0%"
                ax_h.text(ki, ri, txt, ha="center", va="center", fontsize=7.8, fontweight="bold" if sv >= 20.0 else "normal", color=tcol)
        ax_h.set_xticks(range(n_k))
        x_lbls = []
        for a in anc1:
            wt = "W" if a["first_phase"] == "warmup" else "S"
            if is_wind and a.get("is_modal_bootstrap"):
                x_lbls.append(f"k={a['k']} ({wt})\npre-WL")
            elif is_wind:
                x_lbls.append(f"k={a['k']} ({wt})\n{a.get('wind_speed_mps', 0):.1f}m/s")
            else:
                x_lbls.append(f"k={a['k']} ({wt})")
        ax_h.set_xticklabels(x_lbls, fontsize=7.6)
        ax_h.set_yticks(range(n_r))
        y_lbls = [
            f"{mat_use['regimes'][i]}\n(n={mat_use['n_chunks'][i]})"
            for i in range(n_r)
        ]
        ax_h.set_yticklabels(y_lbls, fontsize=8.2, fontweight="bold")
        ax_h.set_xlabel("Discovered Cluster k  (W=Warmup-born, S=Science-born)", fontsize=8.8)
        ax_h.set_ylabel("Ground-Truth Regime", fontsize=8.8)
        ax_h.set_title(
            f"{primary['short_label']}: Science Regime → Cluster Retrieval Matrix  (mean % / hard %)",
            fontsize=9.5,
            fontweight="bold",
        )
    else:
        ax_h.text(0.5, 0.5, "No cluster mapping rows", ha="center", va="center", transform=ax_h.transAxes)
        ax_h.set_axis_off()

    # (2,0) EOF/MEM Effective Sample Memory Dynamics
    ax_e = axes[2, 0]
    t1 = np.asarray(tr1["t_phys_s"], dtype=np.float64)
    w_tot = np.asarray(tr1["w_mem_total"], dtype=np.float64) / 1000.0
    w_emp = np.asarray(tr1["w_emp"], dtype=np.float64) / 1000.0
    w_pri = np.asarray(tr1["w_prior"], dtype=np.float64) / 1000.0
    nbt_k = float(mem1.get("nbtrain_fr", 12000)) / 1000.0
    _draw_regime_backdrop(ax_e, primary["segments"], float(np.min(t1)), float(np.max(t1)), label_top=True)

    for a in anc1:
        wk_k = np.asarray(tr1["w_eff"][a["k"]], dtype=np.float64) / 1000.0
        ax_e.plot(t1, wk_k, color=a["color"], lw=1.25, alpha=0.82, label=f"w_eff[k={a['k']}]")
    ax_e.plot(t1, w_tot, color="#0f172a", lw=2.0, label="Total Library Σ w_eff")
    ax_e.plot(t1, w_emp, color="#dc2626", lw=1.6, ls="--", label="Active Blended N_eff")
    ax_e.axhline(nbt_k, color="#64748b", ls=":", lw=1.25, label=f"Sliding NBtrain ({nbt_k:.0f}k)")
    if float(np.max(w_pri)) > 0.05:
        ax_e.plot(t1, w_pri, color="#0891b2", lw=1.1, ls="-.", label="Physics Prior n_prior")
    ax_e.set_xlim(float(np.min(t1)), float(np.max(t1)))
    ax_e.set_ylim(0.0, max(float(np.max(w_tot)), nbt_k) * 1.16 + 0.5)
    ax_e.set_xlabel("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", fontsize=8.8)
    ax_e.set_ylabel("Effective Samples [×10³ frames]", fontsize=8.8)
    ax_e.set_title(
        f"{primary['short_label']}: EOF/MEM Effective Sample Memory  "
        f"(Peak Σ={mem1['peak_w_mem_total']/1000:.1f}k = {mem1['mem_gain_vs_nbtrain_total']:.2f}× NBtrain)",
        fontsize=9.5,
        fontweight="bold",
        pad=15,
    )
    ax_e.grid(True, alpha=0.25)
    ax_e.legend(loc="upper left", fontsize=6.9, ncol=2, framealpha=0.90)

    # (2,1) Live Out-of-Sample Predictive Gain & Overfit Ratio
    ax_g = axes[2, 1]
    t_all_min = float(np.min(t1))
    t_all_max = float(np.max(t1))
    if st2 is not None:
        t2 = np.asarray(st2["trace"]["t_phys_s"], dtype=np.float64)
        t_all_min = min(t_all_min, float(np.min(t2)))
        t_all_max = max(t_all_max, float(np.max(t2)))
    _draw_regime_backdrop(ax_g, primary["segments"], t_all_min, t_all_max, label_top=True)

    for st_i, col_oos, col_in, tag in (
        (st1, "#2563eb", "#93c5fd", "Stg1 (AO3k)"),
        (st2, "#ea580c", "#fdba74", "Stg2 (SCExAO)"),
    ):
        if st_i is None:
            continue
        tri = st_i["trace"]
        ti = np.asarray(tri["t_phys_s"], dtype=np.float64)
        ea = np.asarray(tri["eof_active"], dtype=np.float64)
        oos = np.asarray(tri["var_red_oos_pct"], dtype=np.float64)
        ins = np.asarray(tri["var_red_in_pct"], dtype=np.float64)
        m_act = ea >= 1.5
        if np.any(m_act):
            ax_g.plot(ti[m_act], oos[m_act], color=col_oos, lw=1.7, label=f"{tag} OOS ΔVar [%]")
            ax_g.plot(ti[m_act], ins[m_act], color=col_in, lw=1.0, ls="--", alpha=0.85, label=f"{tag} In-sample ΔVar [%]")

    ax_g.axhline(0.0, color="#64748b", lw=0.85, ls=":")
    ax_g.set_xlim(t_all_min, t_all_max)
    ax_g.set_xlabel("Physical Time t [s]  (< 0 Warmup | ≥ 0 Science)", fontsize=8.8)
    ax_g.set_ylabel("Predictive Variance Reduction ΔVar [%]", fontsize=8.8)

    # Secondary axis for Stage-1 overfit ratio
    ax_ov = ax_g.twinx()
    ea1 = np.asarray(tr1["eof_active"], dtype=np.float64)
    ov1 = np.asarray(tr1["overfit_ratio"], dtype=np.float64)
    m_ov = (ea1 >= 1.5) & (ov1 > 0.05) & (ov1 < 3.0)
    if np.any(m_ov):
        ax_ov.plot(t1[m_ov], ov1[m_ov], color="#475569", lw=1.0, ls=":", alpha=0.75, label="Stg1 Overfit Ratio")
        ax_ov.axhline(1.0, color="#94a3b8", lw=0.7, ls="--", alpha=0.6)
        ax_ov.set_ylim(0.4, max(1.5, float(np.nanmax(ov1[m_ov])) * 1.15))
    ax_ov.set_ylabel("Overfit Ratio (OOS / In-Sample RMS)", fontsize=8.2, color="#475569")
    ax_ov.tick_params(axis="y", labelcolor="#475569", labelsize=8.0)

    ax_g.set_title("Live Out-of-Sample Predictive Gain ΔVar [%] & Generalization Over Regimes", fontsize=9.5, fontweight="bold", pad=15)
    ax_g.grid(True, alpha=0.25)
    h1, l1 = ax_g.get_legend_handles_labels()
    h2, l2 = ax_ov.get_legend_handles_labels()
    ax_g.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0, ncol=2, framealpha=0.90)

    out_png = os.path.join(out_dir, "eof_mem_reg_summary_3x2.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return True
