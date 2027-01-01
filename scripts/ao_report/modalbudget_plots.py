# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Fast C-backed real-time modal residual variance breakdown loader & figure generator.

Runs the standalone C+OpenMP binary ``cacao-modalbudget-replay`` on Stage 1 & Stage 2
telemetry (or reuses cached ``modalbudget_stg{1,2}.{csv,_pm.fits,_wf.fits}`` artifacts),
writes ``modalbudget_stats.json``, and renders two publication figures:
  - ``modalbudget_timetrace_3x2.png`` (plot slot 29)
  - ``modalbudget_modal_2d.png``      (plot slot 30, zero-redundancy kx >= 0 half-plane)
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

COLORS = {
    "phot": "#2563eb",
    "ron": "#06b6d4",
    "lag_pred": "#f97316",
    "dc_leak": "#eab308",
    "vib": "#e11d48",
    "probe": "#a855f7",
    "tlm_tot": "#111827",
    "nopf": "#6b7280",
    "colored_gap": "#f59e0b",
    "petal": "#8b5cf6",
    "dc_ncpa": "#ec4899",
    "mid_oob": "#94a3b8",
    "fitting": "#cbd5e1",
    "gt_tot": "#0f172a",
}


def _find_modalbudget_replay_bin() -> str | None:
    """Locate the installed standalone ``cacao-modalbudget-replay`` C binary."""
    here = Path(__file__).resolve().parent
    cands: list[Path] = []
    for env_key in ("MILK_INSTALLDIR", "MILK_INSTALL_ROOT", "MILK_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            cands.append(Path(val) / "bin" / "cacao-modalbudget-replay")
    hit = shutil.which("cacao-modalbudget-replay")
    if hit:
        cands.append(Path(hit))
    # Common local milk install sibling checkout
    milk_inst_root = here.parent.parent.parent / "milk" / "_install"
    if milk_inst_root.is_dir():
        for p in sorted(milk_inst_root.glob("*/bin/cacao-modalbudget-replay"), reverse=True):
            cands.append(p)
    for cand in cands:
        if cand and cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


def _read_csv_columns(csv_path: str) -> tuple[list[str], dict[str, np.ndarray]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return [], {}
        rows = list(reader)
    if not rows:
        return header, {}
    arr = np.asarray([[float(x) for x in r] for r in rows], dtype=np.float64)
    cols = {name: arr[:, idx] for idx, name in enumerate(header)}
    return header, cols


def _summarize_stage_csv(
    csv_path: str,
    pm_path: str,
    wf_path: str,
    stage: int,
    t_ss_req: float = 3.0,
) -> dict | None:
    header, cols = _read_csv_columns(csv_path)
    if not cols or "t_phys_s" not in cols:
        return None
    t = cols["t_phys_s"]
    n_slices = int(t.size)
    if n_slices == 0:
        return None
    t_end = float(t[-1])
    t_ss = float(t_ss_req) if t_end > (t_ss_req + 1.0) else max(0.0, 0.15 * t_end)
    mask = t >= t_ss
    if not np.any(mask):
        mask = np.ones(n_slices, dtype=bool)

    def _ss_rms(vkey: str) -> float:
        if vkey not in cols:
            return 0.0
        v = float(np.mean(cols[vkey][mask]))
        return math.sqrt(max(v, 0.0))

    def _ss_mean(key: str, default: float = 0.0) -> float:
        if key not in cols:
            return default
        return float(np.mean(cols[key][mask]))

    nopf_var = (
        cols.get("nopf_lag_var", np.zeros_like(t)) + cols.get("nopf_noise_var", np.zeros_like(t))
    )
    tot_var_ss = float(np.mean(cols["tot_sky_var"][mask]))
    nopf_var_ss = float(np.mean(nopf_var[mask]))
    pf_var_red = (
        100.0 * (nopf_var_ss - tot_var_ss) / nopf_var_ss if nopf_var_ss > 1e-12 else 0.0
    )

    n_modes = 0
    if os.path.isfile(pm_path):
        try:
            from astropy.io import fits

            with fits.open(pm_path) as hdul:
                n_modes = int(hdul[0].header.get("NAXIS1", 0))
        except Exception:
            n_modes = 0

    # Extract radial mode-band summaries from b<m0>_<m1>_tot_var columns
    bands: list[dict] = []
    for name in header:
        if not (name.startswith("b") and name.endswith("_tot_var")):
            continue
        stem = name[: -len("_tot_var")]
        parts = stem[1:].split("_")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            continue
        m0, m1 = int(parts[0]), int(parts[1])
        bands.append(
            {
                "label": f"m{m0}–{m1}",
                "m0": m0,
                "m1": m1,
                "tot_nm": _ss_rms(f"{stem}_tot_var"),
                "phot_nm": _ss_rms(f"{stem}_phot_var"),
                "ron_nm": _ss_rms(f"{stem}_ron_var"),
                "lag_nm": _ss_rms(f"{stem}_lag_var"),
            }
        )
    if n_modes == 0 and bands:
        n_modes = max(int(b["m1"]) for b in bands)

    solve_ms = cols.get("solve_ms", np.zeros_like(t))
    dt_sl = float(np.median(np.diff(t))) if n_slices > 1 else t_end
    fs_hz = round(256.0 / dt_sl, 1) if dt_sl > 1e-6 else (2000.0 if stage == 2 else 1000.0)

    return {
        "stage": int(stage),
        "n_modes": int(n_modes),
        "n_slices": n_slices,
        "n_ss_slices": int(np.sum(mask)),
        "t_end_s": round(t_end, 3),
        "t_ss_s": round(t_ss, 3),
        "fs_hz": fs_hz,
        "tot_sky_nm": round(_ss_rms("tot_sky_var"), 3),
        "phot_nm": round(_ss_rms("phot_var"), 3),
        "ron_nm": round(_ss_rms("ron_var"), 3),
        "lag_pred_nm": round(_ss_rms("lag_pred_var"), 3),
        "dc_leak_nm": round(_ss_rms("dc_leak_var"), 3),
        "vib_nm": round(_ss_rms("vib_var"), 3),
        "probe_nm": round(_ss_rms("probe_var"), 3),
        "overshoot_nm": round(
            math.sqrt(float(np.mean(cols["overshoot_nm"][mask] ** 2)))
            if "overshoot_nm" in cols
            else 0.0,
            3,
        ),
        "noise_xeof_nm": round(
            math.sqrt(float(np.mean(cols["noise_xeof_nm"][mask] ** 2)))
            if "noise_xeof_nm" in cols
            else 0.0,
            3,
        ),
        "nopf_tot_nm": round(math.sqrt(max(nopf_var_ss, 0.0)), 3),
        "nopf_lag_nm": round(_ss_rms("nopf_lag_var"), 3),
        "nopf_noise_nm": round(_ss_rms("nopf_noise_var"), 3),
        "pf_var_red_pct": round(pf_var_red, 2),
        "wfs_obs_nm": round(
            math.sqrt(float(np.mean(cols["wfs_obs_nm"][mask] ** 2)))
            if "wfs_obs_nm" in cols
            else 0.0,
            3,
        ),
        "wfs_mod_nm": round(
            math.sqrt(float(np.mean(cols["wfs_mod_nm"][mask] ** 2)))
            if "wfs_mod_nm" in cols
            else 0.0,
            3,
        ),
        "closure_ratio": round(_ss_mean("closure_ratio", 1.0), 5),
        "emp_vs_fisher": round(_ss_mean("emp_vs_fisher", 0.0), 4),
        "wfs_rho_d": round(_ss_mean("wfs_rho_d", 0.0), 5),
        "eta_phot": round(_ss_mean("eta_phot", 1.0), 4),
        "g_med": round(_ss_mean("g_med", 0.0), 5),
        "a_med": round(_ss_mean("a_med", 0.0), 5),
        "mu_med": round(_ss_mean("mu_med", 0.0), 4),
        "solve_ms_med": round(float(np.median(solve_ms)), 3),
        "solve_ms_p95": round(float(np.percentile(solve_ms, 95)), 3),
        "bands": bands,
        "csv_file": os.path.basename(csv_path),
        "pm_fits_file": os.path.basename(pm_path) if os.path.isfile(pm_path) else "",
        "wf_fits_file": os.path.basename(wf_path) if os.path.isfile(wf_path) else "",
    }


def _compute_stage_ground_truth(
    out_dir: str,
    t_grid: np.ndarray,
    tlm_tot_var: np.ndarray,
    stage: int,
    tau_s: float = 1.5,
    t_ss: float = 3.0,
) -> tuple[dict[str, np.ndarray], dict[str, float]] | None:
    """Compute causal-EWMA ground-truth WFE reconciliation aligned onto ``t_grid``."""
    wf_ts_p = os.path.join(out_dir, "wf_timeseries.csv")
    pup_p = os.path.join(out_dir, "telemetry", "csim_pup.fits")
    if not os.path.isfile(pup_p):
        pup_p = os.path.join(out_dir, "csim_pup.fits")
    cm_p = os.path.join(out_dir, "telemetry", f"calib_stg{stage}", "CMmodesDM.fits")
    wf_raw_p = os.path.join(out_dir, "telemetry", "wf_full_raw.fits")
    dm1_p = os.path.join(out_dir, "telemetry", "dm_full_opd_stg1.fits")
    wf_fin_p = os.path.join(out_dir, "telemetry", "wf_full_final.fits")

    if not (os.path.isfile(wf_ts_p) and os.path.isfile(pup_p) and os.path.isfile(cm_p)):
        return None
    if stage == 1 and not (os.path.isfile(wf_raw_p) and os.path.isfile(dm1_p)):
        return None
    if stage == 2 and not os.path.isfile(wf_fin_p):
        return None

    try:
        from astropy.io import fits
        from scipy.ndimage import label as nd_label
        from ao_report.tlm_loaders import _gather_cm_modes, _parse_bench_dm_cfgs
    except Exception:
        return None

    wf_ts = np.loadtxt(wf_ts_p, delimiter=",", skiprows=1, dtype=np.float64)
    if wf_ts.ndim != 2 or wf_ts.shape[1] < 11:
        return None
    t_wf = wf_ts[:, 1]
    if stage == 1:
        v_tot_hi = wf_ts[:, 3] ** 2
        v_out_hi = wf_ts[:, 8] ** 2
    else:
        v_tot_hi = wf_ts[:, 4] ** 2
        v_out_hi = wf_ts[:, 10] ** 2

    n_t = int(t_grid.size)
    dt_sl = float(np.median(np.diff(t_grid))) if n_t > 1 else 0.256
    lam = min(1.0, dt_sl / max(tau_s, dt_sl))
    gt_tot = np.zeros(n_t, dtype=np.float64)
    gt_out = np.zeros(n_t, dtype=np.float64)
    for k in range(n_t):
        t0 = 0.0 if k == 0 else float(t_grid[k - 1])
        t1 = float(t_grid[k])
        i0 = int(np.searchsorted(t_wf, t0, side="left"))
        i1 = int(np.searchsorted(t_wf, t1, side="right"))
        if i1 <= i0:
            i1 = min(t_wf.size, i0 + 1)
        mt = float(np.mean(v_tot_hi[i0:i1]))
        mo = float(np.mean(v_out_hi[i0:i1]))
        if k == 0:
            gt_tot[k], gt_out[k] = mt, mo
        else:
            gt_tot[k] = (1.0 - lam) * gt_tot[k - 1] + lam * mt
            gt_out[k] = (1.0 - lam) * gt_out[k - 1] + lam * mo

    pup = np.asarray(fits.getdata(pup_p), dtype=np.float64)
    m_p = pup > 0.5
    lbl, n_isl = nd_label(m_p)
    active_idx = np.flatnonzero(m_p)
    isl_id = lbl.ravel()[active_idx]
    w_act = pup.ravel()[active_idx] ** 2
    w_act /= float(np.sum(w_act))
    sw_act = np.sqrt(w_act)

    if stage == 1:
        wf_cube = np.asarray(fits.getdata(wf_raw_p), dtype=np.float64) - np.asarray(
            fits.getdata(dm1_p), dtype=np.float64
        )
    else:
        wf_cube = np.asarray(fits.getdata(wf_fin_p), dtype=np.float64)

    n_gt = int(wf_cube.shape[0])
    t_end = float(t_wf[-1]) if t_wf.size else float(t_grid[-1])
    t_gt = (np.arange(n_gt, dtype=np.float64) + 0.5) * (t_end / float(max(n_gt, 1)))
    s_all = wf_cube.reshape(n_gt, -1)[:, active_idx]
    s_all = s_all - (s_all @ w_act)[:, None]

    s_nopet = s_all.copy()
    for isl in range(1, int(n_isl) + 1):
        im = isl_id == isl
        wi = w_act[im]
        wi_sum = float(np.sum(wi))
        if wi_sum > 1e-12:
            pi = (s_all[:, im] @ wi) / wi_sum
            s_nopet[:, im] -= pi[:, None]

    dm_cfgs = _parse_bench_dm_cfgs(out_dir)
    dm_cfg = (
        dm_cfgs[stage - 1]
        if stage - 1 < len(dm_cfgs) and isinstance(dm_cfgs[stage - 1], dict)
        else {"dm_diam": 0.984375 if stage == 1 else 0.9986413, "if_coupling": 0.08 if stage == 1 else 0.15}
    )
    m_mat, _ = _gather_cm_modes(cm_p, dm_cfg, pup.shape[0], active_idx, w_act, sw_act)
    q_stg, _ = np.linalg.qr(m_mat, mode="reduced")
    proj_tot = (s_all * sw_act[None, :]) @ q_stg
    proj_nopet = (s_nopet * sw_act[None, :]) @ q_stg

    in_tot_fr = np.sum(proj_tot**2, axis=1)
    in_nopet_fr = np.sum(proj_nopet**2, axis=1)
    in_pet_fr = np.maximum(in_tot_fr - in_nopet_fr, 0.0)

    win_dc = max(8, int(round(3.0 * n_gt / max(t_end, 1.0))))
    in_dc_fr = np.zeros(n_gt, dtype=np.float64)
    for k in range(n_gt):
        k0 = max(0, k - win_dc + 1)
        nw = k - k0 + 1
        sub = proj_nopet[k0 : k + 1]
        mu = np.mean(sub, axis=0)
        v_raw = float(np.sum(mu**2))
        v_ac = float(np.sum(np.var(sub, axis=0))) if nw > 2 else 0.0
        in_dc_fr[k] = max(0.0, v_raw - v_ac / float(max(nw, 1)))
    in_ac_nopet_fr = np.maximum(in_nopet_fr - in_dc_fr, 0.0)

    gt_stg_in = np.zeros(n_t, dtype=np.float64)
    gt_stg_pet = np.zeros(n_t, dtype=np.float64)
    gt_stg_dc = np.zeros(n_t, dtype=np.float64)
    gt_stg_ac = np.zeros(n_t, dtype=np.float64)
    for k in range(n_t):
        t0 = 0.0 if k == 0 else float(t_grid[k - 1])
        t1 = float(t_grid[k])
        i0 = int(np.searchsorted(t_gt, t0, side="left"))
        i1 = int(np.searchsorted(t_gt, t1, side="right"))
        if i1 <= i0:
            i0 = max(0, min(n_gt - 1, i0))
            i1 = i0 + 1
        v_si = float(np.mean(in_tot_fr[i0:i1]))
        v_sp = float(np.mean(in_pet_fr[i0:i1]))
        v_sd = float(np.mean(in_dc_fr[i0:i1]))
        v_sa = float(np.mean(in_ac_nopet_fr[i0:i1]))
        if k == 0:
            gt_stg_in[k], gt_stg_pet[k], gt_stg_dc[k], gt_stg_ac[k] = v_si, v_sp, v_sd, v_sa
        else:
            gt_stg_in[k] = (1.0 - lam) * gt_stg_in[k - 1] + lam * v_si
            gt_stg_pet[k] = (1.0 - lam) * gt_stg_pet[k - 1] + lam * v_sp
            gt_stg_dc[k] = (1.0 - lam) * gt_stg_dc[k - 1] + lam * v_sd
            gt_stg_ac[k] = (1.0 - lam) * gt_stg_ac[k - 1] + lam * v_sa

    gt_colored_gap = np.maximum(gt_stg_ac - tlm_tot_var, 0.0)
    gt_rem_out = np.maximum(gt_tot - gt_stg_in, 0.0)
    gt_fit = np.minimum(gt_out, gt_rem_out)
    gt_mid_oob = np.maximum(gt_rem_out - gt_fit, 0.0)

    series = {
        "t_phys_s": t_grid,
        "gt_tot_var": gt_tot,
        "gt_stg_in_var": gt_stg_in,
        "gt_stg_pet_var": gt_stg_pet,
        "gt_stg_dc_var": gt_stg_dc,
        "gt_stg_ac_nopet_var": gt_stg_ac,
        "gt_colored_wfs_gap_var": gt_colored_gap,
        "gt_mid_oob_var": gt_mid_oob,
        "gt_fit_var": gt_fit,
    }

    mask = t_grid >= t_ss
    if not np.any(mask):
        mask = np.ones(n_t, dtype=bool)

    def _srms(arr: np.ndarray) -> float:
        return round(math.sqrt(max(float(np.mean(arr[mask])), 0.0)), 3)

    v_tlm_ss = float(np.mean(tlm_tot_var[mask]))
    v_ac_ss = float(np.mean(gt_stg_ac[mask]))
    tlm_share = 100.0 * min(v_tlm_ss / max(v_ac_ss, 1e-12), 1.0)
    summary = {
        "gt_tot_pupil_nm": _srms(gt_tot),
        "gt_stg_in_nm": _srms(gt_stg_in),
        "gt_stg_ac_nopet_nm": _srms(gt_stg_ac),
        "gt_stg_petal_nm": _srms(gt_stg_pet),
        "gt_stg_dc_ncpa_nm": _srms(gt_stg_dc),
        "gt_colored_wfs_gap_nm": _srms(gt_colored_gap),
        "gt_mid_oob_nm": _srms(gt_mid_oob),
        "gt_out_fitting_nm": _srms(gt_fit),
        "tlm_share_of_in_ac_pct": round(tlm_share, 1),
    }
    return series, summary


def _write_gt_csv(gt_csv_p: str, series: dict[str, np.ndarray]) -> None:
    keys = [
        "t_phys_s",
        "gt_tot_var",
        "gt_stg_in_var",
        "gt_stg_pet_var",
        "gt_stg_dc_var",
        "gt_stg_ac_nopet_var",
        "gt_colored_wfs_gap_var",
        "gt_mid_oob_var",
        "gt_fit_var",
    ]
    n = int(series["t_phys_s"].size)
    with open(gt_csv_p, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(keys) + "\n")
        for i in range(n):
            vals = [f"{float(series[k][i]):.4f}" for k in keys]
            fh.write(",".join(vals) + "\n")


def load_or_run_modalbudget(
    out_dir: str,
    force: bool = False,
    n_threads: int = 8,
) -> dict | None:
    """Run ``cacao-modalbudget-replay`` (if needed) and return structured modalbudget stats."""
    replay_bin = _find_modalbudget_replay_bin()
    tdir = os.path.join(out_dir, "telemetry")
    stages_out: dict[str, dict] = {}

    for stg in (1, 2):
        csv_p = os.path.join(out_dir, f"modalbudget_stg{stg}.csv")
        pm_p = os.path.join(out_dir, f"modalbudget_stg{stg}_pm.fits")
        wf_p = os.path.join(out_dir, f"modalbudget_stg{stg}_wf.fits")
        gt_csv_p = os.path.join(out_dir, f"modalbudget_gt_stg{stg}.csv")
        has_tlm = bool(glob.glob(os.path.join(tdir, f"aol{stg}_modevalOL_*.fits")))
        need_run = force or not (os.path.isfile(csv_p) and os.path.isfile(pm_p))

        if need_run and has_tlm and replay_bin is not None:
            cmd = [
                replay_bin,
                "--rundir",
                out_dir,
                "--stage",
                str(stg),
                "--outcsv",
                csv_p,
                "--outfits",
                pm_p,
                "--outwf",
                wf_p,
                "--threads",
                str(max(1, int(n_threads))),
                "--quiet",
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if res.returncode != 0:
                    print(
                        f"[cacaosim-ao-report] Warning: cacao-modalbudget-replay stg{stg} "
                        f"failed (rc={res.returncode}): {res.stderr.strip()}"
                    )
            except Exception as exc:
                print(
                    f"[cacaosim-ao-report] Warning: cacao-modalbudget-replay stg{stg} "
                    f"raised {exc}"
                )

        if os.path.isfile(csv_p):
            st_sum = _summarize_stage_csv(csv_p, pm_p, wf_p, stage=stg)
            if st_sum is not None:
                # Attach aligned ground-truth reconciliation if simulation wavefronts exist
                _, cols = _read_csv_columns(csv_p)
                if cols and "t_phys_s" in cols and "tot_sky_var" in cols:
                    gt_need = force or not os.path.isfile(gt_csv_p)
                    gt_sum: dict[str, float] | None = None
                    if gt_need:
                        gt_res = _compute_stage_ground_truth(
                            out_dir,
                            cols["t_phys_s"],
                            cols["tot_sky_var"],
                            stage=stg,
                            tau_s=1.5,
                            t_ss=float(st_sum.get("t_ss_s", 3.0)),
                        )
                        if gt_res is not None:
                            gt_series, gt_sum = gt_res
                            _write_gt_csv(gt_csv_p, gt_series)
                    elif os.path.isfile(gt_csv_p):
                        _, gcols = _read_csv_columns(gt_csv_p)
                        if gcols and "gt_tot_var" in gcols:
                            t_g = gcols["t_phys_s"]
                            mk = t_g >= float(st_sum.get("t_ss_s", 3.0))
                            if not np.any(mk):
                                mk = np.ones(t_g.size, dtype=bool)
                            v_tlm_ss = float(np.mean(cols["tot_sky_var"][mk]))
                            v_ac_ss = float(np.mean(gcols["gt_stg_ac_nopet_var"][mk]))
                            gt_sum = {
                                "gt_tot_pupil_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_tot_var"][mk])), 0.0)), 3
                                ),
                                "gt_stg_in_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_stg_in_var"][mk])), 0.0)), 3
                                ),
                                "gt_stg_ac_nopet_nm": round(math.sqrt(max(v_ac_ss, 0.0)), 3),
                                "gt_stg_petal_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_stg_pet_var"][mk])), 0.0)), 3
                                ),
                                "gt_stg_dc_ncpa_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_stg_dc_var"][mk])), 0.0)), 3
                                ),
                                "gt_colored_wfs_gap_nm": round(
                                    math.sqrt(
                                        max(float(np.mean(gcols["gt_colored_wfs_gap_var"][mk])), 0.0)
                                    ),
                                    3,
                                ),
                                "gt_mid_oob_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_mid_oob_var"][mk])), 0.0)), 3
                                ),
                                "gt_out_fitting_nm": round(
                                    math.sqrt(max(float(np.mean(gcols["gt_fit_var"][mk])), 0.0)), 3
                                ),
                                "tlm_share_of_in_ac_pct": round(
                                    100.0 * min(v_tlm_ss / max(v_ac_ss, 1e-12), 1.0), 1
                                ),
                            }
                    if gt_sum is not None:
                        st_sum["ground_truth"] = gt_sum
                        st_sum["gt_csv_file"] = os.path.basename(gt_csv_p)
                stages_out[f"stage{stg}"] = st_sum

    if not stages_out:
        stats_p = os.path.join(out_dir, "modalbudget_stats.json")
        if os.path.isfile(stats_p):
            try:
                with open(stats_p, "r", encoding="utf-8") as fh:
                    cached = json.load(fh)
                if isinstance(cached, dict) and cached.get("stages"):
                    return cached
            except Exception:
                pass
        return None

    result = {
        "enabled": True,
        "engine": "cacao-modalbudget-replay (AOloopControl/modalbudget)",
        "stages": stages_out,
    }
    stats_p = os.path.join(out_dir, "modalbudget_stats.json")
    try:
        with open(stats_p, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
    except Exception:
        pass
    return result


def _extract_mode_spatial_freqs(
    cm_path: str, dm_diam: float, pup_diam: float = 0.9375
) -> tuple[np.ndarray, np.ndarray]:
    """Dominant 2D spatial frequency (kx, ky) [cyc/pup] in unique right half-plane kx >= 0."""
    from astropy.io import fits

    cm = np.asarray(fits.getdata(cm_path), dtype=np.float64)
    nm, ny, nx = cm.shape
    d_pup_act = (pup_diam / max(dm_diam, 0.1)) * float(nx)
    nfft = 128
    fk = np.fft.fftfreq(nfft) * d_pup_act
    kx_out = np.zeros(nm, dtype=np.float64)
    ky_out = np.zeros(nm, dtype=np.float64)

    yy, xx = np.mgrid[:ny, :nx] - 0.5 * (nx - 1)
    win = np.where(np.hypot(xx, yy) <= 0.52 * d_pup_act, 1.0, 0.0)
    chunk = 256
    for i0 in range(0, nm, chunk):
        i1 = min(nm, i0 + chunk)
        sub = cm[i0:i1] * win[None, :, :]
        sub = sub - np.mean(sub, axis=(1, 2), keepdims=True)
        ft = np.fft.fft2(sub, s=(nfft, nfft), axes=(1, 2))
        pw = ft.real**2 + ft.imag**2
        pw[:, 0, 0] = 0.0
        flat_idx = np.argmax(pw.reshape(i1 - i0, -1), axis=1)
        iy = flat_idx // nfft
        ix = flat_idx % nfft
        kx = fk[ix]
        ky = fk[iy]
        # Canonicalize into unique right half-plane (kx > 0, or kx == 0 and ky >= 0)
        flip = (kx < 0.0) | ((kx == 0.0) & (ky < 0.0))
        kx_out[i0:i1] = np.where(flip, -kx, kx)
        ky_out[i0:i1] = np.where(flip, -ky, ky)
    return kx_out, ky_out


def _rms_arr(var: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(var, 0.0))


def _resolve_stages(out_dir: str, data: dict | None) -> dict[str, dict]:
    mb = data.get("modalbudget") if isinstance(data, dict) else None
    if not isinstance(mb, dict) or not mb.get("stages"):
        stats_p = os.path.join(out_dir, "modalbudget_stats.json")
        if os.path.isfile(stats_p):
            try:
                with open(stats_p, "r", encoding="utf-8") as fh:
                    mb = json.load(fh)
            except Exception:
                mb = None
    if not isinstance(mb, dict) or not mb.get("stages"):
        mb = load_or_run_modalbudget(out_dir)
    if not isinstance(mb, dict):
        return {}
    stages = mb.get("stages")
    return stages if isinstance(stages, dict) else {}


def plot_modalbudget_timetrace(out_dir: str, data: dict | None = None) -> str | None:
    """Render ``modalbudget_timetrace_3x2.png`` (plot slot 29)."""
    stages = _resolve_stages(out_dir, data)
    active = [
        (stg, stages[f"stage{stg}"])
        for stg in (1, 2)
        if f"stage{stg}" in stages
        and os.path.isfile(os.path.join(out_dir, f"modalbudget_stg{stg}.csv"))
    ]
    if not active:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    ncols = len(active)
    has_any_gt = any(
        os.path.isfile(os.path.join(out_dir, f"modalbudget_gt_stg{stg}.csv"))
        for stg, _ in active
    )
    nrows = 4 if has_any_gt else 3
    h_ratios = [1.22, 1.12, 1.28, 0.82] if has_any_gt else [1.25, 1.15, 0.85]
    fig = plt.figure(figsize=(8.6 * ncols, 13.8 if has_any_gt else 11.2), dpi=180)
    gs = gridspec.GridSpec(
        nrows,
        ncols,
        height_ratios=h_ratios,
        hspace=0.38,
        wspace=0.22 if ncols > 1 else 0.15,
        left=0.065,
        right=0.935,
        top=0.920 if has_any_gt else 0.905,
        bottom=0.045 if has_any_gt else 0.055,
    )

    stage_labels = {
        1: "Stage 1 — AO3k NIR PyWFS",
        2: "Stage 2 — SCExAO Vis PyWFS",
    }

    for col_i, (stg, st_meta) in enumerate(active):
        csv_p = os.path.join(out_dir, f"modalbudget_stg{stg}.csv")
        _, c = _read_csv_columns(csv_p)
        t = c["t_phys_s"]
        t_max = float(t[-1]) if t.size else 30.0
        t_ss = float(st_meta.get("t_ss_s", 3.0))

        # Row 0: Stacked On-Sky Physical Variance [nm^2]
        ax0 = fig.add_subplot(gs[0, col_i])
        y_stack = [
            c["phot_var"],
            c["ron_var"],
            c["lag_pred_var"],
            c["dc_leak_var"],
            c["vib_var"],
        ]
        lbls = [
            f"Photon ({st_meta['phot_nm']:.1f} nm)",
            f"Readout ({st_meta['ron_nm']:.1f} nm)",
            f"Lag / Pred ({st_meta['lag_pred_nm']:.1f} nm)",
            f"DC / Leak ({st_meta['dc_leak_nm']:.1f} nm)",
            f"Narrowband Vib ({st_meta['vib_nm']:.1f} nm)",
        ]
        cols_s = [
            COLORS["phot"],
            COLORS["ron"],
            COLORS["lag_pred"],
            COLORS["dc_leak"],
            COLORS["vib"],
        ]
        ax0.stackplot(t, y_stack, labels=lbls, colors=cols_s, alpha=0.86)
        ax0.plot(
            t,
            c["tot_sky_var"],
            color=COLORS["tlm_tot"],
            lw=1.6,
            label=f"Total Sky ({st_meta['tot_sky_nm']:.1f} nm)",
        )
        m_hi = t >= min(1.0, 0.1 * t_max)
        ymax0 = float(np.max(c["tot_sky_var"][m_hi])) * 1.32 if np.any(m_hi) else 100.0
        ax0.set_xlim(0.0, t_max)
        ax0.set_ylim(0.0, max(ymax0, 1.0))
        ax0.set_ylabel("Variance [nm$^2$]")
        ax0.grid(alpha=0.22, lw=0.6)
        ax0.set_title(
            f"{stage_labels[stg]} ({st_meta['n_modes']} m @ {st_meta['fs_hz']:.0f} Hz)\n"
            f"Stacked Variance: Tot = {st_meta['tot_sky_nm']:.1f} nm vs "
            f"No-PF = {st_meta['nopf_tot_nm']:.1f} nm "
            f"(−{st_meta['pf_var_red_pct']:.1f}% var)",
            fontsize=9.5,
            fontweight="bold",
        )
        ax0.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.92)

        # Row 1: Component RMS Evolution [nm] vs No-PF Counterfactual
        ax1 = fig.add_subplot(gs[1, col_i])
        nopf_v = c["nopf_lag_var"] + c["nopf_noise_var"]
        ax1.plot(
            t,
            _rms_arr(nopf_v),
            color=COLORS["nopf"],
            lw=1.5,
            ls="--",
            alpha=0.92,
            label=f"No-PF Counterfactual ({st_meta['nopf_tot_nm']:.1f} nm)",
        )
        ax1.plot(t, _rms_arr(c["tot_sky_var"]), color=COLORS["tlm_tot"], lw=2.0, label="Total Sky")
        ax1.plot(t, _rms_arr(c["lag_pred_var"]), color=COLORS["lag_pred"], lw=1.7, label="Lag / Pred")
        ax1.plot(t, _rms_arr(c["phot_var"]), color=COLORS["phot"], lw=1.6, label="Photon")
        ax1.plot(t, _rms_arr(c["ron_var"]), color=COLORS["ron"], lw=1.4, label="RON")
        ax1.plot(t, _rms_arr(c["vib_var"]), color=COLORS["vib"], lw=1.4, label="Vib")
        if "overshoot_nm" in c:
            ax1.plot(
                t,
                c["overshoot_nm"],
                color="#991b1b",
                lw=1.1,
                ls=":",
                label=f"Overshoot ({st_meta['overshoot_nm']:.1f} nm)",
            )
        m_ss = t >= t_ss
        ref_rms = _rms_arr(nopf_v[m_ss]) if np.any(m_ss) else _rms_arr(nopf_v)
        ymax1 = max(float(np.percentile(ref_rms, 99)) * 1.24, 5.0)
        ax1.set_xlim(0.0, t_max)
        ax1.set_ylim(0.0, ymax1)
        ax1.set_ylabel("RMS [nm OPD]")
        ax1.grid(alpha=0.22, lw=0.6)
        ax1.set_title("Per-Component On-Sky RMS Evolution [nm] & Predictive Gain", fontsize=9.2)
        ax1.legend(loc="upper right", ncol=3, fontsize=7.2, framealpha=0.92)

        # Optional Row 2: Full Simulation Ground-Truth Reconciliation (Telemetry + WFS-Blind Terms)
        qa_row = 3 if has_any_gt else 2
        if has_any_gt:
            ax_gt = fig.add_subplot(gs[2, col_i])
            gt_csv_p = os.path.join(out_dir, f"modalbudget_gt_stg{stg}.csv")
            gt_meta = st_meta.get("ground_truth") if isinstance(st_meta.get("ground_truth"), dict) else {}
            if os.path.isfile(gt_csv_p):
                _, gc = _read_csv_columns(gt_csv_p)
                n_m = min(t.size, gc["t_phys_s"].size)
                tg = t[:n_m]
                gt_stack = [
                    c["phot_var"][:n_m] + c["ron_var"][:n_m],
                    c["lag_pred_var"][:n_m] + c["dc_leak_var"][:n_m] + c["vib_var"][:n_m],
                    gc["gt_colored_wfs_gap_var"][:n_m],
                    gc["gt_stg_pet_var"][:n_m],
                    gc["gt_stg_dc_var"][:n_m],
                ]
                gt_lbls = [
                    f"Tlm Phot+RON ({math.hypot(st_meta['phot_nm'], st_meta['ron_nm']):.1f} nm)",
                    f"Tlm Lag+DC+Vib ({math.sqrt(st_meta['lag_pred_nm']**2+st_meta['dc_leak_nm']**2+st_meta['vib_nm']**2):.1f} nm)",
                    f"WFS-Blind Colored ({gt_meta.get('gt_colored_wfs_gap_nm', 0.0):.1f} nm)",
                    f"Island Petal Piston ({gt_meta.get('gt_stg_petal_nm', 0.0):.1f} nm)",
                    f"Static DC / NCPA ({gt_meta.get('gt_stg_dc_ncpa_nm', 0.0):.1f} nm)",
                ]
                gt_cols = [
                    COLORS["phot"],
                    COLORS["lag_pred"],
                    COLORS["colored_gap"],
                    COLORS["petal"],
                    COLORS["dc_ncpa"],
                ]
                if stg == 2 and float(np.mean(gc["gt_mid_oob_var"][:n_m])) > 20.0:
                    gt_stack.append(gc["gt_mid_oob_var"][:n_m])
                    gt_lbls.append(f"Stg1 Rim 23–30 c/p ({gt_meta.get('gt_mid_oob_nm', 0.0):.1f} nm)")
                    gt_cols.append(COLORS["mid_oob"])
                gt_stack.append(gc["gt_fit_var"][:n_m])
                gt_lbls.append(f"Fitting >30 c/p ({gt_meta.get('gt_out_fitting_nm', 0.0):.1f} nm)")
                gt_cols.append(COLORS["fitting"])

                ax_gt.stackplot(tg, gt_stack, labels=gt_lbls, colors=gt_cols, alpha=0.88)
                ax_gt.plot(
                    tg,
                    gc["gt_tot_var"][:n_m],
                    color=COLORS["gt_tot"],
                    lw=1.8,
                    label=f"GT Total Pupil ({gt_meta.get('gt_tot_pupil_nm', 0.0):.1f} nm)",
                )
                ax_gt.plot(
                    tg,
                    gc["gt_stg_in_var"][:n_m],
                    color="#ffffff",
                    lw=1.3,
                    ls="--",
                    alpha=0.92,
                    label=f"GT In-Stage Basis ({gt_meta.get('gt_stg_in_nm', 0.0):.1f} nm)",
                )
                m_post = tg >= min(6.0, 0.25 * t_max)
                ref_gt = gc["gt_tot_var"][:n_m][m_post] if np.any(m_post) else gc["gt_tot_var"][:n_m]
                ymax_gt = max(float(np.percentile(ref_gt, 99)) * 1.38, 100.0)
                peak_v = float(np.max(gc["gt_tot_var"][:n_m]))
                ax_gt.set_xlim(0.0, t_max)
                ax_gt.set_ylim(0.0, ymax_gt)
                if peak_v > ymax_gt:
                    t_pk = float(tg[int(np.argmax(gc["gt_tot_var"][:n_m]))])
                    ax_gt.annotate(
                        f"Petal jump: {peak_v/1000.0:.1f}k nm$^2$ ({math.sqrt(peak_v):.0f} nm)",
                        xy=(t_pk, ymax_gt * 0.96),
                        xytext=(max(0.5, t_pk - 0.5), ymax_gt * 0.72),
                        fontsize=7.1,
                        fontweight="bold",
                        color="#4c1d95",
                        arrowprops=dict(arrowstyle="->", color="#4c1d95", lw=1.0),
                        bbox=dict(boxstyle="round,pad=0.2", fc="#f5f3ff", ec="#8b5cf6", alpha=0.94),
                    )
                ax_gt.set_ylabel("Variance [nm$^2$]")
                ax_gt.grid(alpha=0.22, lw=0.6)
                ax_gt.set_title(
                    f"Full Ground-Truth Reconciliation: Telemetry ({gt_meta.get('tlm_share_of_in_ac_pct', 0.0):.0f}% of Smooth In-Basis AC) + WFS-Blind Terms",
                    fontsize=9.1,
                )
                ax_gt.legend(loc="upper right", ncol=2, fontsize=6.9, framealpha=0.92)
            else:
                ax_gt.text(0.5, 0.5, "Ground-truth wavefront cubes not saved", ha="center", va="center", transform=ax_gt.transAxes)
                ax_gt.axis("off")

        # Bottom Row: Live Spectral Closure, Emp/Fisher & Lag-d Autocorrelation QA
        ax2 = fig.add_subplot(gs[qa_row, col_i])
        ax2.plot(
            t,
            c["closure_ratio"],
            color="#1d4ed8",
            lw=1.6,
            label=f"Linear Closure WFS_obs/WFS_mod ({st_meta['closure_ratio']:.4f})",
        )
        if np.any(c["emp_vs_fisher"] > 0.0):
            ax2.plot(
                t,
                c["emp_vs_fisher"],
                color="#0f766e",
                lw=1.4,
                ls="--",
                label=f"Emp HF / Fisher wfsRecVar ({st_meta['emp_vs_fisher']:.3f})",
            )
        ax2.axhline(1.0, color="#334155", lw=0.8, ls=":")
        ax2.set_xlim(0.0, t_max)
        ax2.set_ylim(0.35, 1.45)
        ax2.set_xlabel("Physical Simulation Time [s]")
        ax2.set_ylabel("Ratio")
        ax2.grid(alpha=0.22, lw=0.6)

        ax2b = ax2.twinx()
        ax2b.plot(
            t,
            c["wfs_rho_d"],
            color="#b45309",
            lw=1.1,
            alpha=0.78,
            label=f"WFS lag-d ρ(d) ({st_meta['wfs_rho_d']:+.4f})",
        )
        ax2b.axhline(0.0, color="#b45309", lw=0.6, ls=":", alpha=0.5)
        ax2b.set_ylim(-0.22, 0.22)
        ax2b.set_ylabel("WFS ρ(d)", color="#b45309")
        ax2b.tick_params(axis="y", labelcolor="#b45309")
        ax2.set_title(
            f"Spectral Closure & Noise-Model QA  "
            f"(C solve: {st_meta['solve_ms_med']:.2f} ms/sl med, "
            f"η_phot = {st_meta['eta_phot']:.3f})",
            fontsize=9.0,
        )
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=7.0, framealpha=0.92)

    fig.suptitle(
        "Real-Time Modal Residual Variance Time Trace (cacao-modalbudget — Telemetry-Only Parseval Breakdown)",
        fontsize=12.0,
        fontweight="bold",
        y=0.968,
    )
    out_png = os.path.join(out_dir, "modalbudget_timetrace_3x2.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def plot_modalbudget_modal_2d(out_dir: str, data: dict | None = None) -> str | None:
    """Render ``modalbudget_modal_2d.png`` (plot slot 30) with zero-redundancy kx >= 0 half-plane."""
    stages = _resolve_stages(out_dir, data)
    active = [
        (stg, stages[f"stage{stg}"])
        for stg in (1, 2)
        if f"stage{stg}" in stages
        and os.path.isfile(os.path.join(out_dir, f"modalbudget_stg{stg}.csv"))
        and os.path.isfile(os.path.join(out_dir, f"modalbudget_stg{stg}_pm.fits"))
    ]
    if not active:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    from matplotlib.colors import LogNorm
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from ao_report.tlm_loaders import _parse_bench_dm_cfgs

    dm_cfgs = _parse_bench_dm_cfgs(out_dir)
    n_stg = len(active)
    fig = plt.figure(figsize=(8.6 * n_stg, 12.2), dpi=180)
    gs = gridspec.GridSpec(
        3,
        2 * n_stg,
        height_ratios=[1.08, 1.0, 1.18],
        hspace=0.38,
        wspace=0.40,
        left=0.055,
        right=0.955,
        top=0.915,
        bottom=0.055,
    )

    stage_labels = {
        1: "Stage 1 — AO3k",
        2: "Stage 2 — SCExAO",
    }

    for si, (stg, st_meta) in enumerate(active):
        c0 = si * 2
        _, cols = _read_csv_columns(os.path.join(out_dir, f"modalbudget_stg{stg}.csv"))
        t = cols["t_phys_s"]
        t_max = float(t[-1]) if t.size else 30.0
        pm = np.asarray(
            fits.getdata(os.path.join(out_dir, f"modalbudget_stg{stg}_pm.fits")),
            dtype=np.float64,
        )
        # pm shape is [14, NBmode] matching MBUDGET_COL
        nm = pm.shape[1]

        # Row 0: Per-Mode RMS vs Control Mode Index (log-spaced radial bins)
        ax_pm = fig.add_subplot(gs[0, c0 : c0 + 2])
        edges = np.unique(
            np.concatenate([np.arange(0, min(16, nm), 1), np.rint(np.geomspace(16, nm, 42)).astype(int)])
            if nm > 16
            else np.arange(0, nm + 1, 1)
        )
        edges = edges[edges <= nm]
        if edges[-1] < nm:
            edges = np.append(edges, nm)
        xc: list[float] = []
        yc: dict[str, list[float]] = {k: [] for k in ("tot", "phot", "ron", "lag", "dc_vib", "nopf")}
        for i in range(len(edges) - 1):
            a0, a1 = int(edges[i]), int(edges[i + 1])
            if a1 <= a0:
                continue
            xc.append(0.5 * (a0 + a1) + 0.5)
            v_ph = float(np.mean(pm[1, a0:a1]))
            v_rn = float(np.mean(pm[2, a0:a1]))
            v_lg = float(np.mean(pm[3, a0:a1]))
            v_dv = float(np.mean(pm[4, a0:a1] + pm[5, a0:a1]))
            v_nf = float(np.mean(pm[9, a0:a1]))
            yc["phot"].append(math.sqrt(max(v_ph, 1e-12)))
            yc["ron"].append(math.sqrt(max(v_rn, 1e-12)))
            yc["lag"].append(math.sqrt(max(v_lg, 1e-12)))
            yc["dc_vib"].append(math.sqrt(max(v_dv, 1e-12)))
            yc["tot"].append(math.sqrt(max(v_ph + v_rn + v_lg + v_dv, 1e-12)))
            yc["nopf"].append(math.sqrt(max(v_nf, 1e-12)))

        ax_pm.loglog(xc, yc["nopf"], color=COLORS["nopf"], lw=1.5, ls="--", label="No-PF Lag (per mode)")
        ax_pm.loglog(xc, yc["tot"], color=COLORS["tlm_tot"], lw=2.1, label="Total Sky (per mode)")
        ax_pm.loglog(xc, yc["lag"], color=COLORS["lag_pred"], lw=1.8, label="Lag / Prediction")
        ax_pm.loglog(xc, yc["phot"], color=COLORS["phot"], lw=1.8, label="Photon Noise")
        ax_pm.loglog(xc, yc["ron"], color=COLORS["ron"], lw=1.5, label="Readout Noise")
        ax_pm.loglog(xc, yc["dc_vib"], color=COLORS["vib"], lw=1.3, alpha=0.85, label="Vib + DC/Leak")
        ax_pm.set_xlim(1, nm)
        ymax_pm = max(max(yc["tot"]) * 1.4, 2.0)
        ax_pm.set_ylim(0.03, ymax_pm)
        ax_pm.grid(alpha=0.22, lw=0.6)
        ax_pm.set_xlabel("Control Mode Index $m$ (low $\\rightarrow$ high spatial frequency)")
        ax_pm.set_ylabel("Per-Mode RMS [nm / mode]")
        ax_pm.set_title(
            f"{stage_labels[stg]} ({nm} modes, {st_meta['fs_hz']:.0f} Hz) — "
            f"Per-Mode Budget (t = {st_meta['t_ss_s']:.0f}–{t_max:.0f} s Mean)",
            fontsize=9.4,
            fontweight="bold",
        )
        ax_pm.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.92)

        # Row 1: Time x Mode Dominant Error Bottleneck Waterfall
        ax_wf = fig.add_subplot(gs[1, c0 : c0 + 2])
        wf_p = os.path.join(out_dir, f"modalbudget_stg{stg}_wf.fits")
        if os.path.isfile(wf_p):
            wf = np.asarray(fits.getdata(wf_p), dtype=np.float64)
            # wf shape: [4, Nslices, NBmode] -> planes: 0=tot, 1=phot+ron, 2=lag, 3=dc+vib
            wf_pr = wf[1]
            wf_dyn = wf[2] + wf[3]
            b_edges = np.unique(
                np.concatenate(
                    [[0, 2, 5, 10, 16], np.rint(np.geomspace(16, nm, 32)).astype(int)]
                )
                if nm > 16
                else np.arange(0, nm + 1, 1)
            )
            b_edges = b_edges[b_edges <= nm]
            if b_edges[-1] < nm:
                b_edges = np.append(b_edges, nm)
            nb = len(b_edges) - 1
            frac_dyn = np.zeros((nb, wf.shape[1]), dtype=np.float64)
            for bi in range(nb):
                a0, a1 = int(b_edges[bi]), int(b_edges[bi + 1])
                vd = np.sum(wf_dyn[:, a0:a1], axis=1)
                vn = np.sum(wf_pr[:, a0:a1], axis=1)
                frac_dyn[bi] = vd / np.maximum(vd + vn, 1e-12)
            t_edges = np.concatenate([[0.0], t[: wf.shape[1]]])
            im = ax_wf.pcolormesh(
                t_edges,
                np.arange(nb + 1),
                frac_dyn,
                cmap="RdYlBu_r",
                vmin=0.0,
                vmax=1.0,
                shading="flat",
            )
            tick_modes = [m for m in (1, 10, 50, 200, 600, nm) if m <= nm]
            tick_pos = [float(np.searchsorted(b_edges, tm)) for tm in tick_modes]
            ax_wf.set_yticks(tick_pos)
            ax_wf.set_yticklabels([str(tm) for tm in tick_modes])
            ax_wf.set_xlim(0.0, t_max)
            ax_wf.set_xlabel("Physical Simulation Time [s]")
            ax_wf.set_ylabel("Mode Index $m$")
            ax_wf.set_title(
                "Time $\\times$ Mode Bottleneck Map: Blue = Noise-Limited, Red = Lag/Vib-Limited",
                fontsize=9.1,
            )
            cb = fig.colorbar(im, ax=ax_wf, pad=0.02, fraction=0.032)
            cb.set_label("Dynamic Frac $\\sigma_{\\mathrm{dyn}}^2 / \\sigma_{\\mathrm{sky}}^2$", fontsize=7.6)
        else:
            ax_wf.text(0.5, 0.5, "Waterfall FITS unavailable", ha="center", va="center", transform=ax_wf.transAxes)
            ax_wf.axis("off")

        # Row 2: Zero-redundancy right half-plane (kx >= 0, ky in [-kmax, +kmax]) 2D maps
        cm_p = os.path.join(out_dir, "telemetry", f"calib_stg{stg}", "CMmodesDM.fits")
        if os.path.isfile(cm_p):
            dm_diam = 0.984375 if stg == 1 else 0.9986413
            if stg - 1 < len(dm_cfgs) and isinstance(dm_cfgs[stg - 1], dict):
                dm_diam = float(dm_cfgs[stg - 1].get("dm_diam", dm_diam))
            kx_hp, ky_hp = _extract_mode_spatial_freqs(cm_p, dm_diam=dm_diam)
            kx_hp = kx_hp[:nm]
            ky_hp = ky_hp[:nm]
            r_noi = _rms_arr(pm[1] + pm[2])
            r_lag = _rms_arr(pm[3])
            kmax = max(float(np.max(np.abs(ky_hp))), float(np.max(kx_hp))) + 1.5
            vmax_2d = max(
                float(np.percentile(r_noi, 99)), float(np.percentile(r_lag, 99)), 0.8
            )
            theta_arc = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 180)
            rings = (10.0, 20.0, 30.0) if kmax > 28.0 else (8.0, 16.0, 23.0)

            for ax_k, vals_hp, cmap_k, title_k in (
                (
                    fig.add_subplot(gs[2, c0]),
                    r_noi,
                    "viridis",
                    f"Stg{stg}: Phot+RON [nm/mode] ($k_x\\geq 0$)",
                ),
                (
                    fig.add_subplot(gs[2, c0 + 1]),
                    r_lag,
                    "inferno",
                    f"Stg{stg}: Lag/Pred [nm/mode] ($k_x\\geq 0$)",
                ),
            ):
                sc = ax_k.scatter(
                    kx_hp,
                    ky_hp,
                    c=np.maximum(vals_hp, 0.04),
                    norm=LogNorm(vmin=0.05, vmax=vmax_2d),
                    s=15,
                    cmap=cmap_k,
                    edgecolors="none",
                )
                for rk in rings:
                    ax_k.plot(
                        rk * np.cos(theta_arc),
                        rk * np.sin(theta_arc),
                        color="#94a3b8",
                        lw=0.65,
                        ls=":",
                        alpha=0.65,
                    )
                ax_k.axhline(0.0, color="#64748b", lw=0.65, ls="--", alpha=0.55)
                ax_k.set_aspect("equal")
                ax_k.set_xlim(-1.0, kmax)
                ax_k.set_ylim(-kmax, kmax)
                ax_k.set_xlabel("$k_x$ [cyc/pup]")
                ax_k.set_ylabel("$k_y$ [cyc/pup]")
                ax_k.set_title(title_k, fontsize=9.1)
                fig.colorbar(sc, ax=ax_k, fraction=0.065, pad=0.04)
        else:
            for j in (0, 1):
                ax_k = fig.add_subplot(gs[2, c0 + j])
                ax_k.text(
                    0.5,
                    0.5,
                    "CMmodesDM.fits unavailable",
                    ha="center",
                    va="center",
                    transform=ax_k.transAxes,
                )
                ax_k.axis("off")

    fig.suptitle(
        "Per-Mode Budget, Time × Mode Bottleneck & Half-Plane (kx ≥ 0) 2D Spatial-Frequency Maps (cacao-modalbudget)",
        fontsize=12.0,
        fontweight="bold",
        y=0.968,
    )
    out_png = os.path.join(out_dir, "modalbudget_modal_2d.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png
