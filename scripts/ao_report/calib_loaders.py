# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Calibration & control loaders: mlat, selfRM, modal gains, EOF predictive, and 2WFS-1DM."""

import glob
import json
import math
import os
import re

import numpy as np
from astropy.io import fits

def fit_mlat_curve(dt_fr, val):
    x = np.asarray(dt_fr, dtype=np.float64)
    y = np.asarray(val, dtype=np.float64)
    ym = float(np.mean(y))

    def search_grid(taus, sigs):
        g = np.exp(
            -0.5 * ((x[None, None, :] - taus[:, None, None]) / sigs[None, :, None]) ** 2
        )
        gm = np.mean(g, axis=2)
        gd = g - gm[:, :, None]
        gv = np.maximum(np.mean(gd**2, axis=2), 1e-18)
        cov = np.mean(gd * (y - ym)[None, None, :], axis=2)
        a_hat = np.maximum(0.0, cov / gv)
        b_hat = ym - a_hat * gm
        pred = b_hat[:, :, None] + a_hat[:, :, None] * g
        sse = np.sum((y[None, None, :] - pred) ** 2, axis=2)
        it, isg = np.unravel_index(int(np.argmin(sse)), sse.shape)
        return float(taus[it]), float(sigs[isg]), float(a_hat[it, isg]), float(
            b_hat[it, isg]
        ), float(sse[it, isg])

    t0, s0, _, _, _ = search_grid(
        np.linspace(0.4, 3.6, 161), np.linspace(0.18, 1.30, 57)
    )
    tau_f, sig_f, a_f, b_f, sse_f = search_grid(
        np.linspace(max(0.2, t0 - 0.03), t0 + 0.03, 61),
        np.linspace(max(0.10, s0 - 0.03), s0 + 0.03, 61),
    )
    sst = max(float(np.sum((y - ym) ** 2)), 1e-30)
    r2 = max(0.0, 1.0 - sse_f / sst)
    dof = max(len(x) - 4, 1)
    s2 = sse_f / dof
    g_opt = np.exp(-0.5 * ((x - tau_f) / sig_f) ** 2)
    dg_dtau = a_f * ((x - tau_f) / (sig_f**2)) * g_opt
    tau_err = math.sqrt(s2 / max(float(np.sum(dg_dtau**2)), 1e-18))
    return {
        "tau_fit_fr": tau_f,
        "tau_err_fr": tau_err,
        "sigma_fit_fr": sig_f,
        "fwhm_fit_fr": 2.35482 * sig_f,
        "amp_fit": a_f,
        "base_fit": b_f,
        "r2": r2,
    }


def smooth_boxcar_1d(arr, win):
    x = np.asarray(arr, dtype=np.float64)
    if x.size <= 3 or win <= 1:
        return x.copy()
    w = min(int(win) | 1, x.size if x.size % 2 == 1 else max(1, x.size - 1))
    if w <= 1:
        return x.copy()
    pad = w // 2
    xp = np.pad(x, pad, mode="reflect")
    kern = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(xp, kern, mode="valid")


def analyze_selfrm_pair(conf_dir, out_dir, loop_num, tmp_npys):
    cal_cands = [
        os.path.join(out_dir, f"selfRM_calib_stg{loop_num}.fits"),
        os.path.join(conf_dir, "selfRM_calib.fits"),
    ]
    sky_p = os.path.join(out_dir, f"selfRM_onsky_stg{loop_num}.fits")
    cal_p = next((p for p in cal_cands if os.path.isfile(p)), None)
    if cal_p is None or not os.path.isfile(sky_p):
        return None

    scal = np.asarray(fits.getdata(cal_p), dtype=np.float64)
    ssky = np.asarray(fits.getdata(sky_p), dtype=np.float64)
    if scal.ndim != 3 or ssky.ndim != 3:
        return None

    nm_tot = min(scal.shape[1], scal.shape[2], ssky.shape[1], ssky.shape[2])
    scal = scal[:, :nm_tot, :nm_tot]
    ssky = ssky[:, :nm_tot, :nm_tot]

    row_pk = np.max(np.abs(scal), axis=(0, 2))
    active_rows = np.where(row_pk > 1e-5)[0]
    m_cnt = int(active_rows[-1] + 1) if active_rows.size > 0 else nm_tot
    scal = scal[:, :m_cnt, :m_cnt]
    ssky = ssky[:, :m_cnt, :m_cnt]

    # Detect active z slices independently so short open-loop calib (e.g. zsize=10)
    # never truncates or zeroes out long closed-loop on-sky decay (e.g. zsize=26).
    cal_z_pk = np.max(np.abs(scal), axis=(1, 2))
    active_cz = np.where(cal_z_pk > 1e-6)[0]
    nz_cal = int(active_cz[-1] + 1) if active_cz.size > 0 else scal.shape[0]

    sky_z_pk = np.max(np.abs(ssky), axis=(1, 2))
    active_sz = np.where(sky_z_pk > 1e-6)[0]
    nz_sky = int(active_sz[-1] + 1) if active_sz.size > 0 else ssky.shape[0]

    cal_net = scal[:nz_cal]
    sky_net = ssky[:nz_sky]

    idx_d = np.arange(m_cnt)
    d_cal_z = cal_net[:, idx_d, idx_d]
    d_sky_z = sky_net[:, idx_d, idx_d]

    mean_cal_z = np.mean(d_cal_z, axis=1)
    mean_sky_z = np.mean(d_sky_z, axis=1)

    pk_cal_val = float(np.max(mean_cal_z))
    settled = np.where(mean_cal_z >= 0.96 * pk_cal_val)[0]
    z_cal = int(settled[0]) if settled.size > 0 else int(np.argmax(mean_cal_z))
    z_sky = int(np.argmax(mean_sky_z))

    m_cal = cal_net[z_cal]
    m_sky = sky_net[z_sky]

    cal_diag = np.diag(m_cal)
    sky_diag = np.diag(m_sky)
    og_ratio = sky_diag / np.maximum(cal_diag, 0.20)
    win = max(3, min(17, (m_cnt // 9) | 1))
    sky_smooth = smooth_boxcar_1d(sky_diag, win)
    og_smooth = smooth_boxcar_1d(og_ratio, win)

    off_mask = ~np.eye(m_cnt, dtype=bool)
    cal_off_rms = float(np.sqrt(np.mean(m_cal[off_mask] ** 2))) if m_cnt > 1 else 0.0
    sky_off_rms = float(np.sqrt(np.mean(m_sky[off_mask] ** 2))) if m_cnt > 1 else 0.0

    n_lo = max(2, min(20, m_cnt // 5))
    i_hi = max(0, (3 * m_cnt) // 4)

    cal_npy = os.path.join(out_dir, f"srm_cal_stg{loop_num}.npy")
    sky_npy = os.path.join(out_dir, f"srm_sky_stg{loop_num}.npy")
    np.save(cal_npy, m_cal.astype(np.float32))
    np.save(sky_npy, m_sky.astype(np.float32))
    if tmp_npys is not None:
        tmp_npys.extend([cal_npy, sky_npy])

    return {
        "n_modes_probed": m_cnt,
        "zsize": nz_sky,
        "zsize_cal": nz_cal,
        "z_cal_slice": z_cal,
        "z_sky_slice": z_sky,
        "cal_diag_mean": float(np.mean(cal_diag)),
        "cal_diag_std": float(np.std(cal_diag)),
        "cal_offdiag_rms": cal_off_rms,
        "sky_og_mean": float(np.mean(sky_diag)),
        "sky_og_ratio_mean": float(np.mean(og_ratio)),
        "sky_og_tt": float(np.mean(sky_diag[: min(2, m_cnt)])),
        "sky_og_low": float(np.mean(sky_diag[:n_lo])),
        "sky_og_high": float(np.mean(sky_diag[i_hi:])),
        "sky_ratio_tt": float(np.mean(og_ratio[: min(2, m_cnt)])),
        "sky_ratio_low": float(np.mean(og_ratio[:n_lo])),
        "sky_ratio_high": float(np.mean(og_ratio[i_hi:])),
        "sky_offdiag_rms": sky_off_rms,
        "cal_diag": cal_diag.tolist(),
        "sky_diag": sky_diag.tolist(),
        "sky_diag_smooth": sky_smooth.tolist(),
        "og_ratio_smooth": og_smooth.tolist(),
        "trace_cal_mean": mean_cal_z.tolist(),
        "trace_sky_low": np.mean(d_sky_z[:, :n_lo], axis=1).tolist(),
        "trace_sky_high": np.mean(d_sky_z[:, i_hi:], axis=1).tolist(),
    }


def load_loop_calib(
    work_dir, loop_name, loop_num, out_dir, tmp_npys=None, phys_hz_override=None
):
    conf_dir = os.path.join(work_dir, loop_name, "conf")
    if not os.path.isdir(conf_dir):
        alt_conf = os.path.join(work_dir, f"stage{loop_num}")
        if os.path.isdir(alt_conf):
            conf_dir = alt_conf
    info = {"loop_name": loop_name, "loop_number": loop_num}
    zresp_p = os.path.join(conf_dir, "zrespC.fits")
    syn_p = os.path.join(conf_dir, "RMsyn_modesDM.fits")
    cmdm_p = os.path.join(conf_dir, "CMmodesDM.fits")
    dmmask_p = os.path.join(conf_dir, "dmmask.fits")
    wfsmask_p = os.path.join(conf_dir, "wfsmask.fits")
    meta_p = os.path.join(conf_dir, "rm_meta.env")

    if os.path.isfile(zresp_p):
        info["n_rm_modes"] = int(fits.getheader(zresp_p).get("NAXIS3", 0))
    if os.path.isfile(syn_p):
        info["n_syn_modes"] = int(fits.getheader(syn_p).get("NAXIS3", 0))
    dm_m = None
    if os.path.isfile(dmmask_p):
        dm_m = np.asarray(fits.getdata(dmmask_p)) > 0.5
        info["active_dm_act"] = int(np.sum(dm_m))
        info["total_dm_act"] = int(dm_m.size)
    if os.path.isfile(cmdm_p):
        cm_arr = np.asarray(fits.getdata(cmdm_p), dtype=np.float64)
        info["n_cm_modes"] = int(cm_arr.shape[0])
        if dm_m is not None and cm_arr.ndim == 3:
            mx = dm_m[:, 1:] & dm_m[:, :-1]
            my = dm_m[1:, :] & dm_m[:-1, :]
            n_mx = max(int(np.sum(mx)), 1)
            n_my = max(int(np.sum(my)), 1)
            n_dm = max(int(np.sum(dm_m)), 1)
            v_dm = cm_arr[:, dm_m]
            v_dm_mean = np.mean(v_dm, axis=1)
            v = cm_arr - v_dm_mean[:, None, None]
            gx2 = np.sum((v[:, :, 1:][:, mx] - v[:, :, :-1][:, mx]) ** 2, axis=1) / n_mx
            gy2 = np.sum((v[:, 1:, :][:, my] - v[:, :-1, :][:, my]) ** 2, axis=1) / n_my
            v2 = np.sum((v_dm - v_dm_mean[:, None]) ** 2, axis=1) / n_dm
            info["mode_rel_grad"] = np.sqrt((gx2 + gy2) / np.maximum(v2, 1e-12)).tolist()
    if os.path.isfile(wfsmask_p):
        wfs_m = np.asarray(fits.getdata(wfsmask_p))
        info["active_wfs_pix"] = int(np.sum(wfs_m > 0.5))
        info["total_wfs_pix"] = int(wfs_m.size)
    if os.path.isfile(meta_p):
        txt = open(meta_p, "r", encoding="utf-8").read()
        mf = re.search(r'RM_WFSFRATE="([0-9eE.+\-]+)"', txt)
        ml = re.search(r'RM_LATENCYHARDWFR="([0-9eE.+\-]+)"', txt)
        ms = re.search(r'RM_SVDLIM="([0-9eE.+\-]+)"', txt)
        if mf:
            info["wall_cal_hz"] = float(mf.group(1))
        if ml:
            info["latency_fr"] = float(ml.group(1))
        if ms:
            info["svdlim"] = float(ms.group(1))

    for tag, fname in [
        ("wfs_rms", f"aol{loop_num}_imWFS2.fits"),
        ("mval_rms", f"aol{loop_num}_modevalWFS.fits"),
        ("dm_rms_um", f"aol{loop_num}_dmC.fits"),
        ("zpo_dm_rms_um", f"aol{loop_num}_dmzpo.fits"),
        ("zpo_wfs_rms", f"aol{loop_num}_wfszpo.fits"),
    ]:
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath):
            arr = np.asarray(fits.getdata(fpath), dtype=np.float64)
            info[tag] = float(np.sqrt(np.mean(arr**2)))
            if tag == "dm_rms_um":
                info["dm_ptv_um"] = float(np.max(arr) - np.min(arr))

    mg_p = os.path.join(out_dir, f"aol{loop_num}_mgain.fits")
    mgf_p = os.path.join(out_dir, f"aol{loop_num}_mgainfact.fits")
    mm_p = os.path.join(out_dir, f"aol{loop_num}_mmult.fits")
    mpf_p = os.path.join(out_dir, f"aol{loop_num}_mPFmix.fits")
    if os.path.isfile(mg_p):
        mg = np.asarray(fits.getdata(mg_p), dtype=np.float64).ravel()
        info["mgain_curve"] = mg.tolist()
        info["mgain_tt"] = float(mg[0]) if mg.size else 0.0
        info["mgain_median"] = float(np.median(mg)) if mg.size else 0.0
        info["mgain_min"] = float(np.min(mg)) if mg.size else 0.0
        info["mgain_max"] = float(np.max(mg)) if mg.size else 0.0
    if os.path.isfile(mgf_p):
        mgf = np.asarray(fits.getdata(mgf_p), dtype=np.float64).ravel()
        info["mgainfact_curve"] = mgf.tolist()
    if os.path.isfile(mm_p):
        mm = np.asarray(fits.getdata(mm_p), dtype=np.float64).ravel()
        info["mmult_curve"] = mm.tolist()
        info["mmult_median"] = float(np.median(mm)) if mm.size else 0.0
    if os.path.isfile(mpf_p):
        mpf = np.asarray(fits.getdata(mpf_p), dtype=np.float64).ravel()
        info["mpfmix_curve"] = mpf.tolist()
        info["mpfmix_median"] = float(np.median(mpf)) if mpf.size else 0.0
    for _dk, _sfx, _unit in (
        ("mopt_geff", "mopt_geff", ""),
        ("mopt_bw", "mopt_bw", "_hz"),
        ("mopt_dcuncorr", "mopt_dcuncorr", ""),
    ):
        _dp = os.path.join(out_dir, f"aol{loop_num}_{_sfx}.fits")
        if os.path.isfile(_dp):
            _v = np.asarray(fits.getdata(_dp), dtype=np.float64).ravel()
            info[f"{_dk}_curve"] = _v.tolist()
            if _v.size:
                _nlo = min(20, _v.size)
                info[f"{_dk}_median{_unit}"] = float(np.nanmedian(_v))
                info[f"{_dk}_lo_median{_unit}"] = float(np.nanmedian(_v[:_nlo]))
                info[f"{_dk}_hi_median{_unit}"] = (
                    float(np.nanmedian(_v[_nlo:]))
                    if _v.size > _nlo
                    else info[f"{_dk}_median{_unit}"]
                )
    _cdm_p = os.path.join(out_dir, "mopt_ctrl_diag_meta.json")
    if os.path.isfile(_cdm_p):
        try:
            with open(_cdm_p, "r", encoding="utf-8") as fh:
                _cdm = json.load(fh)
            _cstg = (_cdm.get("stages") or {}).get(f"stage{loop_num}")
            if isinstance(_cstg, dict):
                info["mopt_ctrl_diag"] = {
                    "phys_time_s": _cdm.get("phys_time_s"),
                    "n_frames": _cstg.get("n_frames", 0),
                    "n_modes": _cstg.get("n_modes", 0),
                    "fs_hz": _cstg.get("fs_hz", 0.0),
                    "streams": _cstg.get("streams", {}),
                }
        except Exception:
            pass
    mopt_p = os.path.join(out_dir, "modalopt_stats.json")
    if os.path.isfile(mopt_p):
        try:
            with open(mopt_p, "r", encoding="utf-8") as fh:
                mopt_d = json.load(fh)
            stg_key = f"stage{loop_num}"
            if mopt_d.get("enabled") and isinstance(mopt_d.get(stg_key), dict):
                info["modalopt"] = {
                    "enabled": True,
                    "pf_blend_mode": mopt_d.get("pf_blend_mode", "parallel"),
                    "alpha_min": mopt_d.get("alpha_min", 0.85),
                    "apply_pfmix": mopt_d.get("apply_pfmix", 1),
                    **mopt_d[stg_key],
                }
        except Exception:
            pass

    pts_cands = [
        os.path.join(conf_dir, "mlat_hardwlatencypts.dat"),
        os.path.join(out_dir, f"stg{loop_num}_mlat_hardwlatencypts.dat"),
    ]
    raw_cands = [
        os.path.join(conf_dir, "mlat_hardwlatency.dat"),
        os.path.join(out_dir, f"stg{loop_num}_mlat_hardwlatency.dat"),
    ]
    pts_p = next((p for p in pts_cands if os.path.isfile(p)), None)
    raw_p = next((p for p in raw_cands if os.path.isfile(p)), None)
    def_wall_hz = {1: 40.0, 2: 80.0, 3: 20.0}.get(loop_num, 40.0)
    def_phys_hz = {1: 1000.0, 2: 2000.0, 3: 500.0}.get(loop_num, 1000.0)
    if "wall_cal_hz" not in info and raw_p is not None:
        # Standalone re-runs after WORK_ROOT cleanup lack rm_meta.env: recover the exact
        # wall-clock calibration frame rate directly from consecutive frame timestamps [us]
        # inside stg{N}_mlat_hardwlatency.dat (columns: frame_idx, t_us, response).
        _dts_us = []
        _prev_fi, _prev_tu = None, None
        for _ln in open(raw_p, "r", encoding="utf-8"):
            _s = _ln.strip()
            if not _s or _s.startswith("#"):
                _prev_fi, _prev_tu = None, None
                continue
            _tk = _s.split()
            if len(_tk) >= 2:
                try:
                    _fi, _tu = int(_tk[0]), float(_tk[1])
                    if _prev_fi is not None and _fi == _prev_fi + 1 and _tu > _prev_tu:
                        _dts_us.append(_tu - _prev_tu)
                    _prev_fi, _prev_tu = _fi, _tu
                except ValueError:
                    _prev_fi, _prev_tu = None, None
        if len(_dts_us) >= 5:
            _med_us = float(np.median(_dts_us))
            if _med_us > 10.0:
                info["wall_cal_hz"] = 1.0e6 / _med_us
    fps_cal = float(info.get("wall_cal_hz", def_wall_hz))
    phys_hz = float(phys_hz_override or def_phys_hz)

    if pts_p is not None:
        pts = np.loadtxt(pts_p)
        if pts.ndim == 2 and pts.shape[0] >= 6:
            dt_raw_fr = pts[:, 1] * fps_cal
            val_raw = pts[:, 2]
            dt_med_fr = pts[:, 7] * fps_cal
            val_med = pts[:, 8]
            ipeak = int(np.argmax(val_med))
            lat_fr = float(info.get("latency_fr", dt_med_fr[ipeak]))
            fit = fit_mlat_curve(dt_raw_fr, val_raw)
            nb_excl = 2
            dtfr = (lat_fr - 0.5) + 0.5 * nb_excl
            rm_del_fr = int(math.ceil(dtfr)) if dtfr > 0.0 else 0
            wait_fr = max(0.0, float(rm_del_fr) - dtfr)
            iter_lats = []
            if raw_p is not None:
                for line in open(raw_p, "r", encoding="utf-8"):
                    s = line.strip()
                    if s.startswith("#"):
                        toks = s[1:].split()
                        if len(toks) >= 2:
                            iter_lats.append(float(toks[1]) * fps_cal)
            info["mlat"] = {
                "n_points": int(pts.shape[0]),
                "n_iter": len(iter_lats),
                "wall_fps_hz": fps_cal,
                "phys_fps_hz": phys_hz,
                "phys_frame_ms": 1000.0 / phys_hz,
                "latency_fr": lat_fr,
                "latency_phys_ms": lat_fr * (1000.0 / phys_hz),
                "peak_val": float(val_med[ipeak]),
                "iter_lat_mean_fr": (
                    float(np.mean(iter_lats)) if iter_lats else lat_fr
                ),
                "iter_lat_std_fr": (
                    float(np.std(iter_lats)) if len(iter_lats) > 1 else 0.0
                ),
                "rm_nbave": 2,
                "rm_nbexcl": nb_excl,
                "rm_dtfr": dtfr,
                "rm_delay_fr": rm_del_fr,
                "rm_subframe_wait_fr": wait_fr,
                "rm_subframe_wait_wall_ms": (wait_fr / fps_cal) * 1000.0,
                "fit": {
                    **fit,
                    "tau_fit_phys_ms": fit["tau_fit_fr"] * (1000.0 / phys_hz),
                },
                "dt_raw_fr": dt_raw_fr.tolist(),
                "val_raw": val_raw.tolist(),
                "dt_med_fr": dt_med_fr.tolist(),
                "val_med": val_med.tolist(),
            }

    srm_info = analyze_selfrm_pair(conf_dir, out_dir, loop_num, tmp_npys)
    if srm_info is not None:
        info["selfrm"] = srm_info
    return info


def load_predictive_control_metrics(out_dir, tmp_npys):
    pf_json_p = os.path.join(out_dir, "pf_stats.json")
    env_pred = os.environ.get("CACAOSIM_PREDICTIVE", "0").lower() not in (
        "0",
        "off",
        "false",
        "",
    )
    has_pf_fits = os.path.isfile(os.path.join(out_dir, "aol1_arPFmat.fits")) or os.path.isfile(
        os.path.join(out_dir, "aol1_eofPFmat.fits")
    )
    if not env_pred and not os.path.isfile(pf_json_p) and not has_pf_fits:
        return None

    raw = {}
    if os.path.isfile(pf_json_p):
        try:
            with open(pf_json_p, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except Exception:
            raw = {}

    pf_mode = str(raw.get("pf_mode", "ar")).lower()
    pf_blocksize = int(raw.get("pf_blocksize", 1 if pf_mode != "eof" else 128))
    pf_order = int(raw.get("pf_order", os.environ.get("CACAOSIM_PF_ORDER", "8")))
    pf_trans = int(float(raw.get("pf_trans", 0) or 0))
    pf_trans_k = int(float(raw.get("pf_trans_k", 64) or 64))
    pf_trans_nlo = int(float(raw.get("pf_trans_nlo", 16) or 16))
    pf_trans_lo_perp = float(raw.get("pf_trans_lo_perp", 15.0) or 15.0)
    pf_mix = float(raw.get("pf_mix", os.environ.get("CACAOSIM_PF_MIX", "0.90")))
    pf_reg = float(raw.get("pf_reg", os.environ.get("CACAOSIM_PF_REG", "0.005")))
    pf_mgain_exp = float(
        raw.get("pf_mgain_exp", os.environ.get("CACAOSIM_PF_MGAIN_EXP", "0.50"))
    )

    if pf_mode == "eof" and pf_trans:
        algo_str = (
            f"PSOL Translation-Basis EOF([Self,Dx,Dy], K={pf_trans_k}, "
            f"Nlo={pf_trans_nlo}, P={pf_order}) Predictor (mkEOFPF + applyEOFPF)"
        )
    elif pf_mode == "eof":
        algo_str = (
            f"PSOL Block Cross-Mode EOF(B={pf_blocksize}, P={pf_order}) Predictor "
            "(mkEOFPF + applyEOFPF)"
        )
    else:
        algo_str = "PSOL Regularized Wiener Auto-Regressive Predictor (mkARPF + applyARPF)"
    out = {
        "enabled": True,
        "algorithm": algo_str,
        "pf_mode": pf_mode,
        "pf_blocksize": pf_blocksize,
        "pf_order": pf_order,
        "pf_trans": pf_trans,
        "pf_trans_k": pf_trans_k,
        "pf_trans_nlo": pf_trans_nlo,
        "pf_trans_lo_perp": pf_trans_lo_perp,
        "pf_mix": pf_mix,
        "pf_mix2": float(raw.get("pf_mix2", pf_mix)),
        "pf_reg": pf_reg,
        "pf_reg2": float(raw.get("pf_reg2", pf_reg)),
        "pf_warmup_sec": float(raw.get("pf_warmup_sec", 0.0) or 0.0),
        "pf_mgain_exp": pf_mgain_exp,
        "pf_zoh_ridge": str(raw.get("pf_zoh_ridge", "ON")),
        "pf_zoh_ridge2": str(raw.get("pf_zoh_ridge2", raw.get("pf_zoh_ridge", "ON"))),
        "pf_gram_halflife": int(float(raw.get("pf_gram_halflife", 0) or 0)),
        "pf_gram_halflife2": int(float(raw.get("pf_gram_halflife2", raw.get("pf_gram_halflife", 0)) or 0)),
        "pf_regime_kmax": int(float(raw.get("pf_regime_kmax", 0) or 0)),
        "pf_regime_kappa": float(raw.get("pf_regime_kappa", 0.03) or 0.03),
        "pf_regime_bw": float(raw.get("pf_regime_bw", 2.5) or 2.5),
        "pf_regime_rlim": float(raw.get("pf_regime_rlim", 3.0) or 3.0),
        "pf_regime_act_scale": int(float(raw.get("pf_regime_act_scale", 0) or 0)),
        "pf_regime_merge": int(float(raw.get("pf_regime_merge", 0) or 0)),
        "pf_regime_bw_adapt": int(float(raw.get("pf_regime_bw_adapt", 0) or 0)),
        "pf_regime_metric_adapt": int(float(raw.get("pf_regime_metric_adapt", 0) or 0)),
        "pf_regime_merge_thresh": float(raw.get("pf_regime_merge_thresh", 1.25) or 1.25),
        "pf_regime_merge_tau": float(raw.get("pf_regime_merge_tau", 2.5) or 2.5),
        "pf_n_prior": float(raw.get("pf_n_prior", 0.0) or 0.0),
        "pf_wl_switch_decay": float(raw.get("pf_wl_switch_decay", 0.0) or 0.0),
        "pf_diff_basis": int(float(raw.get("pf_diff_basis", 0) or 0)),
        "pf_diff_nmode": int(float(raw.get("pf_diff_nmode", 0) or 0)),
        "pf_diff_order": int(float(raw.get("pf_diff_order", 0) or 0)),
    }

    for stg_idx, stg_key, rate_hz in ((1, "stage1", 1000.0), (2, "stage2", 2000.0)):
        st_in = dict(raw.get(stg_key) or {})
        st_out = {
            "loop_rate_hz": float(st_in.get("frate_hz", rate_hz) or rate_hz),
            "frate_hz": float(st_in.get("frate_hz", rate_hz) or rate_hz),
            "dm_dx_m": float(st_in.get("dm_dx_m", 0.1325 if stg_idx == 1 else 0.1656) or (0.1325 if stg_idx == 1 else 0.1656)),
            "nbtrain": int(float(st_in.get("nbtrain", 0) or 0)),
            "total_frames": int(float(st_in.get("total_frames", 0) or 0)),
            "science_start_frames": int(float(st_in.get("science_start_frames", 0) or 0)),
            "reghist_rows": int(float(st_in.get("reghist_rows", 0) or 0)),
            "pflatency_fr": float(st_in.get("pflatency_fr", 0.0)),
            "pflatency_ms": float(st_in.get("pflatency_fr", 0.0)) * (1000.0 / rate_hz),
            "wfsfact": float(st_in.get("wfsfact", 1.0)),
            "n_updates": int(st_in.get("n_updates", 0)),
            "n_eof_updates": int(st_in.get("n_eof_updates", 0)),
            "eof_active": int(st_in.get("eof_active", 0)),
            "n_samples": int(st_in.get("n_samples", 0)),
            "eff_samples": float(st_in.get("eff_samples", 0.0)),
            "phys_active": int(st_in.get("phys_active", 0)),
            "n_prior_eff": float(st_in.get("n_prior_eff", 0.0)),
            "fx_active": int(st_in.get("fx_active", 0)),
            "trans_active": int(st_in.get("trans_active", pf_trans)),
            "regime_k": int(st_in.get("regime_k", 0)),
            "regime_cur_k": int(st_in.get("regime_cur_k", -1)),
            "regime_merges": int(st_in.get("regime_merges", 0)),
            "regime_eff_bw": float(st_in.get("regime_eff_bw", 0.0)),
            "regime_best_mr": float(st_in.get("regime_best_mr", -1.0)),
            "regime_k5": int(st_in.get("regime_k5", 0)),
            "wl_switches": int(st_in.get("wl_switches", 0)),
            "rms_ol": float(st_in.get("rms_ol", 0.0)),
            "rms_zoh": float(st_in.get("rms_zoh", 0.0)),
            "rms_pred": float(st_in.get("rms_pred", 0.0)),
            "var_red_pct": float(st_in.get("var_red_pct", 0.0)),
            "rms_zoh_oos": float(st_in.get("rms_zoh_oos", 0.0)),
            "rms_pred_oos": float(st_in.get("rms_pred_oos", 0.0)),
            "var_red_oos_pct": float(st_in.get("var_red_oos_pct", 0.0)),
            "overfit_ratio": float(st_in.get("overfit_ratio", 0.0)),
            "oos_rho_d_b0": float(st_in.get("oos_rho_d_b0", 0.0)),
            "offdiag_frac": float(st_in.get("offdiag_frac", 0.0)),
            "last_lam": float(st_in.get("last_lam", 0.0)),
            "active_frames": int(st_in.get("active_frames", 0)),
            "timeout_cnt": int(st_in.get("timeout_cnt", 0)),
        }
        pf_mat_p = os.path.join(out_dir, f"aol{stg_idx}_arPFmat.fits")
        eof_mat_p = os.path.join(out_dir, f"aol{stg_idx}_eofPFmat.fits")
        if os.path.isfile(eof_mat_p):
            fmat = np.asarray(fits.getdata(eof_mat_p), dtype=np.float64)
            if fmat.ndim == 2:
                # FITS stores (NBmode, stride): either [3*P + diag_tail] (trans)
                # or [PForder*B + diag_tail] (block-EOF).
                n_m, stride = fmat.shape
                b_sz = max(1, pf_blocksize)
                is_trans = (
                    bool(pf_trans)
                    or bool(st_out.get("trans_active"))
                    or (b_sz > 3 and stride >= 3 * pf_order and stride < pf_order * b_sz)
                )
                if is_trans:
                    p_ord = pf_order if stride >= 3 * pf_order else max(1, stride // 3)
                    pb_len = 3 * p_ord
                    diag_tail = max(0, stride - pb_len)
                    wmat = fmat[:, :p_ord].T.copy()
                    dxmat = fmat[:, p_ord : 2 * p_ord]
                    dymat = fmat[:, 2 * p_ord : 3 * p_ord]
                    npy_w = os.path.join(out_dir, f"pf_wmat_stg{stg_idx}.npy")
                    np.save(npy_w, wmat.astype(np.float32))
                    tmp_npys.append(npy_w)
                    e_self = np.sum(wmat.T**2, axis=0)
                    e_off = np.sum(dxmat**2 + dymat**2, axis=0)
                    lag_e = e_self + e_off
                    tot_e_all = max(float(np.sum(lag_e)), 1e-30)
                    lag_energy_frac = [float(x / tot_e_all) for x in lag_e]
                    lag_offdiag_frac = [
                        float(e_off[k_i] / max(lag_e[k_i], 1e-30)) for k_i in range(p_ord)
                    ]
                    dc_g = np.sum(wmat, axis=0)
                    if diag_tail > 0:
                        dc_g = dc_g + np.sum(fmat[:, pb_len:], axis=1)
                    n2_g = np.sum(fmat**2, axis=1)
                    npy_n2 = os.path.join(out_dir, f"pf_n2_stg{stg_idx}.npy")
                    np.save(npy_n2, n2_g.astype(np.float32))
                    tmp_npys.append(npy_n2)
                    st_out.update(
                        {
                            "n_modes": int(n_m),
                            "tap_order": int(p_ord),
                            "blocksize": 3,
                            "n_blocks": 0,
                            "trans_mode": True,
                            "w0_median": float(np.median(wmat[0])),
                            "w0_max": float(np.max(wmat[0])),
                            "w1_median": float(np.median(wmat[1])) if p_ord > 1 else 0.0,
                            "dc_gain_median": float(np.median(dc_g)),
                            "dc_gain_max": float(np.max(dc_g)),
                            "norm2_median": float(np.median(n2_g)),
                            "norm2_max": float(np.max(n2_g)),
                            "lag_energy_frac": lag_energy_frac,
                            "lag_offdiag_frac": lag_offdiag_frac,
                            "offdiag_by_block": [],
                            "blk0_top_pairs": [],
                        }
                    )
                else:
                    p_ord = pf_order if stride >= pf_order * b_sz else max(1, stride // b_sz)
                    pb_len = p_ord * b_sz
                    diag_tail = max(0, stride - pb_len)
                    wmat = np.zeros((p_ord, n_m), dtype=np.float64)
                    for m_i in range(n_m):
                        loc_m = m_i % b_sz
                        for k_i in range(p_ord):
                            col_i = k_i * b_sz + loc_m
                            if col_i < pb_len:
                                wmat[k_i, m_i] = fmat[m_i, col_i]
                    npy_w = os.path.join(out_dir, f"pf_wmat_stg{stg_idx}.npy")
                    np.save(npy_w, wmat.astype(np.float32))
                    tmp_npys.append(npy_w)
                    npy_eof = os.path.join(out_dir, f"pf_eofmat_stg{stg_idx}.npy")
                    np.save(npy_eof, fmat[:, :pb_len].astype(np.float32))
                    tmp_npys.append(npy_eof)
                    nblocks = (n_m + b_sz - 1) // b_sz
                    lag_e = np.zeros(p_ord, dtype=np.float64)
                    lag_off = np.zeros(p_ord, dtype=np.float64)
                    off_by_blk = []
                    for bk in range(nblocks):
                        s0 = bk * b_sz
                        b_cur = min(b_sz, n_m - s0)
                        sub_b = fmat[s0 : s0 + b_cur, :pb_len].reshape(b_cur, p_ord, b_sz)[
                            :, :, :b_cur
                        ]
                        b_tot = float(np.sum(sub_b**2))
                        b_diag = float(np.sum(np.diagonal(sub_b, axis1=0, axis2=2) ** 2))
                        off_by_blk.append(float((b_tot - b_diag) / max(b_tot, 1e-30)))
                        for k_i in range(p_ord):
                            sl_k = sub_b[:, k_i, :]
                            tk = float(np.sum(sl_k**2))
                            dk = float(np.sum(np.diag(sl_k) ** 2))
                            lag_e[k_i] += tk
                            lag_off[k_i] += max(0.0, tk - dk)
                    tot_e_all = max(float(np.sum(lag_e)), 1e-30)
                    lag_energy_frac = [float(x / tot_e_all) for x in lag_e]
                    lag_offdiag_frac = [
                        float(lag_off[k_i] / max(lag_e[k_i], 1e-30)) for k_i in range(p_ord)
                    ]
                    b0 = min(b_sz, n_m)
                    sub0 = fmat[:b0, :pb_len].reshape(b0, p_ord, b_sz)[:, :, :b0]
                    c0 = np.sqrt(np.sum(sub0**2, axis=1))
                    np.fill_diagonal(c0, 0.0)
                    flat_top = np.argsort(c0.ravel())[::-1][:6]
                    blk0_top_pairs = [
                        [int(idx // b0), int(idx % b0), float(c0.ravel()[idx])]
                        for idx in flat_top
                        if c0.ravel()[idx] > 0.0
                    ]
                    dc_g = np.sum(wmat, axis=0)
                    if diag_tail > 0:
                        dc_g = dc_g + np.sum(fmat[:, pb_len:], axis=1)
                    n2_g = np.sum(fmat**2, axis=1)
                    npy_n2 = os.path.join(out_dir, f"pf_n2_stg{stg_idx}.npy")
                    np.save(npy_n2, n2_g.astype(np.float32))
                    tmp_npys.append(npy_n2)
                    st_out.update(
                        {
                            "n_modes": int(n_m),
                            "tap_order": int(p_ord),
                            "blocksize": int(b_sz),
                            "n_blocks": int(nblocks),
                            "w0_median": float(np.median(wmat[0])),
                            "w0_max": float(np.max(wmat[0])),
                            "w1_median": float(np.median(wmat[1])) if p_ord > 1 else 0.0,
                            "dc_gain_median": float(np.median(dc_g)),
                            "dc_gain_max": float(np.max(dc_g)),
                            "norm2_median": float(np.median(n2_g)),
                            "norm2_max": float(np.max(n2_g)),
                            "lag_energy_frac": lag_energy_frac,
                            "lag_offdiag_frac": lag_offdiag_frac,
                            "offdiag_by_block": off_by_blk,
                            "blk0_top_pairs": blk0_top_pairs,
                        }
                    )
        elif os.path.isfile(pf_mat_p):
            wmat = np.asarray(fits.getdata(pf_mat_p), dtype=np.float64)
            if wmat.ndim == 2:
                # FITS stores (PForder, NBmode) when xsize=NBmode, ysize=PForder
                if wmat.shape[0] <= 64 and wmat.shape[1] > wmat.shape[0]:
                    p_ord, n_m = wmat.shape
                else:
                    wmat = wmat.T
                    p_ord, n_m = wmat.shape
                npy_w = os.path.join(out_dir, f"pf_wmat_stg{stg_idx}.npy")
                np.save(npy_w, wmat.astype(np.float32))
                tmp_npys.append(npy_w)
                dc_g = np.sum(wmat, axis=0)
                n2_g = np.sum(wmat**2, axis=0)
                st_out.update(
                    {
                        "n_modes": int(n_m),
                        "tap_order": int(p_ord),
                        "w0_median": float(np.median(wmat[0])),
                        "w0_max": float(np.max(wmat[0])),
                        "w1_median": float(np.median(wmat[1])) if p_ord > 1 else 0.0,
                        "dc_gain_median": float(np.median(dc_g)),
                        "dc_gain_max": float(np.max(dc_g)),
                        "norm2_median": float(np.median(n2_g)),
                        "norm2_max": float(np.max(n2_g)),
                    }
                )
        vecs = {}
        for sfx in ("mvalOLrms", "mvalPFresrms", "mvalWFSrms", "mvalDMrms", "mPFmix"):
            fp = os.path.join(out_dir, f"aol{stg_idx}_{sfx}.fits")
            if os.path.isfile(fp):
                v = np.asarray(fits.getdata(fp), dtype=np.float64).ravel()
                vecs[sfx] = v
                npy_v = os.path.join(out_dir, f"pf_{sfx}_stg{stg_idx}.npy")
                np.save(npy_v, v.astype(np.float32))
                tmp_npys.append(npy_v)
        if "mvalOLrms" in vecs:
            st_out["quad_ol_rms"] = float(np.linalg.norm(vecs["mvalOLrms"]))
        if "mvalPFresrms" in vecs:
            st_out["quad_pfres_rms"] = float(np.linalg.norm(vecs["mvalPFresrms"]))
        if "mvalWFSrms" in vecs:
            st_out["quad_wfs_rms"] = float(np.linalg.norm(vecs["mvalWFSrms"]))
        if "mvalDMrms" in vecs:
            st_out["quad_dm_rms"] = float(np.linalg.norm(vecs["mvalDMrms"]))
        out[stg_key] = st_out

    return out


def _bilinear_resample_2d(arr, new_h, new_w, scale_x=1.0, scale_y=1.0):
    """Pure-NumPy bilinear resampling of 2D array centered on grid midpoint."""
    old_h, old_w = arr.shape
    cy_old = 0.5 * (old_h - 1.0)
    cx_old = 0.5 * (old_w - 1.0)
    cy_new = 0.5 * (new_h - 1.0)
    cx_new = 0.5 * (new_w - 1.0)
    yy = (np.arange(new_h, dtype=np.float64) - cy_new) * scale_y + cy_old
    xx = (np.arange(new_w, dtype=np.float64) - cx_new) * scale_x + cx_old
    valid_y = (yy >= 0.0) & (yy <= old_h - 1.0)
    valid_x = (xx >= 0.0) & (xx <= old_w - 1.0)
    y0 = np.clip(np.floor(yy).astype(np.int64), 0, old_h - 1)
    x0 = np.clip(np.floor(xx).astype(np.int64), 0, old_w - 1)
    y1 = np.clip(y0 + 1, 0, old_h - 1)
    x1 = np.clip(x0 + 1, 0, old_w - 1)
    wy = (yy - y0)[:, None]
    wx = (xx - x0)[None, :]
    out = (
        (1.0 - wy) * (1.0 - wx) * arr[np.ix_(y0, x0)]
        + (1.0 - wy) * wx * arr[np.ix_(y0, x1)]
        + wy * (1.0 - wx) * arr[np.ix_(y1, x0)]
        + wy * wx * arr[np.ix_(y1, x1)]
    )
    mask = valid_y[:, None] & valid_x[None, :]
    out[~mask] = 0.0
    return out


def load_calib_2wfs1dm_metrics(out_dir, work_dir, tmp_npys):
    """Load 2-WFS + inter-stage DM telemetry calibration outputs (mlt.calib2wfs1dm / mlt.sysid)."""
    cands = [
        os.path.join(out_dir, "calib_2wfs1dm"),
        os.path.join(out_dir, "telemetry", "analysis", "calib_2wfs1dm"),
    ]
    cdir = next(
        (d for d in cands if os.path.isfile(os.path.join(d, "sysid_summary.json"))),
        None,
    )
    if cdir is None:
        return None

    try:
        with open(os.path.join(cdir, "sysid_summary.json"), "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    # Copy compact JSON summary into out_dir root so web bundler stages it as downloadable data.
    root_json = os.path.join(out_dir, "calib_2wfs1dm_summary.json")
    if os.path.abspath(os.path.join(cdir, "sysid_summary.json")) != os.path.abspath(root_json):
        try:
            with open(root_json, "w", encoding="utf-8") as fh:
                json.dump(raw, fh, indent=2)
                fh.write("\n")
        except Exception:
            pass

    out = dict(raw)
    out["enabled"] = True
    out["algorithm"] = (
        "Joint 2-WFS + 1-DM Telemetry Calibration "
        "(B = Mab A + Mdb D + b0 & virtual A = Mba B - Mda_virt D + a0 via AR(p) W(z))"
    )
    out["source_dir"] = cdir

    fits_map = {
        "Mab": "Mab.fits",
        "Mdb": "Mdb.fits",
        "Mba": "Mba.fits",
        "Mda_virt": "Mda_virt.fits",
        "ar_taps": "ar_taps.fits",
        "eta_d": "eta_d.fits",
        "eta_d_raw": "eta_d_raw.fits",
        "mdb_diag": "mdb_diag.fits",
        "mdb_diag_raw": "mdb_diag_raw.fits",
        "r2_b_w": "r2_b_w.fits",
        "r2_ol_raw": "r2_ol_raw.fits",
        "r2_a_raw": "r2_a_raw.fits",
        "r2_a_w": "r2_a_w.fits",
        "og_selfrm": "og_selfrm.fits",
    }
    loaded = {}
    for key, fname in fits_map.items():
        fp = os.path.join(cdir, fname)
        if os.path.isfile(fp):
            arr = np.asarray(fits.getdata(fp), dtype=np.float64)
            loaded[key] = arr
            npy_p = os.path.join(out_dir, f"calib2wfs_{key}.npy")
            np.save(npy_p, arr.astype(np.float32))
            tmp_npys.append(npy_p)

    # Parse optional causal lag scan curve.
    lscan_p = os.path.join(cdir, "lag_scan.txt")
    if os.path.isfile(lscan_p):
        rows = []
        try:
            with open(lscan_p, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    parts = s.split()
                    if len(parts) >= 4:
                        rows.append(
                            {
                                "lag_db_fr": float(parts[0]),
                                "lag_ab_fr": float(parts[1]),
                                "r2_b_w_med": float(parts[2]),
                                "mdb_diag_med": float(parts[3]),
                            }
                        )
        except Exception:
            rows = []
        if rows:
            out["lag_scan"] = rows

    # Independent geometric cross-DM verification: project Stage-2 CMmodesDM onto Stage-1 grid.
    cm1_cands = [
        os.path.join(work_dir, "ao3k", "conf", "CMmodesDM.fits"),
        os.path.join(out_dir, "telemetry", "calib_stg1", "CMmodesDM.fits"),
    ]
    cm2_cands = [
        os.path.join(work_dir, "scexao", "conf", "CMmodesDM.fits"),
        os.path.join(out_dir, "telemetry", "calib_stg2", "CMmodesDM.fits"),
    ]
    cm1_p = next((p for p in cm1_cands if os.path.isfile(p)), None)
    cm2_p = next((p for p in cm2_cands if os.path.isfile(p)), None)
    if cm1_p and cm2_p and "Mda_virt" in loaded:
        try:
            mda = loaded["Mda_virt"]  # (dA, dD)
            d_a, d_d = mda.shape
            m1_raw = np.asarray(fits.getdata(cm1_p), dtype=np.float64)
            m2_raw = np.asarray(fits.getdata(cm2_p), dtype=np.float64)
            if m1_raw.ndim == 3 and m2_raw.ndim == 3:
                # FITS (nmodes, ny, nx)
                k1 = min(d_a, m1_raw.shape[0])
                k2 = min(d_d, m2_raw.shape[0])
                ny1, nx1 = m1_raw.shape[1], m1_raw.shape[2]
                # Match pupil diameter ratio: DM1 D=60 act on 64x64, DM2 D=46 act on 50x50
                scale = 46.0 / 60.0
                u1 = m1_raw[:k1].reshape(k1, ny1 * nx1)  # (k1, P1)
                u2_on_1 = np.empty((k2, ny1 * nx1), dtype=np.float64)
                for j in range(k2):
                    u2_on_1[j] = _bilinear_resample_2d(
                        m2_raw[j], ny1, nx1, scale_x=scale, scale_y=scale
                    ).ravel()
                # Least-squares geometric DM2 -> DM1 modal projection: U1^T * M_geom = U2^T
                g11 = u1 @ u1.T + 1e-6 * np.eye(k1)
                m_geom = np.linalg.solve(g11, u1 @ u2_on_1.T)  # (k1, k2)
                npy_g = os.path.join(out_dir, "calib2wfs_Mgeom.npy")
                np.save(npy_g, m_geom.astype(np.float32))
                tmp_npys.append(npy_g)
                # Column-wise cosine similarity between Mda_virt and geometric M_geom
                sub_est = mda[:k1, :k2]
                cos_list = []
                for j in range(k2):
                    n1 = np.linalg.norm(sub_est[:, j])
                    n2 = np.linalg.norm(m_geom[:, j])
                    if n1 > 1e-12 and n2 > 1e-12:
                        cos_list.append(abs(float(np.dot(sub_est[:, j], m_geom[:, j]) / (n1 * n2))))
                if cos_list:
                    out["geom_col_cos_med"] = float(np.median(cos_list))
                    out["geom_col_cos_mean"] = float(np.mean(cos_list))
                v1 = sub_est.ravel()
                v2 = m_geom.ravel()
                if np.std(v1) > 1e-12 and np.std(v2) > 1e-12:
                    out["geom_matrix_corr"] = abs(float(np.corrcoef(v1, v2)[0, 1]))
        except Exception:
            pass

    return out


