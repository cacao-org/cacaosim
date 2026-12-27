# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Telemetry loaders: pyWFStlm, windlayers, petal-ctrl, modalwhite, ctrl breakdown, timeseries."""

import csv
import glob
import json
import math
import os
import re

import numpy as np
from astropy.io import fits

from ao_report.constants import RAD2MAS, TEL_DIAM_M

def _safe_pearson_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 6:
        return None
    xm = x[m] - np.mean(x[m])
    ym = y[m] - np.mean(y[m])
    den = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if den <= 1e-18:
        return None
    return float(np.sum(xm * ym) / den)


def _read_csv_colmap(csv_path):
    if not os.path.isfile(csv_path):
        return None
    try:
        with open(csv_path, "r", encoding="utf-8") as fh:
            hdr = fh.readline().strip()
        if not hdr:
            return None
        cols = [c.strip() for c in hdr.split(",")]
        mat = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] == 0:
            return None
        return {
            cols[i]: mat[:, i]
            for i in range(min(len(cols), mat.shape[1]))
        }
    except Exception:
        return None


def load_pyrwfs_telemetry_metrics(out_dir, tmp_npys=None, chrom_info=None):
    """Load live Pyramid WFS telemetry CSVs + 2D FITS maps and compute summary stats."""
    stg1_csv = os.path.join(out_dir, "pyrwfs_tlm_stg1.csv")
    stg2_csv = os.path.join(out_dir, "pyrwfs_tlm_stg2.csv")
    if not (os.path.isfile(stg1_csv) or os.path.isfile(stg2_csv)):
        return None

    meta_p = os.path.join(out_dir, "pyrwfs_tlm_meta.json")
    meta = {}
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    wf_cols = _read_csv_colmap(os.path.join(out_dir, "wf_timeseries.csv"))
    pert_cols = _read_csv_colmap(os.path.join(out_dir, "perturb_timeseries.csv"))

    sensor_by_id = {}
    if isinstance(chrom_info, dict):
        for sn in chrom_info.get("sensors") or []:
            if isinstance(sn, dict) and sn.get("id"):
                sensor_by_id[str(sn["id"])] = sn

    plot_cols = [
        "t_phys_s", "ftot", "bg_mean", "bg_std", "sat_hi_frac", "sat_dark_frac", "flux_ok",
        "f_pup", "f_diam", "f_bH", "f_bV", "f_out", "df_pup", "aniso", "nl_ratio",
        "qx", "qy", "qx_mean", "qy_mean", "qx_rms", "qy_rms", "qdiag",
        "scint_idx", "scint_debias", "curl_ratio", "lwe_metric",
        "pup_dx", "pup_dy", "pup_ds", "pup_dast", "pup_rot", "pup_corr",
    ]

    result = {
        "schema_version": 1,
        "enabled": True,
        "spider_angle_deg": float(meta.get("spider_angle_deg", 51.75)),
        "reg_stride": int(meta.get("reg_stride", 20)),
        "plot_columns": plot_cols,
        "stages": {},
    }

    stage_specs = (
        (1, "stage1", "wfs_nir", "Stage 1 (AO3k J-Band PyWFS)", "Stage 1 (AO3k NIR)", 1.22, 1000.0, "rms_stg1_nm"),
        (2, "stage2", "wfs_vis", "Stage 2 (SCExAO Vis PyWFS)", "Stage 2 (SCExAO Vis)", 0.75, 2000.0, "rms_final_nm"),
    )

    for stg_i, stg_key, sid, lbl, short_lbl, def_lam, def_rate, wf_col_key in stage_specs:
        csv_p = os.path.join(out_dir, f"pyrwfs_tlm_stg{stg_i}.csv")
        cmap = _read_csv_colmap(csv_p)
        if not cmap or "t_phys_s" not in cmap or "f_pup" not in cmap:
            continue

        t_arr = cmap["t_phys_s"]
        n_fr = int(t_arr.size)
        if n_fr == 0:
            continue
        t_start = float(t_arr[0])
        t_end = float(t_arr[-1])
        t_cut = min(0.5, 0.1 * max(t_end - t_start, 0.0)) + t_start
        ss_mask = t_arr >= t_cut
        if int(np.sum(ss_mask)) < min(16, n_fr):
            ss_mask = np.ones(n_fr, dtype=bool)

        st_meta = meta.get(stg_key) if isinstance(meta.get(stg_key), dict) else {}
        sn_cfg = sensor_by_id.get(sid, {})
        lam_um = float(sn_cfg.get("lambda0_um", def_lam))
        mod_rad = sn_cfg.get("mod_rad", None)
        if mod_rad is None:
            m_ov = str(st_meta.get("mod_rad_override", "")).strip()
            if m_ov:
                try:
                    mod_rad = float(m_ov)
                except ValueError:
                    mod_rad = None
        rate_hz = float(st_meta.get("rate_hz", def_rate))
        stride = int(st_meta.get("stride", max(1, int(round(rate_hz / 200.0)))))
        eff_hz = rate_hz / max(stride, 1)

        def _col(name, default=0.0):
            if name in cmap:
                return cmap[name]
            return np.full(n_fr, default, dtype=np.float64)

        def _stat(arr, mask=ss_mask):
            v = arr[mask]
            v = v[np.isfinite(v)]
            if v.size == 0:
                return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
            return {
                "mean": float(np.mean(v)),
                "std": float(np.std(v)),
                "p10": float(np.percentile(v, 10.0)),
                "p90": float(np.percentile(v, 90.0)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
            }

        f_pup = _col("f_pup")
        df_pup = _col("df_pup")
        f_diam = _col("f_diam")
        f_bH = _col("f_bH")
        f_bV = _col("f_bV")
        f_out = _col("f_out")
        aniso = _col("aniso")
        nl_ratio = _col("nl_ratio")
        ftot = _col("ftot")
        bg_mean = _col("bg_mean")
        bg_std = _col("bg_std")
        sat_hi = _col("sat_hi_frac")
        sat_dk = _col("sat_dark_frac")
        flux_ok = _col("flux_ok", 1.0)
        qx = _col("qx")
        qy = _col("qy")
        qx_rms = _col("qx_rms")
        qy_rms = _col("qy_rms")
        qdiag = _col("qdiag")
        scint = _col("scint_idx")
        has_scint_debias = "scint_debias" in cmap
        scint_deb = _col("scint_debias", float("nan"))
        curl = _col("curl_ratio")
        lwe = _col("lwe_metric")
        pup_dx = _col("pup_dx")
        pup_dy = _col("pup_dy")
        pup_ds = _col("pup_ds")
        pup_dast = _col("pup_dast")
        pup_rot = _col("pup_rot")
        pup_corr = _col("pup_corr", 1.0)

        f_pup0 = float(st_meta.get("f_pup0", 0.0) or 0.0)
        if f_pup0 <= 0.0:
            f_pup0 = float(np.median(f_pup - df_pup))

        # Compute flat-WF reference zone flux breakdown if reference + zones FITS exist
        ref_zones_budget = {}
        ref_fp = os.path.join(out_dir, f"pyrwfs_ref_stg{stg_i}.fits")
        zon_fp = os.path.join(out_dir, f"pyrwfs_zones_stg{stg_i}.fits")
        if os.path.isfile(ref_fp) and os.path.isfile(zon_fp):
            try:
                ref_im = np.asarray(fits.getdata(ref_fp), dtype=np.float64)
                zon_im = np.asarray(fits.getdata(zon_fp), dtype=np.float64)
                zcode = np.rint(zon_im).astype(np.int32) & 0x0F
                bg_m = zcode == 9
                if meta.get("bg_const_adu") is not None:
                    bg_v = float(meta["bg_const_adu"])
                else:
                    bg_v = float(np.mean(ref_im[bg_m])) if np.any(bg_m) else 0.0
                net = ref_im - bg_v
                s_pup = float(np.sum(net[(zcode >= 1) & (zcode <= 4)]))
                s_dia = float(np.sum(net[zcode == 5]))
                s_bh = float(np.sum(net[zcode == 6]))
                s_bv = float(np.sum(net[zcode == 7]))
                s_out = float(np.sum(net[zcode == 8]))
                s_tot = max(s_pup + s_dia + s_bh + s_bv + s_out, 1e-9)
                ref_zones_budget = {
                    "f_pup": s_pup / s_tot,
                    "f_diam": s_dia / s_tot,
                    "f_bH": s_bh / s_tot,
                    "f_bV": s_bv / s_tot,
                    "f_out": s_out / s_tot,
                    "ftot": s_tot,
                    "bg_mean": bg_v,
                }
                if f_pup0 <= 0.0:
                    f_pup0 = s_pup / s_tot
            except Exception:
                ref_zones_budget = {}

        # Save compact .npy arrays for matplotlib subprocess
        if tmp_npys is not None:
            ts_mat = np.column_stack(
                [_col(c, float("nan") if c == "scint_debias" else 0.0) for c in plot_cols]
            ).astype(np.float32)
            ts_npy = os.path.join(out_dir, f"pyrwfs_ts_stg{stg_i}.npy")
            np.save(ts_npy, ts_mat)
            tmp_npys.append(ts_npy)
            for tag in ("ref", "zones", "isum", "scint", "scint_debias", "lvar", "pupgeom"):
                fp = os.path.join(out_dir, f"pyrwfs_{tag}_stg{stg_i}.fits")
                if os.path.isfile(fp):
                    try:
                        arr = np.asarray(fits.getdata(fp), dtype=np.float32)
                        mp_npy = os.path.join(out_dir, f"pyrwfs_map_{tag}_stg{stg_i}.npy")
                        np.save(mp_npy, arr)
                        tmp_npys.append(mp_npy)
                    except Exception:
                        pass

        # Load detected 4-pupil geometry rows if available
        pupgeom_rows = []
        pg_fp = os.path.join(out_dir, f"pyrwfs_pupgeom_stg{stg_i}.fits")
        if os.path.isfile(pg_fp):
            try:
                pg = np.asarray(fits.getdata(pg_fp), dtype=np.float64)
                if pg.ndim == 2 and pg.shape[0] >= 4 and pg.shape[1] >= 4:
                    q_names = ("BL (Q0)", "TL (Q1)", "BR (Q2)", "TR (Q3)")
                    for qi in range(4):
                        pupgeom_rows.append(
                            {
                                "quadrant": q_names[qi],
                                "xc_pix": round(float(pg[qi, 0]), 3),
                                "yc_pix": round(float(pg[qi, 1]), 3),
                                "rout_pix": round(float(pg[qi, 2]), 3),
                                "corr": round(float(pg[qi, 3]), 4),
                            }
                        )
            except Exception:
                pupgeom_rows = []

        # Cross-checks against ground-truth WFE / Maréchal Strehl / Petaling / Vibrations
        xcheck = {}
        if wf_cols and "t_phys_s" in wf_cols and wf_col_key in wf_cols:
            wt = wf_cols["t_phys_s"]
            wv = wf_cols[wf_col_key]
            if wt.size >= 2:
                wfe_i = np.interp(t_arr, wt, wv)
                phi_rad = (2.0 * np.pi) * (wfe_i / (lam_um * 1000.0))
                sr_mar = np.exp(-(phi_rad ** 2))
                om_sr = 1.0 - sr_mar
                xcheck["wfe_rms_mean_nm"] = float(np.mean(wfe_i[ss_mask]))
                xcheck["marechal_sr_mean"] = float(np.mean(sr_mar[ss_mask]))
                xcheck["corr_dfpup_vs_wfe"] = _safe_pearson_r(df_pup[ss_mask], wfe_i[ss_mask])
                xcheck["corr_dfpup_vs_1mS"] = _safe_pearson_r(df_pup[ss_mask], om_sr[ss_mask])
                vx = om_sr[ss_mask]
                vy = df_pup[ss_mask]
                if np.std(vx) > 1e-6:
                    xcheck["slope_dfpup_per_1mS"] = float(
                        np.cov(vx, vy)[0, 1] / (np.var(vx) + 1e-18)
                    )
                if tmp_npys is not None:
                    xc_npy = os.path.join(out_dir, f"pyrwfs_xcheck_stg{stg_i}.npy")
                    np.save(
                        xc_npy,
                        np.column_stack([t_arr, wfe_i, sr_mar, om_sr]).astype(np.float32),
                    )
                    tmp_npys.append(xc_npy)

        if pert_cols and "t_phys_s" in pert_cols:
            pt = pert_cols["t_phys_s"]
            if pt.size >= 2:
                if "petal_rms_nm" in pert_cols:
                    pet_i = np.interp(t_arr, pt, pert_cols["petal_rms_nm"])
                    if float(np.max(pet_i)) > 1e-2:
                        xcheck["petal_rms_mean_nm"] = float(np.mean(pet_i[ss_mask]))
                        xcheck["corr_lwe_vs_petal"] = _safe_pearson_r(
                            lwe[ss_mask], pet_i[ss_mask]
                        )
                if "vib_rms_nm" in pert_cols:
                    vib_i = np.interp(t_arr, pt, pert_cols["vib_rms_nm"])
                    if float(np.max(vib_i)) > 1e-2:
                        qtt_arr = np.hypot(qx_rms, qy_rms)
                        xcheck["vib_rms_mean_nm"] = float(np.mean(vib_i[ss_mask]))
                        xcheck["corr_qtt_vs_vib"] = _safe_pearson_r(
                            qtt_arr[ss_mask], vib_i[ss_mask]
                        )

        fp_s = _stat(f_pup)
        df_s = _stat(df_pup)
        fd_s = _stat(f_diam)
        bh_s = _stat(f_bH)
        bv_s = _stat(f_bV)
        fo_s = _stat(f_out)
        an_s = _stat(aniso)
        nl_s = _stat(nl_ratio)
        ft_s = _stat(ftot)
        qx_s = _stat(qx)
        qy_s = _stat(qy)
        qxr_s = _stat(qx_rms)
        qyr_s = _stat(qy_rms)
        qd_s = _stat(qdiag)
        sc_s = _stat(scint)
        scd_s = _stat(scint_deb) if has_scint_debias else None
        cu_s = _stat(curl)
        lw_s = _stat(lwe)
        dx_s = _stat(pup_dx)
        dy_s = _stat(pup_dy)
        ds_s = _stat(pup_ds)
        da_s = _stat(pup_dast)
        rt_s = _stat(pup_rot)
        cr_s = _stat(pup_corr)

        result["stages"][stg_key] = {
            "stage": stg_i,
            "label": lbl,
            "short_label": short_lbl,
            "stream": str(st_meta.get("stream", f"csim_wfs_{'nir' if stg_i == 1 else 'vis'}")),
            "loop_closed": bool(st_meta.get("loop_closed", True)),
            "lambda_um": lam_um,
            "mod_rad_ld": float(mod_rad) if mod_rad is not None else None,
            "rate_hz": rate_hz,
            "stride": stride,
            "eff_rate_hz": eff_hz,
            "n_frames": n_fr,
            "n_steady": int(np.sum(ss_mask)),
            "t_start_s": t_start,
            "t_end_s": t_end,
            "ntorn": int(st_meta.get("ntorn", 0)),
            "csv_file": f"pyrwfs_tlm_stg{stg_i}.csv",
            "f_pup0": f_pup0,
            "ref_zones_budget": ref_zones_budget,
            "flux": {
                "f_pup_mean": fp_s["mean"],
                "f_pup_std": fp_s["std"],
                "f_pup_p10": fp_s["p10"],
                "f_pup_p90": fp_s["p90"],
                "df_pup_mean": df_s["mean"],
                "df_pup_std": df_s["std"],
                "df_pup_p10": df_s["p10"],
                "df_pup_p90": df_s["p90"],
                "df_pup_min": df_s["min"],
                "df_pup_max": df_s["max"],
                "f_diam_mean": fd_s["mean"],
                "f_diam_std": fd_s["std"],
                "f_bH_mean": bh_s["mean"],
                "f_bV_mean": bv_s["mean"],
                "f_out_mean": fo_s["mean"],
                "aniso_mean": an_s["mean"],
                "aniso_std": an_s["std"],
                "aniso_abs_mean": float(np.mean(np.abs(aniso[ss_mask]))),
                "nl_ratio_mean": nl_s["mean"],
                "nl_ratio_std": nl_s["std"],
            },
            "health": {
                "ftot_mean": ft_s["mean"],
                "ftot_std": ft_s["std"],
                "ftot_rel_std_pct": 100.0 * ft_s["std"] / max(abs(ft_s["mean"]), 1e-9),
                "bg_mean": float(np.mean(bg_mean[ss_mask])),
                "bg_std": float(np.mean(bg_std[ss_mask])),
                "sat_hi_frac_max": float(np.max(sat_hi)),
                "sat_dark_frac_max": float(np.max(sat_dk)),
                "flux_ok_pct": 100.0 * float(np.mean(flux_ok > 0.5)),
            },
            "jitter": {
                "qx_mean": qx_s["mean"],
                "qy_mean": qy_s["mean"],
                "qx_rms_mean": qxr_s["mean"],
                "qy_rms_mean": qyr_s["mean"],
                "q_tt_rms_quad": float(
                    np.sqrt(qxr_s["mean"] ** 2 + qyr_s["mean"] ** 2)
                ),
                "qdiag_mean": qd_s["mean"],
                "qdiag_std": qd_s["std"],
            },
            "wavefront": {
                "scint_idx_mean": sc_s["mean"],
                "scint_idx_p90": sc_s["p90"],
                **(
                    {
                        "scint_debias_mean": scd_s["mean"],
                        "scint_debias_p90": scd_s["p90"],
                        "scint_noise_floor_mean": max(sc_s["mean"] - scd_s["mean"], 0.0),
                    }
                    if scd_s is not None
                    else {}
                ),
                "curl_ratio_mean": cu_s["mean"],
                "curl_ratio_p90": cu_s["p90"],
                "lwe_metric_mean": lw_s["mean"],
                "lwe_metric_p90": lw_s["p90"],
            },
            "alignment": {
                "pup_dx_mean": dx_s["mean"],
                "pup_dx_std": dx_s["std"],
                "pup_dx_max_abs": float(np.max(np.abs(pup_dx[ss_mask]))),
                "pup_dy_mean": dy_s["mean"],
                "pup_dy_std": dy_s["std"],
                "pup_dy_max_abs": float(np.max(np.abs(pup_dy[ss_mask]))),
                "pup_ds_mean": ds_s["mean"],
                "pup_ds_std": ds_s["std"],
                "pup_dast_mean": da_s["mean"],
                "pup_dast_std": da_s["std"],
                "pup_rot_mrad_mean": rt_s["mean"],
                "pup_rot_mrad_std": rt_s["std"],
                "pup_corr_mean": cr_s["mean"],
                "pup_corr_min": cr_s["min"],
                "pupgeom": pupgeom_rows,
            },
            "crosscheck": xcheck,
        }

    if not result["stages"]:
        return None

    summary_out_p = os.path.join(out_dir, "pyrwfs_tlm_summary.json")
    with open(summary_out_p, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    return result


# Exact 7-layer Maunakea von Karman atmospheric profile (atmturb_profile.c, site_alt = 4205 m ASL)
_MK_ATM_LAYERS = (
    {"index": 0, "alt_agl_m": 10.0,    "regime": "Boundary Layer", "cn2_raw": 5.32,  "speed_mps": 6.50,  "dir_rad": 1.47},
    {"index": 1, "alt_agl_m": 25.0,    "regime": "Boundary Layer", "cn2_raw": 1.47,  "speed_mps": 6.55,  "dir_rad": 1.57},
    {"index": 2, "alt_agl_m": 144.0,   "regime": "Boundary Layer", "cn2_raw": 1.08,  "speed_mps": 6.60,  "dir_rad": 1.67},
    {"index": 3, "alt_agl_m": 802.0,   "regime": "Boundary Layer", "cn2_raw": 2.11,  "speed_mps": 6.70,  "dir_rad": 1.77},
    {"index": 4, "alt_agl_m": 7795.0,  "regime": "Free Atm (Jet)", "cn2_raw": 1.83,  "speed_mps": 22.00, "dir_rad": 3.10},
    {"index": 5, "alt_agl_m": 11995.0, "regime": "Free Atm",       "cn2_raw": 1.48,  "speed_mps": 9.50,  "dir_rad": 3.20},
    {"index": 6, "alt_agl_m": 19496.0, "regime": "Free Atm",       "cn2_raw": 0.697, "speed_mps": 5.60,  "dir_rad": 3.30},
)


def _parse_wl_info_txt(info_path):
    """Extract parameter and .res.* key-values from milk-fps-info wl-1 output."""
    out = {}
    if not os.path.isfile(info_path):
        return out
    ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
    try:
        with open(info_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = ansi_re.sub("", line).strip()
                if not s.startswith("---"):
                    continue
                toks = s.split()
                if len(toks) >= 4:
                    key = toks[1]
                    typ = toks[2]
                    val = toks[3]
                    if typ in ("FLOAT64", "FLOAT32"):
                        try:
                            out[key] = float(val)
                        except ValueError:
                            pass
                    elif typ in ("INT64", "INT32"):
                        try:
                            out[key] = int(val)
                        except ValueError:
                            pass
                    elif typ == "ONOFF":
                        out[key] = val.upper() in ("ON", "1", "TRUE")
                    else:
                        out[key] = val
    except OSError:
        pass
    return out


def _wl_ang_diff_deg(a_deg, b_deg):
    """Signed angular difference (a - b) wrapped to [-180, 180]."""
    d = (float(a_deg) - float(b_deg) + 180.0) % 360.0 - 180.0
    return d


def _wl_bulk_wind(layer_list, weight_key="cn2_frac", skip_static=False):
    """Compute weighted bulk wind summary (vbar_x, vbar_y, speed, dir_deg, v_std)."""
    xs, ys, ws = [], [], []
    for l in layer_list or []:
        if not isinstance(l, dict):
            continue
        if skip_static and l.get("is_static"):
            continue
        vx = l.get("vx_mps")
        vy = l.get("vy_mps")
        w = l.get(weight_key)
        if w is None and weight_key == "frac_k":
            w = l.get("pk_k")
        if vx is None or vy is None or w is None:
            continue
        fx, fy, fw = float(vx), float(vy), float(w)
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fw)) or fw <= 1e-6:
            continue
        if skip_static and math.hypot(fx, fy) < 0.15:
            continue
        xs.append(fx)
        ys.append(fy)
        ws.append(fw)
    wsum = sum(ws)
    if wsum <= 1e-12:
        return None
    vbx = sum(w * x for w, x in zip(ws, xs)) / wsum
    vby = sum(w * y for w, y in zip(ws, ys)) / wsum
    vvar = sum(w * ((x - vbx) ** 2 + (y - vby) ** 2) for w, x, y in zip(ws, xs, ys)) / wsum
    vstd = math.sqrt(max(0.0, vvar))
    spd = math.hypot(vbx, vby)
    ang = (math.degrees(math.atan2(vby, vbx)) + 360.0) % 360.0
    return {
        "vbar_x": round(vbx, 3),
        "vbar_y": round(vby, 3),
        "speed_mps": round(spd, 3),
        "dir_deg": round(ang, 1),
        "v_std": round(vstd, 3),
    }


def _eval_wl_macro_regime(t_s, reg_sched=None, wind_switch_sec=0.0, wind_switch_deg=0.0):
    """Evaluate macro atmospheric regime (id, label, spd_scale, rot_deg, seeing_scale) at t_s."""
    t_s = float(t_s)
    if isinstance(reg_sched, dict):
        ramp_s = max(0.0, float(reg_sched.get("ramp_s", 0.0) or 0.0))
        warm_sec = float(reg_sched.get("warmup_sec", 0.0) or 0.0)
        if t_s < 0.0 and isinstance(reg_sched.get("warmup_segments"), list) and reg_sched["warmup_segments"]:
            segs = reg_sched["warmup_segments"]
            t_local = max(0.0, warm_sec + t_s)
        else:
            segs = reg_sched.get("science_segments") or []
            t_local = max(0.0, t_s)
        if segs:
            by_id = {str(s.get("id", "")): s for s in segs if isinstance(s, dict)}
            cur = segs[-1]
            cur_idx = len(segs) - 1
            for idx, s in enumerate(segs):
                if t_local <= float(s.get("t_end_s", 0.0)) + 1e-9:
                    cur = s
                    cur_idx = idx
                    break
            spd1 = float(cur.get("wind_spd_scale", 1.0))
            rot1 = float(cur.get("wind_rot_deg", 0.0))
            see1 = float(cur.get("seeing_scale", 1.0))
            prev_id = cur.get("prev_id")
            if prev_id and str(prev_id) in by_id:
                prev = by_id[str(prev_id)]
            elif cur_idx > 0:
                prev = segs[cur_idx - 1]
            else:
                prev = cur
            spd0 = float(prev.get("wind_spd_scale", spd1))
            rot0 = float(prev.get("wind_rot_deg", rot1))
            see0 = float(prev.get("seeing_scale", see1))
            dt_in = t_local - float(cur.get("t_start_s", 0.0))
            if ramp_s > 1e-6 and 0.0 <= dt_in < ramp_s:
                u = max(0.0, min(1.0, dt_in / ramp_s))
                w = 0.5 * (1.0 - math.cos(math.pi * u))
                spd = spd0 + w * (spd1 - spd0)
                rot = rot0 + w * (rot1 - rot0)
                see = see0 + w * (see1 - see0)
            else:
                spd, rot, see = spd1, rot1, see1
            return (
                str(cur.get("id", "R0")),
                str(cur.get("label", cur.get("id", "Nominal"))),
                spd,
                rot,
                see,
            )

    if wind_switch_sec > 0.0:
        if t_s < wind_switch_sec:
            return ("Pre", "Pre-Switch (0 deg)", 1.0, 0.0, 1.0)
        return ("Post", f"Post-Switch ({wind_switch_deg:+.0f} deg)", 1.0, float(wind_switch_deg), 1.0)

    return ("Nominal", "Nominal (Stationary)", 1.0, 0.0, 1.0)


def _transform_wl_gt_layers(
    base_gt,
    reg_spd,
    reg_rot,
    ws_eff=None,
    wd_eff=None,
    be_eff=0.0,
    use_pert=False,
):
    """Map base Maunakea layers to realized velocity frame at a given regime/window.

    Applies the shared macro regime (reg_spd, reg_rot) uniformly across all layers, and when
    realized Cn2-weighted perturbation telemetry (ws_eff, wd_eff, be_eff) is supplied, partitions
    the stochastic/burst deviation from the macro regime between boundary-layer (<= 2 km) and
    free-atmosphere (> 2 km) layers using the MMSE variance + burst weights of atmturb_dynwind.c.
    """
    c_bl = sum(float(g["cn2_frac"]) for g in base_gt if float(g["alt_agl_m"]) <= 2000.0)
    c_fa = sum(float(g["cn2_frac"]) for g in base_gt if float(g["alt_agl_m"]) > 2000.0)
    c_tot = max(c_bl + c_fa, 1e-9)
    c_bl /= c_tot
    c_fa /= c_tot

    # MMSE conditional expectation gains for independent BL/FA Matern-3/2 perturbations
    # (atmturb_dynwind.c: BL sig_d=22/10 deg, sig_s=0.22/0.12; FA sig_d=10/5 deg, sig_s=0.14/0.08)
    var_bl_d = (0.78 * 22.0) ** 2 + (0.62 * 10.0) ** 2
    var_fa_d = (0.78 * 10.0) ** 2 + (0.62 * 5.0) ** 2
    den_d = max((c_bl ** 2) * var_bl_d + (c_fa ** 2) * var_fa_d, 1e-9)
    g_bl_d_mmse = (c_bl * var_bl_d) / den_d
    g_fa_d_mmse = (c_fa * var_fa_d) / den_d

    var_bl_s = (0.78 * 0.22) ** 2 + (0.62 * 0.12) ** 2
    var_fa_s = (0.78 * 0.14) ** 2 + (0.62 * 0.08) ** 2
    den_s = max((c_bl ** 2) * var_bl_s + (c_fa ** 2) * var_fa_s, 1e-9)
    g_bl_s_mmse = (c_bl * var_bl_s) / den_s
    g_fa_s_mmse = (c_fa * var_fa_s) / den_s

    # Burst partition (atmturb_dynwind.c: b_wt = 1.0 BL vs 0.35 FA)
    w_b_norm = max(c_bl * 1.0 + c_fa * 0.35, 1e-9)
    g_bl_b = 1.0 / w_b_norm
    g_fa_b = 0.35 / w_b_norm

    g_frac = min(1.0, max(0.0, float(be_eff) * 1.5))
    g_bl_d = (1.0 - g_frac) * g_bl_d_mmse + g_frac * g_bl_b
    g_fa_d = (1.0 - g_frac) * g_fa_d_mmse + g_frac * g_fa_b
    g_bl_s = (1.0 - g_frac) * g_bl_s_mmse + g_frac * g_bl_b
    g_fa_s = (1.0 - g_frac) * g_fa_s_mmse + g_frac * g_fa_b

    has_pert_vals = (
        use_pert
        and ws_eff is not None
        and wd_eff is not None
        and math.isfinite(float(ws_eff))
        and math.isfinite(float(wd_eff))
    )
    delta_spd = (float(ws_eff) - float(reg_spd)) if has_pert_vals else 0.0
    delta_deg = (float(wd_eff) - float(reg_rot)) if has_pert_vals else 0.0

    rad_m = math.radians(float(reg_rot))
    cs_m, sn_m = math.cos(rad_m), math.sin(rad_m)

    out = []
    for g in base_gt:
        vx0 = float(g["vx_mps"])
        vy0 = float(g["vy_mps"])
        is_bl = float(g["alt_agl_m"]) <= 2000.0
        # Pure macro regime vector
        mvx = float(reg_spd) * (cs_m * vx0 - sn_m * vy0)
        mvy = float(reg_spd) * (sn_m * vx0 + cs_m * vy0)
        mspd = math.hypot(mvx, mvy)
        mdir = (math.degrees(math.atan2(mvy, mvx)) + 360.0) % 360.0

        # Realized (macro + BL/FA-partitioned perturbation) vector
        spdk = max(0.25, min(4.0, float(reg_spd) + (g_bl_s if is_bl else g_fa_s) * delta_spd))
        degk = float(reg_rot) + (g_bl_d if is_bl else g_fa_d) * delta_deg
        rad = math.radians(degk)
        cs, sn = math.cos(rad), math.sin(rad)
        vx = spdk * (cs * vx0 - sn * vy0)
        vy = spdk * (sn * vx0 + cs * vy0)
        spd = math.hypot(vx, vy)
        ang = (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0
        out.append(
            {
                "index": int(g["index"]),
                "regime": str(g["regime"]),
                "alt_agl_m": float(g["alt_agl_m"]),
                "z_los_m": float(g["z_los_m"]),
                "cn2_frac": float(g["cn2_frac"]),
                "speed_mps": round(spd, 2),
                "dir_deg": round(ang, 1),
                "vx_mps": round(vx, 3),
                "vy_mps": round(vy, 3),
                "macro_speed_mps": round(mspd, 2),
                "macro_dir_deg": round(mdir, 1),
                "macro_vx_mps": round(mvx, 3),
                "macro_vy_mps": round(mvy, 3),
            }
        )
    return out


def _eval_wl_gt_window(
    base_gt,
    t_end_s,
    tavg_s,
    pert_cols=None,
    reg_sched=None,
    wind_switch_sec=0.0,
    wind_switch_deg=0.0,
    use_pert=False,
):
    """Compute exponentially-weighted (matching mlt-windlayers tavg) truth over [t_start, t_end]."""
    t_end = float(t_end_s)
    tau = float(tavg_s) if (tavg_s is not None and float(tavg_s) > 0.0) else 0.0
    t_start = max(0.0, t_end - tau) if tau > 0.0 else 0.0

    # Evaluate macro regime (exponentially weighted over the window if crossing a ramp)
    reg_id, reg_lbl, reg_spd_end, reg_rot_end, reg_see_end = _eval_wl_macro_regime(
        t_end, reg_sched, wind_switch_sec, wind_switch_deg
    )
    if tau > 0.0:
        n_q = 25
        ts_q = np.linspace(max(0.0, t_end - 4.0 * tau), t_end, n_q)
        ws_q = np.exp(-(t_end - ts_q) / tau)
        ws_q /= np.sum(ws_q)
        reg_spd_eff = 0.0
        reg_rot_eff = 0.0
        for tq, wq in zip(ts_q, ws_q):
            _, _, spq, rtq, _ = _eval_wl_macro_regime(
                float(tq), reg_sched, wind_switch_sec, wind_switch_deg
            )
            reg_spd_eff += float(wq) * spq
            reg_rot_eff += float(wq) * rtq
    else:
        reg_spd_eff = reg_spd_end
        reg_rot_eff = reg_rot_end

    ws_eff = None
    wd_eff = None
    be_eff = 0.0
    if isinstance(pert_cols, dict) and "t_phys_s" in pert_cols and "wind_scale" in pert_cols:
        tp = pert_cols["t_phys_s"]
        if tp.size > 0 and t_end >= float(tp[0]) - 0.1:
            t_lo = max(float(tp[0]), t_end - 4.0 * tau) if tau > 0.0 else float(tp[0])
            mask = (tp >= t_lo - 1e-9) & (tp <= t_end + 1e-6)
            if not np.any(mask):
                idx = int(np.argmin(np.abs(tp - t_end)))
                ws_eff = float(pert_cols["wind_scale"][idx])
                wd_eff = float(pert_cols["wind_deg"][idx]) if "wind_deg" in pert_cols else reg_rot_eff
                be_eff = float(pert_cols["burst_env"][idx]) if "burst_env" in pert_cols else 0.0
            else:
                ts_m = tp[mask]
                wt = np.exp(-(t_end - ts_m) / tau) if tau > 0.0 else np.ones_like(ts_m)
                wsum = float(np.sum(wt))
                if wsum > 1e-12:
                    ws_eff = float(np.sum(wt * pert_cols["wind_scale"][mask]) / wsum)
                    if "wind_deg" in pert_cols:
                        wd_eff = float(np.sum(wt * pert_cols["wind_deg"][mask]) / wsum)
                    else:
                        wd_eff = reg_rot_eff
                    if "burst_env" in pert_cols:
                        be_eff = float(np.sum(wt * pert_cols["burst_env"][mask]) / wsum)

    d_spd = 1.0
    if isinstance(reg_sched, dict):
        _ds = reg_sched.get("disturb_speed_scale")
        if isinstance(_ds, (int, float)) and float(_ds) > 1e-4:
            d_spd = float(_ds)
    if ws_eff is not None:
        ws_eff *= d_spd

    gt_real = _transform_wl_gt_layers(
        base_gt,
        reg_spd_eff,
        reg_rot_eff,
        ws_eff=ws_eff,
        wd_eff=wd_eff,
        be_eff=be_eff,
        use_pert=use_pert,
    )
    gt_bulk = _wl_bulk_wind(gt_real, weight_key="cn2_frac", skip_static=False) or {}
    meta = {
        "t_start_s": round(t_start, 2),
        "t_end_s": round(t_end, 2),
        "tavg_s": round(tau, 2),
        "regime_id": reg_id,
        "regime_label": reg_lbl,
        "macro_wind_spd_scale": round(reg_spd_eff, 3),
        "macro_wind_rot_deg": round(reg_rot_eff, 1),
        "realized_wind_scale": round(ws_eff, 3) if ws_eff is not None else round(reg_spd_eff, 3),
        "realized_wind_deg": round(wd_eff, 1) if wd_eff is not None else round(reg_rot_eff, 1),
        "realized_burst_env": round(be_eff, 3),
        "gt_vbar_x": gt_bulk.get("vbar_x"),
        "gt_vbar_y": gt_bulk.get("vbar_y"),
        "gt_vbar_speed_mps": gt_bulk.get("speed_mps"),
        "gt_vbar_dir_deg": gt_bulk.get("dir_deg"),
        "gt_v_std": gt_bulk.get("v_std"),
    }
    return gt_real, meta


def _match_wl_layers(tbl_rows, gt_layers, max_dv_mps=6.5):
    """Parse layer rows (array or list of dicts) and match against realized ground-truth layers."""
    def _safe_f(v, digits=3):
        if v is None:
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        return round(fv, digits) if math.isfinite(fv) else None

    layers = []
    for row in tbl_rows:
        if isinstance(row, dict):
            vx = float(row["vx_mps"])
            vy = float(row["vy_mps"])
            spd = float(row["speed_mps"])
            ddeg = float(row["dir_deg"])
            snr = _safe_f(row.get("snr"), 2)
            pk_k = _safe_f(row.get("pk_k"), 4)
            pk_i = _safe_f(row.get("pk_i"), 4)
            pk_x = _safe_f(row.get("pk_x"), 4)
            frac_k = _safe_f(row.get("frac_k"), 4)
            frac_i = _safe_f(row.get("frac_i"), 4)
            z_v = _safe_f(row.get("z_m"), 1)
            zerr_v = _safe_f(row.get("zerr_m"), 1)
            coh_v = _safe_f(row.get("coh"), 3)
            z_ax = _safe_f(row.get("z_axis_m"), 1)
            z_dg = _safe_f(row.get("z_diag_m"), 1)
        else:
            if not (math.isfinite(row[15]) and row[15] >= 0.5):
                continue
            vx, vy, spd, ddeg = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            snr = _safe_f(row[4], 2)
            pk_k = _safe_f(row[5], 4)
            pk_i = _safe_f(row[6], 4)
            pk_x = _safe_f(row[7], 4)
            frac_k = _safe_f(row[8], 4)
            frac_i = _safe_f(row[9], 4)
            z_v = _safe_f(row[10], 1)
            zerr_v = _safe_f(row[11], 1)
            coh_v = _safe_f(row[12], 3)
            z_ax = _safe_f(row[13], 1)
            z_dg = _safe_f(row[14], 1)

        is_static = spd < 0.5
        best_gt = None
        best_dv = 1e9
        best_score = 1e9
        if not is_static and gt_layers:
            for g in gt_layers:
                dv = math.hypot(vx - float(g["vx_mps"]), vy - float(g["vy_mps"]))
                if dv > max_dv_mps:
                    continue
                # Gentle altitude tie-breaker when scintillation coherence is informative
                score = dv
                if z_v is not None and coh_v is not None and coh_v >= 0.15:
                    z_km_diff = abs(z_v - float(g["z_los_m"])) / 1000.0
                    score += 0.08 * min(z_km_diff, 15.0)
                if score < best_score:
                    best_score = score
                    best_dv = dv
                    best_gt = g
        dz_v = round(z_v - float(best_gt["z_los_m"]), 1) if (z_v is not None and best_gt is not None) else None
        layers.append(
            {
                "index": len(layers),
                "vx_mps": round(vx, 3),
                "vy_mps": round(vy, 3),
                "speed_mps": round(spd, 3),
                "dir_deg": round(ddeg % 360.0, 2),
                "snr": snr,
                "pk_k": pk_k,
                "pk_i": pk_i,
                "pk_x": pk_x,
                "frac_k": frac_k,
                "frac_i": frac_i,
                "z_m": z_v,
                "zerr_m": zerr_v,
                "coh": coh_v,
                "z_axis_m": z_ax,
                "z_diag_m": z_dg,
                "is_static": is_static,
                "matched_gt_index": best_gt["index"] if best_gt is not None else None,
                "matched_gt_regime": best_gt["regime"] if best_gt is not None else ("Static / LWE" if is_static else None),
                "matched_gt_speed_mps": best_gt["speed_mps"] if best_gt is not None else None,
                "matched_gt_dir_deg": best_gt["dir_deg"] if best_gt is not None else None,
                "matched_gt_z_los_m": best_gt["z_los_m"] if best_gt is not None else None,
                "dv_mps": round(best_dv, 2) if best_gt is not None else None,
                "dz_m": dz_v,
            }
        )
    return layers


def _flip_wl_table_polarity(tbl):
    """Return a copy of a (N, 16) mlt-windlayers layer table with ksign-linear columns negated."""
    out = np.array(tbl, dtype=np.float64, copy=True)
    if out.ndim == 2 and out.shape[1] >= 15:
        for col in (7, 10, 12, 13, 14):
            out[:, col] = -out[:, col]
    return out


def _flip_wl_dict_polarity(d):
    """Return a copy of a parsed layer dict with ksign-linear fields negated."""
    out = dict(d)
    for k in ("pk_x", "z_m", "coh", "z_axis_m", "z_diag_m"):
        if out.get(k) is not None:
            out[k] = -float(out[k])
    return out


def _load_wl_history_csv(hist_fp, meta, phys_time_s, frate_hz):
    """Load per-update layer history from wl1_history.csv, mapped to physical science time."""
    if not os.path.isfile(hist_fp):
        return None
    sci_start = meta.get("sci_start_wfs_cnt0")
    sci_end = meta.get("sci_end_wfs_cnt0")
    frate = float(meta.get("frate_hz") or frate_hz or 1000.0)
    if frate <= 0.0:
        frate = 1000.0

    grouped = {}
    order = []
    try:
        with open(hist_fp, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "update_idx" not in reader.fieldnames:
                return None
            for row in reader:
                try:
                    uid = int(row["update_idx"])
                    wcnt = int(float(row["wfs_cnt0"]))
                    ncum = int(float(row["nframes_cum"]))
                    nblk = int(float(row["nblocks"]))
                    tint = float(row["tint_s"])
                    lidx = int(row["layer_idx"])
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    ks_raw = int(float(row.get("ksign", 1)))
                    ks_val = -1 if ks_raw < 0 else 1
                except (TypeError, ValueError):
                    ks_val = 1
                if uid not in grouped:
                    grouped[uid] = {
                        "update_idx": uid,
                        "wfs_cnt0": wcnt,
                        "nframes_cum": ncum,
                        "nblocks": nblk,
                        "tint_s": tint,
                        "ksign": ks_val,
                        "ksign_raw": ks_val,
                        "layers_raw": [],
                    }
                    order.append(uid)
                if lidx >= 0:
                    def _opt_f(k):
                        v = row.get(k, "")
                        if v in ("", None):
                            return None
                        try:
                            fv = float(v)
                            return fv if math.isfinite(fv) else None
                        except ValueError:
                            return None
                    vx = _opt_f("vx_mps")
                    vy = _opt_f("vy_mps")
                    spd = _opt_f("speed_mps")
                    ang = _opt_f("dir_deg")
                    if vx is not None and vy is not None and spd is not None and ang is not None:
                        grouped[uid]["layers_raw"].append(
                            {
                                "vx_mps": vx,
                                "vy_mps": vy,
                                "speed_mps": spd,
                                "dir_deg": ang,
                                "snr": _opt_f("snr"),
                                "pk_k": _opt_f("pk_k"),
                                "pk_i": _opt_f("pk_i"),
                                "pk_x": _opt_f("pk_x"),
                                "frac_k": _opt_f("frac_k"),
                                "frac_i": _opt_f("frac_i"),
                                "z_m": _opt_f("z_m"),
                                "zerr_m": _opt_f("zerr_m"),
                                "coh": _opt_f("coh"),
                                "z_axis_m": _opt_f("z_axis_m"),
                                "z_diag_m": _opt_f("z_diag_m"),
                            }
                        )
    except OSError:
        return None

    if not order:
        return None

    # Map wfs_cnt0 -> t_phys_s
    if sci_start is not None:
        c0 = float(sci_start)
    elif sci_end is not None and phys_time_s > 0.0:
        c0 = float(sci_end) - phys_time_s * frate
    else:
        c_last = float(grouped[order[-1]]["wfs_cnt0"])
        c0 = c_last - phys_time_s * frate if phys_time_s > 0.0 else float(grouped[order[0]]["wfs_cnt0"])

    updates = []
    for uid in order:
        rec = grouped[uid]
        t_s = (float(rec["wfs_cnt0"]) - c0) / frate
        rec["t_phys_s"] = round(t_s, 3)
        updates.append(rec)
    return updates


def load_windlayers_metrics(out_dir, tmp_npys=None, zenith_deg=30.0):
    """Load Stage-1 mlt-windlayers FITS/history/info/report & match against time-varying truth."""
    lay_fp = os.path.join(out_dir, "wl1_layers.fits")
    rep_fp = os.path.join(out_dir, "wl1_report.txt")
    info_fp = os.path.join(out_dir, "wl1_info.txt")
    if not os.path.isfile(lay_fp):
        return None

    try:
        tbl = np.asarray(fits.getdata(lay_fp), dtype=np.float64)
    except Exception:
        return None
    if tbl.ndim != 2 or tbl.shape[1] < 16:
        return None

    # Read run_options.json for geometry, scintillation & dynamic wind configuration
    atmturb_fresnel = 0
    disp_pa_deg = 0.0
    wind_var = True
    wind_burst = True
    wind_switch_sec = 0.0
    wind_switch_deg = 0.0
    regime_profile = "none"
    phys_time_s = 0.0
    wfs1_rate_hz = 1000.0
    ro_fp = os.path.join(out_dir, "run_options.json")
    if os.path.isfile(ro_fp):
        try:
            with open(ro_fp, "r", encoding="utf-8") as fh:
                ro_raw = json.load(fh)
            opts = ro_raw.get("options") if isinstance(ro_raw.get("options"), dict) else ro_raw
            if isinstance(opts, dict):
                if opts.get("zenith_deg") not in (None, ""):
                    zenith_deg = float(opts["zenith_deg"])
                if opts.get("disp_pa_deg") not in (None, ""):
                    disp_pa_deg = float(opts["disp_pa_deg"])
                if opts.get("atmturb_fresnel") not in (None, ""):
                    atmturb_fresnel = int(float(opts["atmturb_fresnel"]))
                if opts.get("wind_var") not in (None, ""):
                    wind_var = str(opts["wind_var"]).strip().lower() not in ("0", "false", "off")
                if opts.get("wind_burst") not in (None, ""):
                    wind_burst = str(opts["wind_burst"]).strip().lower() not in ("0", "false", "off")
                if opts.get("wind_switch_sec") not in (None, ""):
                    wind_switch_sec = float(opts["wind_switch_sec"])
                if opts.get("wind_switch_deg") not in (None, ""):
                    wind_switch_deg = float(opts["wind_switch_deg"])
                if opts.get("regime_profile") not in (None, ""):
                    regime_profile = str(opts["regime_profile"]).strip().lower()
                if opts.get("phys_time") not in (None, ""):
                    phys_time_s = float(opts["phys_time"])
                if opts.get("wfs1_rate") not in (None, ""):
                    wfs1_rate_hz = float(opts["wfs1_rate"])
        except Exception:
            pass

    reg_sched = None
    rs_fp = os.path.join(out_dir, "regime_schedule.json")
    if os.path.isfile(rs_fp):
        try:
            with open(rs_fp, "r", encoding="utf-8") as fh:
                loaded_rs = json.load(fh)
            if isinstance(loaded_rs, dict):
                reg_sched = loaded_rs
                if phys_time_s <= 0.0 and loaded_rs.get("science_sec"):
                    phys_time_s = float(loaded_rs["science_sec"])
                if loaded_rs.get("profile"):
                    regime_profile = str(loaded_rs["profile"]).strip().lower()
        except Exception:
            reg_sched = None

    wl_meta = {}
    meta_fp = os.path.join(out_dir, "wl1_meta.json")
    if os.path.isfile(meta_fp):
        try:
            with open(meta_fp, "r", encoding="utf-8") as fh:
                loaded_m = json.load(fh)
            if isinstance(loaded_m, dict):
                wl_meta = loaded_m
        except Exception:
            wl_meta = {}

    pert_cols = _read_csv_colmap(os.path.join(out_dir, "perturb_timeseries.csv"))
    if phys_time_s <= 0.0 and isinstance(pert_cols, dict) and "t_phys_s" in pert_cols and pert_cols["t_phys_s"].size > 0:
        phys_time_s = float(pert_cols["t_phys_s"][-1])

    pert_varies = False
    if isinstance(pert_cols, dict) and "wind_scale" in pert_cols and pert_cols["wind_scale"].size > 2:
        ws_arr = pert_cols["wind_scale"]
        wd_arr = pert_cols.get("wind_deg")
        if float(np.nanmax(ws_arr) - np.nanmin(ws_arr)) > 0.02:
            pert_varies = True
        if wd_arr is not None and wd_arr.size > 2 and float(np.nanmax(wd_arr) - np.nanmin(wd_arr)) > 2.0:
            pert_varies = True

    has_regimes = bool(isinstance(reg_sched, dict) and (reg_sched.get("science_segments") or []))
    is_time_varying = bool(has_regimes or wind_switch_sec > 0.0 or wind_var or wind_burst or pert_varies)
    if has_regimes:
        regime_mode = str(reg_sched.get("profile") or regime_profile or "standard")
    elif wind_switch_sec > 0.0:
        regime_mode = "wind_switch"
    elif wind_var or wind_burst or pert_varies:
        regime_mode = "dynamic_stochastic"
    else:
        regime_mode = "stationary"

    fps_kv = _parse_wl_info_txt(info_fp)
    tavg_s = float(fps_kv.get("tavg") or wl_meta.get("tavg_s") or 0.0)
    tupdate_s = float(fps_kv.get("tupdate") or wl_meta.get("tupdate_s") or 0.0)
    frate_hz = float(fps_kv.get("frate") or wl_meta.get("frate_hz") or wfs1_rate_hz or 1000.0)
    tint_s = float(fps_kv.get("res.tint", 0.0) or 0.0)
    if tavg_s <= 0.0 and is_time_varying and tint_s > 0.0 and tint_s < max(phys_time_s * 0.5, 5.0):
        tavg_s = tint_s

    hist_fp = os.path.join(out_dir, str(wl_meta.get("history_csv") or "wl1_history.csv"))
    hist_updates = _load_wl_history_csv(hist_fp, wl_meta, phys_time_s, frate_hz)

    # Auto-sign (phasign=0) polarity reconciliation:
    # When mlt-windlayers runs with phasign=0, a strong near-ground lag peak can briefly
    # out-peak high-altitude scintillation and flip res.ksign on a minority of updates.
    # Reconcile those updates/snapshots to the run's majority polarity (>=70% of history).
    phasign_cfg = int(fps_kv.get("phasign", 0) or 0)
    ksign_raw_v = int(fps_kv.get("res.ksign", 1) or 1)
    ksign_raw = -1 if ksign_raw_v < 0 else 1
    ksign_eff = ksign_raw
    ksign_maj = None
    ksign_reconciled = False
    if phasign_cfg == 0 and hist_updates and len(hist_updates) >= 5:
        n_pos = sum(1 for u in hist_updates if u.get("ksign_raw", 1) > 0)
        n_neg = sum(1 for u in hist_updates if u.get("ksign_raw", 1) < 0)
        n_tot = n_pos + n_neg
        if n_tot >= 5 and max(n_pos, n_neg) >= 0.70 * n_tot:
            ksign_maj = 1 if n_pos >= n_neg else -1
            for u in hist_updates:
                if u.get("ksign_raw", 1) != ksign_maj:
                    u["layers_raw"] = [_flip_wl_dict_polarity(d) for d in u["layers_raw"]]
                    u["ksign"] = ksign_maj
            if ksign_raw != ksign_maj:
                tbl = _flip_wl_table_polarity(tbl)
                ksign_eff = ksign_maj
                ksign_reconciled = True

    cos_z = max(math.cos(math.radians(float(zenith_deg))), 0.1)
    airmass = 1.0 / cos_z
    pa_rad = math.radians(float(disp_pa_deg))
    ez_x, ez_y = math.sin(pa_rad), math.cos(pa_rad)
    ep_x, ep_y = ez_y, -ez_x

    # Base nominal 7-layer Maunakea profile mapped to WFS pupil pattern-motion frame
    # including exact zenith foreshortening along ez (matches atmturb_geometry.c)
    tot_cn2 = sum(l["cn2_raw"] for l in _MK_ATM_LAYERS)
    gt_nominal = []
    for l in _MK_ATM_LAYERS:
        spd_raw = float(l["speed_mps"])
        dr = float(l["dir_rad"])
        v_rx = spd_raw * math.cos(dr)
        v_ry = spd_raw * math.sin(dr)
        v_par = v_rx * ez_x + v_ry * ez_y
        v_perp = v_rx * ep_x + v_ry * ep_y
        # atmturb shifts screen lookup by +v_proj*t -> pattern drifts across pupil by -v_proj*t
        vx_gt = -((v_par * cos_z) * ez_x + v_perp * ep_x)
        vy_gt = -((v_par * cos_z) * ez_y + v_perp * ep_y)
        spd = math.hypot(vx_gt, vy_gt)
        dir_gt = (math.degrees(math.atan2(vy_gt, vx_gt)) + 360.0) % 360.0
        z_los = float(l["alt_agl_m"]) * airmass
        gt_nominal.append(
            {
                "index": int(l["index"]),
                "regime": str(l["regime"]),
                "alt_agl_m": round(float(l["alt_agl_m"]), 1),
                "z_los_m": round(z_los, 1),
                "cn2_frac": round(float(l["cn2_raw"]) / tot_cn2, 4),
                "speed_mps": round(spd, 2),
                "dir_deg": round(dir_gt, 1),
                "vx_mps": round(vx_gt, 3),
                "vy_mps": round(vy_gt, 3),
            }
        )

    # Evaluate realized ground truth aligned with the final snapshot's rolling window
    t_snap_end = phys_time_s
    if t_snap_end <= 0.0:
        t_snap_end = float(tint_s) if tint_s > 0.0 else 0.0
    if is_time_varying:
        gt_layers, snap_window = _eval_wl_gt_window(
            gt_nominal,
            t_end_s=t_snap_end,
            tavg_s=tavg_s,
            pert_cols=pert_cols,
            reg_sched=reg_sched,
            wind_switch_sec=wind_switch_sec,
            wind_switch_deg=wind_switch_deg,
            use_pert=bool(wind_var or wind_burst or pert_varies),
        )
    else:
        gt_layers = [dict(g) for g in gt_nominal]
        gt_bulk = _wl_bulk_wind(gt_layers, weight_key="cn2_frac", skip_static=False) or {}
        snap_window = {
            "t_start_s": 0.0,
            "t_end_s": round(t_snap_end, 2),
            "tavg_s": round(tavg_s, 2),
            "regime_id": "Nominal",
            "regime_label": "Nominal (Stationary)",
            "macro_wind_spd_scale": 1.0,
            "macro_wind_rot_deg": 0.0,
            "realized_wind_scale": 1.0,
            "realized_wind_deg": 0.0,
            "realized_burst_env": 0.0,
            "gt_vbar_x": gt_bulk.get("vbar_x"),
            "gt_vbar_y": gt_bulk.get("vbar_y"),
            "gt_vbar_speed_mps": gt_bulk.get("speed_mps"),
            "gt_vbar_dir_deg": gt_bulk.get("dir_deg"),
            "gt_v_std": gt_bulk.get("v_std"),
        }

    layers = _match_wl_layers(tbl, gt_layers)
    rec_bulk = _wl_bulk_wind(layers, weight_key="frac_k", skip_static=True)
    if rec_bulk is not None:
        snap_window["rec_vbar_x"] = rec_bulk["vbar_x"]
        snap_window["rec_vbar_y"] = rec_bulk["vbar_y"]
        snap_window["rec_vbar_speed_mps"] = rec_bulk["speed_mps"]
        snap_window["rec_vbar_dir_deg"] = rec_bulk["dir_deg"]
        snap_window["rec_v_std"] = rec_bulk["v_std"]
        if snap_window.get("gt_vbar_x") is not None and snap_window.get("gt_vbar_y") is not None:
            snap_window["bulk_dv_mps"] = round(
                math.hypot(
                    rec_bulk["vbar_x"] - float(snap_window["gt_vbar_x"]),
                    rec_bulk["vbar_y"] - float(snap_window["gt_vbar_y"]),
                ),
                2,
            )

    # Save velocity maps as .npy for plotter and read VMAX / DV headers
    vmax = float(fps_kv.get("vmax", 50.0) or 50.0)
    dv_step = float(fps_kv.get("dv", 0.75) or 0.75)
    has_vmaps = False
    for tag in ("vmapk", "vmapi", "vmapx"):
        fp = os.path.join(out_dir, f"wl1_{tag}.fits")
        if os.path.isfile(fp):
            try:
                with fits.open(fp) as hdul:
                    hdr = hdul[0].header
                    if "VMAX" in hdr:
                        vmax = float(hdr["VMAX"])
                    if "DV" in hdr:
                        dv_step = float(hdr["DV"])
                    arr = np.asarray(hdul[0].data, dtype=np.float32)
                if tmp_npys is not None and arr.ndim == 2:
                    np_p = os.path.join(out_dir, f"wl1_{tag}.npy")
                    np.save(np_p, arr)
                    tmp_npys.append(np_p)
                    has_vmaps = True
            except Exception:
                pass

    # Load per-regime snapshots (wl1_layers_<tag>.fits & wl1_vmap*_<tag>.fits) when present
    regime_snapshots = []
    snap_specs = []
    if isinstance(wl_meta.get("snapshots"), list) and wl_meta["snapshots"]:
        snap_specs = [s for s in wl_meta["snapshots"] if isinstance(s, dict) and s.get("id")]
    else:
        # Discover any wl1_layers_<tag>.fits files on disk
        for cand_tag in ("R0", "R1", "R2", "pre", "post"):
            cand_fp = os.path.join(out_dir, f"wl1_layers_{cand_tag}.fits")
            if os.path.isfile(cand_fp):
                t_guess = phys_time_s
                if has_regimes:
                    for seg in reg_sched.get("science_segments") or []:
                        if str(seg.get("id")) == cand_tag:
                            t_guess = float(seg.get("t_end_s", phys_time_s))
                            break
                elif cand_tag == "pre" and wind_switch_sec > 0.0:
                    t_guess = wind_switch_sec
                snap_specs.append({"id": cand_tag, "t_phys_s": t_guess, "layers_fits": f"wl1_layers_{cand_tag}.fits"})

    for sp in snap_specs:
        sid = str(sp["id"])
        s_lay_fp = os.path.join(out_dir, str(sp.get("layers_fits") or f"wl1_layers_{sid}.fits"))
        if not os.path.isfile(s_lay_fp):
            continue
        try:
            stbl = np.asarray(fits.getdata(s_lay_fp), dtype=np.float64)
        except Exception:
            continue
        if stbl.ndim != 2 or stbl.shape[1] < 16:
            continue
        t_sp = float(sp.get("t_phys_s", phys_time_s))
        if ksign_maj is not None and hist_updates:
            sp_wcnt = sp.get("wfs_cnt0")
            snap_upd = None
            if sp_wcnt is not None:
                c_sp = int(sp_wcnt)
                prior = [u for u in hist_updates if int(u["wfs_cnt0"]) <= c_sp]
                snap_upd = prior[-1] if prior else hist_updates[0]
            else:
                prior = [u for u in hist_updates if float(u["t_phys_s"]) <= t_sp + 0.15]
                snap_upd = prior[-1] if prior else hist_updates[0]
            if snap_upd is not None and snap_upd.get("ksign_raw", ksign_maj) != ksign_maj:
                stbl = _flip_wl_table_polarity(stbl)
        s_gt, s_win = _eval_wl_gt_window(
            gt_nominal,
            t_end_s=t_sp,
            tavg_s=tavg_s,
            pert_cols=pert_cols,
            reg_sched=reg_sched,
            wind_switch_sec=wind_switch_sec,
            wind_switch_deg=wind_switch_deg,
            use_pert=bool(wind_var or wind_burst or pert_varies),
        )
        s_lays = _match_wl_layers(stbl, s_gt)
        s_mov = [l for l in s_lays if not l["is_static"]]
        s_mat = [l for l in s_mov if l["matched_gt_index"] is not None]
        s_dvs = [float(l["dv_mps"]) for l in s_mat if l.get("dv_mps") is not None]
        s_rec_b = _wl_bulk_wind(s_lays, weight_key="frac_k", skip_static=True)
        if s_rec_b is not None:
            s_win["rec_vbar_x"] = s_rec_b["vbar_x"]
            s_win["rec_vbar_y"] = s_rec_b["vbar_y"]
            s_win["rec_vbar_speed_mps"] = s_rec_b["speed_mps"]
            s_win["rec_vbar_dir_deg"] = s_rec_b["dir_deg"]
            s_win["rec_v_std"] = s_rec_b["v_std"]
            if s_win.get("gt_vbar_x") is not None and s_win.get("gt_vbar_y") is not None:
                s_win["bulk_dv_mps"] = round(
                    math.hypot(
                        s_rec_b["vbar_x"] - float(s_win["gt_vbar_x"]),
                        s_rec_b["vbar_y"] - float(s_win["gt_vbar_y"]),
                    ),
                    2,
                )
        s_has_vm = False
        s_vk_fp = os.path.join(out_dir, str(sp.get("vmapk_fits") or f"wl1_vmapk_{sid}.fits"))
        if os.path.isfile(s_vk_fp):
            try:
                arr = np.asarray(fits.getdata(s_vk_fp), dtype=np.float32)
                if tmp_npys is not None and arr.ndim == 2:
                    np_p = os.path.join(out_dir, f"wl1_vmapk_{sid}.npy")
                    np.save(np_p, arr)
                    tmp_npys.append(np_p)
                    s_has_vm = True
            except Exception:
                pass
        regime_snapshots.append(
            {
                "id": sid,
                "label": s_win["regime_label"],
                "t_phys_s": round(t_sp, 2),
                "tint_s": round(float(sp.get("tint_s") or tint_s), 3),
                "nblocks": int(sp.get("nblocks") or 0),
                "n_moving_layers": len(s_mov),
                "n_matched_gt": len(s_mat),
                "mean_dv_mps": round(sum(s_dvs) / len(s_dvs), 2) if s_dvs else None,
                "has_vmapk": s_has_vm,
                "window": s_win,
                "layers": s_lays,
                "ground_truth_layers": s_gt,
            }
        )

    # Build continuous time-evolution block (ground truth + live reconstructed history)
    evolution = None
    if is_time_varying or os.path.isfile(os.path.join(out_dir, "wl1_history.csv")):
        reg_segs_out = []
        if has_regimes:
            for seg in reg_sched.get("science_segments") or []:
                reg_segs_out.append(
                    {
                        "id": str(seg.get("id", "")),
                        "label": str(seg.get("label", "")),
                        "t_start_s": round(float(seg.get("t_start_s", 0.0)), 2),
                        "t_end_s": round(float(seg.get("t_end_s", 0.0)), 2),
                        "wind_spd_scale": round(float(seg.get("wind_spd_scale", 1.0)), 3),
                        "wind_rot_deg": round(float(seg.get("wind_rot_deg", 0.0)), 1),
                        "seeing_arcsec": round(float(seg.get("seeing_arcsec", 0.8)), 3),
                    }
                )
        elif wind_switch_sec > 0.0 and phys_time_s > 0.0:
            reg_segs_out = [
                {
                    "id": "Pre",
                    "label": "Pre-Switch (0 deg)",
                    "t_start_s": 0.0,
                    "t_end_s": round(wind_switch_sec, 2),
                    "wind_spd_scale": 1.0,
                    "wind_rot_deg": 0.0,
                },
                {
                    "id": "Post",
                    "label": f"Post-Switch ({wind_switch_deg:+.0f} deg)",
                    "t_start_s": round(wind_switch_sec, 2),
                    "t_end_s": round(phys_time_s, 2),
                    "wind_spd_scale": 1.0,
                    "wind_rot_deg": round(wind_switch_deg, 1),
                },
            ]

        # Sample realized ground-truth trajectories across science [0..phys_time_s]
        gt_trace = {
            "t_s": [],
            "wind_scale": [],
            "wind_deg": [],
            "burst_env": [],
            "macro_spd_scale": [],
            "macro_rot_deg": [],
            "vbar_x": [],
            "vbar_y": [],
            "vbar_speed_mps": [],
            "vbar_dir_deg": [],
            "v_std": [],
            "bl_speed_mps": [],
            "bl_dir_deg": [],
            "jet_speed_mps": [],
            "jet_dir_deg": [],
            "fa_mid_speed_mps": [],
            "fa_mid_dir_deg": [],
        }
        t_max_gt = phys_time_s if phys_time_s > 0.0 else 30.0
        n_gt_pts = min(121, max(31, int(round(t_max_gt * 4.0)) + 1))
        gt_t_grid = np.linspace(0.0, t_max_gt, n_gt_pts)
        tp_p = pert_cols["t_phys_s"] if (isinstance(pert_cols, dict) and "t_phys_s" in pert_cols) else None
        for tg in gt_t_grid:
            tgf = float(tg)
            _, _, r_sp, r_rt, _ = _eval_wl_macro_regime(tgf, reg_sched, wind_switch_sec, wind_switch_deg)
            ws_i, wd_i, be_i = r_sp, r_rt, 0.0
            if tp_p is not None and tp_p.size > 0:
                idx = int(np.searchsorted(tp_p, tgf))
                if idx >= tp_p.size:
                    idx = tp_p.size - 1
                elif idx > 0 and abs(tp_p[idx - 1] - tgf) < abs(tp_p[idx] - tgf):
                    idx -= 1
                ws_i = float(pert_cols["wind_scale"][idx])
                wd_i = float(pert_cols["wind_deg"][idx]) if "wind_deg" in pert_cols else r_rt
                be_i = float(pert_cols["burst_env"][idx]) if "burst_env" in pert_cols else 0.0
            gt_inst = _transform_wl_gt_layers(
                gt_nominal,
                r_sp,
                r_rt,
                ws_eff=ws_i,
                wd_eff=wd_i,
                be_eff=be_i,
                use_pert=bool(tp_p is not None and (wind_var or wind_burst or pert_varies)),
            )
            gb = _wl_bulk_wind(gt_inst, weight_key="cn2_frac", skip_static=False) or {}
            g_bl = gt_inst[0] if len(gt_inst) > 0 else {}
            g_jet = gt_inst[4] if len(gt_inst) > 4 else gt_inst[-1]
            g_fam = gt_inst[5] if len(gt_inst) > 5 else g_jet
            gt_trace["t_s"].append(round(tgf, 3))
            gt_trace["wind_scale"].append(round(ws_i, 3))
            gt_trace["wind_deg"].append(round(wd_i, 1))
            gt_trace["burst_env"].append(round(be_i, 3))
            gt_trace["macro_spd_scale"].append(round(r_sp, 3))
            gt_trace["macro_rot_deg"].append(round(r_rt, 1))
            gt_trace["vbar_x"].append(gb.get("vbar_x"))
            gt_trace["vbar_y"].append(gb.get("vbar_y"))
            gt_trace["vbar_speed_mps"].append(gb.get("speed_mps"))
            gt_trace["vbar_dir_deg"].append(gb.get("dir_deg"))
            gt_trace["v_std"].append(gb.get("v_std"))
            gt_trace["bl_speed_mps"].append(g_bl.get("speed_mps"))
            gt_trace["bl_dir_deg"].append(g_bl.get("dir_deg"))
            gt_trace["jet_speed_mps"].append(g_jet.get("speed_mps"))
            gt_trace["jet_dir_deg"].append(g_jet.get("dir_deg"))
            gt_trace["fa_mid_speed_mps"].append(g_fam.get("speed_mps"))
            gt_trace["fa_mid_dir_deg"].append(g_fam.get("dir_deg"))

        # Reconstructed time series: prefer full wl1_history.csv, else fallback to eof_regime_trace_stg1.csv
        rec_trace = {
            "t_s": [],
            "phase": [],
            "regime": [],
            "vbar_x": [],
            "vbar_y": [],
            "vbar_speed_mps": [],
            "vbar_dir_deg": [],
            "v_std": [],
            "n_moving": [],
            "bulk_dv_mps": [],
        }
        layer_points = []
        evo_source = "ground_truth_only"
        has_per_layer_hist = False

        if hist_updates:
            evo_source = "wl1_history"
            has_per_layer_hist = True
            for upd in hist_updates:
                ts = float(upd["t_phys_s"])
                if phys_time_s > 0.0 and ts > phys_time_s + 0.35:
                    continue
                phase = "warmup" if ts < -1e-6 else "science"
                gt_u, win_u = _eval_wl_gt_window(
                    gt_nominal,
                    t_end_s=max(0.0, ts) if phase == "science" else ts,
                    tavg_s=tavg_s,
                    pert_cols=pert_cols if phase == "science" else None,
                    reg_sched=reg_sched,
                    wind_switch_sec=wind_switch_sec,
                    wind_switch_deg=wind_switch_deg,
                    use_pert=bool(phase == "science" and (wind_var or wind_burst or pert_varies)),
                )
                matched_u = _match_wl_layers(upd["layers_raw"], gt_u)
                mov_u = [l for l in matched_u if not l["is_static"]]
                rb = _wl_bulk_wind(matched_u, weight_key="frac_k", skip_static=True)
                if rb is not None:
                    bdv = None
                    if win_u.get("gt_vbar_x") is not None and win_u.get("gt_vbar_y") is not None:
                        bdv = round(
                            math.hypot(
                                rb["vbar_x"] - float(win_u["gt_vbar_x"]),
                                rb["vbar_y"] - float(win_u["gt_vbar_y"]),
                            ),
                            2,
                        )
                    rec_trace["t_s"].append(round(ts, 3))
                    rec_trace["phase"].append(phase)
                    rec_trace["regime"].append(win_u["regime_id"])
                    rec_trace["vbar_x"].append(rb["vbar_x"])
                    rec_trace["vbar_y"].append(rb["vbar_y"])
                    rec_trace["vbar_speed_mps"].append(rb["speed_mps"])
                    rec_trace["vbar_dir_deg"].append(rb["dir_deg"])
                    rec_trace["v_std"].append(rb["v_std"])
                    rec_trace["n_moving"].append(len(mov_u))
                    rec_trace["bulk_dv_mps"].append(bdv)
                if phase == "science":
                    for l in mov_u:
                        layer_points.append(
                            {
                                "t_s": round(ts, 3),
                                "regime": win_u["regime_id"],
                                "layer_idx": l["index"],
                                "vx_mps": l["vx_mps"],
                                "vy_mps": l["vy_mps"],
                                "speed_mps": l["speed_mps"],
                                "dir_deg": l["dir_deg"],
                                "z_m": l["z_m"],
                                "coh": l["coh"],
                                "frac_k": l["frac_k"],
                                "snr": l["snr"],
                                "matched_gt_index": l["matched_gt_index"],
                                "matched_gt_regime": l["matched_gt_regime"],
                                "dv_mps": l["dv_mps"],
                            }
                        )
        else:
            # Fallback for existing runs: live mlt-windlayers bulk descriptor logged by mkEOFPF
            eof_csv_fp = os.path.join(out_dir, "eof_regime_trace_stg1.csv")
            if os.path.isfile(eof_csv_fp):
                try:
                    with open(eof_csv_fp, "r", encoding="utf-8", newline="") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            try:
                                dmode = int(float(row.get("desc_mode", 0)))
                                if dmode != 1:
                                    continue
                                ts = float(row["t_phys_s"])
                                if phys_time_s > 0.0 and ts > phys_time_s + 0.35:
                                    continue
                                vbx = float(row["desc_0"])
                                vby = float(row["desc_1"])
                                vst = float(row["desc_2"])
                            except (KeyError, TypeError, ValueError):
                                continue
                            if not (math.isfinite(ts) and math.isfinite(vbx) and math.isfinite(vby)):
                                continue
                            phase = str(row.get("phase") or ("warmup" if ts < 0.0 else "science"))
                            reg_r = str(row.get("gt_regime") or "")
                            spd = math.hypot(vbx, vby)
                            ang = (math.degrees(math.atan2(vby, vbx)) + 360.0) % 360.0
                            bdv = None
                            if phase == "science":
                                _, win_u = _eval_wl_gt_window(
                                    gt_nominal,
                                    t_end_s=max(0.0, ts),
                                    tavg_s=tavg_s,
                                    pert_cols=pert_cols,
                                    reg_sched=reg_sched,
                                    wind_switch_sec=wind_switch_sec,
                                    wind_switch_deg=wind_switch_deg,
                                    use_pert=bool(wind_var or wind_burst or pert_varies),
                                )
                                if not reg_r:
                                    reg_r = win_u["regime_id"]
                                if win_u.get("gt_vbar_x") is not None and win_u.get("gt_vbar_y") is not None:
                                    bdv = round(
                                        math.hypot(
                                            vbx - float(win_u["gt_vbar_x"]),
                                            vby - float(win_u["gt_vbar_y"]),
                                        ),
                                        2,
                                    )
                            rec_trace["t_s"].append(round(ts, 3))
                            rec_trace["phase"].append(phase)
                            rec_trace["regime"].append(reg_r or "Nominal")
                            rec_trace["vbar_x"].append(round(vbx, 3))
                            rec_trace["vbar_y"].append(round(vby, 3))
                            rec_trace["vbar_speed_mps"].append(round(spd, 3))
                            rec_trace["vbar_dir_deg"].append(round(ang, 1))
                            rec_trace["v_std"].append(round(vst, 3) if math.isfinite(vst) else None)
                            rec_trace["n_moving"].append(None)
                            rec_trace["bulk_dv_mps"].append(bdv)
                    if rec_trace["t_s"]:
                        evo_source = "eof_regime_trace"
                except OSError:
                    pass

        # Compute science tracking summary (overall + per-regime, skipping 1.5*tavg settle margin)
        settle_s = min(2.5, max(0.5, 1.2 * tavg_s)) if tavg_s > 0.0 else 0.0
        sci_idx = [i for i, p in enumerate(rec_trace["phase"]) if p == "science"]
        sci_dvs = [rec_trace["bulk_dv_mps"][i] for i in sci_idx if rec_trace["bulk_dv_mps"][i] is not None]
        per_regime_stats = []
        for seg in reg_segs_out:
            rid = seg["id"]
            t0_s = float(seg["t_start_s"])
            t1_s = float(seg["t_end_s"])
            t_settle = min(t1_s - 0.5, t0_s + settle_s)
            r_idx = [
                i for i in sci_idx
                if (t_settle <= rec_trace["t_s"][i] <= t1_s + 0.05)
            ]
            r_dvs = [rec_trace["bulk_dv_mps"][i] for i in r_idx if rec_trace["bulk_dv_mps"][i] is not None]
            r_vbx = [rec_trace["vbar_x"][i] for i in r_idx if rec_trace["vbar_x"][i] is not None]
            r_vby = [rec_trace["vbar_y"][i] for i in r_idx if rec_trace["vbar_y"][i] is not None]
            r_vstd = [rec_trace["v_std"][i] for i in r_idx if rec_trace["v_std"][i] is not None]
            # True bulk mean over same settled sub-window
            gt_sub = [
                j for j, tg in enumerate(gt_trace["t_s"])
                if t_settle <= tg <= t1_s + 0.05
            ]
            gt_vbx = [gt_trace["vbar_x"][j] for j in gt_sub if gt_trace["vbar_x"][j] is not None]
            gt_vby = [gt_trace["vbar_y"][j] for j in gt_sub if gt_trace["vbar_y"][j] is not None]
            gt_jet_s = [gt_trace["jet_speed_mps"][j] for j in gt_sub if gt_trace["jet_speed_mps"][j] is not None]
            gt_jet_d = [gt_trace["jet_dir_deg"][j] for j in gt_sub if gt_trace["jet_dir_deg"][j] is not None]
            rec_mean_spd = math.hypot(sum(r_vbx) / len(r_vbx), sum(r_vby) / len(r_vby)) if r_vbx else None
            rec_mean_dir = (
                (math.degrees(math.atan2(sum(r_vby) / len(r_vby), sum(r_vbx) / len(r_vbx))) + 360.0) % 360.0
                if r_vbx
                else None
            )
            gt_mean_spd = math.hypot(sum(gt_vbx) / len(gt_vbx), sum(gt_vby) / len(gt_vby)) if gt_vbx else None
            gt_mean_dir = (
                (math.degrees(math.atan2(sum(gt_vby) / len(gt_vby), sum(gt_vbx) / len(gt_vbx))) + 360.0) % 360.0
                if gt_vbx
                else None
            )
            entry = {
                "id": rid,
                "label": seg["label"],
                "t_start_s": t0_s,
                "t_end_s": t1_s,
                "wind_spd_scale": seg["wind_spd_scale"],
                "wind_rot_deg": seg["wind_rot_deg"],
                "n_updates": len(r_idx),
                "rec_vbar_speed_mps": round(rec_mean_spd, 2) if rec_mean_spd is not None else None,
                "rec_vbar_dir_deg": round(rec_mean_dir, 1) if rec_mean_dir is not None else None,
                "rec_v_std": round(sum(r_vstd) / len(r_vstd), 2) if r_vstd else None,
                "gt_vbar_speed_mps": round(gt_mean_spd, 2) if gt_mean_spd is not None else None,
                "gt_vbar_dir_deg": round(gt_mean_dir, 1) if gt_mean_dir is not None else None,
                "gt_jet_speed_mps": round(sum(gt_jet_s) / len(gt_jet_s), 1) if gt_jet_s else None,
                "gt_jet_dir_deg": round(gt_jet_d[len(gt_jet_d) // 2], 0) if gt_jet_d else None,
                "mean_bulk_dv_mps": round(sum(r_dvs) / len(r_dvs), 2) if r_dvs else None,
                "dir_err_deg": (
                    round(_wl_ang_diff_deg(rec_mean_dir, gt_mean_dir), 1)
                    if (rec_mean_dir is not None and gt_mean_dir is not None)
                    else None
                ),
            }
            if has_per_layer_hist and r_idx:
                r_times = {rec_trace["t_s"][i] for i in r_idx}
                lp_r = [p for p in layer_points if p["t_s"] in r_times]
                jet_hits = {p["t_s"] for p in lp_r if p.get("matched_gt_index") == 4}
                bl_hits = {p["t_s"] for p in lp_r if p.get("matched_gt_index") in (0, 1, 2, 3)}
                jet_dvs = [float(p["dv_mps"]) for p in lp_r if p.get("matched_gt_index") == 4 and p.get("dv_mps") is not None]
                bl_dvs = [float(p["dv_mps"]) for p in lp_r if p.get("matched_gt_index") in (0, 1, 2, 3) and p.get("dv_mps") is not None]
                entry["jet_detect_pct"] = round(100.0 * len(jet_hits) / len(r_times), 1)
                entry["bl_detect_pct"] = round(100.0 * len(bl_hits) / len(r_times), 1)
                entry["jet_mean_dv_mps"] = round(sum(jet_dvs) / len(jet_dvs), 2) if jet_dvs else None
                entry["bl_mean_dv_mps"] = round(sum(bl_dvs) / len(bl_dvs), 2) if bl_dvs else None
            per_regime_stats.append(entry)

        tracking_metrics = {
            "science_updates": len(sci_idx),
            "bulk_dv_mean_mps": round(sum(sci_dvs) / len(sci_dvs), 2) if sci_dvs else None,
            "bulk_dv_median_mps": round(float(np.median(sci_dvs)), 2) if sci_dvs else None,
            "per_regime": per_regime_stats,
        }
        evolution = {
            "source": evo_source,
            "has_per_layer_history": has_per_layer_hist,
            "regime_segments": reg_segs_out,
            "ground_truth_trace": gt_trace,
            "reconstructed_trace": rec_trace,
            "layer_points": layer_points,
            "tracking_metrics": tracking_metrics,
        }

    pupgeom_rows = []
    pg_fp = os.path.join(out_dir, "wl1_pupgeom.fits")
    if os.path.isfile(pg_fp):
        try:
            pg = np.asarray(fits.getdata(pg_fp), dtype=np.float64)
            if pg.ndim == 2 and pg.shape[0] >= 4 and pg.shape[1] >= 4:
                q_names = ("BL (Q0)", "TL (Q1)", "BR (Q2)", "TR (Q3)")
                for qi in range(4):
                    pupgeom_rows.append(
                        {
                            "quadrant": q_names[qi],
                            "xc_pix": round(float(pg[qi, 0]), 3),
                            "yc_pix": round(float(pg[qi, 1]), 3),
                            "rout_pix": round(float(pg[qi, 2]), 3),
                            "corr": round(float(pg[qi, 3]), 4),
                        }
                    )
        except Exception:
            pupgeom_rows = []

    report_text = ""
    if os.path.isfile(rep_fp):
        try:
            with open(rep_fp, "r", encoding="utf-8", errors="replace") as fh:
                report_text = fh.read().strip()
        except OSError:
            report_text = ""

    moving_layers = [l for l in layers if not l["is_static"]]
    matched_layers = [l for l in moving_layers if l["matched_gt_index"] is not None]
    fresnel_labels = {0: "Geometric (fresnel=0)", 1: "Split-Step Fresnel (fresnel=1)", 2: "Fourier Rytov (fresnel=2)"}
    nupdates = int(fps_kv.get("res.nupdates", 0) or 0)
    if nupdates == 0 and evolution and evolution.get("reconstructed_trace"):
        nupdates = len(evolution["reconstructed_trace"].get("t_s") or [])

    wl_res = {
        "schema_version": 2,
        "enabled": True,
        "stage": 1,
        "wfs_stream": str(fps_kv.get("wfs", "csim_wfs_nir")),
        "pha_stream": str(fps_kv.get("pha", "aol1_dmC")),
        "in_pupgeom": str(fps_kv.get("in_pupgeom", "")),
        "autocal_pup": bool(fps_kv.get("autocal_pup", True)),
        "atmturb_fresnel": atmturb_fresnel,
        "atmturb_fresnel_label": fresnel_labels.get(atmturb_fresnel, f"fresnel={atmturb_fresnel}"),
        "zenith_deg": round(float(zenith_deg), 2),
        "airmass": round(airmass, 4),
        "wind_var": wind_var,
        "wind_burst": wind_burst,
        "is_time_varying": is_time_varying,
        "regime_profile": regime_mode,
        "phys_time_s": round(phys_time_s, 2),
        "tavg_s": round(tavg_s, 2),
        "tupdate_s": round(tupdate_s, 2),
        "nupdates": nupdates,
        "nframes": int(fps_kv.get("res.nframes", 0) or 0),
        "nblocks": int(fps_kv.get("res.nblocks", 0) or 0),
        "tint_s": round(tint_s, 3),
        "nlayers": len(layers),
        "n_moving_layers": len(moving_layers),
        "n_matched_gt": len(matched_layers),
        "ksign": ksign_eff,
        "ksign_raw": ksign_raw,
        "ksign_reconciled": ksign_reconciled,
        "zvalid": bool(int(fps_kv.get("res.zvalid", 1) or 0)),
        "npix": int(fps_kv.get("res.npix", 0) or 0),
        "dx_m": round(float(fps_kv.get("res.dx", 0.0) or 0.0), 5),
        "diampix": round(float(fps_kv.get("res.diampix", 0.0) or 0.0), 2),
        "bg_adu": round(float(fps_kv.get("res.bg", 0.0) or 0.0), 2),
        "corefrac": round(float(fps_kv.get("res.corefrac", 1.0) or 1.0), 3),
        "fluxin": round(float(fps_kv.get("res.fluxin", 1.0) or 1.0), 4),
        "lambda_um": round(float(fps_kv["lambda"]) if fps_kv.get("lambda") not in (None, "") else 1.22, 3),
        "modrad_ld": round(float(fps_kv["modrad"]) if fps_kv.get("modrad") not in (None, "") else 3.0, 2),
        "dm_plate_k2": round(float(fps_kv.get("dm_plate_k2", 0.0) or 0.0), 4),
        "dm_plate_k4": round(float(fps_kv.get("dm_plate_k4", 0.0) or 0.0), 4),
        "vmax_mps": round(vmax, 2),
        "dv_mps": round(dv_step, 3),
        "has_vmaps": has_vmaps,
        "snapshot_window": snap_window,
        "pupgeom": pupgeom_rows,
        "layers": layers,
        "ground_truth_layers": gt_layers,
        "ground_truth_nominal_layers": gt_nominal,
        "regime_snapshots": regime_snapshots,
        "evolution": evolution,
        "report_text": report_text,
    }

    wl_sum_p = os.path.join(out_dir, "windlayers_summary.json")
    with open(wl_sum_p, "w", encoding="utf-8") as fh:
        json.dump(wl_res, fh, indent=2)
        fh.write("\n")
    return wl_res


def load_petal_ctrl_metrics(out_dir, tmp_npys):
    """Load Stage-1 passive petal-unwrap controller stats, measurements, applied corrections & residual island OPD."""
    import glob as _glob
    from collections import deque as _deque

    stats_p = os.path.join(out_dir, "petal_stats.json")
    if not os.path.isfile(stats_p):
        return None
    try:
        with open(stats_p, "r", encoding="utf-8") as fh:
            stats = json.load(fh)
    except Exception:
        return None
    if not isinstance(stats, dict) or not stats.get("enabled"):
        return None

    res = dict(stats)
    meta_p = os.path.join(out_dir, "petal_ctrl", "petal_ctrl_meta.json")
    cmeta = {}
    if os.path.isfile(meta_p):
        try:
            with open(meta_p, "r", encoding="utf-8") as fh:
                cmeta = json.load(fh)
                res["calib_meta"] = cmeta
        except Exception:
            pass
    dm_step_um = float(cmeta.get("dm_step_surface_um", 0.60268))
    peq_nm = float(cmeta.get("p_eq_um", 1.20536)) * 1000.0

    dm06_p = os.path.join(out_dir, "dm01disp06.fits")
    if os.path.isfile(dm06_p):
        try:
            dm06 = np.asarray(fits.getdata(dm06_p), dtype=np.float32)
            if dm06.ndim == 2:
                dm06_npy = os.path.join(out_dir, "petal_dm06.npy")
                np.save(dm06_npy, dm06)
                tmp_npys.append(dm06_npy)
                nz = dm06[np.abs(dm06) > 1e-6]
                res["dm06_rms_um"] = float(np.sqrt(np.mean(dm06.astype(np.float64) ** 2)))
                res["dm06_ptv_um"] = float(np.max(dm06) - np.min(dm06))
                res["dm06_active_act"] = int(nz.size)
        except Exception:
            pass

    tlm_dir = os.environ.get("CACAOSIM_TELEMETRY_DIR", "").strip()
    if not tlm_dir or not os.path.isdir(tlm_dir):
        tlm_dir = os.path.join(out_dir, "telemetry")

    def _cat_fits(pattern):
        files = sorted(_glob.glob(os.path.join(tlm_dir, pattern)))
        chunks = []
        for fp in files:
            try:
                arr = np.asarray(fits.getdata(fp), dtype=np.float32)
                if arr.ndim >= 2 and arr.shape[0] > 0:
                    chunks.append(arr)
            except Exception:
                continue
        return np.concatenate(chunks, axis=0) if chunks else None

    ema_raw = _cat_fits("aol1_petal_ema_*.fits")
    n_ema = 0
    j_idx = []
    if ema_raw is not None:
        ema_ts = ema_raw.reshape(-1, 7) if ema_raw.shape[-1] == 7 else None
        if ema_ts is not None and ema_ts.shape[0] > 0:
            ema_npy = os.path.join(out_dir, "petal_ema_ts.npy")
            np.save(ema_npy, ema_ts)
            tmp_npys.append(ema_npy)
            n_ema = int(ema_ts.shape[0])
            is_zero = np.all(np.abs(ema_ts) < 1e-7, axis=1)
            j_idx = [
                int(i)
                for i in range(5, n_ema)
                if is_zero[i] and not is_zero[i - 1]
            ]
            res["ema_n_frames"] = n_ema
            res["jump_frames_in_science"] = j_idx
            res["ev_sn_max_abs"] = float(np.max(np.abs(ema_ts[:, 0])))
            res["ev_ew_max_abs"] = float(np.max(np.abs(ema_ts[:, 1])))
            res["ev_adj_max_abs"] = float(np.max(np.abs(ema_ts[:, 2])))
            tail = ema_ts[max(0, n_ema // 2) :]
            if tail.shape[0] > 10:
                res["steady_ev_rms"] = float(
                    np.sqrt(np.mean(tail[:, :3].astype(np.float64) ** 2))
                )

    # Load 1 kHz applied correction command trace w[E, N, W, S](t) in waves:
    # Priority 1: native aol1_petal_cmd_*.fits (8 floats: w_e..w_s, n_jumps, n_aborts, n_rollbacks, trial_p)
    # Priority 2: reconstruct from dm01disp - aol1_dmC projected onto petal_dm_modes.fits
    cmd_waves = None
    cmd_raw = _cat_fits("aol1_petal_cmd_*.fits")
    if cmd_raw is not None and cmd_raw.shape[-1] == 8:
        cmd_all = cmd_raw.reshape(-1, 8)
        cmd_waves = cmd_all[:, :4].astype(np.float32)
        res["cmd_source"] = "aol1_petal_cmd"
    elif n_ema > 0 and int(res.get("n_jumps", 0)) == 0 and float(res.get("dm06_ptv_um", 0.0)) < 1e-5:
        cmd_waves = np.zeros((n_ema, 4), dtype=np.float32)
        res["cmd_source"] = "zero_verified"
    else:
        dm_modes_p = os.path.join(out_dir, "petal_ctrl", "petal_dm_modes.fits")
        dm_c = _cat_fits("aol1_dmC_*.fits")
        dm_d = _cat_fits("dm01disp_*.fits")
        if (
            os.path.isfile(dm_modes_p)
            and dm_c is not None
            and dm_d is not None
            and dm_c.ndim == 3
            and dm_d.ndim == 3
        ):
            try:
                dmm = np.asarray(fits.getdata(dm_modes_p), dtype=np.float64)
                n_dm = min(dm_c.shape[0], dm_d.shape[0])
                yy, xx = np.indices(dmm.shape[1:], dtype=np.float64)
                rr = np.hypot(xx - 0.5 * (dmm.shape[2] - 1.0), yy - 0.5 * (dmm.shape[1] - 1.0))
                pup_dm = (rr >= 10.5) & (rr <= 28.5)
                imasks_dm = [(dmm[p] > 0.2 * dm_step_um) & pup_dm for p in range(4)]
                if all(int(m.sum()) > 10 for m in imasks_dm):
                    diff_dm = (dm_d[:n_dm] - dm_c[:n_dm]).astype(np.float64)
                    # Zero-mean island projection in waves
                    u = np.column_stack([diff_dm[:, m].mean(axis=1) for m in imasks_dm]) / max(dm_step_um, 1e-6)
                    u -= u.mean(axis=1, keepdims=True)
                    # Piecewise-constant integer reconstruction anchored on jump segments
                    w_rec = np.zeros((n_dm, 4), dtype=np.float32)
                    cuts = sorted({0, *[min(max(j, 0), n_dm) for j in j_idx], n_dm})
                    w_fin = np.asarray(res.get("waves_enws") or [0, 0, 0, 0], dtype=np.float64)
                    # Work segment by segment: each plateau has exact integer differences modulo common mode
                    seg_u = []
                    for s0, s1 in zip(cuts[:-1], cuts[1:]):
                        if s1 > s0:
                            pad = min(25, (s1 - s0) // 4)
                            seg_u.append((s0, s1, np.median(u[s0 + pad : max(s0 + pad + 1, s1 - pad)], axis=0)))
                    if seg_u:
                        # Anchor final segment to w_final and propagate integer jumps backward
                        w_segs = [None] * len(seg_u)
                        w_segs[-1] = np.round(w_fin).astype(int)
                        for k in range(len(seg_u) - 2, -1, -1):
                            du = seg_u[k + 1][2] - seg_u[k][2]
                            # Find integer jump dw matching du modulo common mode
                            # (single-petal jump has 3 entries ~ -dw/4 and 1 entry ~ +3*dw/4)
                            du_shift = du - np.median(du)
                            dw = np.round(du_shift).astype(int)
                            w_segs[k] = w_segs[k + 1] - dw
                        for (s0, s1, _), wv in zip(seg_u, w_segs):
                            w_rec[s0:s1] = wv.astype(np.float32)
                    cmd_waves = w_rec
                    res["cmd_source"] = "reconstructed_dm01disp_minus_dmC"
            except Exception:
                cmd_waves = None

    jump_events = []
    if cmd_waves is not None and cmd_waves.shape[0] > 1:
        cmd_npy = os.path.join(out_dir, "petal_cmd_waves.npy")
        np.save(cmd_npy, cmd_waves)
        tmp_npys.append(cmd_npy)
        p_names = ("E", "N", "W", "S")
        dw_arr = np.diff(cmd_waves, axis=0)
        chg = np.where(np.any(np.abs(dw_arr) > 0.5, axis=1))[0] + 1
        for ci in chg:
            dw = np.round(dw_arr[ci - 1]).astype(int)
            parts = [f"{p_names[p]}{int(dw[p]):+d}λ" for p in range(4) if dw[p] != 0]
            jump_events.append(
                {
                    "frame": int(ci),
                    "n_frames": int(cmd_waves.shape[0]),
                    "delta_enws": [int(x) for x in dw],
                    "waves_after": [int(round(x)) for x in cmd_waves[ci]],
                    "label": ", ".join(parts) if parts else "step",
                }
            )
    res["jump_events"] = jump_events

    # Compute ground-truth Post-AO3k differential residual island OPD [nm] from wf_full_final.fits
    pup_p = os.path.join(out_dir, "wf_pupil_mask.fits")
    wff_p = os.path.join(tlm_dir, "wf_full_final.fits")
    if os.path.isfile(pup_p) and os.path.isfile(wff_p):
        try:
            pup = np.asarray(fits.getdata(pup_p), dtype=np.float64)
            pm = pup > 0.5
            ny, nx = pup.shape
            # Pure-NumPy 4-connected component labeling to isolate the 4 Subaru islands
            visited = np.zeros((ny, nx), dtype=bool)
            comps = []
            cy0, cx0 = 0.5 * (ny - 1.0), 0.5 * (nx - 1.0)
            ys_all, xs_all = np.nonzero(pm)
            for y0, x0 in zip(ys_all.tolist(), xs_all.tolist()):
                if visited[y0, x0]:
                    continue
                q = _deque([(y0, x0)])
                visited[y0, x0] = True
                pts = []
                while q:
                    cy, cx = q.popleft()
                    pts.append((cy, cx))
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny_i, nx_i = cy + dy, cx + dx
                        if 0 <= ny_i < ny and 0 <= nx_i < nx and pm[ny_i, nx_i] and not visited[ny_i, nx_i]:
                            visited[ny_i, nx_i] = True
                            q.append((ny_i, nx_i))
                if len(pts) >= 200:
                    m = np.zeros((ny, nx), dtype=bool)
                    py_a = np.fromiter((p[0] for p in pts), dtype=np.intp)
                    px_a = np.fromiter((p[1] for p in pts), dtype=np.intp)
                    m[py_a, px_a] = True
                    comps.append((float(px_a.mean() - cx0), float(py_a.mean() - cy0), m))
            if len(comps) >= 4:
                imasks_wf = [
                    max(comps, key=lambda c: c[0])[2],  # E (+x)
                    max(comps, key=lambda c: c[1])[2],  # N (+y)
                    min(comps, key=lambda c: c[0])[2],  # W (-x)
                    min(comps, key=lambda c: c[1])[2],  # S (-y)
                ]
                yy, xx = np.indices((ny, nx), dtype=np.float64)
                ux = (xx - cx0) / (0.5 * nx)
                uy = (yy - cy0) / (0.5 * ny)
                Z = np.column_stack([np.ones(int(pm.sum())), ux[pm], uy[pm]])
                pinvZ = np.linalg.pinv(Z)
                wf_cube = np.asarray(fits.getdata(wff_p), dtype=np.float64)
                if wf_cube.ndim == 3 and wf_cube.shape[0] > 4 and wf_cube.shape[1:] == (ny, nx):
                    mid_rms = float(np.sqrt(np.mean(wf_cube[wf_cube.shape[0] // 2, pm] ** 2)))
                    scale_nm = 1000.0 if mid_rms < 20.0 else 1.0
                    n_wf = wf_cube.shape[0]
                    res_p = np.zeros((n_wf, 4), dtype=np.float64)
                    for fi in range(n_wf):
                        w = wf_cube[fi] * scale_nm
                        c = pinvZ @ w[pm]
                        w_ptt = w - (c[0] + c[1] * ux + c[2] * uy)
                        res_p[fi] = [float(w_ptt[m].mean()) for m in imasks_wf]
                    res_p -= res_p.mean(axis=1, keepdims=True)
                    res_npy = os.path.join(out_dir, "petal_res_opd_ts.npy")
                    np.save(res_npy, res_p.astype(np.float32))
                    tmp_npys.append(res_npy)
                    res["residual_island_opd_nm"] = {
                        "n_frames": int(n_wf),
                        "mean_enws": [round(float(res_p[:, p].mean()), 2) for p in range(4)],
                        "std_enws": [round(float(res_p[:, p].std()), 2) for p in range(4)],
                        "max_abs_enws": [round(float(np.max(np.abs(res_p[:, p]))), 2) for p in range(4)],
                        "rms_total_nm": round(float(np.sqrt(np.mean(res_p ** 2))), 2),
                        "max_abs_any_nm": round(float(np.max(np.abs(res_p))), 2),
                        "wrap_exceeded": bool(float(np.max(np.abs(res_p))) > 0.5 * peq_nm),
                    }
        except Exception:
            pass
    return res


def load_modalwhite_metrics(out_dir):
    """Load closed-loop modal whiteness audit metrics (modalwhite_stats.json)."""
    mw_p = os.path.join(out_dir, "modalwhite_stats.json")
    if not os.path.isfile(mw_p):
        return None
    try:
        with open(mw_p, "r", encoding="utf-8") as fh:
            mw = json.load(fh)
        if isinstance(mw, dict) and mw.get("enabled") and mw.get("stages"):
            return mw
    except Exception:
        pass
    return None


def load_pywfsfft_metrics(out_dir):
    """Load nonlinear 2D-FFT Gauss-Newton PyWFS reconstructor metrics (pywfsfft_stats.json)."""
    p_stats = os.path.join(out_dir, "pywfsfft_stats.json")
    if not os.path.isfile(p_stats):
        return None
    try:
        with open(p_stats, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return None
        w1 = str(data.get("wfs1_recon", "mvm")).lower()
        w2 = str(data.get("wfs2_recon", "mvm")).lower()
        if w1 != "fft" and w2 != "fft":
            return None
        for sk, idx in (("stage1", 1), ("stage2", 2)):
            cal_p = os.path.join(out_dir, f"pywfsfft_cal_stg{idx}.json")
            if os.path.isfile(cal_p):
                with open(cal_p, "r", encoding="utf-8") as cfh:
                    cmeta = json.load(cfh)
                if isinstance(cmeta, dict) and isinstance(data.get(sk), dict):
                    data[sk]["calib"] = cmeta
        data["enabled"] = True
        return data
    except Exception:
        return None



def _parse_bench_dm_cfgs(out_dir):
    """Parse [dm.*] geometry (nact_x, nact_y, dm_diam, if_coupling) from the .bench file."""
    benches = sorted(
        fn for fn in os.listdir(out_dir) if fn.endswith(".bench") and fn != "csim_active.bench"
    )
    if not benches:
        return []
    dms = []
    cur = None
    with open(os.path.join(out_dir, benches[0]), "r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                sec = line[1:-1].strip()
                if sec.startswith("dm."):
                    cur = {
                        "id": sec[3:],
                        "nact_x": 64,
                        "nact_y": 64,
                        "dm_diam": 0.9375,
                        "if_coupling": 0.15,
                    }
                    dms.append(cur)
                else:
                    cur = None
                continue
            if cur is not None and "=" in line:
                k, v = [p.strip() for p in line.split("=", 1)]
                v = v.strip('"').strip("'")
                if k in ("nact_x", "nact_y"):
                    try:
                        cur[k] = int(v)
                    except ValueError:
                        pass
                elif k in ("dm_diam", "if_coupling"):
                    try:
                        cur[k] = float(v)
                    except ValueError:
                        pass
    return dms


def _build_dm_stencil(nx, ny, nwf, dm_diam, if_coupling, active_idx):
    """Build exact 16-tap Gaussian DM gather stencil matching cacaosim_dm_engine.c."""
    span = dm_diam * float(nwf)
    ctr = 0.5 * float(nwf - 1)
    px = span / float(max(nx - 1, 1))
    py = span / float(max(ny - 1, 1))
    x0 = ctr - 0.5 * float(nx - 1) * px
    y0 = ctr - 0.5 * float(ny - 1) * py
    coupl = min(max(float(if_coupling), 0.005), 0.45)
    alpha = -math.log(coupl)
    ys, xs = np.unravel_index(active_idx, (nwf, nwf))
    fx = (xs.astype(np.float64) - x0) / px
    fy = (ys.astype(np.float64) - y0) / py
    ax0 = np.floor(fx).astype(np.int64) - 1
    ay0 = np.floor(fy).astype(np.int64) - 1
    lat_sum = np.zeros(active_idx.size, dtype=np.float64)
    for dy in range(4):
        ry = fy - (ay0 + dy)
        for dx in range(4):
            rx = fx - (ax0 + dx)
            lat_sum += np.exp(-alpha * (rx * rx + ry * ry))
    w_scale = 2.0 / np.where(lat_sum > 1e-8, lat_sum, 1.0)
    idx_list, w_list = [], []
    for dy in range(4):
        ay = ay0 + dy
        for dx in range(4):
            ax = ax0 + dx
            ok = (ax >= 0) & (ax < nx) & (ay >= 0) & (ay < ny)
            rx = fx - ax
            ry = fy - ay
            idx_list.append(np.where(ok, ay * nx + ax, 0))
            w_list.append(np.where(ok, w_scale * np.exp(-alpha * (rx * rx + ry * ry)), 0.0))
    return np.stack(idx_list, axis=1), np.stack(w_list, axis=1)


def _gather_cm_modes(cm_path, dm_cfg, nwf, active_idx, w_act, sw_act):
    """Load CMmodesDM.fits, propagate through DM stencil, piston-remove, and sqrt(w)-weight."""
    if not cm_path or not os.path.isfile(cm_path):
        return None, 0
    cube = np.asarray(fits.getdata(cm_path), dtype=np.float64)
    if cube.ndim == 2:
        cube = cube[None, :, :]
    if cube.ndim != 3 or cube.shape[0] == 0:
        return None, 0
    nmodes, ny, nx = cube.shape
    s_idx, s_w = _build_dm_stencil(
        nx,
        ny,
        nwf,
        dm_cfg.get("dm_diam", 0.9375),
        dm_cfg.get("if_coupling", 0.15),
        active_idx,
    )
    flat = cube.reshape(nmodes, -1)
    M = np.empty((active_idx.size, nmodes), dtype=np.float64)
    for m in range(nmodes):
        col = np.sum(flat[m][s_idx] * s_w, axis=1)
        col -= float(np.dot(w_act, col))
        M[:, m] = col * sw_act
    return M, int(nmodes)


def _orthonormalize_mat(M, rel_tol=1e-4):
    """Fast rank-revealing QR orthonormalization returning Q [nrows, rank]."""
    if M is None or M.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    col_n2 = np.sum(M * M, axis=0)
    valid = col_n2 > 1e-24
    if not np.any(valid):
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    Mv = M[:, valid]
    Q, R = np.linalg.qr(Mv, mode="reduced")
    diag_r = np.abs(np.diag(R))
    orig_n = np.sqrt(col_n2[valid])
    keep = diag_r > math.sqrt(rel_tol) * orig_n
    if not np.all(keep):
        Q, _ = np.linalg.qr(Mv[:, keep], mode="reduced")
    return Q


def compute_wf_ctrl_breakdown(out_dir, work_dir=None, wf_metrics=None):
    """Compute within/outside control-mode WFE breakdown and write wf_ctrl_breakdown.json."""
    out_path = os.path.join(out_dir, "wf_ctrl_breakdown.json")
    wf_csv_p = os.path.join(out_dir, "wf_timeseries.csv")
    if wf_metrics is None:
        wf_json_p = os.path.join(out_dir, "wf_stats.json")
        if os.path.isfile(wf_json_p):
            try:
                with open(wf_json_p, "r", encoding="utf-8") as fh:
                    wf_metrics = json.load(fh)
            except Exception:
                wf_metrics = None

    # Priority 1: exact per-frame breakdown already recorded in wf_timeseries.csv
    if os.path.isfile(wf_csv_p):
        try:
            with open(wf_csv_p, "r", encoding="utf-8") as fh:
                hdr = [c.strip() for c in fh.readline().strip().split(",")]
            if "rms_stg1_in_nm" in hdr and "rms_stg1_out_nm" in hdr:
                arr = np.loadtxt(wf_csv_p, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
                cmap = {c: i for i, c in enumerate(hdr)}
                cm_blk = (wf_metrics or {}).get("control_modes") or {}
                n1 = int(cm_blk.get("stg1_cm_modes") or 0)
                n2 = int(cm_blk.get("stg2_cm_modes") or 0)
                r1 = int(cm_blk.get("stg1_basis_rank") or n1)
                rf = int(cm_blk.get("final_basis_rank") or max(n1, n2))
                planes = {}
                for pk, clbl, cm_cnt in (
                    ("raw", "Stage 1+2" if rf > r1 else "Stage 1", rf or r1),
                    ("stg1", "Stage 1", r1),
                    ("final", "Stage 1+2" if rf > r1 else "Stage 1", rf or r1),
                ):
                    ki = f"rms_{pk}_in_nm"
                    ko = f"rms_{pk}_out_nm"
                    kt = f"rms_{pk}_nm"
                    if ki in cmap and ko in cmap and kt in cmap:
                        vin = arr[:, cmap[ki]]
                        vout = arr[:, cmap[ko]]
                        vtot = arr[:, cmap[kt]]
                        planes[pk] = {
                            "ctrl_label": clbl,
                            "ctrl_modes": cm_cnt,
                            "tot_rms_nm": round(float(np.mean(vtot)), 4),
                            "in_rms_nm": round(float(np.mean(vin)), 4),
                            "out_rms_nm": round(float(np.mean(vout)), 4),
                        }
                if planes:
                    res = {
                        "schema_version": 1,
                        "source": "exact_per_frame",
                        "stg1_cm_modes": n1,
                        "stg2_cm_modes": n2,
                        "stg1_basis_rank": r1,
                        "final_basis_rank": rf,
                        "planes": planes,
                    }
                    with open(out_path, "w", encoding="utf-8") as fh:
                        json.dump(res, fh, indent=2)
                        fh.write("\n")
                    return res
        except Exception:
            pass

    # Priority 2: exact orthogonal projection of wf_samples_*.fits onto CMmodesDM.fits
    pup_p = os.path.join(out_dir, "wf_pupil_mask.fits")
    if not os.path.isfile(pup_p):
        return None
    cm1_cands = [
        os.path.join(out_dir, "telemetry", "calib_stg1", "CMmodesDM.fits"),
        os.path.join(out_dir, "calib_stg1", "CMmodesDM.fits"),
    ]
    cm2_cands = [
        os.path.join(out_dir, "telemetry", "calib_stg2", "CMmodesDM.fits"),
        os.path.join(out_dir, "calib_stg2", "CMmodesDM.fits"),
    ]
    if work_dir:
        cm1_cands.append(os.path.join(work_dir, "ao3k", "conf", "CMmodesDM.fits"))
        cm2_cands.append(os.path.join(work_dir, "scexao", "conf", "CMmodesDM.fits"))
    cm1_p = next((p for p in cm1_cands if os.path.isfile(p)), None)
    cm2_p = next((p for p in cm2_cands if os.path.isfile(p)), None)
    if cm1_p is None and cm2_p is None:
        return None

    pup = np.asarray(fits.getdata(pup_p), dtype=np.float64)
    nwf = pup.shape[0]
    m_p = pup > 0.5
    active_idx = np.flatnonzero(m_p)
    if active_idx.size == 0:
        return None
    w_act = pup.ravel()[active_idx] ** 2
    w_act /= float(np.sum(w_act))
    sw_act = np.sqrt(w_act)

    dm_cfgs = _parse_bench_dm_cfgs(out_dir)
    dm1_cfg = dm_cfgs[0] if len(dm_cfgs) >= 1 else {"dm_diam": 0.984375, "if_coupling": 0.08}
    dm2_cfg = dm_cfgs[1] if len(dm_cfgs) >= 2 else {"dm_diam": 0.9986413, "if_coupling": 0.15}

    M1, raw_n1 = _gather_cm_modes(cm1_p, dm1_cfg, nwf, active_idx, w_act, sw_act)
    M2, raw_n2 = _gather_cm_modes(cm2_p, dm2_cfg, nwf, active_idx, w_act, sw_act)
    if M1 is None and M2 is None:
        return None

    Q1 = _orthonormalize_mat(M1, rel_tol=1e-4) if M1 is not None else np.zeros((active_idx.size, 0))
    r1 = int(Q1.shape[1])

    if M2 is not None:
        orig_n2 = np.sum(M2 * M2, axis=0)
        M2p = M2.copy()
        if r1 > 0:
            for _ in range(2):
                M2p -= Q1 @ (Q1.T @ M2p)
        rem_n2 = np.sum(M2p * M2p, axis=0)
        keep2 = (orig_n2 > 1e-24) & (rem_n2 > 0.25 * orig_n2)
        if np.any(keep2):
            Q2p = _orthonormalize_mat(M2p[:, keep2], rel_tol=1e-4)
            if r1 > 0 and Q2p.shape[1] > 0:
                Q2p -= Q1 @ (Q1.T @ Q2p)
                Q2p = _orthonormalize_mat(Q2p, rel_tol=1e-4)
            Q_fin = np.hstack([Q1, Q2p]) if r1 > 0 else Q2p
        else:
            Q_fin = Q1
    else:
        Q_fin = Q1
    rf = int(Q_fin.shape[1])
    if rf == 0:
        return None

    samp_times = []
    if isinstance(wf_metrics, dict) and isinstance(wf_metrics.get("samples"), list):
        samp_times = [float(sm.get("t_phys_s", 0.0)) for sm in wf_metrics["samples"]]

    planes = {}
    for pk, Q_use, clbl, cm_cnt in (
        ("raw", Q_fin, "Stage 1+2" if raw_n2 > 0 else "Stage 1", rf),
        ("stg1", Q1 if r1 > 0 else Q_fin, "Stage 1", r1 if r1 > 0 else rf),
        ("final", Q_fin, "Stage 1+2" if raw_n2 > 0 else "Stage 1", rf),
    ):
        sp = os.path.join(out_dir, f"wf_samples_{pk}.fits")
        if not os.path.isfile(sp):
            continue
        cube = np.asarray(fits.getdata(sp), dtype=np.float64)
        if cube.ndim == 2:
            cube = cube[None, :, :]
        s_rows = []
        for idx in range(cube.shape[0]):
            v = cube[idx].ravel()[active_idx]
            v = v - float(np.dot(w_act, v))
            vw = v * sw_act
            tot2 = float(np.dot(vw, vw))
            c = Q_use.T @ vw
            in2 = min(tot2, float(np.dot(c, c)))
            out2 = max(0.0, tot2 - in2)
            t_s = samp_times[idx] if idx < len(samp_times) else float(idx)
            s_rows.append(
                {
                    "t_phys_s": round(t_s, 6),
                    "tot_nm": round(math.sqrt(max(tot2, 0.0)), 4),
                    "in_nm": round(math.sqrt(max(in2, 0.0)), 4),
                    "out_nm": round(math.sqrt(max(out2, 0.0)), 4),
                }
            )
        if s_rows:
            planes[pk] = {
                "ctrl_label": clbl,
                "ctrl_modes": int(cm_cnt),
                "tot_rms_nm": round(float(np.mean([r["tot_nm"] for r in s_rows])), 4),
                "in_rms_nm": round(float(np.mean([r["in_nm"] for r in s_rows])), 4),
                "out_rms_nm": round(float(np.mean([r["out_nm"] for r in s_rows])), 4),
                "samples": s_rows,
            }

    if not planes:
        return None

    res = {
        "schema_version": 1,
        "source": "snapshot_calibrated",
        "stg1_cm_modes": raw_n1,
        "stg2_cm_modes": raw_n2,
        "stg1_basis_rank": r1,
        "final_basis_rank": rf,
        "planes": planes,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
        fh.write("\n")
    return res


def load_and_summarize_timeseries(out_dir, wf_metrics, tmp_npys):
    ts_summary = {}

    wf_arr = None
    has_full_wf = False
    wf_csv_p = os.path.join(out_dir, "wf_timeseries.csv")
    if os.path.isfile(wf_csv_p):
        try:
            loaded = np.loadtxt(wf_csv_p, delimiter=",", skiprows=1, ndmin=2)
            if loaded.ndim == 2 and loaded.shape[0] > 0 and loaded.shape[1] >= 5:
                wf_arr = loaded[:, :5].astype(np.float64)
                has_full_wf = True
        except Exception:
            wf_arr = None

    if wf_arr is None and wf_metrics and wf_metrics.get("samples"):
        rows = []
        for sm in wf_metrics["samples"]:
            rows.append(
                [
                    float(sm.get("frame", 0)),
                    float(sm.get("t_phys_s", 0.0)),
                    float(sm.get("raw", {}).get("rms_nm", float("nan"))),
                    float(sm.get("stg1", {}).get("rms_nm", float("nan"))),
                    float(sm.get("final", {}).get("rms_nm", float("nan"))),
                ]
            )
        if rows:
            wf_arr = np.asarray(rows, dtype=np.float64)

    if wf_arr is not None and wf_arr.shape[0] > 0:
        wf_npy = os.path.join(out_dir, "ts_wf_plot.npy")
        np.save(wf_npy, wf_arr.astype(np.float32))
        tmp_npys.append(wf_npy)
        wf_rms_summary = {}
        for col_i, k in ((2, "raw"), (3, "stg1"), (4, "final")):
            vals = wf_arr[:, col_i]
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                wf_rms_summary[k] = {
                    "n_frames": int(vals.size),
                    "mean_nm": float(np.mean(vals)),
                    "std_nm": float(np.std(vals)),
                    "min_nm": float(np.min(vals)),
                    "p05_nm": float(np.percentile(vals, 5.0)),
                    "median_nm": float(np.median(vals)),
                    "p95_nm": float(np.percentile(vals, 95.0)),
                    "max_nm": float(np.max(vals)),
                    "has_full_csv": has_full_wf,
                }
        if wf_rms_summary:
            ts_summary["wf_rms_nm"] = wf_rms_summary

    sr_cols = [
        ("vis", "raw"),
        ("vis", "stg1"),
        ("vis", "final"),
        ("nir", "raw"),
        ("nir", "stg1"),
        ("nir", "final"),
    ]
    sr_arr = None
    has_full_sr = False
    sr_csv_p = os.path.join(out_dir, "strehl_timeseries.csv")
    if os.path.isfile(sr_csv_p):
        try:
            with open(sr_csv_p, "r", encoding="utf-8") as fh:
                hdr_line = fh.readline().strip()
            col_names = [c.strip() for c in hdr_line.split(",")]
            col_map = {name: idx for idx, name in enumerate(col_names)}
            if "t_phys_s" in col_map and "vis_raw_inst" in col_map:
                raw_mat = np.loadtxt(
                    sr_csv_p, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64
                )
                if raw_mat.ndim == 2 and raw_mat.shape[0] > 0:
                    nrows = raw_mat.shape[0]
                    cols_data = [raw_mat[:, col_map["t_phys_s"]]]
                    for bkey, skey in sr_cols:
                        ik = f"{bkey}_{skey}_inst"
                        lk = f"{bkey}_{skey}_long"
                        cols_data.append(
                            raw_mat[:, col_map[ik]]
                            if ik in col_map and col_map[ik] < raw_mat.shape[1]
                            else np.full(nrows, np.nan)
                        )
                        cols_data.append(
                            raw_mat[:, col_map[lk]]
                            if lk in col_map and col_map[lk] < raw_mat.shape[1]
                            else np.full(nrows, np.nan)
                        )
                    sr_arr = np.column_stack(cols_data)
                    has_full_sr = True
        except Exception:
            sr_arr = None

    if sr_arr is None and wf_metrics and wf_metrics.get("samples"):
        samps = wf_metrics["samples"]
        if any(sm.get("inst_psf", {}).get("vis") for sm in samps):
            t_vec = np.asarray([float(sm.get("t_phys_s", 0.0)) for sm in samps], dtype=np.float64)
            cols_data = [t_vec]
            for bkey, skey in sr_cols:
                vals = np.asarray(
                    [
                        float(
                            sm.get("inst_psf", {})
                            .get(bkey, {})
                            .get(skey, {})
                            .get("strehl_peak", float("nan"))
                        )
                        for sm in samps
                    ],
                    dtype=np.float64,
                )
                lvals = np.full(vals.shape, np.nan, dtype=np.float64)
                fin = np.isfinite(vals)
                if np.any(fin):
                    cnt = np.cumsum(fin.astype(np.float64))
                    csum = np.cumsum(np.where(fin, vals, 0.0))
                    lvals[fin] = csum[fin] / cnt[fin]
                cols_data.extend([vals, lvals])
            sr_arr = np.column_stack(cols_data)

    if sr_arr is not None and sr_arr.shape[0] > 0:
        sr_npy = os.path.join(out_dir, "ts_strehl_plot.npy")
        np.save(sr_npy, sr_arr.astype(np.float32))
        tmp_npys.append(sr_npy)
        sr_summary = {"vis": {}, "nir": {}}
        for idx, (bkey, skey) in enumerate(sr_cols):
            iv = sr_arr[:, 1 + 2 * idx]
            lv = sr_arr[:, 2 + 2 * idx]
            iv_f = iv[np.isfinite(iv)]
            lv_f = lv[np.isfinite(lv)]
            if iv_f.size > 0:
                sr_summary[bkey][skey] = {
                    "n_exposures": int(iv_f.size),
                    "inst_mean": float(np.mean(iv_f)),
                    "inst_std": float(np.std(iv_f)),
                    "inst_min": float(np.min(iv_f)),
                    "inst_p05": float(np.percentile(iv_f, 5.0)),
                    "inst_median": float(np.median(iv_f)),
                    "inst_p95": float(np.percentile(iv_f, 95.0)),
                    "inst_max": float(np.max(iv_f)),
                    "long_final": float(lv_f[-1]) if lv_f.size > 0 else float("nan"),
                    "has_full_csv": has_full_sr,
                }
        if sr_summary["vis"] or sr_summary["nir"]:
            ts_summary["strehl"] = sr_summary

    pert_csv_p = os.path.join(out_dir, "perturb_timeseries.csv")
    if os.path.isfile(pert_csv_p):
        try:
            pmat = np.loadtxt(pert_csv_p, delimiter=",", skiprows=1, ndmin=2, dtype=np.float64)
            if pmat.ndim == 2 and pmat.shape[0] > 0 and pmat.shape[1] >= 16:
                pnpy = os.path.join(out_dir, "ts_perturb_plot.npy")
                np.save(pnpy, pmat.astype(np.float32))
                tmp_npys.append(pnpy)
                ws = pmat[:, 2]
                wd = pmat[:, 3]
                wb = pmat[:, 4]
                wc = pmat[:, 5]
                vr = pmat[:, 6]
                pr = pmat[:, 10]
                pp = pmat[:, 11]
                ts_summary["perturbations"] = {
                    "n_frames": int(pmat.shape[0]),
                    "wind_active": bool(
                        float(np.max(np.abs(ws - 1.0))) > 1e-3
                        or float(np.max(np.abs(wd))) > 0.1
                    ),
                    "burst_active": bool(float(np.max(wb)) > 1e-3),
                    "vib_active": bool(float(np.max(vr)) > 1e-2),
                    "petal_active": bool(float(np.max(pr)) > 1e-2),
                    "wind_scale_min": float(np.min(ws)),
                    "wind_scale_mean": float(np.mean(ws)),
                    "wind_scale_max": float(np.max(ws)),
                    "wind_deg_min": float(np.min(wd)),
                    "wind_deg_mean": float(np.mean(wd)),
                    "wind_deg_max": float(np.max(wd)),
                    "wind_deg_std": float(np.std(wd)),
                    "burst_peak": float(np.max(wb)),
                    "burst_frac_pct": float(np.mean(wb > 0.05) * 100.0),
                    "cn2_scale_mean": float(np.mean(wc)),
                    "cn2_scale_max": float(np.max(wc)),
                    "vib_rms_nm_quad": float(np.sqrt(np.mean(vr ** 2))),
                    "vib_rms_nm_max": float(np.max(vr)),
                    "vib_tip_rms_nm": float(np.std(pmat[:, 7])),
                    "vib_tilt_rms_nm": float(np.std(pmat[:, 8])),
                    "vib_foc_rms_nm": float(np.std(pmat[:, 9])),
                    "petal_rms_nm_mean": float(np.mean(pr)),
                    "petal_rms_nm_max": float(np.max(pr)),
                    "petal_ptv_nm_mean": float(np.mean(pp)),
                    "petal_ptv_nm_max": float(np.max(pp)),
                }
        except Exception:
            pass

    reg_sched_p = os.path.join(out_dir, "regime_schedule.json")
    if os.path.isfile(reg_sched_p):
        try:
            with open(reg_sched_p, "r", encoding="utf-8") as fh:
                reg_raw = json.load(fh)
            if isinstance(reg_raw, dict) and isinstance(reg_raw.get("science_segments"), list):
                def _quad_mean(arr_1d):
                    fin = arr_1d[np.isfinite(arr_1d)]
                    return float(np.sqrt(np.mean(fin ** 2))) if fin.size > 0 else None

                def _arith_mean(arr_1d):
                    fin = arr_1d[np.isfinite(arr_1d)]
                    return float(np.mean(fin)) if fin.size > 0 else None

                sci_out = []
                for seg in reg_raw["science_segments"]:
                    if not isinstance(seg, dict):
                        continue
                    t0 = float(seg.get("t_start_s", 0.0))
                    t1 = float(seg.get("t_end_s", 0.0))
                    t_tr = min(t1, t0 + 2.0)
                    rec = dict(seg)
                    if wf_arr is not None and wf_arr.shape[0] > 0:
                        tw = wf_arr[:, 1]
                        m_all = (tw >= t0) & (tw < t1 + 1e-6)
                        m_tr = (tw >= t0) & (tw < t_tr + 1e-6)
                        m_st = (tw >= t_tr) & (tw < t1 + 1e-6)
                        rec["wfe_raw_rms_nm"] = _quad_mean(wf_arr[m_all, 2])
                        rec["wfe_stg1_rms_nm"] = _quad_mean(wf_arr[m_all, 3])
                        rec["wfe_final_rms_nm"] = _quad_mean(wf_arr[m_all, 4])
                        rec["trans_2s_stg1_rms_nm"] = _quad_mean(wf_arr[m_tr, 3])
                        rec["trans_2s_final_rms_nm"] = _quad_mean(wf_arr[m_tr, 4])
                        rec["steady_stg1_rms_nm"] = _quad_mean(wf_arr[m_st, 3])
                        rec["steady_final_rms_nm"] = _quad_mean(wf_arr[m_st, 4])
                    if sr_arr is not None and sr_arr.shape[0] > 0:
                        ts = sr_arr[:, 0]
                        m_all = (ts >= t0) & (ts < t1 + 1e-6)
                        m_tr = (ts >= t0) & (ts < t_tr + 1e-6)
                        rec["vis_stg1_sr_mean"] = _arith_mean(sr_arr[m_all, 3])
                        rec["vis_final_sr_mean"] = _arith_mean(sr_arr[m_all, 5])
                        rec["nir_stg1_sr_mean"] = _arith_mean(sr_arr[m_all, 9])
                        rec["nir_final_sr_mean"] = _arith_mean(sr_arr[m_all, 11])
                        rec["trans_2s_vis_final_sr"] = _arith_mean(sr_arr[m_tr, 5])
                        rec["trans_2s_nir_final_sr"] = _arith_mean(sr_arr[m_tr, 11])
                    sci_out.append(rec)
                ts_summary["regimes"] = {
                    "profile": str(reg_raw.get("profile", "standard")),
                    "ramp_s": float(reg_raw.get("ramp_s", 0.5)),
                    "base_seeing_arcsec": float(reg_raw.get("base_seeing_arcsec", 0.8)),
                    "warmup_sec": float(reg_raw.get("warmup_sec", 0.0)),
                    "science_sec": float(reg_raw.get("science_sec", 0.0)),
                    "warmup_segments": list(reg_raw.get("warmup_segments") or []),
                    "science_segments": sci_out,
                }
        except Exception:
            pass

    return ts_summary if ts_summary else None


