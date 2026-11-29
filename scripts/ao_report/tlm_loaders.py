# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Telemetry loaders: pyWFStlm, windlayers, petal-ctrl, modalwhite, ctrl breakdown, timeseries."""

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


def load_windlayers_metrics(out_dir, tmp_npys=None, zenith_deg=30.0):
    """Load Stage-1 mlt-windlayers FITS/info/report outputs & match against Maunakea truth."""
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

    # Read run_options.json for zenith_deg, disp_pa_deg & atmturb_fresnel if available
    atmturb_fresnel = 0
    disp_pa_deg = 0.0
    wind_var = True
    wind_burst = True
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
        except Exception:
            pass

    fps_kv = _parse_wl_info_txt(info_fp)
    cos_z = max(math.cos(math.radians(float(zenith_deg))), 0.1)
    airmass = 1.0 / cos_z
    pa_rad = math.radians(float(disp_pa_deg))
    ez_x, ez_y = math.sin(pa_rad), math.cos(pa_rad)
    ep_x, ep_y = ez_y, -ez_x

    # Ground-truth 7-layer Maunakea profile mapped to WFS pupil pattern-motion frame
    # including exact zenith foreshortening along ez (matches atmturb_geometry.c)
    tot_cn2 = sum(l["cn2_raw"] for l in _MK_ATM_LAYERS)
    gt_layers = []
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
        gt_layers.append(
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

    def _safe_f(v, digits=3):
        fv = float(v)
        return round(fv, digits) if math.isfinite(fv) else None

    layers = []
    for row_i in range(tbl.shape[0]):
        r = tbl[row_i]
        if not (math.isfinite(r[15]) and r[15] >= 0.5):
            continue
        vx, vy, spd, ddeg = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        is_static = spd < 0.5
        best_gt = None
        best_dv = 1e9
        if not is_static:
            for g in gt_layers:
                dv = math.hypot(vx - g["vx_mps"], vy - g["vy_mps"])
                if dv < best_dv:
                    best_dv = dv
                    best_gt = g
        if best_dv > 6.5:
            best_gt = None
        z_v = _safe_f(r[10], 1)
        dz_v = round(z_v - best_gt["z_los_m"], 1) if (z_v is not None and best_gt is not None) else None
        layers.append(
            {
                "index": len(layers),
                "vx_mps": round(vx, 3),
                "vy_mps": round(vy, 3),
                "speed_mps": round(spd, 3),
                "dir_deg": round(ddeg % 360.0, 2),
                "snr": _safe_f(r[4], 2),
                "pk_k": _safe_f(r[5], 4),
                "pk_i": _safe_f(r[6], 4),
                "pk_x": _safe_f(r[7], 4),
                "frac_k": _safe_f(r[8], 4),
                "frac_i": _safe_f(r[9], 4),
                "z_m": z_v,
                "zerr_m": _safe_f(r[11], 1),
                "coh": _safe_f(r[12], 3),
                "z_axis_m": _safe_f(r[13], 1),
                "z_diag_m": _safe_f(r[14], 1),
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

    wl_res = {
        "schema_version": 1,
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
        "nframes": int(fps_kv.get("res.nframes", 0) or 0),
        "nblocks": int(fps_kv.get("res.nblocks", 0) or 0),
        "tint_s": round(float(fps_kv.get("res.tint", 0.0) or 0.0), 3),
        "nlayers": len(layers),
        "n_moving_layers": len(moving_layers),
        "n_matched_gt": len(matched_layers),
        "ksign": int(fps_kv.get("res.ksign", 1) or 1),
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
        "pupgeom": pupgeom_rows,
        "layers": layers,
        "ground_truth_layers": gt_layers,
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

    return ts_summary if ts_summary else None


