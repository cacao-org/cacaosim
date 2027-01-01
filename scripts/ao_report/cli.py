# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI orchestration for cacaosim-ao-report."""

import json
import math
import os
import sys

import numpy as np
from astropy.io import fits

from ao_report.calib_loaders import (
    load_calib_2wfs1dm_metrics,
    load_loop_calib,
    load_predictive_control_metrics,
)
from ao_report.constants import BANDS, RAD2MAS, STAGES, TEL_DIAM_M
from ao_report.eof_regime import analyze_eof_regimes
from ao_report.modalbudget_plots import load_or_run_modalbudget
from ao_report.markdown import (
    collect_reproducibility_info,
    ensure_gui_screenshots,
    ensure_telemetry_video,
    write_ao_report_md,
)
from ao_report.optics_chrom import analyze_adc_and_dispersion, analyze_bench_chromaticity
from ao_report.optics_psf import (
    analyze_band_stage,
    analyze_coronagraph_and_lowfs,
    compute_expected_seeing_fwhm,
    estimate_fwhm_pix,
    solve_r0_for_seeing,
)
from ao_report.plots_dispatch import render_report_plots
from ao_report.tlm_loaders import (
    compute_wf_ctrl_breakdown,
    load_and_summarize_timeseries,
    load_modalwhite_metrics,
    load_petal_ctrl_metrics,
    load_pyrwfs_telemetry_metrics,
    load_pywfsfft_metrics,
    load_windlayers_metrics,
)

def main():
    if any(a in ("-h1", "--help-oneline") for a in sys.argv[1:]):
        print("compile AO optical/control PSF, wavefront, mlat, and selfRM metrics + REPORT.md")
        return
    if any(a in ("-h2", "--help-description") for a in sys.argv[1:]):
        print(
            "Analyze FITS PSFs, coronagraph dark holes, wavefront stats, mlat latency, and\n"
            "selfRM cubes from Subaru AO3k + SCExAO + LLOWFS simulation runs to generate\n"
            "REPORT.md, ao3k_scexao_metrics.json, and 13 publication figures."
        )
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot-modalbudget":
        out_dir = os.path.abspath(sys.argv[2])
        summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
        force_mb = "--force" in sys.argv[3:]
        mb_info = load_or_run_modalbudget(out_dir, force=force_mb)
        if mb_info is None:
            raise FileNotFoundError(
                f"No modal telemetry or modalbudget_stg*.csv found in {out_dir}"
            )
        summary = None
        if os.path.isfile(summary_path):
            with open(summary_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            summary["modalbudget"] = mb_info
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")
        prev_slot = os.environ.get("CACAOSIM_PLOT_SLOT")
        os.environ["CACAOSIM_PLOT_SLOT"] = "29,30"
        try:
            render_report_plots(out_dir, summary_path, data=summary or {"modalbudget": mb_info})
        finally:
            if prev_slot is None:
                os.environ.pop("CACAOSIM_PLOT_SLOT", None)
            else:
                os.environ["CACAOSIM_PLOT_SLOT"] = prev_slot
        if summary is not None:
            bench_name = os.path.basename(
                str((summary.get("reproducibility") or {}).get("bench_file", "ao3k_scexao.bench"))
            )
            write_ao_report_md(out_dir, summary, bench_filename=bench_name)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot-calib2wfs":
        out_dir = os.path.abspath(sys.argv[2])
        summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(f"Missing {summary_path}")
        tmp_npys = []
        try:
            c2d = load_calib_2wfs1dm_metrics(out_dir, out_dir, tmp_npys)
            if c2d is None:
                raise FileNotFoundError(f"Missing calib_2wfs1dm/sysid_summary.json in {out_dir}")
            with open(summary_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            if not isinstance(summary.get("calib_2wfs1dm"), dict):
                summary["calib_2wfs1dm"] = c2d
                with open(summary_path, "w", encoding="utf-8") as fh:
                    json.dump(summary, fh, indent=2)
                    fh.write("\n")
            prev_slot = os.environ.get("CACAOSIM_PLOT_SLOT")
            os.environ["CACAOSIM_PLOT_SLOT"] = "17"
            try:
                render_report_plots(out_dir, summary_path)
            finally:
                if prev_slot is None:
                    os.environ.pop("CACAOSIM_PLOT_SLOT", None)
                else:
                    os.environ["CACAOSIM_PLOT_SLOT"] = prev_slot
        finally:
            for npy_p in tmp_npys:
                if os.path.exists(npy_p):
                    os.remove(npy_p)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot-eof-pf":
        out_dir = os.path.abspath(sys.argv[2])
        summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(f"Missing {summary_path}")
        tmp_npys = []
        try:
            pc_upd = load_predictive_control_metrics(out_dir, tmp_npys)
            if not isinstance(pc_upd, dict) or str(pc_upd.get("pf_mode", "")).lower() != "eof":
                raise FileNotFoundError(f"Missing EOF predictive control FITS/stats in {out_dir}")
            with open(summary_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            summary["predictive_control"] = pc_upd
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")
            prev_slot = os.environ.get("CACAOSIM_PLOT_SLOT")
            os.environ["CACAOSIM_PLOT_SLOT"] = "18,19"
            try:
                render_report_plots(out_dir, summary_path)
            finally:
                if prev_slot is None:
                    os.environ.pop("CACAOSIM_PLOT_SLOT", None)
                else:
                    os.environ["CACAOSIM_PLOT_SLOT"] = prev_slot
            benches = sorted(
                fn
                for fn in os.listdir(out_dir)
                if fn.endswith(".bench") and fn != "csim_active.bench"
            )
            bench_fn = benches[0] if benches else None
            write_ao_report_md(out_dir, summary, bench_filename=bench_fn)
        finally:
            for npy_p in tmp_npys:
                if os.path.exists(npy_p):
                    os.remove(npy_p)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--ctrl-breakdown":
        out_dir = os.path.abspath(sys.argv[2])
        res = compute_wf_ctrl_breakdown(out_dir)
        if res is None:
            print(f"[cacaosim-ao-report] No control-mode breakdown sources in {out_dir}")
            return
        pl = res.get("planes", {})
        s1 = pl.get("stg1", {})
        fn = pl.get("final", {})
        print(
            f"[cacaosim-ao-report] {os.path.basename(out_dir)} ({res['source']}): "
            f"Stg1({res['stg1_cm_modes']}m) in={s1.get('in_rms_nm', 0):.1f}/out={s1.get('out_rms_nm', 0):.1f} nm | "
            f"Final({res['final_basis_rank']}m) in={fn.get('in_rms_nm', 0):.1f}/out={fn.get('out_rms_nm', 0):.1f} nm"
        )
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot-pyrwfs":
        out_dir = os.path.abspath(sys.argv[2])
        summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(f"Missing {summary_path}")
        tmp_npys = []
        try:
            with open(summary_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            pyr_upd = load_pyrwfs_telemetry_metrics(
                out_dir, tmp_npys=tmp_npys, chrom_info=summary.get("chromaticity")
            )
            if pyr_upd is None:
                raise FileNotFoundError(f"Missing pyrwfs_tlm_stg*.csv in {out_dir}")
            summary["pyrwfs_telemetry"] = pyr_upd
            wl_upd = load_windlayers_metrics(out_dir, tmp_npys=tmp_npys)
            if wl_upd is not None:
                summary["windlayers"] = wl_upd
            if os.path.isfile(os.path.join(out_dir, "perturb_timeseries.csv")):
                try:
                    pmat = np.loadtxt(
                        os.path.join(out_dir, "perturb_timeseries.csv"),
                        delimiter=",",
                        skiprows=1,
                        ndmin=2,
                        dtype=np.float64,
                    )
                    if pmat.ndim == 2 and pmat.shape[0] > 0:
                        pnpy = os.path.join(out_dir, "ts_perturb_plot.npy")
                        np.save(pnpy, pmat.astype(np.float32))
                        tmp_npys.append(pnpy)
                except Exception:
                    pass
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")
            prev_slot = os.environ.get("CACAOSIM_PLOT_SLOT")
            os.environ["CACAOSIM_PLOT_SLOT"] = "21,22,23,26"
            try:
                render_report_plots(out_dir, summary_path)
            finally:
                if prev_slot is None:
                    os.environ.pop("CACAOSIM_PLOT_SLOT", None)
                else:
                    os.environ["CACAOSIM_PLOT_SLOT"] = prev_slot
        finally:
            for npy_p in tmp_npys:
                if os.path.exists(npy_p):
                    os.remove(npy_p)
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--replot-psf":
        out_dir = os.path.abspath(sys.argv[2])
        summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
        if not os.path.isfile(summary_path):
            raise FileNotFoundError(f"Missing {summary_path}")
        tmp_npys = []
        try:
            with open(summary_path, "r", encoding="utf-8") as fh:
                summary = json.load(fh)
            tel_blk = summary.get("telescope", {})
            sa_blk = summary.get("star_and_atmosphere", {})
            tel_d_r = float(tel_blk.get("diameter_m", TEL_DIAM_M))
            cobs_r = float(tel_blk.get("cobs", 0.307))
            seeing_r = float(sa_blk.get("seeing_arcsec_500nm", 0.60))
            exp_r = compute_expected_seeing_fwhm(seeing_r, tel_diam_m=tel_d_r, cobs=cobs_r)
            sa_blk["seeing_ref_lambda_um"] = 0.50
            sa_blk["r0_500nm_m"] = round(exp_r["r0_500nm_m"], 5)
            sa_blk["outer_scale_short"] = "L0=25/100 m"
            sa_blk["outer_scale_eff_m"] = round(exp_r["l0_eff_m"], 2)
            sa_blk["profile"] = (
                "7-layer Maunakea von Karman (4.2..23.7 km, wind 6.5..22.0 m/s, L0=25/100 m)"
            )
            sa_blk["expected_fwhm_500nm_mas"] = exp_r["ref_500nm"]
            sa_blk["expected_fwhm_mas"] = exp_r["bands"]

            psf_m = {}
            for bkey, bcfg in BANDS.items():
                psf_m[bkey] = {}
                dl_img = np.asarray(
                    fits.getdata(os.path.join(out_dir, f"psf_{bkey}_dl.fits")), dtype=np.float64
                )
                dl_sum = float(np.sum(dl_img))
                for skey, _ in STAGES:
                    fp = os.path.join(out_dir, f"psf_{bkey}_{skey}.fits")
                    img = np.asarray(fits.getdata(fp), dtype=np.float64)
                    npy_p = os.path.join(out_dir, f"psf_{bkey}_{skey}.npy")
                    np.save(npy_p, img.astype(np.float32))
                    tmp_npys.append(npy_p)
                    psf_m[bkey][skey] = analyze_band_stage(
                        img, dl_sum, bcfg, tel_diam_m=tel_d_r, stage=skey
                    )
            summary["psf_metrics"] = psf_m
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
                fh.write("\n")

            prev_slot = os.environ.get("CACAOSIM_PLOT_SLOT")
            os.environ["CACAOSIM_PLOT_SLOT"] = "0,1"
            try:
                render_report_plots(out_dir, summary_path)
            finally:
                if prev_slot is None:
                    os.environ.pop("CACAOSIM_PLOT_SLOT", None)
                else:
                    os.environ["CACAOSIM_PLOT_SLOT"] = prev_slot
            benches = sorted(
                fn
                for fn in os.listdir(out_dir)
                if fn.endswith(".bench") and fn != "csim_active.bench"
            )
            bench_fn = benches[0] if benches else None
            write_ao_report_md(out_dir, summary, bench_filename=bench_fn)
        finally:
            for npy_p in tmp_npys:
                if os.path.exists(npy_p):
                    os.remove(npy_p)
        return
    if len(sys.argv) < 11 or any(a in ("-h", "--help", "-hm", "--help-mono") for a in sys.argv[1:]):
        print(
            "Usage: cacaosim-ao-report <work_dir> <out_dir> <seeing> <phys_time> <master_ticks>\n"
            "                          <wall_elapsed> <gain1> <gain2> <mult1> <mult2>\n"
            "                          [mgain_alpha] [mgain_floor] [mgain_tt]"
        )
        return

    (
        work_dir,
        out_dir,
        seeing,
        phys_time,
        master_ticks,
        wall_elapsed,
        gain1,
        gain2,
        mult1,
        mult2,
    ) = sys.argv[1:11]
    mgain_alpha = float(sys.argv[11]) if len(sys.argv) > 11 else 0.8
    mgain_floor = float(sys.argv[12]) if len(sys.argv) > 12 else 0.10
    mgain_tt = float(sys.argv[13]) if len(sys.argv) > 13 else 1.0
    gain3 = float(os.environ.get("CACAOSIM_GAIN3", "0.20"))
    mult3 = float(os.environ.get("CACAOSIM_MULT3", "0.995"))
    svdlim3_env = float(os.environ.get("CACAOSIM_SVDLIM3", "0.02"))
    enable_lowfs = os.environ.get("CACAOSIM_ENABLE_LOWFS", "1").lower() not in (
        "0",
        "off",
        "false",
    )

    bench_filename = ensure_gui_screenshots(work_dir, out_dir)
    chrom_info = (
        analyze_bench_chromaticity(os.path.join(out_dir, bench_filename))
        if bench_filename
        else None
    )
    bcfg_parsed = (chrom_info or {}).get("bench", {})
    tel_diam_m = float(bcfg_parsed.get("tel_diam_m", TEL_DIAM_M))

    tmp_npys = []
    psf_metrics = {}
    dl_imgs = {}
    for bkey, bcfg in BANDS.items():
        psf_metrics[bkey] = {}
        dl_img = np.asarray(
            fits.getdata(os.path.join(out_dir, f"psf_{bkey}_dl.fits")), dtype=np.float64
        )
        dl_imgs[bkey] = dl_img
        dl_sum = float(np.sum(dl_img))
        for skey, _ in STAGES:
            fpath = os.path.join(out_dir, f"psf_{bkey}_{skey}.fits")
            img = np.asarray(fits.getdata(fpath), dtype=np.float64)
            npy_p = os.path.join(out_dir, f"psf_{bkey}_{skey}.npy")
            np.save(npy_p, img.astype(np.float32))
            tmp_npys.append(npy_p)
            psf_metrics[bkey][skey] = analyze_band_stage(
                img, dl_sum, bcfg, tel_diam_m=tel_diam_m, stage=skey
            )

    wf_metrics = None
    wf_json_p = os.path.join(out_dir, "wf_stats.json")
    if os.path.isfile(wf_json_p):
        with open(wf_json_p, "r", encoding="utf-8") as fh:
            wf_metrics = json.load(fh)
        wf_stems = [
            "wf_pupil_mask",
            "wfs_raw_stg1_samples",
            "wfs_sig_stg1_samples",
            "wfs_raw_stg2_samples",
            "wfs_sig_stg2_samples",
            "dm_cmd_stg1_samples",
            "dm_opd_stg1_samples",
            "dm_cmd_stg2_samples",
            "dm_opd_stg2_samples",
        ]
        for k in ("raw", "stg1", "final"):
            wf_stems.extend([f"wf_samples_{k}", f"wf_mean_{k}", f"wf_std_{k}"])
        for stem in wf_stems:
            fp = os.path.join(out_dir, f"{stem}.fits")
            if os.path.isfile(fp):
                npy_p = os.path.join(out_dir, f"{stem}.npy")
                np.save(npy_p, np.asarray(fits.getdata(fp), dtype=np.float32))
                tmp_npys.append(npy_p)

        samples_list = wf_metrics.get("samples", [])
        for sm in samples_list:
            sm["inst_psf"] = {"vis": {}, "nir": {}}

        for bkey, bcfg in BANDS.items():
            dl_img = dl_imgs[bkey]
            ny, nx = dl_img.shape
            c0 = nx // 2
            yy, xx = np.indices((ny, nx), dtype=np.float64)
            core_m = np.hypot(xx - c0, yy - c0) <= 20.0
            dl_core_sum = max(float(np.sum(dl_img[core_m])), 1e-6)
            dl_tot_sum = max(float(np.sum(dl_img)), 1e-6)
            ld_mas = (bcfg["lam_um"] * 1e-6 / tel_diam_m) * RAD2MAS
            pix_mas = ld_mas / bcfg["pixscale_ld"]
            rr_mas = np.hypot(xx - c0, yy - c0) * pix_mas
            rgrid_mas = np.linspace(0.5 * pix_mas, 1500.0, 200)

            for skey in ("raw", "stg1", "final"):
                sp = os.path.join(out_dir, f"psf_inst_{bkey}_{skey}_samples.fits")
                dlp = os.path.join(out_dir, f"det_{bkey}_{skey}_dl.fits")
                if not os.path.isfile(sp):
                    continue
                scube = np.asarray(fits.getdata(sp), dtype=np.float64)
                if os.path.isfile(dlp):
                    det_dl = np.asarray(fits.getdata(dlp), dtype=np.float64)
                    det_sub = np.maximum(det_dl - 100.0, 0.0)
                    adu_per_sr = max(float(np.sum(det_sub[core_m])) / dl_core_sum, 1.0)
                else:
                    adu_per_sr = max(float(np.max(scube - 100.0)), 1.0)

                sr_cube = np.maximum(scube - 100.0, 0.0) / adu_per_sr
                npy_sr = os.path.join(out_dir, f"psf_inst_{bkey}_{skey}_sr.npy")
                np.save(npy_sr, sr_cube.astype(np.float32))
                tmp_npys.append(npy_sr)

                for idx in range(min(len(samples_list), sr_cube.shape[0])):
                    frm = sr_cube[idx]
                    pidx = int(np.argmax(frm))
                    py, px = divmod(pidx, nx)
                    sr_pk = float(frm[py, px])
                    fw_px = estimate_fwhm_pix(
                        frm, (px, py), method="moffat" if skey == "raw" else "core"
                    )
                    ee_c = np.array(
                        [float(np.sum(frm[rr_mas <= r]) / dl_tot_sum) for r in rgrid_mas]
                    )
                    i50 = int(np.searchsorted(ee_c, 0.50))
                    r50 = (
                        float(rgrid_mas[i50])
                        if i50 < len(rgrid_mas)
                        else float(rgrid_mas[-1])
                    )
                    samples_list[idx]["inst_psf"][bkey][skey] = {
                        "strehl_peak": sr_pk,
                        "fwhm_mas": fw_px * pix_mas,
                        "fwhm_ld": (fw_px * pix_mas) / ld_mas,
                        "ee50_radius_mas": r50,
                        "peak_adu": float(np.max(scube[idx] - 100.0)),
                        "adu_per_sr": adu_per_sr,
                    }

    stage1_info = load_loop_calib(work_dir, "ao3k", 1, out_dir, tmp_npys)
    stage2_info = load_loop_calib(work_dir, "scexao", 2, out_dir, tmp_npys)
    stage3_raw = load_loop_calib(
        work_dir, "llowfs", 3, out_dir, tmp_npys, phys_hz_override=500.0
    )
    has_stg3 = any(
        k in stage3_raw for k in ("n_cm_modes", "dm_rms_um", "mlat", "selfrm")
    )
    stage3_info = (
        {
            **stage3_raw,
            "enabled": enable_lowfs,
            "dm_grid": "50x50 (dm02disp04 ZPO)",
            "dm_pupil_diam_act": 46,
            "wfs_detector": "64x64",
            "wfs_band": (
                "H-band 1.65 um Lyot-Refl Defocused LLOWFS "
                "(18% BW, N=3ch, +200 nm Z4)"
            ),
            "phys_rate_hz": 500.0,
            "gain": gain3 if enable_lowfs else 0.0,
            "mult": mult3,
            "svdlim": stage3_raw.get("svdlim", svdlim3_env),
        }
        if has_stg3
        else None
    )

    ts_metrics = load_and_summarize_timeseries(out_dir, wf_metrics, tmp_npys)
    ctrl_breakdown = compute_wf_ctrl_breakdown(out_dir, work_dir=work_dir, wf_metrics=wf_metrics)
    if ctrl_breakdown is not None and isinstance(wf_metrics, dict):
        wf_metrics["control_mode_breakdown"] = ctrl_breakdown
    pred_info = load_predictive_control_metrics(out_dir, tmp_npys)
    eof_regime_info = analyze_eof_regimes(
        out_dir, pred_info, ts_metrics=ts_metrics, phys_time=float(phys_time)
    )
    calib_2wfs_info = load_calib_2wfs1dm_metrics(out_dir, work_dir, tmp_npys)
    pyrwfs_info = load_pyrwfs_telemetry_metrics(
        out_dir, tmp_npys=tmp_npys, chrom_info=chrom_info
    )
    windlayers_info = load_windlayers_metrics(
        out_dir, tmp_npys=tmp_npys, zenith_deg=float(bcfg_parsed.get("zenith_deg", 30.0))
    )
    petal_ctrl_info = load_petal_ctrl_metrics(out_dir, tmp_npys)
    modalwhite_info = load_modalwhite_metrics(out_dir)
    modalbudget_info = load_or_run_modalbudget(out_dir)
    pywfsfft_info = load_pywfsfft_metrics(out_dir)
    coro_metrics = analyze_coronagraph_and_lowfs(
        out_dir,
        chrom_info,
        psf_metrics,
        stage2_info,
        stage3_info,
        tel_diam_m,
        tmp_npys,
    )
    adc_disp_info = analyze_adc_and_dispersion(out_dir, chrom_info, tel_diam_m=tel_diam_m)

    nwf_tel = int(bcfg_parsed.get("nwf", 256))
    pup_dpix = float(bcfg_parsed.get("pup_diam_pix", 240.0))
    lowfs_mode_lbl = "LLOWFS Loop Closed" if enable_lowfs else "LLOWFS Loop Open"
    if pred_info is None:
        pred_mode_lbl = ""
    elif pred_info.get("pf_mode") == "eof":
        pred_mode_lbl = (
            f" + PSOL Block-EOF(B={pred_info.get('pf_blocksize', 128)}, "
            f"P={pred_info['pf_order']}) Predictive Control"
        )
    else:
        pred_mode_lbl = f" + PSOL AR({pred_info['pf_order']}) Predictive Control"
    c2d_mode_lbl = (
        " + 2-WFS/1-DM Telemetry Calib"
        if calib_2wfs_info is not None
        else ""
    )
    cfg_label = (
        f"Subaru {tel_diam_m:.2f}m AO3k + SCExAO + Lyot Coronagraph "
        f"({lowfs_mode_lbl}{pred_mode_lbl}{c2d_mode_lbl})"
        if coro_metrics is not None
        else f"Subaru {tel_diam_m:g}m AO3k + SCExAO "
        f"(Two-Stage Pyramid WFS{pred_mode_lbl}{c2d_mode_lbl})"
    )

    def _fmt_pyrwfs_band(sid, default_lbl, band_prefix):
        if chrom_info is not None:
            for sn in chrom_info.get("sensors", []):
                if sn.get("id") == sid:
                    bw_pct = int(round(100.0 * float(sn.get("bw_frac", 0.20))))
                    nch = int(sn.get("eff_nlam", 2))
                    nc = int(sn.get("ncam", 160))
                    lam = float(sn.get("lambda0_um", 1.22))
                    mrad = float(sn.get("mod_rad", 3.0))
                    csep = float(sn.get("chrom_sep", 0.0))
                    mod_str = f"mod {mrad:g} l0/D" if mrad > 0.0 else "unmod"
                    cs_str = f", chrom_sep {csep:+g}" if abs(csep) > 1e-6 else ""
                    return f"{band_prefix} {lam:.2f} um PyWFS ({bw_pct}% BW, N={nch}ch, {nc}x{nc}, {mod_str}{cs_str})"
        return default_lbl

    loops_dict = {
        "stage1_ao3k": {
            **stage1_info,
            "dm_grid": "64x64",
            "dm_pupil_diam_act": 60,
            "wfs_detector": "160x160",
            "wfs_band": _fmt_pyrwfs_band(
                "wfs_nir",
                "J-band 1.22 um PyWFS (20% BW, N=2ch, 160x160, mod 3.0 l0/D)",
                "J-band",
            ),
            "phys_rate_hz": 1000.0,
            "gain": float(gain1),
            "mult": float(mult1),
            "mgain_alpha": mgain_alpha,
            "mgain_floor": mgain_floor,
            "mgain_tt_factor": mgain_tt,
        },
        "stage2_scexao": {
            **stage2_info,
            "dm_grid": "50x50",
            "dm_pupil_diam_act": 46,
            "wfs_detector": "120x120",
            "wfs_band": _fmt_pyrwfs_band(
                "wfs_vis",
                "Visible 0.75 um PyWFS (20% BW, N=2ch, 120x120, mod 3.0 l0/D)",
                "Visible",
            ),
            "phys_rate_hz": 2000.0,
            "gain": float(gain2),
            "mult": float(mult2),
            "mgain_alpha": mgain_alpha,
            "mgain_floor": mgain_floor,
            "mgain_tt_factor": mgain_tt,
        },
    }
    if stage3_info is not None:
        loops_dict["stage3_llowfs"] = stage3_info

    cobs_tel = float(bcfg_parsed.get("cobs", 0.307))
    exp_atm = compute_expected_seeing_fwhm(
        float(seeing), tel_diam_m=tel_diam_m, cobs=cobs_tel
    )

    summary = {
        "configuration": cfg_label,
        "telescope": {
            "pupil_geom": bcfg_parsed.get("pupil_geom", "subaru"),
            "diameter_m": tel_diam_m,
            "cobs": cobs_tel,
            "nspider": int(bcfg_parsed.get("nspider", 4)),
            "spider_w": float(bcfg_parsed.get("spider_w", 0.02314)),
            "spider_deg": float(bcfg_parsed.get("spider_deg", 51.75)),
            "spider_offset": float(bcfg_parsed.get("spider_offset", 0.08289)),
            "tput_tel": float(bcfg_parsed.get("tput_tel", 0.20)),
            "nwf": nwf_tel,
            "pup_diam_pix": pup_dpix,
            "pupil_scale_m_pix": tel_diam_m / max(pup_dpix, 1.0),
        },
        "star_and_atmosphere": {
            "star_mV": float(bcfg_parsed.get("star_mag", 8.0)),
            "star_mH": float(bcfg_parsed.get("star_mag", 8.0)),
            "star_teff_K": float(bcfg_parsed.get("star_teff", 9600.0)),
            "seeing_arcsec_500nm": float(seeing),
            "seeing_ref_lambda_um": 0.50,
            "r0_500nm_m": round(exp_atm["r0_500nm_m"], 5),
            "outer_scale_short": "L0=25/100 m",
            "outer_scale_eff_m": round(exp_atm["l0_eff_m"], 2),
            "profile": (
                "7-layer Maunakea von Karman (4.2..23.7 km, wind 6.5..22.0 m/s, L0=25/100 m)"
            ),
            "expected_fwhm_500nm_mas": exp_atm["ref_500nm"],
            "expected_fwhm_mas": exp_atm["bands"],
            "physical_time_s": float(phys_time),
            "master_rate_phys_hz": 2000.0,
            "stage1_rate_phys_hz": 1000.0,
            "stage2_rate_phys_hz": 2000.0,
            "stage3_rate_phys_hz": 500.0 if stage3_info is not None else 0.0,
            "master_ticks_integrated": int(master_ticks),
            "wall_elapsed_s": float(wall_elapsed),
            "calibration_turbulence_gain": 0.0,
        },
        "loops": loops_dict,
        "psf_metrics": psf_metrics,
    }
    if coro_metrics is not None:
        summary["coronagraph_metrics"] = coro_metrics
    if wf_metrics is not None:
        summary["wavefront_metrics"] = wf_metrics
    if ts_metrics is not None:
        summary["timeseries_metrics"] = ts_metrics
    if pred_info is not None:
        summary["predictive_control"] = pred_info
    if eof_regime_info is not None:
        summary["eof_regime"] = eof_regime_info
    if calib_2wfs_info is not None:
        summary["calib_2wfs1dm"] = calib_2wfs_info
    if pyrwfs_info is not None:
        summary["pyrwfs_telemetry"] = pyrwfs_info
    if windlayers_info is not None:
        summary["windlayers"] = windlayers_info
    if adc_disp_info is not None:
        summary["adc_dispersion"] = adc_disp_info
    if petal_ctrl_info is not None:
        summary["petal_ctrl"] = petal_ctrl_info
    if modalwhite_info is not None:
        summary["modalwhite"] = modalwhite_info
    if modalbudget_info is not None:
        summary["modalbudget"] = modalbudget_info
    if pywfsfft_info is not None:
        summary["pywfsfft"] = pywfsfft_info

    if chrom_info is not None:
        summary["chromaticity"] = chrom_info
        t_b = chrom_info.get("timing", {})
        if t_b:
            summary["timing"] = t_b
            sa_blk = summary["star_and_atmosphere"]
            sa_blk["oversample"] = int(t_b["oversample"])
            sa_blk["internal_bench_hz"] = float(t_b["internal_bench_hz"])
            sa_blk["internal_dt_ms"] = float(t_b["internal_dt_ms"])
            sa_blk["internal_dt_us"] = float(t_b["internal_dt_us"])
            sa_blk["internal_subticks_integrated"] = (
                int(master_ticks) * int(t_b["oversample"])
            )

    vid_meta = ensure_telemetry_video(out_dir, realtime=False)
    if vid_meta is not None:
        summary["short_timescale_video"] = vid_meta
    vid_full_meta = ensure_telemetry_video(out_dir, realtime=True)
    if vid_full_meta is not None:
        summary["full_duration_video"] = vid_full_meta

    summary["reproducibility"] = collect_reproducibility_info(
        out_dir, summary, bench_filename=bench_filename
    )

    summary_path = os.path.join(out_dir, "ao3k_scexao_metrics.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    render_report_plots(out_dir, summary_path)
    write_ao_report_md(out_dir, summary, bench_filename=bench_filename)
    for npy_p in tmp_npys:
        if os.path.exists(npy_p):
            os.remove(npy_p)

    print(
        f"\n=== Subaru {tel_diam_m:.2f}m AO3k + SCExAO "
        f"{float(phys_time):.1f}s Performance Summary ==="
    )
    t_prt = summary.get("timing", {})
    if t_prt:
        print(
            f"  Internal Clock : {t_prt['internal_bench_hz']/1000:.1f} kHz "
            f"(dt = {t_prt['internal_dt_ms']:.3f} ms = {t_prt['internal_dt_us']:.0f} us), "
            f"{t_prt['oversample']} sub-samples per {t_prt['outer_dt_ms']:.2f} ms "
            f"({t_prt['outer_master_hz']/1000:.1f} kHz) outer tick"
        )
    if adc_disp_info is not None:
        _ac = adc_disp_info["config"]
        _as = adc_disp_info["state"]
        _ab = adc_disp_info["bands"]
        _ash = adc_disp_info["chrom_shear"]
        print("\n[Atmospheric Dispersion & AO188 ADC]")
        print(
            f"  Geometry / ADC : z={_ac['zenith_deg']:.1f} deg, PA={_ac['disp_pa_deg']:.1f} deg "
            f"({_ac['imr_mode']}), preset={_ac['preset']}, mode={_ac['mode']}, "
            f"opt={_ac['opt_band']}, psi={_as['psi_deg']:.2f} deg, "
            f"chrom_turb={'ON' if _ash['enabled'] else 'OFF'} "
            f"(dr_16km={_ash['max_layer_shear_cm']:.1f} cm)"
        )
        print(
            f"  Dispersion Span: Vis {_ab['vis']['atm_mas']:.1f} -> {_ab['vis']['res_mas']:.2f} mas | "
            f"J {_ab['j']['atm_mas']:.1f} -> {_ab['j']['res_mas']:.2f} mas | "
            f"H {_ab['h']['atm_mas']:.1f} -> {_ab['h']['res_mas']:.2f} mas | "
            f"Vis-H {_ab['vis_to_h']['atm_mas']:.1f} -> {_ab['vis_to_h']['res_mas']:.2f} mas"
        )
        _vtt_p = adc_disp_info.get("vis_pyrwfs_ttm")
        if isinstance(_vtt_p, dict):
            print(
                f"  Vis PyWFS TTM  : mode={_vtt_p.get('mode', 'closed')} (g={float(_vtt_p.get('gain', 0.0)):.3f}), "
                f"cmd=({float(_vtt_p.get('cmd_x_mas', 0.0)):+.2f}, {float(_vtt_p.get('cmd_y_mas', 0.0)):+.2f}) mas "
                f"({float(_vtt_p.get('cmd_x_um', 0.0)):+.4f}, {float(_vtt_p.get('cmd_y_um', 0.0)):+.4f} um), "
                f"res_dm02_TT=({float(_vtt_p.get('res_dm02_tt_x_mas', 0.0)):+.2f}, "
                f"{float(_vtt_p.get('res_dm02_tt_y_mas', 0.0)):+.2f}) mas"
            )
    for bkey, bcfg in BANDS.items():
        print(f"\n[{bcfg['label']}]")
        for skey, slabel in STAGES:
            m = psf_metrics[bkey][skey]
            print(
                f"  {slabel:<28s}: Strehl={m['strehl_peak']*100:6.2f}% "
                f"(axis={m['strehl_axis']*100:6.2f}%), "
                f"FWHM={m['fwhm_mas']:6.2f} mas ({m['fwhm_ld']:4.2f} l/D), "
                f"EE(1.22 l/D)={m['ee_1p22ld']*100:5.1f}%, "
                f"r50={m['ee50_radius_mas']:5.1f} mas"
            )

    if coro_metrics is not None:
        ly_p = coro_metrics["lyot_stop"]
        lo_p = coro_metrics["llowfs"]
        cl_p = coro_metrics["closed_loop"]
        print(
            f"\n[H-Band Lyot Coronagraph (R={coro_metrics['spot_radius_ld']:.1f} l/D) & "
            f"Reflective-Lyot LLOWFS]"
        )
        print(
            f"  Lyot Stop      : outer={ly_p['outer']:.2f}, obs={ly_p['obs']:.2f}, "
            f"T_Lyot={ly_p['intensity_throughput']*100:.1f}%, "
            f"eta_planet={ly_p['planet_peak_throughput']*100:.1f}%"
        )
        print(
            f"  LLOWFS (aol3)  : {'CLOSED' if lo_p['enabled_closed_loop'] else 'OPEN'} "
            f"({lo_p['n_zernike_modes']} Zernikes @ {lo_p['rate_hz']:.0f} Hz, "
            f"+{lo_p['defocus_nm']:.0f} nm Z4), "
            f"dmC_RMS={lo_p['dm3_stroke_rms_nm']:.1f} nm, "
            f"ZPO_WFS={lo_p['stg2_zpo_wfs_rms']*1e4:.2f}e-4"
        )
        lb_p = coro_metrics.get("lowfs_light_budget") or {}
        bdl_p = lb_p.get("diffraction_limited") or {}
        bcl_p = lb_p.get("closed_loop") or {}
        if bdl_p and bcl_p:
            print(
                f"  Pre-Lyot Light : DL={bdl_p['frac_coro_in_incident_on_lyot']*100:.2f}% coro-in "
                f"(FPM abs {bdl_p['frac_coro_in_fpm_absorbed']*100:.2f}%), "
                f"CL={bcl_p['frac_coro_in_incident_on_lyot']*100:.2f}% coro-in "
                f"(FPM abs {bcl_p['frac_coro_in_fpm_absorbed']*100:.2f}%)"
            )
            print(
                f"  LOWFS Cam Light: CL={bcl_p['frac_coro_in_reaching_lowfs_cam_fov']*100:.2f}% "
                f"coro-in ({bcl_p['frac_entrance_pup_h_reaching_lowfs_cam_fov']*100:.2f}% H-pup, "
                f"{bcl_p['frac_sky_h_reaching_lowfs_cam_fov']*100:.2f}% Sky-H, "
                f"{bcl_p['frac_entrance_broadband_reaching_lowfs_cam_fov']*100:.2f}% 0.4-2.4um) | "
                f"DL={bdl_p['frac_coro_in_reaching_lowfs_cam_fov']*100:.2f}% coro-in"
            )
            print(
                f"  LOWFS Cam Flux : {bcl_p['lowfs_cam_incident_ph_per_frame']:.2e} ph/fr "
                f"({bcl_p['lowfs_cam_detected_phe_per_frame']:.2e} e-/fr @ "
                f"QE={lb_p['lowfs_qe']*100:.0f}%, {lo_p['rate_hz']:.0f} Hz)"
            )
        for row in coro_metrics["contrast_table"]:
            print(
                f"  r = {row['sep_ld']:4.0f} l/D ({row['sep_mas']:4.0f} mas): "
                f"CL_Raw={row['cl_raw_contrast']:.2e}, "
                f"CL_Planet={row['cl_planet_contrast']:.2e}, "
                f"5sig_Planet={row['cl_5sigma_planet_contrast']:.2e}, "
                f"Supp={row['coro_suppression_factor']:5.1f}x"
            )

    if wf_metrics is not None:
        print(
            f"\n[Wavefront OPD Telemetry ({wf_metrics['n_frames']} frames, "
            f"{wf_metrics['phys_time_recorded_s']:.2f} s)]"
        )
        for k in ("raw", "stg1", "final"):
            lm = wf_metrics["locations"][k]
            print(
                f"  {lm['label']:<36s}: "
                f"TotRMS={lm['quad_total_rms_nm']:6.1f} nm "
                f"(MeanMapRMS={lm['mean_map_rms_nm']:5.1f} nm, "
                f"StdMapRMS={lm['std_map_rms_nm']:6.1f} nm)"
            )

    loop_print_list = [
        ("Stage 1 (AO3k)", stage1_info),
        ("Stage 2 (SCExAO)", stage2_info),
    ]
    if stage3_info is not None:
        loop_print_list.append(("Stage 3 (LLOWFS)", stage3_info))

    if any(sinf.get("mlat") for _, sinf in loop_print_list):
        print("\n[Hardware Latency (mlat) & RM Timing]")
        for tag, sinf in loop_print_list:
            ml = sinf.get("mlat")
            if ml:
                fit = ml["fit"]
                print(
                    f"  {tag:<18s}: mlat={ml['latency_fr']:.3f} fr "
                    f"({ml['latency_phys_ms']:.2f} ms phys), "
                    f"GaussFit={fit['tau_fit_fr']:.3f}+/-{fit['tau_err_fr']:.3f} fr "
                    f"(FWHM={fit['fwhm_fit_fr']:.2f} fr, R2={fit['r2']:.2f}), "
                    f"RMdelayfr={ml['rm_delay_fr']} (+{ml['rm_subframe_wait_fr']:.2f} fr)"
                )

    if any(sinf.get("selfrm") for _, sinf in loop_print_list):
        print("\n[Modal Self-Response Matrix (selfRM) — Calibration vs On-Sky]")
        for tag, sinf in loop_print_list:
            sr = sinf.get("selfrm")
            if sr:
                print(
                    f"  {tag:<18s}: N={sr['n_modes_probed']:3d} | "
                    f"Calib Diag={sr['cal_diag_mean']:.3f}+/-{sr['cal_diag_std']:.3f} "
                    f"(OffRMS={sr['cal_offdiag_rms']:.4f}) | "
                    f"OnSky Diag={sr['sky_og_mean']:.3f}, "
                    f"g_opt(OnSky/Cal)={sr['sky_og_ratio_mean']:.3f} "
                    f"[TT={sr['sky_ratio_tt']:.3f}, Low={sr['sky_ratio_low']:.3f}, "
                    f"High={sr['sky_ratio_high']:.3f}] "
                    f"(OffRMS={sr['sky_offdiag_rms']:.4f})"
                )


    if pyrwfs_info is not None and pyrwfs_info.get("stages"):
        print("\n[Pyramid WFS Live Telemetry (pyWFStlm)]")
        for sk, tag in (("stage1", "Stage 1 (AO3k NIR)"), ("stage2", "Stage 2 (SCExAO Vis)")):
            sd = pyrwfs_info["stages"].get(sk)
            if isinstance(sd, dict):
                fl = sd.get("flux") or {}
                jt = sd.get("jitter") or {}
                wf = sd.get("wavefront") or {}
                al = sd.get("alignment") or {}
                xc = sd.get("crosscheck") or {}
                r_s = xc.get("corr_dfpup_vs_1mS")
                r_txt = f", r(df,1-S)={r_s:+.2f}" if r_s is not None else ""
                _sc_deb = wf.get("scint_debias_mean")
                _sc_txt = (
                    f"scint={wf.get('scint_idx_mean', 0):.4f}(deb={_sc_deb:.4f})"
                    if _sc_deb is not None
                    else f"scint={wf.get('scint_idx_mean', 0):.3f}"
                )
                print(
                    f"  {tag:<20s}: N={sd.get('n_frames', 0):4d} | "
                    f"f_pup={fl.get('f_pup_mean', 0)*100:5.1f}% "
                    f"(f0={sd.get('f_pup0', 0)*100:5.1f}%, df={fl.get('df_pup_mean', 0)*100:+5.2f}%{r_txt}) | "
                    f"TT_rms={jt.get('q_tt_rms_quad', 0):.4f} | "
                    f"{_sc_txt} | "
                    f"curl={wf.get('curl_ratio_mean', 0):.3f} | "
                    f"LWE={wf.get('lwe_metric_mean', 0):.3f} | "
                    f"dx/dy={al.get('pup_dx_mean', 0):+.2f}/{al.get('pup_dy_mean', 0):+.2f} pix"
                )

    if windlayers_info is not None and windlayers_info.get("enabled"):
        _wsw = windlayers_info.get("snapshot_window") if isinstance(windlayers_info.get("snapshot_window"), dict) else {}
        _wtv_hdr = ""
        if windlayers_info.get("is_time_varying") and _wsw:
            _wtv_hdr = (
                f", end-of-run {_wsw.get('regime_id', '')} window "
                f"t={float(_wsw.get('t_start_s', 0.0)):.1f}-{float(_wsw.get('t_end_s', 0.0)):.1f} s, "
                f"tavg={float(windlayers_info.get('tavg_s', 0.0)):.1f} s"
            )
        print(
            f"\n[Atmospheric Wind Layers Reconstruction (mlt-windlayers, "
            f"{windlayers_info.get('atmturb_fresnel_label', '')}{_wtv_hdr})]"
        )
        print(
            f"  N_cum={windlayers_info.get('nframes', 0)} fr | window tint={windlayers_info.get('tint_s', 0.0):.2f} s "
            f"(updates={windlayers_info.get('nupdates', 0)}) | "
            f"D_pix={windlayers_info.get('diampix', 0.0):.1f}, bg={windlayers_info.get('bg_adu', 0.0):.1f} ADU, "
            f"dx={windlayers_info.get('dx_m', 0.0):.4f} m | "
            f"moving={windlayers_info.get('n_moving_layers', 0)}/{windlayers_info.get('nlayers', 0)} "
            f"(matched={windlayers_info.get('n_matched_gt', 0)})"
        )
        for _wl in windlayers_info.get("layers") or []:
            _z_s = f"{float(_wl['z_m']):7.0f}+/-{float(_wl.get('zerr_m') or 0.0):.0f} m" if _wl.get("z_m") is not None else "    n/a"
            _gt_s = (
                f" -> GT{_wl['matched_gt_index']} ({_wl['matched_gt_regime']}, "
                f"{_wl['matched_gt_speed_mps']:.1f} m/s @ {_wl['matched_gt_dir_deg']:.0f} deg, "
                f"z_los={_wl['matched_gt_z_los_m']:.0f} m, dv={float(_wl.get('dv_mps') or 0.0):.2f} m/s)"
                if _wl.get("matched_gt_index") is not None
                else (" [static/LWE]" if _wl.get("is_static") else "")
            )
            print(
                f"  L{_wl['index']}: v={_wl['speed_mps']:5.2f} m/s @ {_wl['dir_deg']:5.1f} deg "
                f"(vx={_wl['vx_mps']:+6.2f}, vy={_wl['vy_mps']:+6.2f}) | "
                f"SNR={float(_wl.get('snr') or 0.0):5.1f} | z={_z_s} | coh={float(_wl.get('coh') or 0.0):.2f}{_gt_s}"
            )
        _wevo = windlayers_info.get("evolution") if isinstance(windlayers_info.get("evolution"), dict) else None
        if _wevo and isinstance(_wevo.get("tracking_metrics"), dict):
            _tm = _wevo["tracking_metrics"]
            print(
                f"  Live time-varying tracking ({_wevo.get('source', '')}): "
                f"{int(_tm.get('science_updates') or 0)} science updates, "
                f"mean |dv_bulk|={_tm.get('bulk_dv_mean_mps')} m/s"
            )
            for _pr in _tm.get("per_regime") or []:
                print(
                    f"    {_pr.get('id')}: rec_vbar={_pr.get('rec_vbar_speed_mps')} m/s @ {_pr.get('rec_vbar_dir_deg')} deg "
                    f"vs gt_vbar={_pr.get('gt_vbar_speed_mps')} m/s @ {_pr.get('gt_vbar_dir_deg')} deg "
                    f"(|dv|={_pr.get('mean_bulk_dv_mps')} m/s, ddir={_pr.get('dir_err_deg')} deg)"
                )

    if petal_ctrl_info is not None:
        _pw = petal_ctrl_info.get("waves_enws") or [0, 0, 0, 0]
        _pe = petal_ctrl_info.get("final_ema") or {}
        print("\n[Stage-1 Passive Petal-Unwrap Control (petal-1 -> dm01disp06)]")
        print(
            f"  Jumps={int(petal_ctrl_info.get('n_jumps', 0))} "
            f"(aborts={int(petal_ctrl_info.get('n_aborts', 0))}, "
            f"rollbacks={int(petal_ctrl_info.get('n_rollbacks', 0))}) | "
            f"Waves(E,N,W,S)=({int(_pw[0]):+d},{int(_pw[1]):+d},{int(_pw[2]):+d},{int(_pw[3]):+d}) | "
            f"DM06 RMS={float(petal_ctrl_info.get('dm06_rms_um', 0.0)):.3f} um | "
            f"Final evSN={float(_pe.get('ev_sn', 0.0)):+.3f}, sgS={float(_pe.get('sg_s', 0.0)):+.3f}"
        )

    if pywfsfft_info is not None and pywfsfft_info.get("enabled"):
        print("\n[Nonlinear Fourier PyWFS Reconstructor (Cal-FFT-GN, pywfsfft)]")
        for _sk, _tag in (("stage1", "Stage 1 (AO3k)"), ("stage2", "Stage 2 (SCExAO)")):
            _fs = pywfsfft_info.get(_sk)
            if isinstance(_fs, dict) and int(_fs.get("nframes", 0)) > 0:
                print(
                    f"  {_tag:<18s}: hs={pywfsfft_info.get('fft_hotstart')} | "
                    f"chi2_pred={float(_fs.get('chi2_pred', 0.0)):.2f}, "
                    f"chi2={float(_fs.get('chi2', 0.0)):.2f}, "
                    f"cohSR={float(_fs.get('coh_sr', 1.0)):.3f}, "
                    f"rms={float(_fs.get('rms_rad', 0.0)):.3f} rad, "
                    f"cold={int(_fs.get('sci_cold_frames', 0))}/{int(_fs.get('sci_frames', 0))} "
                    f"({float(_fs.get('sci_cold_pct', 0.0)):.1f}%), "
                    f"dt={float(_fs.get('dt_us', 0.0)):.0f} us"
                )

    if modalwhite_info is not None and modalwhite_info.get("stages"):
        print("\n[Closed-Loop Modal Whiteness Audit (modalwhite)]")
        for _sk, _tag in (("stage1", "Stage 1 (AO3k)"), ("stage2", "Stage 2 (SCExAO)")):
            _ms = modalwhite_info["stages"].get(_sk)
            if isinstance(_ms, dict):
                print(
                    f"  {_tag:<18s}: N={int(_ms.get('n_samples', 0)):4d} (d={int(_ms.get('causal_lag', 0))}) | "
                    f"tcorr_b0={float(_ms.get('tcorr_b0', 0.0)):6.2f}, "
                    f"xmode_b0={float(_ms.get('xmode_b0', 0.0)):6.2f}, "
                    f"acf_lagd={float(_ms.get('acf_lagd_b0', 0.0)):+.4f}, "
                    f"pred_wfe={float(_ms.get('pred_wfe_nm', 0.0)):5.1f} nm ({float(_ms.get('pred_var_pct', 0.0)):4.1f}%), "
                    f"alerts={int(_ms.get('alert_flags', 0))}"
                )


