# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Matplotlib renderers for AO report core slots (0..12, 20)."""

import json
import math
import os

from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["image.interpolation"] = "nearest"
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

def render_core_slots(out_dir, data, _want_plot):
    tel_info = data.get("telescope", {})
    tel_d = float(tel_info.get("diameter_m", 8.2))
    tput_pct = float(tel_info.get("tput_tel", 0.20)) * 100.0
    sa_top = data.get("star_and_atmosphere", {})
    phys_t_top = float(sa_top.get("physical_time_s", 10.0))
    seeing_top = float(sa_top.get("seeing_arcsec_500nm", 0.60))
    r0_top_m = float(
        sa_top.get(
            "r0_500nm_m",
            0.98 * 0.50e-6 / (max(seeing_top, 1e-3) * np.pi / (180.0 * 3600.0)),
        )
    )
    r0_top_cm = r0_top_m * 100.0
    l0_top_lbl = str(sa_top.get("outer_scale_short", "L0=25/100 m")).replace("L0", "L₀")
    exp_fwhm_top = sa_top.get("expected_fwhm_mas") or {}

    stages = [
        ("raw", f"Uncorrected ({seeing_top:.2f}\" @ 0.50 µm, {l0_top_lbl})"),
        ("stg1", "After Stage 1 (AO3k NIR PyWFS)"),
        ("final", "Final Stage 1+2+3 (AO3k + SCExAO)"),
    ]
    bands = [
        ("vis", "Visible I-Band (0.75 µm, 15% BW, 3ch)", 0.72),
        ("nir", "Near-IR H-Band (1.65 µm, 18% BW, 3ch)", 1.50),
    ]


    if _want_plot(0):
        fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
        fig.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO Correction — "
            f"{phys_t_top:.1f} s Polychromatic PSFs\n"
            f"(Seeing = {seeing_top:.2f}\" @ 0.50 µm, r₀ = {r0_top_cm:.1f} cm, {l0_top_lbl}; "
            f"Tput = {tput_pct:.0f}%, Stg1 = 1 kHz J, Stg2 = 2 kHz Vis, Stg3 = 500 Hz LLOWFS)",
            fontsize=11.8,
            fontweight="bold",
        )

        for r, (bkey, blabel, half_fov_arcsec) in enumerate(bands):
            im_handle = None
            for c, (skey, slabel) in enumerate(stages):
                ax = axes[r, c]
                arr = np.load(os.path.join(out_dir, f"psf_{bkey}_{skey}.npy"))
                m = data["psf_metrics"][bkey][skey]
                ny, nx = arr.shape
                c0 = nx // 2
                pix_arcsec = m["pixscale_mas"] / 1000.0
                hw = min(c0, int(round(half_fov_arcsec / pix_arcsec)))
                sub = np.clip(arr[c0 - hw : c0 + hw, c0 - hw : c0 + hw], 1e-7, 1.0)
                ext = [-hw * pix_arcsec, hw * pix_arcsec, -hw * pix_arcsec, hw * pix_arcsec]

                im_handle = ax.imshow(
                    sub,
                    origin="lower",
                    extent=ext,
                    cmap="inferno",
                    norm=LogNorm(vmin=1e-6, vmax=1e-1),
                    interpolation="nearest",
                )
                ld_arcsec = m["ld_mas"] / 1000.0
                c1 = Circle(
                    (0.0, 0.0),
                    30.0 * ld_arcsec,
                    fill=False,
                    ls="--",
                    lw=0.9,
                    ec="cyan",
                    alpha=0.75,
                    label="AO3k 30 λ/D",
                )
                c2 = Circle(
                    (0.0, 0.0),
                    23.0 * ld_arcsec,
                    fill=False,
                    ls=":",
                    lw=1.0,
                    ec="lime",
                    alpha=0.85,
                    label="SCExAO 23 λ/D",
                )
                ax.add_patch(c1)
                ax.add_patch(c2)
                if r == 0 and c == 2:
                    ax.legend(
                        loc="upper right",
                        fontsize=8,
                        facecolor="#10141c",
                        edgecolor="#556070",
                        labelcolor="white",
                        framealpha=0.85,
                    )

                if r == 0:
                    ax.set_title(slabel, fontsize=11.5, fontweight="bold")
                if c == 0:
                    ax.set_ylabel(f"{blabel}\nΔDec [arcsec]", fontsize=10.5)
                else:
                    ax.set_ylabel("ΔDec [arcsec]", fontsize=9.5)
                ax.set_xlabel("ΔRA [arcsec]", fontsize=9.5)

                exp_b = exp_fwhm_top.get(bkey) if skey == "raw" else None
                if isinstance(exp_b, dict) and "vk_mas" in exp_b and "kolm_mas" in exp_b:
                    txt = (
                        f"Strehl = {m['strehl_peak']*100:.1f}%\n"
                        f"FWHM = {m['fwhm_mas']:.1f} mas ({m['fwhm_ld']:.2f} λ/D)\n"
                        f"vK ∞-exp = {exp_b['vk_mas']:.0f} mas "
                        f"(Kolm {exp_b['kolm_mas']:.0f})\n"
                        f"EE(1.22 λ/D) = {m['ee_1p22ld']*100:.1f}%"
                    )
                else:
                    txt = (
                        f"Strehl = {m['strehl_peak']*100:.1f}%\n"
                        f"FWHM = {m['fwhm_mas']:.1f} mas ({m['fwhm_ld']:.2f} λ/D)\n"
                        f"EE(1.22 λ/D) = {m['ee_1p22ld']*100:.1f}%"
                    )
                ax.text(
                    0.03,
                    0.04,
                    txt,
                    transform=ax.transAxes,
                    fontsize=8.8,
                    color="white",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="none", alpha=0.68),
                )
            cbar = fig.colorbar(im_handle, ax=axes[r, :], shrink=0.88, pad=0.015)
            cbar.set_label("Strehl-Normalized Intensity", fontsize=10)

        fig.savefig(os.path.join(out_dir, "psf_comparison_2x3.png"), dpi=180)
        plt.close(fig)

    if _want_plot(1):
        fig2, axes2 = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=True)
        fig2.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO Azimuthal Radial PSF Profiles & "
            f"Encircled Energy ({phys_t_top:.1f} s)",
            fontsize=12.6,
            fontweight="bold",
        )
        curve_specs = [
            ("dl", "Diffraction-Limited (turb=0)", "black", "--", 1.5),
            ("raw", f"Uncorrected ({seeing_top:.2f}\" @ 0.50 µm, vK)", "#d62728", "-", 1.8),
            ("stg1", "After Stage 1 (AO3k, 1 kHz)", "#ff7f0e", "-", 2.0),
            ("final", "Final Stage 1+2+3 (AO3k+SCExAO, 2 kHz)", "#1f77b4", "-", 2.2),
        ]

        for col, (bkey, blabel, _) in enumerate(bands):
            ax_p = axes2[0, col]
            ax_e = axes2[1, col]
            ld_mas = data["psf_metrics"][bkey]["dl"]["ld_mas"]
            for skey, lab, color, ls, lw in curve_specs:
                m = data["psf_metrics"][bkey][skey]
                r_mas = np.asarray(m["rad_mas"])
                prof = np.clip(np.asarray(m["rad_prof"]), 1e-6, 1.2)
                ax_p.semilogy(
                    r_mas,
                    prof,
                    label=f"{lab} (SR={m['strehl_peak']*100:.1f}%)",
                    color=color,
                    ls=ls,
                    lw=lw,
                )
                if skey != "dl":
                    ax_e.plot(
                        m["ee_grid_mas"],
                        np.asarray(m["ee_grid_val"]) * 100.0,
                        label=f"{lab} (r50={m['ee50_radius_mas']:.0f} mas)",
                        color=color,
                        ls=ls,
                        lw=lw,
                    )
                else:
                    ax_e.plot(
                        m["ee_grid_mas"],
                        np.asarray(m["ee_grid_val"]) * 100.0,
                        label=lab,
                        color=color,
                        ls=ls,
                        lw=lw,
                    )

            ax_p.axvline(30.0 * ld_mas, color="teal", ls="--", lw=1.0, alpha=0.7, label="AO3k 30 λ/D")
            ax_p.axvline(23.0 * ld_mas, color="green", ls=":", lw=1.2, alpha=0.8, label="SCExAO 23 λ/D")
            ax_p.set_xlim(0.0, 750.0 if bkey == "vis" else 1500.0)
            ax_p.set_ylim(2e-5, 1.3)
            ax_p.grid(True, which="both", alpha=0.28)
            ax_p.set_title(f"{blabel} — Radial Intensity Profile", fontsize=11, fontweight="bold")
            ax_p.set_xlabel("Angular Separation [mas]")
            ax_p.set_ylabel("Azimuthal Mean Intensity [Strehl units]")
            ax_p.legend(fontsize=8.2, loc="upper right")

            ax_e.axvline(30.0 * ld_mas, color="teal", ls="--", lw=1.0, alpha=0.7)
            ax_e.axvline(23.0 * ld_mas, color="green", ls=":", lw=1.2, alpha=0.8)
            ax_e.set_xlim(0.0, 750.0 if bkey == "vis" else 1500.0)
            ax_e.set_ylim(0.0, 102.0)
            ax_e.grid(True, alpha=0.28)
            ax_e.set_title(f"{blabel} — Encircled Energy", fontsize=11, fontweight="bold")
            ax_e.set_xlabel("Aperture Radius [mas]")
            ax_e.set_ylabel("Encircled Energy [%]")
            ax_e.legend(fontsize=8.2, loc="lower right")

        fig2.savefig(os.path.join(out_dir, "psf_radial_profiles.png"), dpi=180)
        plt.close(fig2)

    wf_info = data.get("wavefront_metrics")
    if wf_info and os.path.exists(os.path.join(out_dir, "wf_pupil_mask.npy")):
        pup = np.load(os.path.join(out_dir, "wf_pupil_mask.npy"))
        pmask = pup > 0.5
        nwf_grid = pup.shape[0]
        pup_pix = 0.9375 * nwf_grid
        half_m = 0.5 * nwf_grid * (tel_d / pup_pix)
        ext_m = [-half_m, half_m, -half_m, half_m]
        wf_locs = [
            ("raw", "Before Stage 1\n(Entrance Pupil b_pup)"),
            ("stg1", "Between Stages 1 & 2\n(Post-AO3k b_post_stg1)"),
            ("final", "After Stage 2+3\n(Post-SCExAO b_post_stg2)"),
        ]

        cmap_div = matplotlib.colormaps["RdBu_r"].copy()
        cmap_div.set_bad("#141820")
        cmap_std = matplotlib.colormaps["inferno"].copy()
        cmap_std.set_bad("#141820")

        samples = wf_info.get("samples", [])
        nsamp = len(samples)
        if _want_plot(2) and nsamp > 0:
            cubes = {
                k: np.load(os.path.join(out_dir, f"wf_samples_{k}.npy"))
                for k, _ in wf_locs
            }
            vmax_cols = {}
            for k, _ in wf_locs:
                vals = np.abs(cubes[k][:, pmask])
                lim = float(np.percentile(vals, 99.3)) if vals.size else 100.0
                step = 100.0 if lim > 800.0 else (25.0 if lim > 250.0 else 10.0)
                vmax_cols[k] = max(step, np.ceil(lim / step) * step)

            fig3, axes3 = plt.subplots(
                nsamp,
                3,
                figsize=(13.6, 3.15 * nsamp + 1.2),
                constrained_layout=True,
            )
            if nsamp == 1:
                axes3 = axes3[None, :]
            fig3.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Instantaneous Pupil Wavefront Samples\n"
                f"(Piston-removed OPD [nm] across {pup_pix:.0f}-pix Subaru pupil, "
                f"{seeing_top:.2f}\" @ 0.50 µm, r₀={r0_top_cm:.1f} cm, {l0_top_lbl})",
                fontsize=12.6,
                fontweight="bold",
            )

            col_handles = {}
            for c, (k, clabel) in enumerate(wf_locs):
                vlim = vmax_cols[k]
                for r, sm in enumerate(samples):
                    ax = axes3[r, c]
                    wf_s = np.where(pmask, cubes[k][r], np.nan)
                    imh = ax.imshow(
                        wf_s,
                        origin="lower",
                        extent=ext_m,
                        cmap=cmap_div,
                        vmin=-vlim,
                        vmax=vlim,
                        interpolation="nearest",
                    )
                    col_handles[c] = imh
                    if r == 0:
                        ax.set_title(clabel, fontsize=11, fontweight="bold")
                    if c == 0:
                        ax.set_ylabel(
                            f"S{r + 1} (t = {sm['t_phys_s']:.2f} s)\ny [m]",
                            fontsize=10,
                            fontweight="bold",
                        )
                    else:
                        ax.set_ylabel("y [m]", fontsize=9)
                    if r == nsamp - 1:
                        ax.set_xlabel("x [m]", fontsize=9.5)
                    badge = (
                        f"RMS = {sm[k]['rms_nm']:6.1f} nm\n"
                        f"PTV = {sm[k]['ptv_nm']:6.0f} nm"
                    )
                    ax.text(
                        0.03,
                        0.04,
                        badge,
                        transform=ax.transAxes,
                        fontsize=8.5,
                        color="white",
                        family="monospace",
                        bbox=dict(
                            boxstyle="round,pad=0.25",
                            fc="black",
                            ec="none",
                            alpha=0.72,
                        ),
                    )
                cb = fig3.colorbar(
                    col_handles[c],
                    ax=axes3[:, c],
                    orientation="horizontal",
                    shrink=0.88,
                    pad=0.02,
                )
                cb.set_label(f"OPD [nm] (±{vlim:.0f} nm)", fontsize=9.5)

            fig3.savefig(os.path.join(out_dir, "wf_samples_5x3.png"), dpi=175)
            plt.close(fig3)

        if _want_plot(3):
            fig4, axes4 = plt.subplots(2, 3, figsize=(14.5, 9.2), constrained_layout=True)
            nfr = wf_info.get("n_frames", 0)
            t_rec = wf_info.get("phys_time_recorded_s", 0.0)
            fig4.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Wavefront Mean & Std Dev Maps "
                f"({t_rec:.1f} s, {nfr:,d} frames)\n"
                "(Row 1: Time-Averaged WF ⟨OPD⟩_t [nm] | Row 2: Temporal Std Dev std_t(OPD) [nm])",
                fontsize=12.8,
                fontweight="bold",
            )

            for c, (k, clabel) in enumerate(wf_locs):
                loc_m = wf_info["locations"][k]
                mean_arr = np.load(os.path.join(out_dir, f"wf_mean_{k}.npy"))
                std_arr = np.load(os.path.join(out_dir, f"wf_std_{k}.npy"))

                m_vals = np.abs(mean_arr[pmask])
                mlim = float(np.percentile(m_vals, 99.5)) if m_vals.size else 10.0
                mstep = 20.0 if mlim > 120.0 else (5.0 if mlim > 25.0 else 2.0)
                mvmax = max(mstep, np.ceil(mlim / mstep) * mstep)

                ax_m = axes4[0, c]
                im_m = ax_m.imshow(
                    np.where(pmask, mean_arr, np.nan),
                    origin="lower",
                    extent=ext_m,
                    cmap=cmap_div,
                    vmin=-mvmax,
                    vmax=mvmax,
                    interpolation="nearest",
                )
                ax_m.set_title(clabel, fontsize=11, fontweight="bold")
                ax_m.set_xlabel("x [m]", fontsize=9.5)
                ax_m.set_ylabel("Average WF ⟨OPD⟩_t\ny [m]" if c == 0 else "y [m]", fontsize=10)
                cb_m = fig4.colorbar(im_m, ax=ax_m, shrink=0.86, pad=0.02)
                cb_m.set_label("Mean OPD [nm]", fontsize=9)
                ax_m.text(
                    0.03,
                    0.04,
                    f"RMS(mean) = {loc_m['mean_map_rms_nm']:.1f} nm\n"
                    f"PTV(mean) = {loc_m['mean_map_ptv_nm']:.0f} nm",
                    transform=ax_m.transAxes,
                    fontsize=8.6,
                    color="white",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.72),
                )

                s_vals = std_arr[pmask]
                slim = float(np.percentile(s_vals, 99.5)) if s_vals.size else 50.0
                sstep = 100.0 if slim > 600.0 else (20.0 if slim > 150.0 else 10.0)
                svmax = max(sstep, np.ceil(slim / sstep) * sstep)

                ax_s = axes4[1, c]
                im_s = ax_s.imshow(
                    np.where(pmask, std_arr, np.nan),
                    origin="lower",
                    extent=ext_m,
                    cmap=cmap_std,
                    vmin=0.0,
                    vmax=svmax,
                    interpolation="nearest",
                )
                ax_s.set_xlabel("x [m]", fontsize=9.5)
                ax_s.set_ylabel(
                    "Std Dev std_t(OPD)\ny [m]" if c == 0 else "y [m]", fontsize=10
                )
                cb_s = fig4.colorbar(im_s, ax=ax_s, shrink=0.86, pad=0.02)
                cb_s.set_label("Std Dev OPD [nm]", fontsize=9)
                ax_s.text(
                    0.03,
                    0.04,
                    f"RMS(std) = {loc_m['std_map_rms_nm']:.1f} nm\n"
                    f"Med={loc_m['std_map_median_nm']:.0f}, P95={loc_m['std_map_p95_nm']:.0f} nm",
                    transform=ax_s.transAxes,
                    fontsize=8.5,
                    color="white",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.72),
                )

            fig4.savefig(os.path.join(out_dir, "wf_stats_2x3.png"), dpi=180)
            plt.close(fig4)

        samples = wf_info.get("samples", []) if wf_info else []
        nsamp = len(samples)
        wfs_ready = nsamp > 0 and os.path.exists(
            os.path.join(out_dir, "wfs_raw_stg1_samples.npy")
        )
        if _want_plot(4) and wfs_ready:
            wfs_cols = [
                (
                    "wfs_raw_stg1",
                    "Stage 1 AO3k Raw PyWFS\n(csim_wfs_nir, 1.22 µm 20% 2ch @ 1 kHz)",
                    "raw",
                ),
                (
                    "wfs_sig_stg1",
                    "Stage 1 AO3k Ref-Sub Signal\n(aol1_imWFS2, 160×160)",
                    "sig",
                ),
                (
                    "wfs_raw_stg2",
                    "Stage 2 SCExAO Raw PyWFS\n(csim_wfs_vis, 0.75 µm 20% 2ch @ 2 kHz)",
                    "raw",
                ),
                (
                    "wfs_sig_stg2",
                    "Stage 2 SCExAO Ref-Sub Signal\n(aol2_imWFS2, 120×120)",
                    "sig",
                ),
            ]
            wcubes = {
                ek: np.load(os.path.join(out_dir, f"{ek}_samples.npy"))
                for ek, _, _ in wfs_cols
            }
            fig5, axes5 = plt.subplots(
                nsamp,
                4,
                figsize=(16.2, 3.05 * nsamp + 1.3),
                constrained_layout=True,
            )
            if nsamp == 1:
                axes5 = axes5[None, :]
            fig5.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Instantaneous Pyramid WFS Frames\n"
                "(Raw Detector [ADU] & Reference-Subtracted Differential Signal "
                "at 5 Sampled Instants)",
                fontsize=13,
                fontweight="bold",
            )
            for c, (ek, clab, kind) in enumerate(wfs_cols):
                cube = wcubes[ek]
                if kind == "raw":
                    disp_cube = cube
                    vmin = float(np.nanpercentile(disp_cube, 1.0))
                    vmax = float(np.nanpercentile(disp_cube, 99.5))
                    if not np.isfinite(vmin):
                        vmin = 0.0
                    if not np.isfinite(vmax) or vmax <= vmin + 1.0e-6:
                        hi = float(np.nanmax(disp_cube))
                        vmax = hi if (np.isfinite(hi) and hi > vmin + 1.0e-6) else (vmin + 1.0)
                    cmap_w = "magma"
                    cblab = "Detector [ADU]"
                else:
                    abs_c = np.abs(cube)
                    nz = abs_c[abs_c > 0.0]
                    raw_lim = (
                        float(np.percentile(nz, 99.0))
                        if nz.size > 0
                        else float(np.percentile(abs_c, 99.0))
                    )
                    if not np.isfinite(raw_lim) or raw_lim <= 1.0e-12:
                        raw_lim = 1.0e-6
                    exp10 = int(np.floor(np.log10(raw_lim)))
                    scale_w = 10.0 ** (-exp10)
                    disp_cube = cube * scale_w
                    lim = max(0.1, raw_lim * scale_w)
                    vmin, vmax = -lim, lim
                    cmap_w = "RdBu_r"
                    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
                    cblab = f"Ref-Sub Signal [×10{str(exp10).translate(sup)} norm]"
                imh = None
                for r, sm in enumerate(samples):
                    ax = axes5[r, c]
                    imh = ax.imshow(
                        disp_cube[r],
                        origin="lower",
                        cmap=cmap_w,
                        vmin=vmin,
                        vmax=vmax,
                        interpolation="nearest",
                    )
                    if r == 0:
                        ax.set_title(clab, fontsize=10.5, fontweight="bold")
                    if c == 0:
                        ax.set_ylabel(
                            f"S{r + 1} (t = {sm['t_phys_s']:.2f} s)\ny [pix]",
                            fontsize=10,
                            fontweight="bold",
                        )
                    else:
                        ax.set_ylabel("y [pix]", fontsize=8.8)
                    if r == nsamp - 1:
                        ax.set_xlabel("x [pix]", fontsize=9)
                    ex = sm.get("extra", {}).get(ek, {})
                    if kind == "raw":
                        btxt = (
                            f"Max = {ex.get('max_adu', 0.0):6.0f} ADU\n"
                            f"Sum = {ex.get('sum_adu', 0.0)/1e3:5.0f} kADU"
                        )
                    else:
                        frm_f = cube[r].astype(np.float64)
                        rms_v = float(np.sqrt(np.mean(frm_f**2)))
                        ptv_v = float(np.max(frm_f) - np.min(frm_f))
                        rms_s = f"{rms_v:.2e}".replace("e-0", "e-").replace("e+0", "e+")
                        ptv_s = f"{ptv_v:.2e}".replace("e-0", "e-").replace("e+0", "e+")
                        btxt = f"RMS = {rms_s}\nPTV = {ptv_s}"
                    ax.text(
                        0.03,
                        0.04,
                        btxt,
                        transform=ax.transAxes,
                        fontsize=8.1,
                        color="white" if kind == "raw" else "black",
                        family="monospace",
                        bbox=dict(
                            boxstyle="round,pad=0.22",
                            fc="black" if kind == "raw" else "white",
                            ec="none",
                            alpha=0.72 if kind == "raw" else 0.78,
                        ),
                    )
                cb = fig5.colorbar(
                    imh,
                    ax=axes5[:, c],
                    orientation="horizontal",
                    shrink=0.88,
                    pad=0.02,
                )
                if kind == "sig":
                    cb.ax.xaxis.set_major_locator(MaxNLocator(5))
                cb.set_label(cblab, fontsize=9.2)
            fig5.savefig(os.path.join(out_dir, "wfs_samples_5x4.png"), dpi=175)
            plt.close(fig5)

        dm_ready = (
            nsamp > 0
            and os.path.exists(os.path.join(out_dir, "dm_cmd_stg1_samples.npy"))
            and os.path.exists(os.path.join(out_dir, "wf_pupil_mask.npy"))
        )
        if _want_plot(5) and dm_ready:
            dm_cols = [
                (
                    "dm_cmd_stg1",
                    "Stage 1 AO3k Actuator Cmd\n(dm01disp, 64×64, D=60 Stroke [µm])",
                    "cmd",
                ),
                (
                    "dm_opd_stg1",
                    "Stage 1 AO3k Pupil DM OPD\n(csim_dm01_opd, 256×256 [nm])",
                    "opd",
                ),
                (
                    "dm_cmd_stg2",
                    "Stage 2 SCExAO Actuator Cmd\n(dm02disp, 50×50, D=46 Stroke [µm])",
                    "cmd",
                ),
                (
                    "dm_opd_stg2",
                    "Stage 2 SCExAO Pupil DM OPD\n(csim_dm02_opd, 256×256 [nm])",
                    "opd",
                ),
            ]
            dcubes = {
                ek: np.load(os.path.join(out_dir, f"{ek}_samples.npy"))
                for ek, _, _ in dm_cols
            }
            fig6, axes6 = plt.subplots(
                nsamp,
                4,
                figsize=(16.2, 3.05 * nsamp + 1.3),
                constrained_layout=True,
            )
            if nsamp == 1:
                axes6 = axes6[None, :]
            fig6.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Instantaneous DM Actuator Commands & "
                "Pupil OPD Shapes\n"
                "(Mechanical Stroke [µm] & Piston-Removed Reflective OPD [nm] "
                "at 5 Sampled Instants)",
                fontsize=13,
                fontweight="bold",
            )
            for c, (ek, clab, kind) in enumerate(dm_cols):
                cube = dcubes[ek]
                if kind == "cmd":
                    lim = max(0.05, float(np.percentile(np.abs(cube), 99.5)))
                    vlim = np.ceil(lim * 20.0) / 20.0
                    cblab = f"Stroke [µm] (±{vlim:.2f} µm)"
                else:
                    vals = np.abs(cube[:, pmask])
                    lim = max(10.0, float(np.percentile(vals, 99.3)))
                    step = 100.0 if lim > 800.0 else (25.0 if lim > 200.0 else 10.0)
                    vlim = max(step, np.ceil(lim / step) * step)
                    cblab = f"DM OPD [nm] (±{vlim:.0f} nm)"
                imh = None
                for r, sm in enumerate(samples):
                    ax = axes6[r, c]
                    ex = sm.get("extra", {}).get(ek, {})
                    if kind == "cmd":
                        imh = ax.imshow(
                            cube[r],
                            origin="lower",
                            cmap="RdBu_r",
                            vmin=-vlim,
                            vmax=vlim,
                            interpolation="nearest",
                        )
                        ylab = "act y"
                        xlab = "act x"
                        btxt = (
                            f"RMS = {ex.get('rms_um', 0.0):.3f} µm\n"
                            f"PTV = {ex.get('ptv_um', 0.0):.2f} µm"
                        )
                        tc, fc, al = "black", "white", 0.78
                    else:
                        imh = ax.imshow(
                            np.where(pmask, cube[r], np.nan),
                            origin="lower",
                            extent=ext_m,
                            cmap=cmap_div,
                            vmin=-vlim,
                            vmax=vlim,
                            interpolation="nearest",
                        )
                        ylab = "y [m]"
                        xlab = "x [m]"
                        btxt = (
                            f"RMS = {ex.get('rms_nm', 0.0):6.1f} nm\n"
                            f"PTV = {ex.get('ptv_nm', 0.0):6.0f} nm"
                        )
                        tc, fc, al = "white", "black", 0.72
                    if r == 0:
                        ax.set_title(clab, fontsize=10.5, fontweight="bold")
                    if c == 0:
                        ax.set_ylabel(
                            f"S{r + 1} (t = {sm['t_phys_s']:.2f} s)\n{ylab}",
                            fontsize=10,
                            fontweight="bold",
                        )
                    else:
                        ax.set_ylabel(ylab, fontsize=8.8)
                    if r == nsamp - 1:
                        ax.set_xlabel(xlab, fontsize=9)
                    ax.text(
                        0.03,
                        0.04,
                        btxt,
                        transform=ax.transAxes,
                        fontsize=8.1,
                        color=tc,
                        family="monospace",
                        bbox=dict(
                            boxstyle="round,pad=0.22", fc=fc, ec="none", alpha=al
                        ),
                    )
                cb = fig6.colorbar(
                    imh,
                    ax=axes6[:, c],
                    orientation="horizontal",
                    shrink=0.88,
                    pad=0.02,
                )
                cb.locator = MaxNLocator(nbins=5)
                cb.update_ticks()
                cb.set_label(cblab, fontsize=9.2)
            fig6.savefig(os.path.join(out_dir, "dm_samples_5x4.png"), dpi=175)
            plt.close(fig6)

        psf_inst_stages = [
            ("raw", "Before Stage 1\n(Uncorrected Entrance Pupil)"),
            ("stg1", "Between Stages 1 & 2\n(After AO3k 1 kHz NIR PyWFS)"),
            ("final", "After Stage 2\n(Final AO3k + SCExAO 2 kHz)"),
        ]
        for _bi, (bkey, blabel, half_fov_arcsec) in enumerate(bands):
            if not _want_plot(6 + _bi):
                continue
            sr_check = os.path.join(out_dir, f"psf_inst_{bkey}_final_sr.npy")
            if nsamp == 0 or not os.path.exists(sr_check):
                continue
            pcubes = {
                sk: np.load(os.path.join(out_dir, f"psf_inst_{bkey}_{sk}_sr.npy"))
                for sk, _ in psf_inst_stages
            }
            m_ref = data["psf_metrics"][bkey]["final"]
            pix_arcsec = m_ref["pixscale_mas"] / 1000.0
            ld_arcsec = m_ref["ld_mas"] / 1000.0
            c0 = pcubes["final"].shape[-1] // 2
            hw = min(c0, int(round(half_fov_arcsec / pix_arcsec)))
            ext_p = [
                -hw * pix_arcsec,
                hw * pix_arcsec,
                -hw * pix_arcsec,
                hw * pix_arcsec,
            ]

            figp, axesp = plt.subplots(
                nsamp,
                3,
                figsize=(13.8, 3.15 * nsamp + 1.3),
                constrained_layout=True,
            )
            if nsamp == 1:
                axesp = axesp[None, :]
            figp.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Instantaneous {blabel} PSFs (10 ms Exposures)\n"
                "(Detector Speckle Snapshots Normalized to Strehl Intensity Units, "
                f"{seeing_top:.2f}\" @ 0.50 µm, {l0_top_lbl})",
                fontsize=12.6,
                fontweight="bold",
            )
            imh_p = None
            for c, (sk, slab) in enumerate(psf_inst_stages):
                for r, sm in enumerate(samples):
                    ax = axesp[r, c]
                    sub = np.clip(
                        pcubes[sk][r, c0 - hw : c0 + hw, c0 - hw : c0 + hw],
                        1e-7,
                        1.0,
                    )
                    imh_p = ax.imshow(
                        sub,
                        origin="lower",
                        extent=ext_p,
                        cmap="inferno",
                        norm=LogNorm(vmin=1e-6, vmax=1e-1),
                        interpolation="nearest",
                    )
                    c1 = Circle(
                        (0.0, 0.0),
                        30.0 * ld_arcsec,
                        fill=False,
                        ls="--",
                        lw=0.85,
                        ec="cyan",
                        alpha=0.72,
                        label="AO3k 30 λ/D",
                    )
                    c2 = Circle(
                        (0.0, 0.0),
                        23.0 * ld_arcsec,
                        fill=False,
                        ls=":",
                        lw=0.95,
                        ec="lime",
                        alpha=0.82,
                        label="SCExAO 23 λ/D",
                    )
                    ax.add_patch(c1)
                    ax.add_patch(c2)
                    if r == 0 and c == 2:
                        ax.legend(
                            loc="upper right",
                            fontsize=8,
                            facecolor="#10141c",
                            edgecolor="#556070",
                            labelcolor="white",
                            framealpha=0.85,
                        )
                    if r == 0:
                        ax.set_title(slab, fontsize=11, fontweight="bold")
                    if c == 0:
                        ax.set_ylabel(
                            f"S{r + 1} (t = {sm['t_phys_s']:.2f} s)\nΔDec [\"]",
                            fontsize=10,
                            fontweight="bold",
                        )
                    else:
                        ax.set_ylabel("ΔDec [\"]", fontsize=9)
                    if r == nsamp - 1:
                        ax.set_xlabel("ΔRA [\"]", fontsize=9.5)
                    pm = sm.get("inst_psf", {}).get(bkey, {}).get(sk, {})
                    ptxt = (
                        f"Inst SR = {pm.get('strehl_peak', 0.0)*100:5.1f}%\n"
                        f"r50 = {pm.get('ee50_radius_mas', 0.0):5.0f} mas"
                    )
                    ax.text(
                        0.03,
                        0.04,
                        ptxt,
                        transform=ax.transAxes,
                        fontsize=8.4,
                        color="white",
                        family="monospace",
                        bbox=dict(
                            boxstyle="round,pad=0.25",
                            fc="black",
                            ec="none",
                            alpha=0.70,
                        ),
                    )
                cb_p = figp.colorbar(
                    imh_p,
                    ax=axesp[:, c],
                    orientation="horizontal",
                    shrink=0.88,
                    pad=0.02,
                )
                cb_p.set_label("Strehl-Normalized Intensity", fontsize=9.2)
            figp.savefig(
                os.path.join(out_dir, f"psf_inst_{bkey}_5x3.png"), dpi=175
            )
            plt.close(figp)

    lp1 = data.get("loops", {}).get("stage1_ao3k", {})
    lp2 = data.get("loops", {}).get("stage2_scexao", {})
    lp3 = data.get("loops", {}).get("stage3_llowfs", {})
    if _want_plot(8) and lp1.get("mgain_curve") and lp2.get("mgain_curve"):
        loop_specs = [
            (
                lp1,
                "Stage 1 — AO3k (64×64 DM D=60, 160×160 NIR PyWFS @ 1 kHz)",
                "#ff7f0e",
            ),
            (
                lp2,
                "Stage 2 — SCExAO (50×50 DM D=46, 120×120 Vis PyWFS @ 2 kHz)",
                "#1f77b4",
            ),
        ]
        if lp3.get("mgain_curve"):
            loop_specs.append(
                (
                    lp3,
                    "Stage 3 — LLOWFS (dm02 ZPO, 64×64 Lyot-Refl @ 500 Hz)",
                    "#059669",
                )
            )
        nc_g = len(loop_specs)
        figg, axesg = plt.subplots(
            1, nc_g, figsize=(6.7 * nc_g + 0.3, 4.9), constrained_layout=True
        )
        mopt_on = bool((lp1.get("modalopt") or {}).get("enabled"))
        if mopt_on:
            m_bm = (lp1.get("modalopt") or {}).get("pf_blend_mode", "parallel")
            figg.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Coordinated Online ModalOpt "
                f"(PF.mode={m_bm})\n"
                "(Jointly Autotuned Integrator Gain mgain[m], Leak mmult[m], "
                "& Predictive Mix mPFmix[m])",
                fontsize=12.0,
                fontweight="bold",
            )
        else:
            figg.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Applied Per-Mode Integrator Gains "
                "(mgain = loopgain × mgainfact)\n"
                f"(Power-Law Rolloff α = {lp1.get('mgain_alpha', 0.8):.2f}, "
                f"Floor = {lp1.get('mgain_floor', 0.10):.2f}, "
                f"Tip/Tilt Factor = {lp1.get('mgain_tt_factor', 1.0):.2f}, "
                f"Leak Mult = {lp1.get('mult', 0.98):.2f})",
                fontsize=12.2,
                fontweight="bold",
            )
        for col, (lp, title, col_g) in enumerate(loop_specs):
            ax = axesg[col]
            mg = np.asarray(lp["mgain_curve"])
            m_idx = np.arange(len(mg))
            lp_mopt = bool((lp.get("modalopt") or {}).get("enabled"))
            l1 = ax.plot(
                m_idx,
                mg,
                color=col_g,
                lw=1.8 if lp_mopt else 2.2,
                zorder=4,
                label=f"Modal Gain mgain[m] (N={len(mg)})",
            )
            if len(mg) >= 2:
                ax.scatter(
                    [0, 1],
                    mg[:2],
                    color="#d62728",
                    s=36,
                    zorder=5,
                    label=f"Tip/Tilt (m=0,1): g={mg[0]:.3f}",
                )
            lines = list(l1)
            mm_c = lp.get("mmult_curve")
            mpf_c = lp.get("mpfmix_curve")
            if lp_mopt and mpf_c and len(mpf_c) == len(mg):
                l_mu = ax.plot(
                    m_idx,
                    np.asarray(mpf_c),
                    color="#7c3aed",
                    lw=1.35,
                    alpha=0.80,
                    zorder=3,
                    label=f"PF Mix mPFmix[m] (med={np.median(mpf_c):.2f})",
                )
                lines.extend(l_mu)
            if lp_mopt and mm_c and len(mm_c) == len(mg):
                l_a = ax.plot(
                    m_idx,
                    np.asarray(mm_c),
                    color="#059669",
                    ls=":",
                    lw=1.8,
                    alpha=0.90,
                    label=f"Leak Mult mmult[m] (med={np.median(mm_c):.3f})",
                )
                lines.extend(l_a)
            ax.set_title(title, fontsize=10.6, fontweight="bold")
            ax.set_xlabel("Controlled Mode Index m (Low → High Spatial Frequency)")
            if lp_mopt:
                ax.set_ylabel("mgain[m] / mPFmix[m] / mmult[m]", color=col_g)
                ax.set_ylim(0.0, 1.06)
            else:
                ax.set_ylabel("Effective Integrator Gain mgain[m]", color=col_g)
                ax.set_ylim(0.0, max(0.48, float(np.max(mg)) * 1.35))
            ax.set_xlim(-1, len(mg) + 1)
            ax.grid(True, alpha=0.30)

            rgrad = lp.get("mode_rel_grad")
            _txt_ax = ax
            if rgrad and len(rgrad) == len(mg):
                ax_r = ax.twinx()
                _txt_ax = ax_r
                l2 = ax_r.plot(
                    m_idx,
                    rgrad,
                    color="#4d5666",
                    ls="--",
                    lw=1.3,
                    alpha=0.65,
                    label="DM Spatial Gradient ‖∇φ_m‖/‖φ_m‖",
                )
                ax_r.set_ylabel("Relative DM Spatial Gradient", color="#4d5666")
                ax_r.set_ylim(0.0, float(np.max(rgrad)) * 1.36)
                lines.extend(l2)

            g_med = float(np.median(mg))
            g_min = float(np.min(mg))
            if lp_mopt and mm_c and mpf_c:
                txt_lines = [
                    f"TT Gain (m=0,1) : {mg[0]:.3f}",
                    f"Median Gain g   : {g_med:.3f}",
                    f"Median Leak α   : {float(np.median(mm_c)):.4f}",
                    f"Median PF Mix μ : {float(np.median(mpf_c)):.3f}",
                ]
                if lp.get("mopt_geff_median") is not None:
                    txt_lines.append(
                        f"Eff Gain g_eff  : {float(lp['mopt_geff_median']):.3f}"
                    )
                if lp.get("mopt_bw_median_hz") is not None:
                    txt_lines.append(
                        f"0-dB BW f_0dB   : {float(lp['mopt_bw_median_hz']):.1f} Hz"
                    )
                if lp.get("mopt_dcuncorr_median") is not None:
                    txt_lines.append(
                        f"DC Uncorr |S(0)|: {float(lp['mopt_dcuncorr_median'])*100:.1f}%"
                    )
                txt_g = "\n".join(txt_lines)
            else:
                txt_g = (
                    f"Modes 0..1 (TT) : {mg[0]:.3f}\n"
                    f"Median Gain     : {g_med:.3f}\n"
                    f"Highest Mode    : {g_min:.3f}"
                )
            if lp_mopt and mm_c and mpf_c:
                _txt_ax.text(
                    0.975,
                    0.74,
                    txt_g,
                    transform=_txt_ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8.0,
                    family="monospace",
                    zorder=12,
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        fc="white",
                        ec="#ccd2dc",
                        alpha=0.95,
                    ),
                )
            else:
                _txt_ax.text(
                    0.04,
                    0.06,
                    txt_g,
                    transform=_txt_ax.transAxes,
                    fontsize=8.5,
                    family="monospace",
                    zorder=12,
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        fc="white",
                        ec="#ccd2dc",
                        alpha=0.95,
                    ),
                )
            labs = [ln.get_label() for ln in lines]
            _txt_ax.legend(lines, labs, loc="upper right", fontsize=8.0)

        figg.savefig(os.path.join(out_dir, "modal_gains_1x2.png"), dpi=180)
        plt.close(figg)

    if _want_plot(8):
        _diag_stages = []
        _cd_meta = {}
        _cdm_path = os.path.join(out_dir, "mopt_ctrl_diag_meta.json")
        if os.path.isfile(_cdm_path):
            try:
                with open(_cdm_path, "r", encoding="utf-8") as _fh:
                    _cd_meta = json.load(_fh)
            except Exception:
                _cd_meta = {}
        for _sn, _slbl, _sfs in (
            (1, "Stage 1 — AO3k (1.0 kHz NIR PyWFS)", 1000.0),
            (2, "Stage 2 — SCExAO (2.0 kHz Vis PyWFS)", 2000.0),
        ):
            _p_ge = os.path.join(out_dir, f"aol{_sn}_mopt_geff_hist.fits")
            _p_bw = os.path.join(out_dir, f"aol{_sn}_mopt_bw_hist.fits")
            _p_dc = os.path.join(out_dir, f"aol{_sn}_mopt_dcuncorr_hist.fits")
            if os.path.isfile(_p_ge) and os.path.isfile(_p_bw) and os.path.isfile(_p_dc):
                try:
                    _c_ge = np.asarray(fits.getdata(_p_ge), dtype=np.float64)
                    _c_bw = np.asarray(fits.getdata(_p_bw), dtype=np.float64)
                    _c_dc = np.asarray(fits.getdata(_p_dc), dtype=np.float64)
                    if _c_ge.ndim == 2 and _c_ge.shape[0] >= 1 and _c_ge.shape[1] >= 1:
                        _sm = (_cd_meta.get("stages") or {}).get(f"stage{_sn}", {})
                        _diag_stages.append(
                            (_sn, _slbl, float(_sm.get("fs_hz", _sfs)), _c_ge, _c_bw, _c_dc, _sm)
                        )
                except Exception:
                    pass
        if _diag_stages:
            _reg_segs = []
            _rs_path = os.path.join(out_dir, "regime_schedule.json")
            if os.path.isfile(_rs_path):
                try:
                    with open(_rs_path, "r", encoding="utf-8") as _fh:
                        _rs_d = json.load(_fh)
                    _reg_segs = [
                        sg for sg in (_rs_d.get("science_segments") or [])
                        if isinstance(sg, dict)
                    ]
                except Exception:
                    _reg_segs = []
            _nc_d = len(_diag_stages)
            _figd, _axesd = plt.subplots(
                3,
                _nc_d,
                figsize=(7.2 * _nc_d + 0.6, 10.6),
                constrained_layout=True,
                squeeze=False,
            )
            _m_bm = (lp1.get("modalopt") or {}).get("pf_blend_mode", "parallel")
            _t_end_d = float(_cd_meta.get("phys_time_s") or phys_t_top)
            _figd.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Combined Control Loop Dynamics "
                f"(Integrator + Predictive Filter, PF.mode={_m_bm})\n"
                "(Time × Mode Maps of Effective Gain g_eff, 0-dB Temporal Bandwidth f_0dB, "
                "& Asymptotic Leak DC Uncorrected Fraction |S(0)|)",
                fontsize=11.6,
                fontweight="bold",
            )

            def _resample_time_map(cube_2d, t_vec, t_max):
                n_fr, n_m = cube_2d.shape
                if n_fr <= 1:
                    return np.repeat(cube_2d.T, 2, axis=1)
                if t_vec is not None and len(t_vec) == n_fr:
                    tv = np.asarray(t_vec, dtype=np.float64)
                    if np.all(np.isfinite(tv)) and tv[-1] > tv[0] + 1e-6:
                        n_grid = max(n_fr, 240)
                        tg = np.linspace(0.0, max(t_max, float(tv[-1])), n_grid)
                        idx = np.clip(np.searchsorted(tv, tg, side="right") - 1, 0, n_fr - 1)
                        return cube_2d[idx, :].T
                return cube_2d.T

            for _col, (_sn, _slbl, _sfs, _c_ge, _c_bw, _c_dc, _sm) in enumerate(_diag_stages):
                _tv = _sm.get("t_phys_s")
                _nm = _c_ge.shape[1]
                _nfr = _c_ge.shape[0]
                _nlo = min(20, _nm)
                _m_ge = _resample_time_map(_c_ge, _tv, _t_end_d)
                _m_bw = _resample_time_map(_c_bw, _tv, _t_end_d)
                _m_dc = _resample_time_map(_c_dc * 100.0, _tv, _t_end_d)

                _vge_hi = float(np.nanpercentile(_c_ge, 99.5))
                _vge_max = max(0.8, min(2.0, math.ceil(_vge_hi * 10.0) / 10.0))
                _vbw_hi = float(np.nanpercentile(_c_bw, 99.5))
                _vbw_max = max(50.0, math.ceil((_vbw_hi * 1.05) / 10.0) * 10.0)
                _vdc_hi = float(np.nanpercentile(_c_dc * 100.0, 99.0))
                _vdc_max = min(100.0, max(30.0, math.ceil((_vdc_hi * 1.08) / 5.0) * 5.0))

                _rows_spec = [
                    (
                        _m_ge,
                        _c_ge,
                        "viridis",
                        0.0,
                        _vge_max,
                        "g_eff [unitless]",
                        "Effective Loop Gain g_eff (Int + PF lag-0)",
                        lambda v: f"{v:.2f}",
                    ),
                    (
                        _m_bw,
                        _c_bw,
                        "magma",
                        0.0,
                        _vbw_max,
                        "f_0dB [Hz]",
                        "0-dB Rejection Bandwidth f_0dB [Hz] (|S|=1)",
                        lambda v: f"{v:.1f} Hz",
                    ),
                    (
                        _m_dc,
                        _c_dc * 100.0,
                        "inferno",
                        0.0,
                        _vdc_max,
                        "DC Uncorr. |S(0)| [%]",
                        "Asymptotic Leak DC Uncorrected Fraction |S(0)| [%]",
                        lambda v: f"{v:.1f}%",
                    ),
                ]
                for _r, (_mat, _raw_c, _cmap, _vmin, _vmax, _cblbl, _rtit, _fmt) in enumerate(
                    _rows_spec
                ):
                    _ax = _axesd[_r, _col]
                    _im = _ax.imshow(
                        _mat,
                        origin="lower",
                        aspect="auto",
                        extent=[0.0, _t_end_d, -0.5, _nm - 0.5],
                        cmap=_cmap,
                        vmin=_vmin,
                        vmax=_vmax,
                        interpolation="nearest",
                    )
                    for _sg in _reg_segs:
                        _ts0 = float(_sg.get("t_start_s", 0.0))
                        _ts1 = float(_sg.get("t_end_s", _t_end_d))
                        if 0.1 < _ts0 < _t_end_d - 0.1:
                            _ax.axvline(
                                _ts0,
                                color="cyan",
                                ls="--",
                                lw=1.05,
                                alpha=0.82,
                            )
                        if _r == 0 and _ts1 > _ts0 + 0.5:
                            _xm = 0.5 * (max(_ts0, 0.0) + min(_ts1, _t_end_d))
                            _ax.text(
                                _xm,
                                _nm * 0.96,
                                str(_sg.get("id", "")),
                                ha="center",
                                va="top",
                                fontsize=8.0,
                                fontweight="bold",
                                color="white",
                                bbox=dict(
                                    boxstyle="round,pad=0.16",
                                    fc="#0f172a",
                                    ec="cyan",
                                    alpha=0.72,
                                ),
                            )
                    if _r == 0:
                        _ax.set_title(
                            f"{_slbl} (N={_nm} modes, {_nfr} updates)\n{_rtit}",
                            fontsize=10.0,
                            fontweight="bold",
                        )
                    else:
                        _ax.set_title(_rtit, fontsize=9.8, fontweight="bold")
                    if _col == 0:
                        _ax.set_ylabel("Controlled Mode Index m", fontsize=9.4)
                    else:
                        _ax.set_ylabel("Mode Index m", fontsize=9.0)
                    if _r == 2:
                        _ax.set_xlabel("Physical Science Time t [s]", fontsize=9.6)
                    _med_lo = float(np.nanmedian(_raw_c[:, :_nlo]))
                    _med_all = float(np.nanmedian(_raw_c))
                    _med_hi = (
                        float(np.nanmedian(_raw_c[:, _nlo:])) if _nm > _nlo else _med_all
                    )
                    _stat_txt = (
                        f"Lo(0..{_nlo-1}): {_fmt(_med_lo)}\n"
                        f"Median   : {_fmt(_med_all)}\n"
                        f"Hi({_nlo}+)  : {_fmt(_med_hi)}"
                    )
                    _ax.text(
                        0.985,
                        0.79 if (_r == 0 and _reg_segs) else 0.95,
                        _stat_txt,
                        transform=_ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=7.9,
                        family="monospace",
                        color="white",
                        bbox=dict(
                            boxstyle="round,pad=0.28",
                            fc="#0f172a",
                            ec="#94a3b8",
                            alpha=0.82,
                        ),
                    )
                    _cb = _figd.colorbar(_im, ax=_ax, pad=0.018, aspect=26)
                    _cb.set_label(_cblbl, fontsize=8.6)
            _figd.savefig(os.path.join(out_dir, "modal_ctrl_dynamics_3x2.png"), dpi=180)
            plt.close(_figd)

    if _want_plot(9) and lp1.get("mlat") and lp2.get("mlat"):
        mlat_specs = [
            (
                lp1["mlat"],
                "Stage 1 — AO3k (64×64 DM → 160×160 NIR PyWFS, 1.0 kHz)",
                "#ff7f0e",
            ),
            (
                lp2["mlat"],
                "Stage 2 — SCExAO (50×50 DM → 120×120 Vis PyWFS, 2.0 kHz)",
                "#1f77b4",
            ),
        ]
        if lp3.get("mlat"):
            mlat_specs.append(
                (
                    lp3["mlat"],
                    "Stage 3 — LLOWFS (dm02 ZPO → 64×64 Lyot-Refl, 0.5 kHz)",
                    "#059669",
                )
            )
        nc_l = len(mlat_specs)
        figl, axesl = plt.subplots(
            1, nc_l, figsize=(6.8 * nc_l + 0.3, 5.2), constrained_layout=True
        )
        figl.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — Hardware Latency Calibration "
            "(CACAO mlat → measlinresp Timing)\n"
            "(Sub-Frame Randomized DM Step Pokes vs Frame-to-Frame WFS "
            "Differential Response)",
            fontsize=12.2,
            fontweight="bold",
        )
        for col, (ml, title, col_m) in enumerate(mlat_specs):
            ax = axesl[col]
            xr = np.asarray(ml["dt_raw_fr"], dtype=float)
            yr = np.asarray(ml["val_raw"], dtype=float) * 1.0e4
            xm = np.asarray(ml["dt_med_fr"], dtype=float)
            ym = np.asarray(ml["val_med"], dtype=float) * 1.0e4
            fit = ml["fit"]
            xg = np.linspace(-1.6, 6.4, 400)
            yg = (
                fit["base_fit"]
                + fit["amp_fit"]
                * np.exp(-0.5 * ((xg - fit["tau_fit_fr"]) / fit["sigma_fit_fr"]) ** 2)
            ) * 1.0e4

            ax.axvline(0.0, color="#6b7280", ls=":", lw=1.2, label="DM Poke Sent (Δt = 0)")
            ax.scatter(
                xr,
                yr,
                s=17,
                color=col_m,
                alpha=0.36,
                edgecolors="none",
                label=f"Raw Sub-Frame Diffs (N={ml['n_points']})",
            )
            ax.plot(
                xm,
                ym,
                color=col_m,
                lw=2.3,
                label="CACAO mlat Sliding-Window Curve",
            )
            ax.plot(
                xg,
                yg,
                color="#111827",
                ls="--",
                lw=1.9,
                label=(
                    f"Gaussian Fit: τ={fit['tau_fit_fr']:.3f}±{fit['tau_err_fr']:.3f} fr "
                    f"(R²={fit['r2']:.2f})"
                ),
            )
            lat_fr = ml["latency_fr"]
            pk_y = ml["peak_val"] * 1.0e4
            ax.axvline(
                lat_fr,
                color="#d62728",
                ls="-.",
                lw=1.7,
                label=f"mlat Peak: {lat_fr:.3f} fr ({ml['latency_phys_ms']:.2f} ms)",
            )
            ax.scatter([lat_fr], [pk_y], color="#d62728", marker="*", s=115, zorder=6)

            ymax = max(float(np.max(yr)), float(np.max(yg)), pk_y) * 1.38
            ax.set_xlim(-1.5, 6.2)
            ax.set_ylim(0.0, max(ymax, 0.1))
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Time Offset Δt from DM Poke [WFS Frames]")
            ax.set_ylabel("WFS Frame-to-Frame Diff RMS [×10⁻⁴]")
            ax.grid(True, alpha=0.30)

            t_fr_ms = ml["phys_frame_ms"]
            secax = ax.secondary_xaxis(
                "top",
                functions=(
                    lambda f, s=t_fr_ms: f * s,
                    lambda ms, s=t_fr_ms: ms / s,
                ),
            )
            secax.set_xlabel(
                f"Simulated Physical Delay [ms] (1 fr = {t_fr_ms:.2f} ms)",
                fontsize=8.8,
            )

            txt_m = (
                f"mlat WFSfrequ : {ml['wall_fps_hz']:6.2f} Hz (wall)\n"
                f"mlat latency  : {lat_fr:6.3f} fr ({ml['latency_phys_ms']:.2f} ms)\n"
                f"Gauss τ / FWHM: {fit['tau_fit_fr']:6.3f} / {fit['fwhm_fit_fr']:.2f} fr\n"
                f"RM poke shift : RMdelayfr={ml['rm_delay_fr']} fr "
                f"(+{ml['rm_subframe_wait_fr']:.2f} fr)"
            )
            _box_on_left = lat_fr > 2.35
            ax.text(
                0.03 if _box_on_left else 0.97,
                0.57 if pk_y < 0.52 * max(ymax, 0.1) else 0.40,
                txt_m,
                transform=ax.transAxes,
                ha="left" if _box_on_left else "right",
                va="top",
                fontsize=7.8,
                family="monospace",
                bbox=dict(
                    boxstyle="round,pad=0.32",
                    fc="white",
                    ec="#ccd2dc",
                    alpha=0.92,
                ),
            )
            ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

        figl.savefig(os.path.join(out_dir, "mlat_latency_1x2.png"), dpi=180)
        plt.close(figl)

    srm_rows = []
    if _want_plot(10):
        for _snum, _lp_s, _rlabel, _col_s in (
            (1, lp1, "Stage 1 — AO3k (1 kHz NIR)", "#ff7f0e"),
            (2, lp2, "Stage 2 — SCExAO (2 kHz Vis)", "#1f77b4"),
            (3, lp3, "Stage 3 — LLOWFS (500 Hz Z2..Z15)", "#059669"),
        ):
            if isinstance(_lp_s, dict) and _lp_s.get("selfrm"):
                srm_rows.append((_snum, _lp_s["selfrm"], _rlabel, _col_s))
    if srm_rows:
        nr_s = len(srm_rows)
        figs, axess = plt.subplots(
            nr_s, 4, figsize=(18.4, 4.25 * nr_s + 0.55), constrained_layout=True
        )
        axess = np.atleast_2d(axess)
        figs.get_layout_engine().set(w_pad=0.14, h_pad=0.08, wspace=0.06)
        figs.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — Modal Self-Response Matrix (selfRM): "
            f"Zero-Turbulence Calibration vs On-Sky Closed Loop ({seeing_top:.2f}\" @ 0.50 µm)\n"
            "(2D Modal Interaction Matrices, WFS Optical Gain g_opt(m), "
            "and Closed-Loop Temporal Step Rejection)",
            fontsize=12.4,
            fontweight="bold",
        )
        for r, (snum, sr, rlabel, col_s) in enumerate(srm_rows):
            m_cal = np.load(os.path.join(out_dir, f"srm_cal_stg{snum}.npy"))
            m_sky = np.load(os.path.join(out_dir, f"srm_sky_stg{snum}.npy"))
            mcnt = sr["n_modes_probed"]

            ax0 = axess[r, 0]
            im0 = ax0.imshow(
                m_cal.T,
                origin="lower",
                cmap="RdBu_r",
                vmin=-1.05,
                vmax=1.05,
                aspect="equal",
            )
            if r == 0:
                ax0.set_title("Calibration selfRM (turb = 0, OL)", fontsize=10.5, fontweight="bold")
            ax0.set_ylabel(f"{rlabel}\nSensed WFS Mode Index", fontsize=9.0, fontweight="bold")
            if r == nr_s - 1:
                ax0.set_xlabel("Poked DM Mode Index")
            ax0.text(
                0.04,
                0.05,
                f"z={sr['z_cal_slice']} (N={mcnt})\n"
                f"Diag = {sr['cal_diag_mean']:.3f}±{sr['cal_diag_std']:.3f}\n"
                f"OffRMS = {sr['cal_offdiag_rms']:.4f}",
                transform=ax0.transAxes,
                fontsize=8.0,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccd2dc", alpha=0.90),
            )

            ax1 = axess[r, 1]
            im1 = ax1.imshow(
                m_sky.T,
                origin="lower",
                cmap="RdBu_r",
                vmin=-1.05,
                vmax=1.05,
                aspect="equal",
            )
            if r == 0:
                ax1.set_title(
                    f"On-Sky selfRM ({seeing_top:.2f}\" @ 0.50 µm, CL)",
                    fontsize=10.5,
                    fontweight="bold",
                )
            ax1.set_ylabel("Sensed WFS Mode Index", fontsize=8.8)
            if r == nr_s - 1:
                ax1.set_xlabel("Poked DM Mode Index")
            ax1.text(
                0.04,
                0.05,
                f"z={sr['z_sky_slice']} (N={mcnt})\n"
                f"Mean g_opt = {sr['sky_og_mean']:.3f}\n"
                f"OffRMS     = {sr['sky_offdiag_rms']:.4f}",
                transform=ax1.transAxes,
                fontsize=8.0,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccd2dc", alpha=0.90),
            )
            cb = figs.colorbar(im1, ax=[ax0, ax1], fraction=0.030, pad=0.025)
            cb.set_label("Modal WFS / DM Poke", fontsize=8.5, labelpad=6)

            ax2 = axess[r, 2]
            midx = np.arange(mcnt)
            cdiag = np.asarray(sr["cal_diag"], dtype=float)
            sdiag = np.asarray(sr["sky_diag"], dtype=float)
            ssmo = np.asarray(sr["sky_diag_smooth"], dtype=float)
            ax2.plot(
                midx,
                cdiag,
                color="#374151",
                ls="--",
                lw=1.6,
                label=f"Calib (turb=0): {sr['cal_diag_mean']:.3f}",
            )
            ax2.scatter(
                midx,
                sdiag,
                s=14 if mcnt <= 30 else 11,
                color=col_s,
                alpha=0.35 if mcnt <= 30 else 0.28,
                edgecolors="none",
                label="On-Sky Per-Mode Diag",
            )
            ax2.plot(
                midx,
                ssmo,
                color=col_s,
                lw=2.3,
                label=f"On-Sky Smooth Diag (mean={sr['sky_og_mean']:.2f})",
            )
            if sr.get("og_ratio_smooth"):
                ax2.plot(
                    midx,
                    np.asarray(sr["og_ratio_smooth"], dtype=float),
                    color="#7c3aed",
                    ls="-.",
                    lw=1.7,
                    label=f"Optical Gain Ratio OnSky/Cal ({sr['sky_og_ratio_mean']:.2f})",
                )
            if r == 0:
                ax2.set_title("Diagonal Sensitivity & Optical Gain", fontsize=10.5, fontweight="bold")
            ax2.set_ylabel("selfRM[m, m]")
            if r == nr_s - 1:
                ax2.set_xlabel("Controlled Mode Index m")
            ax2.set_xlim(-1, mcnt + 1)
            ax2.set_ylim(-0.08, 1.48)
            ax2.grid(True, alpha=0.30)
            ax2.text(
                0.04,
                0.05,
                f"g_opt TT   : {sr['sky_ratio_tt']:.3f}\n"
                f"g_opt Low  : {sr['sky_ratio_low']:.3f}\n"
                f"g_opt High : {sr['sky_ratio_high']:.3f}",
                transform=ax2.transAxes,
                fontsize=8.0,
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccd2dc", alpha=0.90),
            )
            ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

            ax3 = axess[r, 3]
            t_cal = np.asarray(sr["trace_cal_mean"], dtype=float)
            t_slo = np.asarray(sr["trace_sky_low"], dtype=float)
            t_shi = np.asarray(sr["trace_sky_high"], dtype=float)
            zz_cal = np.arange(t_cal.size)
            zz_slo = np.arange(t_slo.size)
            zz_shi = np.arange(t_shi.size)
            nz_max = max(int(t_cal.size), int(t_slo.size), int(t_shi.size), 1)
            ms_z = 3.4 if nz_max > 12 else 4.6
            ax3.axhline(0.0, color="#9ca3af", ls="-", lw=0.8, alpha=0.65)
            ax3.axvline(
                sr["z_sky_slice"],
                color="#9ca3af",
                ls=":",
                lw=1.3,
                label=f"Arrival Slice z={sr['z_sky_slice']}",
            )
            ax3.plot(
                zz_cal,
                t_cal,
                "o--",
                color="#374151",
                lw=1.7,
                ms=ms_z,
                label="Calib Open-Loop Step",
            )
            if 0 < t_cal.size < nz_max:
                ax3.plot(
                    [t_cal.size - 1, nz_max - 1],
                    [t_cal[-1], t_cal[-1]],
                    color="#6b7280",
                    ls=":",
                    lw=1.2,
                    alpha=0.75,
                )
            ax3.plot(
                zz_slo,
                t_slo,
                "s-",
                color=col_s,
                lw=2.1,
                ms=ms_z,
                label="On-Sky Low Modes (Fast CL)",
            )
            ax3.plot(
                zz_shi,
                t_shi,
                "^--",
                color="#10b981",
                lw=1.9,
                ms=ms_z,
                label="On-Sky High Modes (Low Gain)",
            )
            if r == 0:
                ax3.set_title("Temporal Step & CL Rejection vs z", fontsize=10.5, fontweight="bold")
            ax3.set_ylabel("Mean Diagonal Response")
            if r == nr_s - 1:
                ax3.set_xlabel("Loop Frame Step z After Poke")
            ax3.set_xlim(-0.5, nz_max - 0.5)
            ax3.set_ylim(-0.18, 1.38)
            ax3.grid(True, alpha=0.30)
            ax3.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

        figs.savefig(os.path.join(out_dir, "selfrm_summary_2x4.png"), dpi=180)
        plt.close(figs)

    ts_wf_p = os.path.join(out_dir, "ts_wf_plot.npy")
    ts_sr_p = os.path.join(out_dir, "ts_strehl_plot.npy")
    has_wf_ts = os.path.exists(ts_wf_p)
    has_sr_ts = os.path.exists(ts_sr_p)
    if _want_plot(11) and has_wf_ts and has_sr_ts:
        wf_arr = np.load(ts_wf_p)
        sr_arr = np.load(ts_sr_p)
        ts_m = data.get("timeseries_metrics", {})
        wf_stat = ts_m.get("wf_rms_nm", {})
        sr_stat = ts_m.get("strehl", {})
        sa_m = data.get("star_and_atmosphere", {})
        seeing_v = sa_m.get("seeing_arcsec_500nm", 0.6)
        phys_t = sa_m.get("physical_time_s", 10.0)
        nfr_wf = wf_stat.get("final", {}).get("n_frames", wf_arr.shape[0])
        nexp_sr = sr_stat.get("vis", {}).get("final", {}).get("n_exposures", sr_arr.shape[0])

        def _boxcar_1d(y, win):
            y = np.asarray(y, dtype=float)
            if y.size <= 3 or win <= 1:
                return y
            w = min(int(win) | 1, y.size if y.size % 2 == 1 else max(1, y.size - 1))
            if w <= 1:
                return y
            pad = w // 2
            yp = np.pad(y, pad, mode="edge")
            return np.convolve(yp, np.ones(w) / float(w), mode="valid")

        figt, axest = plt.subplots(
            4, 1, figsize=(14.5, 12.2), sharex=True, constrained_layout=True
        )
        figt.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — Pupil RMS Wavefront Error & "
            "Strehl Ratio vs Time\n"
            f"(Seeing = {seeing_v:.2f}\" @ 0.50 µm, r₀ = {r0_top_cm:.1f} cm, {l0_top_lbl}; "
            f"{phys_t:.1f} s physical, {nfr_wf:,d} WF frames, {nexp_sr:,d} PSF exposures)",
            fontsize=12.4,
            fontweight="bold",
        )

        t_wf = wf_arr[:, 1]
        t_sr = sr_arr[:, 0]
        samp_list = [
            sm for sm in (wf_info or {}).get("samples", []) if sm.get("t_phys_s") is not None
        ]
        vid_info = data.get("short_timescale_video")
        vid_span = None
        if vid_info and vid_info.get("t_start_s") is not None and vid_info.get("t_end_s") is not None:
            vid_span = (float(vid_info["t_start_s"]), float(vid_info["t_end_s"]))

        for ax in axest:
            if vid_span is not None:
                ax.axvspan(
                    vid_span[0],
                    vid_span[1],
                    color="#10b981",
                    alpha=0.22,
                    zorder=2,
                )
                ax.axvline(vid_span[0], color="#059669", lw=1.1, alpha=0.80, zorder=3)
                ax.axvline(vid_span[1], color="#059669", lw=1.1, alpha=0.80, zorder=3)
            for sm in samp_list:
                ax.axvline(
                    float(sm["t_phys_s"]),
                    color="#7c3aed",
                    ls="--",
                    lw=1.35,
                    alpha=0.72,
                    zorder=3,
                )

        wf_specs = [
            (2, "raw", "Before Stage 1 (Entrance Pupil)", "#d62728"),
            (3, "stg1", "Between Stages 1 & 2 (Post-AO3k)", "#ff7f0e"),
            (4, "final", "After Stage 2 (Post-SCExAO)", "#1f77b4"),
        ]
        ax0 = axest[0]
        for col_i, skey, slab, col_c in wf_specs:
            y = wf_arr[:, col_i]
            m = wf_stat.get(skey, {})
            lbl = (
                f"{slab}: mean={m.get('mean_nm', 0):.1f}, med={m.get('median_nm', 0):.1f}, "
                f"P05-95={m.get('p05_nm', 0):.0f}..{m.get('p95_nm', 0):.0f} nm"
            )
            if t_wf.size > 20:
                ax0.plot(t_wf, y, color=col_c, lw=0.5, alpha=0.25)
                ys = _boxcar_1d(y, 21)
                ax0.plot(t_wf, ys, color=col_c, lw=1.85, label=lbl)
            else:
                ax0.plot(t_wf, y, "o-", color=col_c, lw=1.8, ms=4.5, label=lbl)
            if samp_list:
                sx, sy = [], []
                for sm in samp_list:
                    ts_v = float(sm["t_phys_s"])
                    yv = sm.get(skey, {}).get("rms_nm")
                    if yv is None and t_wf.size > 0:
                        yv = float(y[int(np.argmin(np.abs(t_wf - ts_v)))])
                    if yv is not None and np.isfinite(yv):
                        sx.append(ts_v)
                        sy.append(float(yv))
                if sx:
                    ax0.scatter(
                        sx,
                        sy,
                        s=46,
                        facecolor=col_c,
                        edgecolor="#111827",
                        linewidths=1.15,
                        zorder=6,
                    )
        if samp_list:
            sec_s = ax0.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
            s_ticks = [float(sm["t_phys_s"]) for sm in samp_list]
            if phys_t >= 1.0:
                s_labs = [f"S{i + 1} ({tv:.2f} s)" for i, tv in enumerate(s_ticks)]
            else:
                s_labs = [f"S{i + 1} ({tv * 1e3:.0f} ms)" for i, tv in enumerate(s_ticks)]
            sec_s.set_xticks(s_ticks)
            sec_s.set_xticklabels(s_labs, fontsize=9.0, fontweight="bold", color="#5b21b6")
            sec_s.tick_params(axis="x", colors="#5b21b6", length=5, width=1.4, pad=2)
        ax0.set_title(
            "Pupil Piston-Removed RMS Wavefront Error vs Time (All Optical Planes, 10 ms Smooth)",
            fontsize=11,
            fontweight="bold",
        )
        ax0.set_ylabel("Pupil RMS WFE [nm]")
        ymax0 = float(np.nanmax(wf_arr[:, 2])) if np.any(np.isfinite(wf_arr[:, 2])) else 100.0
        ax0.set_ylim(0.0, max(100.0, ymax0 * 1.25))
        ax0.grid(True, alpha=0.28)
        h0, l0 = ax0.get_legend_handles_labels()
        if samp_list:
            h0.append(
                Line2D(
                    [0],
                    [0],
                    color="#7c3aed",
                    ls="--",
                    lw=1.35,
                    marker="o",
                    mfc="white",
                    mec="#111827",
                    mew=1.15,
                    ms=5.8,
                )
            )
            l0.append(f"Sampled Snapshots S1-S{len(samp_list)} (PSF/WF/DM/WFS)")
        if vid_span is not None:
            h0.append(
                Patch(
                    facecolor="#10b981",
                    edgecolor="#059669",
                    alpha=0.45,
                    lw=1.1,
                )
            )
            l0.append(
                f"Video Clip [{vid_span[0]:.2f}..{vid_span[1]:.2f} s] "
                f"({(vid_span[1]-vid_span[0])*1e3:.0f} ms)"
            )
        ax0.legend(h0, l0, loc="upper right", fontsize=8.0, framealpha=0.92)

        ax1 = axest[1]
        for col_i, skey, slab, col_c in wf_specs[1:]:
            y = wf_arr[:, col_i]
            m = wf_stat.get(skey, {})
            lbl = (
                f"{slab}: mean={m.get('mean_nm', 0):.1f}, med={m.get('median_nm', 0):.1f}, "
                f"P05-95={m.get('p05_nm', 0):.0f}..{m.get('p95_nm', 0):.0f} nm"
            )
            if t_wf.size > 20:
                ax1.plot(t_wf, y, color=col_c, lw=0.5, alpha=0.26)
                ys = _boxcar_1d(y, 21)
                ax1.plot(t_wf, ys, color=col_c, lw=1.9, label=lbl)
            else:
                ax1.plot(t_wf, y, "o-", color=col_c, lw=1.8, ms=4.5, label=lbl)
            if samp_list:
                sx, sy = [], []
                for sm in samp_list:
                    ts_v = float(sm["t_phys_s"])
                    yv = sm.get(skey, {}).get("rms_nm")
                    if yv is None and t_wf.size > 0:
                        yv = float(y[int(np.argmin(np.abs(t_wf - ts_v)))])
                    if yv is not None and np.isfinite(yv):
                        sx.append(ts_v)
                        sy.append(float(yv))
                if sx:
                    ax1.scatter(
                        sx,
                        sy,
                        s=46,
                        facecolor=col_c,
                        edgecolor="#111827",
                        linewidths=1.15,
                        zorder=6,
                    )
        ax1.axhline(
            119.37,
            color="#6b7280",
            ls="--",
            lw=1.0,
            alpha=0.70,
            label="1 rad RMS @ 0.75 um (119 nm)",
        )
        ax1.axhline(
            262.61,
            color="#4b5563",
            ls="-.",
            lw=1.0,
            alpha=0.55,
            label="1 rad RMS @ 1.65 um (263 nm)",
        )
        ax1.set_title(
            "Closed-Loop Residual RMS Wavefront Error vs Time (Post-AO3k & Post-SCExAO Zoom)",
            fontsize=11,
            fontweight="bold",
        )
        ax1.set_ylabel("Residual RMS WFE [nm]")
        cl_vals = np.concatenate([wf_arr[:, 3], wf_arr[:, 4]])
        cl_vals = cl_vals[np.isfinite(cl_vals)]
        p99_cl = float(np.percentile(cl_vals, 99.0)) if cl_vals.size else 200.0
        ax1.set_ylim(0.0, max(150.0, p99_cl * 1.25))
        ax1.grid(True, alpha=0.28)
        ax1.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

        sr_band_panels = [
            (
                axest[2],
                "vis",
                "Visible I-Band (0.75 um)",
                [(1, 2, "raw"), (3, 4, "stg1"), (5, 6, "final")],
            ),
            (
                axest[3],
                "nir",
                "Near-IR H-Band (1.65 um)",
                [(7, 8, "raw"), (9, 10, "stg1"), (11, 12, "final")],
            ),
        ]
        sr_stage_meta = {
            "raw": ("Uncorrected (Open-Loop)", "#d62728"),
            "stg1": ("Stage 1 Only (AO3k)", "#ff7f0e"),
            "final": ("Stage 1 + 2 (AO3k + SCExAO)", "#1f77b4"),
        }
        for ax_s, bkey, blab, cols in sr_band_panels:
            max_sr = 10.0
            has_highrate_sr = False
            for ci, cl, skey in cols:
                slab, col_c = sr_stage_meta[skey]
                yi = sr_arr[:, ci] * 100.0
                yl = sr_arr[:, cl] * 100.0
                ms = sr_stat.get(bkey, {}).get(skey, {})
                m_i = np.isfinite(yi)
                if np.any(m_i):
                    t_i = t_sr[m_i]
                    y_i = yi[m_i]
                    max_sr = max(max_sr, float(np.max(y_i)))
                    lbl_i = (
                        f"{slab}: short mean={ms.get('inst_mean', 0)*100:.1f}% "
                        f"(long={ms.get('long_final', 0)*100:.1f}%)"
                    )
                    if y_i.size > 2000:
                        has_highrate_sr = True
                        ax_s.plot(t_i, y_i, color=col_c, lw=0.45, alpha=0.22)
                        ax_s.plot(
                            t_i,
                            _boxcar_1d(y_i, 21),
                            color=col_c,
                            lw=1.55,
                            alpha=0.88,
                            label=lbl_i,
                        )
                    else:
                        ax_s.plot(t_i, y_i, color=col_c, lw=1.15, alpha=0.68, label=lbl_i)
                    if samp_list:
                        sx, sy = [], []
                        for sm in samp_list:
                            ts_v = float(sm["t_phys_s"])
                            sr_pk = (
                                sm.get("inst_psf", {})
                                .get(bkey, {})
                                .get(skey, {})
                                .get("strehl_peak")
                            )
                            if sr_pk is not None and np.isfinite(sr_pk):
                                yv = float(sr_pk) * 100.0
                            elif t_i.size > 0:
                                cand = np.where(t_i <= ts_v + 1e-6)[0]
                                idx_s = (
                                    int(cand[-1])
                                    if cand.size > 0
                                    else int(np.argmin(np.abs(t_i - ts_v)))
                                )
                                yv = float(y_i[idx_s])
                            else:
                                yv = float("nan")
                            if np.isfinite(yv):
                                sx.append(ts_v)
                                sy.append(yv)
                        if sx:
                            ax_s.scatter(
                                sx,
                                sy,
                                s=46,
                                facecolor=col_c,
                                edgecolor="#111827",
                                linewidths=1.15,
                                zorder=6,
                            )
                m_l = np.isfinite(yl)
                if np.any(m_l):
                    max_sr = max(max_sr, float(np.max(yl[m_l])))
                    ax_s.plot(t_sr[m_l], yl[m_l], color=col_c, ls="--", lw=2.2, alpha=0.95)
            exp_desc = (
                "Solid: 0.5 ms Speckle + 10 ms Smooth"
                if has_highrate_sr
                else "Solid: 10 ms Short-Exp"
            )
            ax_s.set_title(
                f"{blab} Strehl Ratios vs Time ({exp_desc} | Dashed: Cumulative Long-Exp)",
                fontsize=11,
                fontweight="bold",
            )
            ax_s.set_ylabel(f"{bkey.upper()} Strehl [%]")
            top_sr = min(122.0, max(max_sr * 1.24, max_sr + 16.0))
            ax_s.set_ylim(0.0, top_sr)
            if top_sr > 100.0:
                ax_s.set_yticks([0, 20, 40, 60, 80, 100])
            ax_s.grid(True, alpha=0.28)
            ax_s.legend(loc="upper right", fontsize=7.8, ncol=3, framealpha=0.92)

        xmax = max(
            float(np.nanmax(t_wf)) if t_wf.size else phys_t,
            float(np.nanmax(t_sr)) if t_sr.size else phys_t,
        )
        reg_segs_ts = (ts_m.get("regimes") or {}).get("science_segments") or []
        if reg_segs_ts:
            _reg_colors = ("#dbeafe", "#fef3c7", "#dcfce7", "#f3e8ff")
            for _ax_i, _ax in enumerate(axest):
                for _ri, _rseg in enumerate(reg_segs_ts):
                    _rt0 = float(_rseg.get("t_start_s", 0.0))
                    _rt1 = float(_rseg.get("t_end_s", xmax))
                    _ax.axvspan(
                        _rt0,
                        _rt1,
                        color=_reg_colors[_ri % len(_reg_colors)],
                        alpha=0.22,
                        zorder=0,
                    )
                    if _rt0 > 0.05:
                        _ax.axvline(
                            _rt0,
                            color="#475569",
                            ls="--",
                            lw=1.0,
                            alpha=0.65,
                            zorder=2,
                        )
                    if _ax_i == 1:
                        _rlbl = (
                            f"{_rseg.get('id', f'R{_ri}')}: "
                            f"{float(_rseg.get('seeing_arcsec', 0.8)):.2f}\", "
                            f"{float(_rseg.get('wind_spd_scale', 1.0)):.2f}x, "
                            f"{float(_rseg.get('wind_rot_deg', 0.0)):+.0f}°"
                        )
                        _ax.text(
                            _rt0 + 0.02 * (_rt1 - _rt0),
                            0.04,
                            _rlbl,
                            transform=_ax.get_xaxis_transform(),
                            ha="left",
                            va="bottom",
                            fontsize=7.8,
                            fontweight="bold",
                            color="#1e293b",
                            bbox=dict(
                                boxstyle="round,pad=0.2",
                                facecolor="white",
                                edgecolor="#94a3b8",
                                alpha=0.84,
                                lw=0.7,
                            ),
                            zorder=7,
                        )
        axest[3].set_xlim(0.0, max(xmax, 0.1))
        axest[3].set_xlabel("Physical Simulation Time t [s]", fontsize=10.5)
        figt.savefig(os.path.join(out_dir, "wf_strehl_timeseries_4x1.png"), dpi=180)
        plt.close(figt)

    pert_npy_p = os.path.join(out_dir, "ts_perturb_plot.npy")
    if _want_plot(20) and os.path.isfile(pert_npy_p):
        parr = np.load(pert_npy_p)
        if parr.ndim == 2 and parr.shape[0] > 4 and parr.shape[1] >= 16:
            tp = parr[:, 1]
            w_scl = parr[:, 2]
            w_deg = parr[:, 3]
            w_bst = parr[:, 4]
            w_cn2 = parr[:, 5]
            v_rms = parr[:, 6]
            v_tip = parr[:, 7]
            v_tlt = parr[:, 8]
            v_foc = parr[:, 9]
            p_rms = parr[:, 10]
            p_ptv = parr[:, 11]
            p_iso = parr[:, 12:16]

            figp, axp = plt.subplots(2, 2, figsize=(14.4, 8.6), constrained_layout=True)
            figp.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Realistic Non-Linear Perturbations "
                f"(Seeing = {seeing_top:.2f}\" @ 0.50 µm, T = {phys_t_top:.1f} s)",
                fontsize=13,
                fontweight="bold",
            )

            # Panel (0,0): Wind speed scale, Cn2 surge & shaded burst envelopes
            ax00 = axp[0, 0]
            ax00.plot(tp, w_scl, color="#1f77b4", lw=1.6, label="Wind speed scale [x nom]")
            ax00.plot(tp, w_cn2, color="#d62728", lw=1.4, ls="--", label="Cn2 RMS scale [x nom]")
            ax00.axhline(1.0, color="#6b7280", lw=0.8, ls=":")
            if float(np.max(w_bst)) > 0.02:
                ax00.fill_between(
                    tp,
                    0.0,
                    1.0 + w_bst,
                    where=(w_bst > 0.02),
                    color="#f59e0b",
                    alpha=0.18,
                    label=f"Wind bursts (peak env={float(np.max(w_bst)):.2f})",
                )
            ax00.set_title("Atmospheric Wind Speed Meandering & Gust Bursts", fontweight="bold")
            ax00.set_ylabel("Multiplier [x nominal]")
            _y00_lo = max(0.2, float(np.min(w_scl)) * 0.85)
            _, _y00_hi = ax00.get_ylim()
            ax00.set_ylim(_y00_lo, _y00_hi + 0.24 * max(_y00_hi - _y00_lo, 0.2))
            ax00.grid(True, alpha=0.28)
            ax00.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

            # Panel (0,1): Wind heading drift
            ax01 = axp[0, 1]
            ax01.plot(tp, w_deg, color="#0d9488", lw=1.6, label="Cn2-weighted heading offset")
            ax01.axhline(0.0, color="#6b7280", lw=0.8, ls=":")
            if float(np.max(w_bst)) > 0.02:
                ax01.fill_between(
                    tp,
                    float(np.min(w_deg)) - 5.0,
                    float(np.max(w_deg)) + 5.0,
                    where=(w_bst > 0.05),
                    color="#f59e0b",
                    alpha=0.12,
                    label="Gust window",
                )
            ax01.set_title("Atmospheric Wind Direction Changes", fontweight="bold")
            ax01.set_ylabel("Heading Offset [deg]")
            _y01_lo, _y01_hi = ax01.get_ylim()
            ax01.set_ylim(_y01_lo, _y01_hi + 0.22 * max(_y01_hi - _y01_lo, 5.0))
            ax01.grid(True, alpha=0.28)
            ax01.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

            _reg_segs_p = ((data.get("timeseries_metrics") or {}).get("regimes") or {}).get(
                "science_segments"
            ) or []
            if _reg_segs_p:
                _reg_colors_p = ("#dbeafe", "#fef3c7", "#dcfce7", "#f3e8ff")
                for _ax_idx, _ax_r in enumerate((ax00, ax01)):
                    for _ri, _rseg in enumerate(_reg_segs_p):
                        _rt0 = float(_rseg.get("t_start_s", 0.0))
                        _rt1 = float(_rseg.get("t_end_s", float(np.nanmax(tp))))
                        _ax_r.axvspan(
                            _rt0,
                            _rt1,
                            color=_reg_colors_p[_ri % len(_reg_colors_p)],
                            alpha=0.20,
                            zorder=0,
                        )
                        if _rt0 > 0.05:
                            _ax_r.axvline(_rt0, color="#475569", ls="--", lw=0.95, alpha=0.65)
                        if _ax_idx == 0:
                            _ax_r.text(
                                _rt0 + 0.03 * (_rt1 - _rt0),
                                0.04,
                                str(_rseg.get("id", f"R{_ri}")),
                                transform=_ax_r.get_xaxis_transform(),
                                ha="left",
                                va="bottom",
                                fontsize=8.0,
                                fontweight="bold",
                                color="#1e293b",
                                bbox=dict(
                                    boxstyle="round,pad=0.18",
                                    facecolor="white",
                                    edgecolor="#94a3b8",
                                    alpha=0.80,
                                    lw=0.6,
                                ),
                            )

            # Panel (1,0): Telescope & bench vibration PSD
            ax10 = axp[1, 0]
            _vib_fsc = 1.0
            _ropt_p = os.path.join(out_dir, "run_options.json")
            if os.path.isfile(_ropt_p):
                try:
                    with open(_ropt_p, "r", encoding="utf-8") as _rfh:
                        _ropts = (json.load(_rfh) or {}).get("options") or {}
                    _vf = _ropts.get("vib_freq_scale")
                    if _vf is None:
                        _vf = _ropts.get("disturb_speed")
                    if isinstance(_vf, (int, float)) and float(_vf) > 1e-3:
                        _vib_fsc = float(_vf)
                except Exception:
                    _vib_fsc = 1.0
            _f_lo = max(0.5, 4.0 * _vib_fsc)
            _f_hi = max(50.0, 200.0 * _vib_fsc)
            dt_p = float(np.median(np.diff(tp))) if tp.size > 2 else 0.0005
            fs_p = 1.0 / max(dt_p, 1e-6)
            n_p = tp.size
            win = np.hanning(n_p)
            wnorm = float(np.sum(win ** 2)) * fs_p
            freqs = np.fft.rfftfreq(n_p, d=dt_p)
            f_mask = (freqs >= _f_lo) & (freqs <= _f_hi)
            psd_tip = (np.abs(np.fft.rfft((v_tip - np.mean(v_tip)) * win)) ** 2) * (2.0 / wnorm)
            psd_tlt = (np.abs(np.fft.rfft((v_tlt - np.mean(v_tlt)) * win)) ** 2) * (2.0 / wnorm)
            psd_foc = (np.abs(np.fft.rfft((v_foc - np.mean(v_foc)) * win)) ** 2) * (2.0 / wnorm)
            v_tot_rms = float(np.sqrt(np.mean(v_rms ** 2)))
            ax10.semilogy(
                freqs[f_mask],
                np.maximum(psd_tip[f_mask], 1e-6),
                color="#2563eb",
                lw=1.1,
                alpha=0.88,
                label=f"Tip Z2 (RMS={float(np.std(v_tip)):.1f} nm)",
            )
            ax10.semilogy(
                freqs[f_mask],
                np.maximum(psd_tlt[f_mask], 1e-6),
                color="#dc2626",
                lw=1.1,
                alpha=0.82,
                label=f"Tilt Z3 (RMS={float(np.std(v_tlt)):.1f} nm)",
            )
            ax10.semilogy(
                freqs[f_mask],
                np.maximum(psd_foc[f_mask], 1e-6),
                color="#059669",
                lw=1.0,
                alpha=0.75,
                label=f"Focus Z4 (RMS={float(np.std(v_foc)):.1f} nm)",
            )
            for f_line in (14.5, 31.0, 49.5, 99.0, 138.0):
                ax10.axvline(f_line * _vib_fsc, color="#6b7280", lw=0.75, ls=":", alpha=0.7)
            _vf_note = f", freq ×{_vib_fsc:g}" if abs(_vib_fsc - 1.0) > 1e-3 else ""
            ax10.set_title(
                f"Telescope & Bench Vibration PSD (Total RMS = {v_tot_rms:.1f} nm{_vf_note})",
                fontweight="bold",
            )
            ax10.set_xlabel("Frequency [Hz]")
            ax10.set_ylabel("OPD PSD [nm² / Hz]")
            ax10.set_xlim(_f_lo, _f_hi)
            ax10.grid(True, which="both", alpha=0.25)
            ax10.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

            # Panel (1,1): Thermally induced slow petaling (4 Subaru islands)
            ax11 = axp[1, 1]
            p_cols = ("#2563eb", "#16a34a", "#dc2626", "#9333ea")
            p_lbls = ("Petal 0 (East)", "Petal 1 (North)", "Petal 2 (West)", "Petal 3 (South)")
            for pi in range(4):
                ax11.plot(tp, p_iso[:, pi], color=p_cols[pi], lw=1.45, label=p_lbls[pi])
            ax11.plot(
                tp,
                p_ptv,
                color="#111827",
                lw=1.35,
                ls="--",
                alpha=0.85,
                label=f"Island PTV (max={float(np.max(p_ptv)):.0f} nm)",
            )
            ax11.axhline(0.0, color="#6b7280", lw=0.8, ls=":")
            ax11.set_title(
                f"Thermally Induced Slow Petaling / LWE "
                f"(Mean RMS = {float(np.mean(p_rms)):.0f} nm)",
                fontweight="bold",
            )
            ax11.set_xlabel("Physical Simulation Time t [s]")
            ax11.set_ylabel("Differential Petal OPD [nm]")
            _y11_lo, _y11_hi = ax11.get_ylim()
            ax11.set_ylim(_y11_lo, _y11_hi + 0.30 * max(_y11_hi - _y11_lo, 200.0))
            ax11.grid(True, alpha=0.28)
            ax11.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

            for ax_t in (ax00, ax01, ax11):
                ax_t.set_xlim(0.0, max(float(np.max(tp)), 0.1))
            ax00.set_xlabel("Physical Simulation Time t [s]")
            ax01.set_xlabel("Physical Simulation Time t [s]")
            figp.savefig(os.path.join(out_dir, "perturb_summary_2x2.png"), dpi=180)
            plt.close(figp)

    chrom = data.get("chromaticity")
    if _want_plot(12) and chrom and chrom.get("beams") and chrom.get("sensors"):
        lam_b = np.asarray(chrom["lambda_bins_um"], dtype=float)
        bmap = chrom["beams"]
        figc, axesc = plt.subplots(
            2,
            1,
            figsize=(14.4, 9.4),
            sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.45]},
            constrained_layout=True,
        )
        figc.get_layout_engine().set(h_pad=0.10, hspace=0.06)
        figc.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — Polychromatic Photon Budget & "
            "Sub-Band Optical Sampling\n"
            "(32-Bin Dichroic Beam Spectra [0.40..2.40 µm] & Bolometric Sub-Band "
            "Centroids λ_c with Focal λ₀/λ_c Scaling)",
            fontsize=12.4,
            fontweight="bold",
        )

        ax_sp = axesc[0]
        beam_plot = [
            ("b_pup", "Entrance Pupil (b_pup)", "#111827", "--", 2.0),
            ("b_nir_wfs", "Stage-1 AO3k J-Band PyWFS Arm (b_nir_wfs)", "#d97706", "-", 2.3),
            ("b_vis_wfs", "Stage-2 SCExAO Vis PyWFS Arm (b_vis_wfs)", "#2563eb", "-", 2.3),
            ("b_vis_sci", "Stage-2 Vis Science Arm (b_vis_sci, 10%)", "#0891b2", "-.", 1.9),
            ("b_nir_sci", "Unocculted H-Band Science (b_nir_sci)", "#dc2626", "-", 2.2),
            ("b_coro_sci", "Post-Lyot Coronagraph Arm (b_coro_sci)", "#7c3aed", ":", 2.1),
            ("b_lowfs_defoc", "Reflective-Lyot LLOWFS Arm (b_lowfs_defoc)", "#059669", "-.", 1.9),
        ]
        _y_peak_sp = 1.0e8
        for bk, blab, col_b, ls_b, lw_b in beam_plot:
            if bk not in bmap:
                continue
            yv = np.maximum(np.asarray(bmap[bk]["ph_s_per_um"], dtype=float), 2.0e4)
            _y_peak_sp = max(_y_peak_sp, float(np.nanmax(yv)))
            tot_s = bmap[bk]["total_ph_s"]
            ax_sp.semilogy(
                lam_b,
                yv,
                color=col_b,
                ls=ls_b,
                lw=lw_b,
                label=f"{blab} ({tot_s:.2e} ph/s)",
            )
        ax_sp.set_ylim(2.0e4, max(8.0e11, _y_peak_sp * 260.0))
        ax_sp.set_ylabel("Spectral Photon Rate [ph / s / µm]")
        _c_bench = chrom.get("bench") or {}
        _mv_sp = float(sa_top.get("star_mV", _c_bench.get("star_mag", 8.0)))
        _teff_sp = float(sa_top.get("star_teff_K", _c_bench.get("star_teff", 9600.0)))
        ax_sp.set_title(
            f"Propagated 32-Bin Stellar & Dichroic Beam Spectra "
            f"(mV = {_mv_sp:.1f}, Teff = {_teff_sp:.0f} K, D = {tel_d:.2f} m, Tput = {tput_pct:.0f}%)",
            fontsize=11,
            fontweight="bold",
        )
        ax_sp.grid(True, which="both", alpha=0.28)
        ax_sp.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

        ax_sb = axesc[1]
        pick_ids = ["wfs_vis", "vis_final", "wfs_nir", "nir_final", "nir_coro", "wfs_lowfs"]
        s_by_id = {sn["id"]: sn for sn in chrom["sensors"]}
        disp_sens = [s_by_id[k] for k in pick_ids if k in s_by_id]
        if not disp_sens:
            disp_sens = chrom["sensors"][:6]
        s_colors = {
            "wfs_vis": "#2563eb",
            "vis_final": "#0891b2",
            "wfs_nir": "#d97706",
            "nir_final": "#dc2626",
            "nir_coro": "#7c3aed",
            "wfs_lowfs": "#059669",
        }
        xmin_sb, xmax_sb = 0.38, 2.42
        ylabels = []
        for idx_y, sn in enumerate(disp_sens):
            col_s = s_colors.get(sn["id"], "#3b82f6")
            lmin = float(sn["lambda_min_um"])
            lmax = float(sn["lambda_max_um"])
            nlam = int(sn["eff_nlam"])
            sub_dl = (lmax - lmin) / max(nlam, 1)
            ax_sb.barh(
                idx_y,
                lmax - lmin,
                left=lmin,
                height=0.52,
                color=col_s,
                alpha=0.22,
                edgecolor=col_s,
                lw=1.5,
            )
            for k_edge in range(1, nlam):
                xe = lmin + k_edge * sub_dl
                ax_sb.plot(
                    [xe, xe],
                    [idx_y - 0.26, idx_y + 0.26],
                    color=col_s,
                    ls=":",
                    lw=1.1,
                )
            clams = sn["chan_lam_um"]
            cws = sn["chan_weight"]
            fscs = sn["focal_scale_lam0_over_lam"]
            _ms_cap = 44.0 if nlam >= 5 else 90.0
            ax_sb.scatter(
                clams,
                [idx_y] * len(clams),
                s=[min(150.0 * max(w, 0.14), _ms_cap) for w in cws],
                color=col_s,
                edgecolors="#111827",
                linewidths=0.95,
                zorder=5,
            )
            hdr_s = f"N={nlam}ch | {sn['flux_ph_per_frame']:.2e} ph/fr"
            items_s = [
                f"{lc:.3f} ({w*100:.0f}%, {sc:.2f}×)"
                for lc, w, sc in zip(clams, cws, fscs)
            ]
            avail_left = lmin - xmin_sb
            avail_right = xmax_sb - lmax
            place_left = avail_left > avail_right
            avail_um = max(0.25, (avail_left if place_left else avail_right) - 0.05)
            max_ch = max(36, int(avail_um * 72.0))
            one_line = f"{hdr_s} | {', '.join(items_s)}"
            if len(one_line) <= max_ch:
                annot_txt = one_line
            else:
                joined_all = ", ".join(items_s)
                if len(joined_all) <= max_ch:
                    annot_txt = f"{hdr_s}\n{joined_all}"
                else:
                    n_it = len(items_s)
                    half = (n_it + 1) // 2
                    l1 = ", ".join(items_s[:half])
                    l2 = ", ".join(items_s[half:])
                    if len(l1) <= max_ch and len(l2) <= max_ch:
                        annot_txt = f"{hdr_s}\n{l1}\n{l2}"
                    else:
                        lines_c = []
                        cur = ""
                        for it in items_s:
                            cand = f"{cur}, {it}" if cur else it
                            if len(cand) <= max_ch:
                                cur = cand
                            else:
                                if cur:
                                    lines_c.append(cur)
                                cur = it
                        if cur:
                            lines_c.append(cur)
                        if len(lines_c) > 2:
                            lines_c = [
                                lines_c[0],
                                f"{items_s[0]} .. {items_s[-1]} ({n_it} slices)",
                            ]
                        annot_txt = "\n".join([hdr_s] + lines_c)
            txt_obj = ax_sb.text(
                (lmin - 0.028) if place_left else (lmax + 0.028),
                idx_y,
                annot_txt,
                va="center",
                ha="right" if place_left else "left",
                fontsize=7.4,
                family="monospace",
                linespacing=1.18,
                color="#111827",
                clip_on=True,
            )
            txt_obj.set_in_layout(False)
            ylabels.append(
                f"{sn['id']} ({sn['kind'].upper()})\n"
                f"λ₀={sn['lambda0_um']:.2f}µm, Δλ/λ₀={sn['bw_frac']*100:.0f}%"
            )
        ax_sb.set_yticks(range(len(disp_sens)))
        ax_sb.set_yticklabels(ylabels, fontsize=8.8, fontweight="bold")
        ax_sb.set_ylim(-0.62, max(len(disp_sens) - 0.38, 0.62))
        ax_sb.set_xlim(xmin_sb, xmax_sb)
        ax_sb.set_xlabel("Wavelength λ [µm]", fontsize=10.5)
        ax_sb.set_title(
            "Sensor Passbands [λ_min..λ_max], Contiguous Sub-Bands & "
            "Flux-Weighted Propagation Slices λ_c [µm] (w_c, λ₀/λ_c)",
            fontsize=10.6,
            fontweight="bold",
        )
        ax_sb.grid(True, axis="x", alpha=0.28)
        figc.savefig(os.path.join(out_dir, "chromatic_passbands_2x1.png"), dpi=180)
        plt.close(figc)

