# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Matplotlib renderers for AO report subsystem slots (13..19, 21..26)."""

import os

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

def render_subsystem_slots(out_dir, data, _want_plot):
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


    coro_m = data.get("coronagraph_metrics")
    if (
        _want_plot(13)
        and coro_m
        and os.path.exists(os.path.join(out_dir, "psf_nir_coro_dl.npy"))
        and os.path.exists(os.path.join(out_dir, "psf_nir_coro.npy"))
    ):
        figk, axesk = plt.subplots(2, 3, figsize=(15.8, 9.6), constrained_layout=True)
        ly = coro_m["lyot_stop"]
        lo = coro_m["llowfs"]
        spot_ld = float(coro_m["spot_radius_ld"])
        ld_mas_c = float(coro_m["ld_mas"])
        pix_mas_c = float(coro_m["pixscale_mas"])
        figk.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — H-Band Lyot Coronagraph & "
            f"Reflective-Lyot Defocused LLOWFS ({phys_t_top:.1f} s)\n"
            f"(Spot R = {spot_ld:.1f} λ/D = {coro_m['spot_iwa_mas']:.0f} mas, "
            f"Lyot Outer/Obs = {ly['outer']:.2f}/{ly['obs']:.2f}, "
            f"LLOWFS Defocus = {lo['defocus_nm']:.0f} nm RMS Z4 @ {lo['rate_hz']:.0f} Hz)",
            fontsize=12.4,
            fontweight="bold",
        )

        # (0, 0): Subaru Nasmyth-IR Pupil + Reflective Lyot Stop Geometry
        ax00 = axesk[0, 0]
        pup_ly = np.load(os.path.join(out_dir, "coro_pup_lyot.npy"))
        p_amp, l_amp = pup_ly[0], pup_ly[1]
        nwf_c = p_amp.shape[0]
        hm_c = 0.5 * nwf_c * (tel_d / (0.9375 * nwf_c))
        ext_c = [-hm_c, hm_c, -hm_c, hm_c]
        rgb = np.zeros((nwf_c, nwf_c, 3), dtype=np.float32)
        rgb[:, :] = np.array([0.08, 0.10, 0.14], dtype=np.float32)
        t_trans = p_amp * l_amp
        t_refl = p_amp * np.maximum(0.0, 1.0 - l_amp)
        for ch, c_tr, c_rf in zip(
            range(3), (0.98, 0.84, 0.30), (0.14, 0.68, 0.90)
        ):
            rgb[:, :, ch] += t_trans * (c_tr - rgb[0, 0, ch]) + t_refl * (
                c_rf - rgb[0, 0, ch]
            )
        ax00.imshow(np.clip(rgb, 0.0, 1.0), origin="lower", extent=ext_c)
        ax00.set_title(
            "Subaru Nasmyth-IR Pupil & Lyot Stop\n"
            "(Gold = Coro Trans, Cyan = Reflected to LLOWFS)",
            fontsize=10.4,
            fontweight="bold",
        )
        ax00.set_xlabel("x [m]")
        ax00.set_ylabel("y [m]")
        ax00.text(
            0.03,
            0.04,
            f"D = {tel_d:.2f} m, cobs = {tel_info.get('cobs', 0.307)*100:.1f}%\n"
            f"V-spiders: ±{tel_info.get('spider_deg', 51.75):.2f}°, "
            f"off={tel_info.get('spider_offset', 0.08289)*tel_d:.3f} m\n"
            f"T_Lyot = {ly['intensity_throughput']*100:.1f}%, "
            f"η_peak = {ly['planet_peak_throughput']*100:.1f}%",
            transform=ax00.transAxes,
            fontsize=8.1,
            color="white",
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.76),
        )

        # (0, 1): Defocused LLOWFS Detector Frame
        ax01 = axesk[0, 1]
        lo_npy_p = os.path.join(out_dir, "det_wfs_lowfs.npy")
        if os.path.exists(lo_npy_p):
            det_lo = np.maximum(np.load(lo_npy_p) - 100.0, 0.5)
            vmax_lo = max(10.0, float(np.percentile(det_lo, 99.8)))
            im01 = ax01.imshow(
                det_lo,
                origin="lower",
                cmap="magma",
                norm=LogNorm(vmin=1.0, vmax=vmax_lo),
                interpolation="nearest",
            )
            cb01 = figk.colorbar(im01, ax=ax01, shrink=0.86, pad=0.02)
            cb01.set_label("Net Detector [ADU]", fontsize=9)
            bcl_k = (coro_m.get("lowfs_light_budget") or {}).get("closed_loop") or {}
            if bcl_k:
                f_ci_k = bcl_k.get("frac_coro_in_reaching_lowfs_cam_fov", 0.0) * 100.0
                f_ph_k = bcl_k.get("frac_entrance_pup_h_reaching_lowfs_cam_fov", 0.0) * 100.0
                lo_badge = (
                    f"LOWFS Light = {f_ci_k:.2f}% coro-in ({f_ph_k:.2f}% H-pup)\n"
                    f"Inc = {bcl_k.get('lowfs_cam_incident_ph_per_frame', 0.0):.2e} ph/fr | "
                    f"Det = {lo['flux_ph_per_frame']:.2e} e⁻/fr\n"
                    f"Defoc = +{lo['defocus_nm']:.0f} nm Z4"
                )
            else:
                lo_badge = (
                    f"Flux = {lo['flux_ph_per_frame']:.2e} ph/fr\n"
                    f"NetSum = {lo.get('cl_net_sum_adu', 0.0)/1e3:.1f} kADU\n"
                    f"Defoc = +{lo['defocus_nm']:.0f} nm Z4"
                )
            ax01.text(
                0.03,
                0.04,
                lo_badge,
                transform=ax01.transAxes,
                fontsize=8.0,
                color="white",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.74),
            )
        ax01.set_title(
            f"Reflective-Lyot Defocused LLOWFS\n"
            f"(csim_wfs_lowfs, {lo['detector']} @ {lo['rate_hz']:.0f} Hz)",
            fontsize=10.4,
            fontweight="bold",
        )
        ax01.set_xlabel("x [pix]")
        ax01.set_ylabel("y [pix]")

        # (0, 2): Stage-3 LLOWFS Ref-Sub Signal & ZPO Coupling
        ax02 = axesk[0, 2]
        im3_p = os.path.join(out_dir, "aol3_imWFS2.npy")
        if os.path.exists(im3_p):
            im3 = np.load(im3_p) * 1.0e4
            lim3 = max(0.5, float(np.percentile(np.abs(im3), 99.5)))
            im02 = ax02.imshow(
                im3,
                origin="lower",
                cmap="RdBu_r",
                vmin=-lim3,
                vmax=lim3,
                interpolation="nearest",
            )
            cb02 = figk.colorbar(im02, ax=ax02, shrink=0.86, pad=0.02)
            cb02.set_label("Ref-Sub Signal [×10⁻⁴]", fontsize=9)
            st_lbl = "CLOSED" if lo["enabled_closed_loop"] else "OPEN"
            ax02.text(
                0.03,
                0.04,
                f"Loop 3 ({st_lbl}, N={lo['n_zernike_modes']} Z2..Z15)\n"
                f"aol3_dmC RMS  = {lo['dm3_stroke_rms_nm']:.1f} nm stroke\n"
                f"Stg2 ZPO WFS  = {lo['stg2_zpo_wfs_rms']*1e4:.2f}e-4",
                transform=ax02.transAxes,
                fontsize=8.1,
                color="black",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#cbd5e1", alpha=0.88),
            )
        ax02.set_title(
            "Stage-3 LLOWFS Differential Signal\n"
            "(aol3_imWFS2 → dm02 ZPO → aol2_wfszpo)",
            fontsize=10.4,
            fontweight="bold",
        )
        ax02.set_xlabel("x [pix]")
        ax02.set_ylabel("y [pix]")

        # (1, 0) & (1, 1): DL vs Closed-Loop Coronagraphic H-band PSFs
        c_dl = np.load(os.path.join(out_dir, "psf_nir_coro_dl.npy"))
        c_cl = np.load(os.path.join(out_dir, "psf_nir_coro.npy"))
        c0_p = c_cl.shape[1] // 2
        pix_arc = pix_mas_c / 1000.0
        ld_arc = ld_mas_c / 1000.0
        hw_p = min(c0_p, int(round(1.35 / pix_arc)))
        ext_k = [-hw_p * pix_arc, hw_p * pix_arc, -hw_p * pix_arc, hw_p * pix_arc]
        coro_panels = [
            (
                axesk[1, 0],
                c_dl,
                "Diffraction-Limited Lyot Coronagraph\n(psf_nir_coro_dl, turb = 0)",
                coro_m["dl"],
            ),
            (
                axesk[1, 1],
                c_cl,
                f"Closed-Loop Lyot Coronagraph\n(psf_nir_coro, {seeing_top:.2f}\" @ 0.50 µm)",
                coro_m["closed_loop"],
            ),
        ]
        im_cp = None
        for idx_cp, (axc, arr_c, ttl_c, m_blk) in enumerate(coro_panels):
            sub_c = np.clip(arr_c[c0_p - hw_p : c0_p + hw_p, c0_p - hw_p : c0_p + hw_p], 1e-8, 1.0)
            im_cp = axc.imshow(
                sub_c,
                origin="lower",
                extent=ext_k,
                cmap="inferno",
                norm=LogNorm(vmin=1e-6, vmax=3e-2),
                interpolation="nearest",
            )
            axc.add_patch(
                Circle(
                    (0.0, 0.0),
                    spot_ld * ld_arc,
                    fill=False,
                    ls="-",
                    lw=1.2,
                    ec="white",
                    alpha=0.90,
                    label=f"Spot {spot_ld:.1f} λ/D",
                )
            )
            axc.add_patch(
                Circle(
                    (0.0, 0.0),
                    23.0 * ld_arc,
                    fill=False,
                    ls=":",
                    lw=1.0,
                    ec="lime",
                    alpha=0.85,
                    label="SCExAO 23 λ/D",
                )
            )
            if idx_cp == 1:
                axc.legend(
                    loc="upper right",
                    fontsize=7.8,
                    facecolor="#10141c",
                    edgecolor="#556070",
                    labelcolor="white",
                    framealpha=0.85,
                )
            axc.set_title(ttl_c, fontsize=10.4, fontweight="bold")
            axc.set_xlabel("ΔRA [arcsec]")
            axc.set_ylabel("ΔDec [arcsec]")
            axc.text(
                0.03,
                0.04,
                f"Peak Raw   = {m_blk['peak_raw_contrast']:.2e}\n"
                f"⟨3..10λ/D⟩ = {m_blk['mean_raw_contrast_3_10ld']:.2e}\n"
                f"⟨5..20λ/D⟩ = {m_blk['mean_raw_contrast_5_20ld']:.2e}",
                transform=axc.transAxes,
                fontsize=8.1,
                color="white",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.74),
            )
            cb_c = figk.colorbar(im_cp, ax=axc, shrink=0.86, pad=0.02)
            cb_c.set_label("Raw Contrast [I / I_DL(0)]", fontsize=8.8)

        # (1, 2): Radial Raw & Planet-Throughput-Normalized Contrast Curves
        ax12 = axesk[1, 2]
        pr = coro_m["profiles"]
        r_ld_v = np.asarray(pr["rad_ld"], dtype=float)
        unocc_v = np.asarray(pr["unocc_cl"], dtype=float)
        if np.any(unocc_v > 0):
            sr_un_pct = coro_m["closed_loop"]["nir_unocculted_strehl"] * 100.0
            ax12.semilogy(
                r_ld_v,
                np.clip(unocc_v, 1e-8, 2.0),
                color="#64748b",
                ls="--",
                lw=1.5,
                label=f"Unocculted CL PSF (SR={sr_un_pct:.1f}%)",
            )
        ax12.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_planet"], dtype=float), 1e-8, 2.0),
            color="#dc2626",
            ls="-",
            lw=2.2,
            label="Coro CL Planet Contrast (Lyot+SR corr.)",
        )
        ax12.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_5sigma_planet"], dtype=float), 1e-8, 2.0),
            color="#f59e0b",
            ls="-.",
            lw=1.7,
            label="Coro CL 5σ Speckle Contrast",
        )
        ax12.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_raw"], dtype=float), 1e-8, 2.0),
            color="#2563eb",
            ls="-",
            lw=1.8,
            label="Coro CL Raw Intensity [I/I_DL(0)]",
        )
        ax12.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["dl_raw"], dtype=float), 1e-8, 2.0),
            color="#111827",
            ls=":",
            lw=1.5,
            label="Coro DL Raw Floor (turb=0)",
        )
        ax12.axvspan(0.0, spot_ld, color="#94a3b8", alpha=0.22, label=f"Spot IWA ({spot_ld:.1f} λ/D)")
        ax12.axvline(23.0, color="green", ls=":", lw=1.2, alpha=0.80)
        ax12.set_xlim(0.0, 32.0)
        ax12.set_ylim(3e-7, 1.5)
        ax12.grid(True, which="both", alpha=0.28)
        ax12.set_title(
            "H-Band Radial Contrast vs Separation", fontsize=10.4, fontweight="bold"
        )
        ax12.set_xlabel("Angular Separation [λ/D at 1.65 µm]")
        ax12.set_ylabel("Azimuthal Contrast")
        sec12 = ax12.secondary_xaxis(
            "top",
            functions=(
                lambda x, s=ld_mas_c: x * s,
                lambda m, s=ld_mas_c: m / s,
            ),
        )
        sec12.set_xlabel("Separation [mas]", fontsize=8.8)
        ax12.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

        figk.savefig(os.path.join(out_dir, "coro_lowfs_summary.png"), dpi=180)
        plt.close(figk)

    if (
        _want_plot(14)
        and coro_m
        and os.path.exists(os.path.join(out_dir, "psf_nir_unocc_dl.npy"))
        and os.path.exists(os.path.join(out_dir, "psf_nir_unocc_cl.npy"))
        and os.path.exists(os.path.join(out_dir, "psf_nir_coro_dl.npy"))
        and os.path.exists(os.path.join(out_dir, "psf_nir_coro.npy"))
    ):
        figba, axesba = plt.subplots(2, 3, figsize=(16.0, 9.6), constrained_layout=True)
        spot_ld = float(coro_m["spot_radius_ld"])
        ld_mas_c = float(coro_m["ld_mas"])
        pix_mas_c = float(coro_m["pixscale_mas"])
        pix_arc = pix_mas_c / 1000.0
        ld_arc = ld_mas_c / 1000.0
        bud_ba = coro_m.get("lowfs_light_budget") or {}
        bdl_ba = bud_ba.get("diffraction_limited") or {}
        bcl_ba = bud_ba.get("closed_loop") or {}

        figba.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — H-Band Focal-Plane PSF "
            f"Before vs After Lyot Coronagraph ({phys_t_top:.1f} s)\n"
            f"(λ₀ = {coro_m['lambda_um']:.2f} µm, {coro_m['bw_frac']*100:.0f}% BW, "
            f"N = {coro_m['nlambda']}ch; Occulting Spot R = {spot_ld:.1f} λ/D = "
            f"{coro_m['spot_iwa_mas']:.0f} mas; Shared I/I_DL(0) Scale)",
            fontsize=12.2,
            fontweight="bold",
        )

        u_dl = np.load(os.path.join(out_dir, "psf_nir_unocc_dl.npy"))
        c_dl = np.load(os.path.join(out_dir, "psf_nir_coro_dl.npy"))
        u_cl = np.load(os.path.join(out_dir, "psf_nir_unocc_cl.npy"))
        c_cl = np.load(os.path.join(out_dir, "psf_nir_coro.npy"))
        c0_ba = c_cl.shape[1] // 2
        hw_ba = min(c0_ba, int(round(1.25 / pix_arc)))
        ext_ba = [-hw_ba * pix_arc, hw_ba * pix_arc, -hw_ba * pix_arc, hw_ba * pix_arc]

        dl_abs_pct = bdl_ba.get("frac_coro_in_fpm_absorbed", 0.882) * 100.0
        cl_abs_pct = bcl_ba.get("frac_coro_in_fpm_absorbed", 0.840) * 100.0
        sr_h_pct = coro_m["closed_loop"]["nir_unocculted_strehl"] * 100.0
        dl_m = coro_m["dl"]
        cl_m = coro_m["closed_loop"]

        ba_panels = [
            (
                axesba[0, 0],
                u_dl,
                "BEFORE Coronagraph — Diffraction-Limited\n(psf_nir_dl, turb = 0)",
                False,
                f"Peak       = 1.000 I_DL(0)\n"
                f"FPM <3λ/D  = {dl_abs_pct:.1f}% (absorbed)\n"
                f"Halo >3λ/D = {100.0 - dl_abs_pct:.1f}% (→ Lyot)",
            ),
            (
                axesba[0, 1],
                c_dl,
                "AFTER Lyot Coronagraph — Diffraction-Limited\n(psf_nir_coro_dl, turb = 0)",
                True,
                f"Peak Raw   = {dl_m['peak_raw_contrast']:.2e}\n"
                f"Tot Leak   = {dl_m['total_leakage_frac']*100:.3f}%\n"
                f"⟨3..10λ/D⟩ = {dl_m['mean_raw_contrast_3_10ld']:.2e}",
            ),
            (
                axesba[1, 0],
                u_cl,
                f"BEFORE Coronagraph — Closed-Loop ({seeing_top:.2f}\" @ 0.50 µm)\n"
                f"(psf_nir_final, Strehl = {sr_h_pct:.1f}%)",
                False,
                f"Peak SR_H  = {sr_h_pct:.1f}%\n"
                f"FPM <3λ/D  = {cl_abs_pct:.1f}% (absorbed)\n"
                f"Halo >3λ/D = {100.0 - cl_abs_pct:.1f}% (→ Lyot)",
            ),
            (
                axesba[1, 1],
                c_cl,
                f"AFTER Lyot Coronagraph — Closed-Loop ({seeing_top:.2f}\" @ 0.50 µm)\n"
                f"(psf_nir_coro, +Stage-3 LLOWFS)",
                True,
                f"Peak Raw   = {cl_m['peak_raw_contrast']:.2e}\n"
                f"Tot Leak   = {cl_m['total_leakage_frac']*100:.2f}%\n"
                f"⟨3..10λ/D⟩ = {cl_m['mean_raw_contrast_3_10ld']:.2e} "
                f"(Pl {cl_m['mean_planet_contrast_3_10ld']:.1e})",
            ),
        ]

        for idx_b, (axb, arr_b, ttl_b, is_after, btxt) in enumerate(ba_panels):
            sub_b = np.clip(
                arr_b[c0_ba - hw_ba : c0_ba + hw_ba, c0_ba - hw_ba : c0_ba + hw_ba],
                3e-7,
                1.0,
            )
            im_b = axb.imshow(
                sub_b,
                origin="lower",
                extent=ext_ba,
                cmap="inferno",
                norm=LogNorm(vmin=3e-7, vmax=1.0),
                interpolation="nearest",
            )
            axb.add_patch(
                Circle(
                    (0.0, 0.0),
                    spot_ld * ld_arc,
                    fill=False,
                    ls="-" if is_after else "--",
                    lw=1.25,
                    ec="white" if is_after else "#22d3ee",
                    alpha=0.92,
                    label=f"Spot {spot_ld:.1f} λ/D",
                )
            )
            axb.add_patch(
                Circle(
                    (0.0, 0.0),
                    23.0 * ld_arc,
                    fill=False,
                    ls=":",
                    lw=1.0,
                    ec="lime",
                    alpha=0.85,
                    label="SCExAO 23 λ/D",
                )
            )
            if idx_b in (0, 1):
                axb.legend(
                    loc="upper right",
                    fontsize=7.6,
                    facecolor="#10141c",
                    edgecolor="#556070",
                    labelcolor="white",
                    framealpha=0.85,
                )
            axb.set_title(ttl_b, fontsize=10.2, fontweight="bold")
            axb.set_xlabel("ΔRA [arcsec]")
            axb.set_ylabel("ΔDec [arcsec]")
            axb.text(
                0.03,
                0.04,
                btxt,
                transform=axb.transAxes,
                fontsize=8.0,
                color="white",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.26", fc="black", ec="none", alpha=0.76),
            )
            cb_b = figba.colorbar(im_b, ax=axb, shrink=0.86, pad=0.02)
            cb_b.set_label("Intensity [I / I_DL(0)]", fontsize=8.8)

        pr = coro_m["profiles"]
        r_ld_v = np.asarray(pr["rad_ld"], dtype=float)

        # (0, 2): Diffraction-Limited Before vs After Radial Profiles
        ax_dl_r = axesba[0, 2]
        ax_dl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr.get("unocc_dl", pr["unocc_cl"]), dtype=float), 1e-8, 2.0),
            color="#334155",
            ls="--",
            lw=1.8,
            label="Before Coro (Unocculted DL PSF)",
        )
        ax_dl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["dl_planet"], dtype=float), 1e-8, 2.0),
            color="#dc2626",
            ls="-",
            lw=2.0,
            label="After Coro Planet Contrast (η_peak corr.)",
        )
        ax_dl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["dl_raw"], dtype=float), 1e-8, 2.0),
            color="#2563eb",
            ls="-",
            lw=1.7,
            label="After Coro Raw Intensity [I/I_DL(0)]",
        )
        ax_dl_r.axvspan(0.0, spot_ld, color="#94a3b8", alpha=0.22, label=f"FPM ({spot_ld:.1f} λ/D)")
        ax_dl_r.axvline(23.0, color="green", ls=":", lw=1.1, alpha=0.80)
        ax_dl_r.set_xlim(0.0, 30.0)
        ax_dl_r.set_ylim(1e-7, 1.5)
        ax_dl_r.grid(True, which="both", alpha=0.28)
        ax_dl_r.set_title(
            "Diffraction-Limited Radial Profile (turb = 0)",
            fontsize=10.2,
            fontweight="bold",
        )
        ax_dl_r.set_xlabel("Angular Separation [λ/D at 1.65 µm]")
        ax_dl_r.set_ylabel("Azimuthal Mean [I / I_DL(0)]")
        sec_dl = ax_dl_r.secondary_xaxis(
            "top",
            functions=(lambda x, s=ld_mas_c: x * s, lambda m, s=ld_mas_c: m / s),
        )
        sec_dl.set_xlabel("Separation [mas]", fontsize=8.6)
        ax_dl_r.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

        # (1, 2): Closed-Loop Before vs After Radial Profiles
        ax_cl_r = axesba[1, 2]
        ax_cl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["unocc_cl"], dtype=float), 1e-8, 2.0),
            color="#334155",
            ls="--",
            lw=1.8,
            label=f"Before Coro CL PSF (SR={sr_h_pct:.1f}%)",
        )
        ax_cl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_planet"], dtype=float), 1e-8, 2.0),
            color="#dc2626",
            ls="-",
            lw=2.1,
            label="After Coro CL Planet Contrast",
        )
        ax_cl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_5sigma_planet"], dtype=float), 1e-8, 2.0),
            color="#f59e0b",
            ls="-.",
            lw=1.6,
            label="After Coro CL 5σ Speckle Contrast",
        )
        ax_cl_r.semilogy(
            r_ld_v,
            np.clip(np.asarray(pr["cl_raw"], dtype=float), 1e-8, 2.0),
            color="#2563eb",
            ls="-",
            lw=1.8,
            label="After Coro CL Raw Intensity [I/I_DL(0)]",
        )
        ax_cl_r.axvspan(0.0, spot_ld, color="#94a3b8", alpha=0.22, label=f"FPM ({spot_ld:.1f} λ/D)")
        ax_cl_r.axvline(23.0, color="green", ls=":", lw=1.1, alpha=0.80)
        ax_cl_r.set_xlim(0.0, 30.0)
        ax_cl_r.set_ylim(3e-7, 1.5)
        ax_cl_r.grid(True, which="both", alpha=0.28)
        ax_cl_r.set_title(
            f"Closed-Loop Radial Profile ({seeing_top:.2f}\" @ 0.50 µm)",
            fontsize=10.2,
            fontweight="bold",
        )
        ax_cl_r.set_xlabel("Angular Separation [λ/D at 1.65 µm]")
        ax_cl_r.set_ylabel("Azimuthal Mean / Contrast")
        sec_cl = ax_cl_r.secondary_xaxis(
            "top",
            functions=(lambda x, s=ld_mas_c: x * s, lambda m, s=ld_mas_c: m / s),
        )
        sec_cl.set_xlabel("Separation [mas]", fontsize=8.6)
        ax_cl_r.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

        figba.savefig(os.path.join(out_dir, "coro_before_after_psf.png"), dpi=180)
        plt.close(figba)

    if (
        _want_plot(15)
        and coro_m
        and os.path.exists(os.path.join(out_dir, "coro_pup_lyot.npy"))
        and os.path.exists(os.path.join(out_dir, "coro_pre_lyot_dl.npy"))
        and os.path.exists(os.path.join(out_dir, "coro_pre_lyot.npy"))
    ):
        bud_ly = coro_m.get("lowfs_light_budget") or {}
        bdl_ly = bud_ly.get("diffraction_limited") or {}
        bcl_ly = bud_ly.get("closed_loop") or {}
        if bdl_ly and bcl_ly:
            figly, axesly = plt.subplots(2, 3, figsize=(16.2, 9.8), constrained_layout=True)
            ly = coro_m["lyot_stop"]
            lo = coro_m["llowfs"]
            spot_ld = float(coro_m["spot_radius_ld"])
            refl_r = float(coro_m["lowfs_refl"])
            up_h = float(bud_ly.get("upstream_ao_h_tput", 0.867))
            is_cone = str(coro_m.get("coro_type", "")) == "cone_pedestal"
            w_sc = float(coro_m.get("wide_lyot_scale", 1.0))
            if is_cone:
                fpm_hdr = (
                    f"Cone FPM D = {coro_m.get('fpm_diam_um', 170.0):.0f} µm "
                    f"(R = {spot_ld:.2f} λ/D, h = {coro_m.get('fpm_cone_h_um', 7.37):.2f}+"
                    f"{coro_m.get('fpm_ped_h_um', 6.0):.1f} µm {coro_m.get('fpm_mat', 'IP-S')})"
                )
                loss_lbl = "Outside Lyot"
            else:
                fpm_hdr = f"Spot R = {spot_ld:.1f} λ/D"
                loss_lbl = "FPM Absorb  "

            figly.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — Light Incident on Lyot Stop & "
                f"Reflective-Lyot LOWFS Power Budget\n"
                f"(H-Band 1.65 µm, 18% BW; {fpm_hdr}; "
                f"Lyot Outer/Obs = {ly['outer']:.2f}/{ly['obs']:.2f}, r = {refl_r:.2f} → "
                f"+{lo['defocus_nm']:.0f} nm Z4 Defocused 64×64 LOWFS @ {lo['rate_hz']:.0f} Hz)",
                fontsize=12.0,
                fontweight="bold",
            )

            pup_ly = np.load(os.path.join(out_dir, "coro_pup_lyot.npy"))
            p_amp, l_amp = pup_ly[0], pup_ly[1]
            wide_ly_p = os.path.join(out_dir, "coro_lyot_wide.npy")
            l_pre_amp = (
                np.load(wide_ly_p) if (w_sc > 1.001 and os.path.exists(wide_ly_p)) else l_amp
            )
            p_int = p_amp**2
            l_pre_int = l_pre_amp**2
            pup_sum = max(float(np.sum(p_int)), 1.0)
            nwf_c = p_amp.shape[0]
            hm_c = 0.5 * nwf_c * (tel_d / (0.9375 * nwf_c))
            ext_c = [-hm_c, hm_c, -hm_c, hm_c]
            hm_lo = hm_c * w_sc
            ext_lo = [-hm_lo, hm_lo, -hm_lo, hm_lo]

            pre_dl_raw = np.load(os.path.join(out_dir, "coro_pre_lyot_dl.npy")).astype(np.float64)
            pre_cl_raw = np.load(os.path.join(out_dir, "coro_pre_lyot.npy")).astype(np.float64)
            f_pre_dl = float(bdl_ly["frac_coro_in_incident_on_lyot"])
            f_pre_cl = float(bcl_ly["frac_coro_in_incident_on_lyot"])
            pre_dl_n = pre_dl_raw * (f_pre_dl * pup_sum / max(float(np.sum(pre_dl_raw)), 1e-30))
            pre_cl_n = pre_cl_raw * (f_pre_cl * pup_sum / max(float(np.sum(pre_cl_raw)), 1e-30))
            refl_cl_n = (refl_r**2) * np.maximum(0.0, 1.0 - l_pre_int) * pre_cl_n

            pup_panels = [
                (
                    axesly[0, 0],
                    p_int,
                    l_amp,
                    ext_c,
                    f"Coronagraph Input Pupil |E_in|²\n(b_nir_sci, Before {fpm_hdr})",
                    f"Coro-In H-Band = 100.00%\n"
                    f"= {up_h*100:.1f}% of b_pup H-Band\n"
                    f"= {up_h*float(bud_ly.get('tput_tel', 0.20))*100:.2f}% of Sky H-Band",
                ),
                (
                    axesly[0, 1],
                    pre_dl_n,
                    l_pre_amp,
                    ext_lo,
                    "Light Incident on Lyot Stop — DL (turb = 0)\n"
                    "(coro_pre_lyot_dl, Cyan = Lyot Stop Edge)",
                    f"Inc on Lyot = {f_pre_dl*100:.2f}% coro-in\n"
                    f"{loss_lbl} = {bdl_ly['frac_coro_in_fpm_absorbed']*100:.2f}%\n"
                    f"Lyot T / R  = {bdl_ly['frac_coro_in_lyot_transmitted_raw']*100:.2f}% / "
                    f"{bdl_ly['frac_coro_in_reflected_to_lowfs_beam']*100:.2f}%",
                ),
                (
                    axesly[0, 2],
                    pre_cl_n,
                    l_pre_amp,
                    ext_lo,
                    f"Light Incident on Lyot Stop — CL ({seeing_top:.2f}\" @ 0.50 µm)\n"
                    "(coro_pre_lyot, Cyan = Lyot Stop Edge)",
                    f"Inc on Lyot = {f_pre_cl*100:.2f}% coro-in\n"
                    f"{loss_lbl} = {bcl_ly['frac_coro_in_fpm_absorbed']*100:.2f}%\n"
                    f"Lyot T / R  = {bcl_ly['frac_coro_in_lyot_transmitted_raw']*100:.2f}% / "
                    f"{bcl_ly['frac_coro_in_reflected_to_lowfs_beam']*100:.2f}%",
                ),
                (
                    axesly[1, 0],
                    refl_cl_n,
                    l_pre_amp,
                    ext_lo,
                    "Light Reflected by Lyot Stop → b_lowfs (CL)\n"
                    f"(r²(1 - |L|²)|E_pre_Lyot|², R = {refl_r**2*100:.2f}%)",
                    f"Refl b_lowfs = "
                    f"{bcl_ly['frac_coro_in_reflected_to_lowfs_beam']*100:.2f}% coro-in\n"
                    f"= {bcl_ly['frac_coro_in_reflected_to_lowfs_beam']*up_h*100:.2f}% "
                    f"of b_pup H-Band\n"
                    f"Blocked Mask = {bcl_ly['frac_coro_in_lyot_blocked']*100:.2f}% coro-in",
                ),
            ]

            for idx_p, (axp, arr_p, cont_p, ext_p, ttl_p, ptxt) in enumerate(pup_panels):
                im_p = axp.imshow(
                    np.clip(arr_p, 3e-4, 1.5),
                    origin="lower",
                    extent=ext_p,
                    cmap="inferno",
                    norm=LogNorm(vmin=3e-4, vmax=1.5),
                    interpolation="nearest",
                )
                axp.contour(
                    cont_p,
                    levels=[0.5],
                    extent=ext_p,
                    origin="lower",
                    colors=["#22d3ee"],
                    linewidths=0.95,
                    linestyles="--" if idx_p == 0 else "-",
                )
                axp.set_title(ttl_p, fontsize=10.1, fontweight="bold")
                axp.set_xlabel("x [m]")
                axp.set_ylabel("y [m]")
                axp.text(
                    0.03,
                    0.04,
                    ptxt,
                    transform=axp.transAxes,
                    fontsize=7.9,
                    color="white",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.78),
                )
                cb_p = figly.colorbar(im_p, ax=axp, shrink=0.86, pad=0.02)
                cb_p.set_label("Pupil Intensity [I / I_in,clear]", fontsize=8.6)

            # (1, 1): Defocused 64x64 LOWFS Camera Image
            ax_cam = axesly[1, 1]
            lo_npy_p = os.path.join(out_dir, "det_wfs_lowfs.npy")
            if os.path.exists(lo_npy_p):
                det_lo = np.maximum(np.load(lo_npy_p) - 100.0, 0.5)
                vmax_lo = max(10.0, float(np.percentile(det_lo, 99.8)))
                im_cam = ax_cam.imshow(
                    det_lo,
                    origin="lower",
                    cmap="magma",
                    norm=LogNorm(vmin=1.0, vmax=vmax_lo),
                    interpolation="nearest",
                )
                cb_cam = figly.colorbar(im_cam, ax=ax_cam, shrink=0.86, pad=0.02)
                cb_cam.set_label("Net Detector [ADU / frame]", fontsize=8.8)
                f_ci_cam = bcl_ly["frac_coro_in_reaching_lowfs_cam_fov"] * 100.0
                f_ph_cam = bcl_ly["frac_entrance_pup_h_reaching_lowfs_cam_fov"] * 100.0
                f_sk_cam = bcl_ly["frac_sky_h_reaching_lowfs_cam_fov"] * 100.0
                ax_cam.text(
                    0.03,
                    0.04,
                    f"LOWFS Cam FOV = {f_ci_cam:.2f}% coro-in\n"
                    f"= {f_ph_cam:.2f}% H-pup | {f_sk_cam:.2f}% Sky H\n"
                    f"Inc = {bcl_ly['lowfs_cam_incident_ph_per_frame']:.2e} ph/fr "
                    f"({bcl_ly['lowfs_cam_detected_phe_per_frame']:.2e} e⁻/fr)",
                    transform=ax_cam.transAxes,
                    fontsize=7.9,
                    color="white",
                    family="monospace",
                    bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.78),
                )
            ax_cam.set_title(
                f"Defocused LOWFS Camera ({lo['detector']} = 32×32 λ/D)\n"
                f"(csim_wfs_lowfs @ {lo['rate_hz']:.0f} Hz, +{lo['defocus_nm']:.0f} nm Z4)",
                fontsize=10.1,
                fontweight="bold",
            )
            ax_cam.set_xlabel("x [pix]")
            ax_cam.set_ylabel("y [pix]")

            # (1, 2): 500 Hz LOWFS Light-Fraction Time Series
            ax_ts = axesly[1, 2]
            ts_npy_p = os.path.join(out_dir, "lowfs_light_ts.npy")
            coro_tp = float(bud_ly.get("coro_relay_tput", 0.92))
            def_tp = float(bud_ly.get("defocus_wfe_tput", 0.99))
            fov_r = float(bcl_ly.get("lowfs_64x64_fov_capture_fraction", 0.96))
            scale_cam = coro_tp * def_tp * fov_r

            if os.path.exists(ts_npy_p):
                ts_d = np.load(ts_npy_p)
                t_v = ts_d[:, 2]
                f_lo_inst = ts_d[:, 3] * 100.0
                f_lo_long = ts_d[:, 4] * 100.0
                f_pre_inst = ts_d[:, 5] * 100.0
                f_cam_inst = f_lo_inst * scale_cam
                f_cam_long = f_lo_long * scale_cam
                dl_cam_pct = bdl_ly["frac_coro_in_reaching_lowfs_cam_fov"] * 100.0

                ax_ts.plot(
                    t_v,
                    f_pre_inst,
                    color="#7c3aed",
                    lw=1.0,
                    alpha=0.65,
                    label=f"Incident on Lyot Stop (mean {float(np.mean(f_pre_inst)):.2f}%)",
                )
                ax_ts.plot(
                    t_v,
                    f_lo_inst,
                    color="#0284c7",
                    lw=1.05,
                    alpha=0.72,
                    label=f"Reflected into b_lowfs (mean {float(np.mean(f_lo_inst)):.2f}%)",
                )
                ax_ts.plot(
                    t_v,
                    f_cam_inst,
                    color="#10b981",
                    lw=1.15,
                    alpha=0.78,
                    label=f"Reaching LOWFS FOV inst (mean {float(np.mean(f_cam_inst)):.2f}%)",
                )
                ax_ts.plot(
                    t_v,
                    f_cam_long,
                    color="#064e3b",
                    lw=2.1,
                    label=f"Reaching LOWFS FOV cumul ({float(f_cam_long[-1]):.2f}%)",
                )
                ax_ts.axhline(
                    dl_cam_pct,
                    color="#dc2626",
                    ls="--",
                    lw=1.4,
                    label=f"DL Floor LOWFS FOV ({dl_cam_pct:.2f}%, turb=0)",
                )
                y_hi = max(22.0, float(np.percentile(f_pre_inst, 99.5)) * 1.45)
                ax_ts.set_xlim(float(t_v[0]), max(float(t_v[-1]), 0.05))
                ax_ts.set_ylim(0.0, y_hi)
                sec_y = ax_ts.secondary_yaxis(
                    "right",
                    functions=(lambda y, u=up_h: y * u, lambda yp, u=up_h: yp / max(u, 1e-6)),
                )
                sec_y.set_ylabel("Entrance-Pupil H-Band Light [%]", fontsize=8.6)
                ax_ts.set_xlabel("Physical Time [s]")
                ax_ts.set_ylabel("Coronagraph-Input H-Band Light [%]")
                ax_ts.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
            else:
                lbls_b = ["Inc Lyot", "Refl b_lowfs", "LOWFS FOV", "H-Pup FOV"]
                vals_dl = [
                    bdl_ly["frac_coro_in_incident_on_lyot"] * 100.0,
                    bdl_ly["frac_coro_in_reflected_to_lowfs_beam"] * 100.0,
                    bdl_ly["frac_coro_in_reaching_lowfs_cam_fov"] * 100.0,
                    bdl_ly["frac_entrance_pup_h_reaching_lowfs_cam_fov"] * 100.0,
                ]
                vals_cl = [
                    bcl_ly["frac_coro_in_incident_on_lyot"] * 100.0,
                    bcl_ly["frac_coro_in_reflected_to_lowfs_beam"] * 100.0,
                    bcl_ly["frac_coro_in_reaching_lowfs_cam_fov"] * 100.0,
                    bcl_ly["frac_entrance_pup_h_reaching_lowfs_cam_fov"] * 100.0,
                ]
                xb = np.arange(len(lbls_b))
                ax_ts.bar(xb - 0.17, vals_dl, 0.34, label="DL (turb=0)", color="#64748b")
                ax_ts.bar(xb + 0.17, vals_cl, 0.34, label="Closed-Loop", color="#059669")
                ax_ts.set_xticks(xb)
                ax_ts.set_xticklabels(lbls_b, fontsize=8.5)
                ax_ts.set_ylabel("Light Fraction [%]")
                ax_ts.legend(loc="upper right", fontsize=8.0)

            ax_ts.grid(True, which="both", alpha=0.28)
            ax_ts.set_title(
                "500 Hz Tracked Light Fraction to LOWFS Camera",
                fontsize=10.1,
                fontweight="bold",
            )

            figly.savefig(os.path.join(out_dir, "coro_lyot_stop_illumination.png"), dpi=180)
            plt.close(figly)

    pc_plot = data.get("predictive_control")
    if (
        _want_plot(16)
        and isinstance(pc_plot, dict)
        and pc_plot.get("enabled")
        and os.path.exists(os.path.join(out_dir, "pf_wmat_stg1.npy"))
        and os.path.exists(os.path.join(out_dir, "pf_wmat_stg2.npy"))
    ):
        figpc, axespc = plt.subplots(2, 2, figsize=(14.4, 9.2), constrained_layout=True)
        p_mode_top = str(pc_plot.get("pf_mode", "ar")).lower()
        p_blk_top = int(pc_plot.get("pf_blocksize", 128))
        p_ord_top = int(pc_plot.get("pf_order", 8))
        p_mix_top = float(pc_plot.get("pf_mix", 0.90))
        if p_mode_top == "eof":
            pc_hdr = (
                f"PSOL Block-EOF(B={p_blk_top}, P={p_ord_top}) Predictive Control "
                f"Summary (mkEOFPF + applyEOFPF + mfilt)"
            )
        else:
            pc_hdr = (
                f"PSOL AR({p_ord_top}) Predictive Control "
                f"Summary (mkARPF + applyARPF + mfilt)"
            )
        figpc.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — {pc_hdr}\n"
            f"(Seeing = {seeing_top:.2f}\" @ 0.50 µm, r₀ = {r0_top_cm:.1f} cm, "
            f"Mix = {p_mix_top:.2f}, Stg1 = 1 kHz J PyWFS, Stg2 = 2 kHz Vis PyWFS)",
            fontsize=11.8,
            fontweight="bold",
        )
        for col_i, (stg_idx, stg_key, stg_lbl) in enumerate(
            (
                (1, "stage1", "Stage 1 (AO3k, 1.0 kHz)"),
                (2, "stage2", "Stage 2 (SCExAO, 2.0 kHz)"),
            )
        ):
            st_pc = pc_plot.get(stg_key, {})
            wmat = np.load(os.path.join(out_dir, f"pf_wmat_stg{stg_idx}.npy"))
            p_o, n_m = wmat.shape
            modes = np.arange(n_m)

            ax_top = axespc[0, col_i]
            dc_g = np.sum(wmat, axis=0)
            n2_p = os.path.join(out_dir, f"pf_n2_stg{stg_idx}.npy")
            if os.path.exists(n2_p):
                n2_g = np.sqrt(np.maximum(np.load(n2_p), 0.0))
                n2_lbl = "Total Noise Gain ‖Fₘ‖₂"
            else:
                n2_g = np.sqrt(np.sum(wmat**2, axis=0))
                n2_lbl = "Noise Gain ‖w‖₂"
            ax_top.plot(modes, wmat[0], color="#2563eb", lw=1.0, alpha=0.82, label="Tap w₀ (t)")
            if p_o > 1:
                ax_top.plot(
                    modes, wmat[1], color="#ea580c", lw=0.95, alpha=0.78, label="Tap w₁ (t−1)"
                )
            if p_o > 2:
                ax_top.plot(
                    modes, wmat[2], color="#059669", lw=0.9, alpha=0.72, label="Tap w₂ (t−2)"
                )
            ax_top.plot(
                modes, dc_g, color="#0f172a", lw=1.5, ls="--", label="Self DC Gain Σwₖ"
            )
            ax_top.plot(
                modes, n2_g, color="#9333ea", lw=1.3, ls=":", label=n2_lbl
            )
            ax_top.axhline(0.0, color="#64748b", lw=0.7, alpha=0.6)
            ax_top.set_xlim(0, max(1, n_m - 1))
            if p_mode_top == "eof":
                sub_t = (
                    f"{stg_lbl} — Learned Block-EOF(B={p_blk_top}, P={p_o}) Weights\n"
                    f"(PFlat = {st_pc.get('pflatency_fr', 0):.2f} fr, "
                    f"Off-Diag = {st_pc.get('offdiag_frac', 0)*100.0:.1f}%, "
                    f"ΔVar vs Lag = {st_pc.get('var_red_pct', 0):.1f}%)"
                )
            else:
                sub_t = (
                    f"{stg_lbl} — Learned AR({p_o}) Filter Weights\n"
                    f"(PFlatency = {st_pc.get('pflatency_fr', 0):.2f} fr, "
                    f"Updates = {st_pc.get('n_updates', 0)}, "
                    f"ΔVar vs Lag = {st_pc.get('var_red_pct', 0):.1f}%)"
                )
            ax_top.set_title(
                sub_t,
                fontsize=10.2,
                fontweight="bold",
            )
            ax_top.set_xlabel("Modal Index")
            ax_top.set_ylabel("Filter Weight / Gain")
            ax_top.grid(True, alpha=0.28)
            ax_top.legend(loc="best", fontsize=7.8, ncol=2, framealpha=0.9)

            ax_bot = axespc[1, col_i]
            ol_p = os.path.join(out_dir, f"pf_mvalOLrms_stg{stg_idx}.npy")
            pr_p = os.path.join(out_dir, f"pf_mvalPFresrms_stg{stg_idx}.npy")
            wf_p = os.path.join(out_dir, f"pf_mvalWFSrms_stg{stg_idx}.npy")
            mx_p = os.path.join(out_dir, f"pf_mPFmix_stg{stg_idx}.npy")
            if os.path.exists(ol_p):
                v_ol = np.maximum(np.load(ol_p) * 1e3, 1e-3)
                ax_bot.semilogy(
                    modes[: len(v_ol)],
                    v_ol,
                    color="#dc2626",
                    lw=1.0,
                    alpha=0.80,
                    label=f"PSOL Open-Loop ({st_pc.get('quad_ol_rms', 0)*1e3:.1f} nm)",
                )
            if os.path.exists(wf_p):
                v_wf = np.maximum(np.load(wf_p) * 1e3, 1e-3)
                ax_bot.semilogy(
                    modes[: len(v_wf)],
                    v_wf,
                    color="#2563eb",
                    lw=1.0,
                    alpha=0.85,
                    label=f"Closed-Loop WFS ({st_pc.get('quad_wfs_rms', 0)*1e3:.1f} nm)",
                )
            if os.path.exists(pr_p):
                v_pr = np.maximum(np.load(pr_p) * 1e3, 1e-3)
                pr_lbl = "EOF Pred Residual" if p_mode_top == "eof" else "AR Pred Residual"
                ax_bot.semilogy(
                    modes[: len(v_pr)],
                    v_pr,
                    color="#059669",
                    lw=0.95,
                    alpha=0.78,
                    label=f"{pr_lbl} ({st_pc.get('quad_pfres_rms', 0)*1e3:.1f} nm)",
                )
            ax_r_bot = None
            if os.path.exists(mx_p):
                v_mx = np.load(mx_p)
                ax_r_bot = ax_bot.twinx()
                ax_r_bot.plot(
                    modes[: len(v_mx)],
                    v_mx,
                    color="#475569",
                    lw=1.4,
                    ls="--",
                    label="Applied PF Mix",
                )
                ax_r_bot.set_ylim(0.0, 1.32)
                ax_r_bot.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                ax_r_bot.set_ylabel("PF Mixing Weight", fontsize=8.8, color="#475569")
            ax_bot.set_xlim(0, max(1, n_m - 1))
            _yb_lo, _yb_hi = ax_bot.get_ylim()
            ax_bot.set_ylim(_yb_lo, _yb_hi * 3.4)
            ax_bot.set_title(
                f"{stg_lbl} — PSOL vs Closed-Loop Modal RMS Spectrum",
                fontsize=10.2,
                fontweight="bold",
            )
            ax_bot.set_xlabel("Modal Index")
            ax_bot.set_ylabel("Modal Amplitude RMS [nm]")
            ax_bot.grid(True, which="both", alpha=0.28)
            _hb, _lb = ax_bot.get_legend_handles_labels()
            if ax_r_bot is not None:
                _hr, _lr = ax_r_bot.get_legend_handles_labels()
                _hb, _lb = _hb + _hr, _lb + _lr
            ax_bot.legend(_hb, _lb, loc="upper right", fontsize=7.5, ncol=2, framealpha=0.92)

        figpc.savefig(os.path.join(out_dir, "predictive_control_summary_2x2.png"), dpi=180)
        plt.close(figpc)

    c2d_plot = data.get("calib_2wfs1dm")
    if (
        _want_plot(17)
        and isinstance(c2d_plot, dict)
        and c2d_plot.get("enabled")
        and os.path.exists(os.path.join(out_dir, "calib2wfs_Mdb.npy"))
        and os.path.exists(os.path.join(out_dir, "calib2wfs_Mab.npy"))
    ):
        fig2w, axes2w = plt.subplots(2, 2, figsize=(14.6, 9.5), constrained_layout=True)
        w_ord_c = int(c2d_plot.get("whiten_order", 4))
        nfr_c = int(c2d_plot.get("nframes", 0))
        lag_db_c = float(c2d_plot.get("lag_db_fr", 2.5))
        lag_ab_c = float(c2d_plot.get("lag_ab_fr", 0.0))
        fig2w.suptitle(
            f"Subaru {tel_d:.2f} m AO3k + SCExAO — Two-WFS + Inter-Stage DM Telemetry Calibration "
            f"(B = Mab A + Mdb D)\n"
            f"(N = {nfr_c} aligned frames, AR({w_ord_c}) whitening W(z), "
            f"lag_DB = {lag_db_c:.2f} fr, lag_AB = {lag_ab_c:+.2f} fr)",
            fontsize=11.8,
            fontweight="bold",
        )

        # Panel (0,0): Conditional DM excitation eta_D (Unwhitened vs Whitened) + W(z) inset
        ax00 = axes2w[0, 0]
        eta_w = np.load(os.path.join(out_dir, "calib2wfs_eta_d.npy")).ravel()
        eta_r = np.load(os.path.join(out_dir, "calib2wfs_eta_d_raw.npy")).ravel()
        md_idx = np.arange(len(eta_w))
        ax00.plot(
            md_idx,
            eta_r,
            color="#dc2626",
            lw=1.4,
            ls="--",
            alpha=0.85,
            label=f"Unwhitened (med η_D = {float(c2d_plot.get('eta_d_raw_med', 0)):.3f})",
        )
        ax00.plot(
            md_idx,
            eta_w,
            color="#2563eb",
            lw=1.7,
            label=f"AR({w_ord_c})-Whitened W(z) (med η_D = {float(c2d_plot.get('eta_d_white_med', 0)):.3f})",
        )
        ax00.fill_between(md_idx, eta_r, eta_w, color="#3b82f6", alpha=0.14)
        ax00.set_ylim(0.0, 1.05)
        ax00.set_xlim(0, max(1, len(eta_w) - 1))
        ax00.set_xlabel("Stage-2 DM Mode Index")
        ax00.set_ylabel("Conditional Excitation η_D = S_D / Σ_DD")
        ax00.set_title("Breaking Closed-Loop Collinearity via W(z)", fontsize=10.3, fontweight="bold")
        ax00.grid(True, alpha=0.28)
        ax00.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
        taps_p = os.path.join(out_dir, "calib2wfs_ar_taps.npy")
        if os.path.exists(taps_p):
            taps = np.load(taps_p).ravel()
            if len(taps) >= 2:
                ax_in = ax00.inset_axes([0.55, 0.37, 0.42, 0.34])
                w_f = np.linspace(0.0, np.pi, 128)
                z_inv = np.exp(-1j * np.outer(w_f, np.arange(len(taps))))
                H_w = np.abs(z_inv @ taps)
                H_db = 20.0 * np.log10(np.maximum(H_w, 1e-4))
                ax_in.plot(w_f / np.pi, H_db, color="#0f172a", lw=1.4)
                ax_in.axhline(0.0, color="#64748b", lw=0.7, ls=":")
                ax_in.set_title(r"$|W(e^{j\omega})|$ [dB]", fontsize=8.0, pad=2)
                ax_in.set_xlabel(r"$f / f_{\mathrm{Nyq}}$", fontsize=7.4, labelpad=1.5)
                ax_in.tick_params(labelsize=6.8)
                ax_in.grid(True, alpha=0.3)

        # Panel (0,1): Recovered Mdb diagonal (Unwhitened vs Whitened vs selfRM truth)
        ax01 = axes2w[0, 1]
        mdb_w = np.load(os.path.join(out_dir, "calib2wfs_mdb_diag.npy")).ravel()
        mdb_r = np.load(os.path.join(out_dir, "calib2wfs_mdb_diag_raw.npy")).ravel()
        mx = np.arange(len(mdb_w))
        ax01.plot(
            mx,
            mdb_r,
            color="#dc2626",
            lw=1.3,
            ls=":",
            alpha=0.85,
            label=f"Unwhitened diag(Mdb) (med = {float(c2d_plot.get('mdb_diag_raw_med', 0)):.3f})",
        )
        ax01.plot(
            mx,
            mdb_w,
            color="#2563eb",
            lw=1.7,
            label=(
                f"AR({w_ord_c}) diag(Mdb) (med = {float(c2d_plot.get('mdb_diag_med', 0)):.3f}, "
                f"off = {float(c2d_plot.get('mdb_offdiag_rms', 0)):.3f})"
            ),
        )
        og_p = os.path.join(out_dir, "calib2wfs_og_selfrm.npy")
        if os.path.exists(og_p):
            og_s = np.load(og_p).ravel()[: len(mdb_w)]
            if np.any(og_s > 0):
                ax01.plot(
                    mx,
                    og_s,
                    color="#0f172a",
                    lw=1.5,
                    ls="--",
                    label=(
                        f"Active selfRM Opt. Gain "
                        f"(med = {float(c2d_plot.get('selfrm_og_med', 0)):.3f}, "
                        f"err = {float(c2d_plot.get('selfrm_rel_err', 0))*100:.1f}%)"
                    ),
                )
        ax01.set_xlim(0, max(1, len(mdb_w) - 1))
        ax01.set_ylim(0.0, max(1.05, float(np.max(mdb_w)) * 1.15))
        ax01.set_xlabel("Stage-2 Modal Index")
        ax01.set_ylabel("DM2 → WFS B Modal Gain diag(Mdb)")
        ax01.set_title("Probe-Free DM2 → WFS B Calibration vs Active selfRM", fontsize=10.3, fontweight="bold")
        ax01.grid(True, alpha=0.28)
        ax01.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

        # Panel (1,0): Calibrated Matrix Structure (|Mdb|, |Mab|, |Mda_virt| normalized tiles)
        ax10 = axes2w[1, 0]
        Mdb_m = np.load(os.path.join(out_dir, "calib2wfs_Mdb.npy"))
        Mab_m = np.load(os.path.join(out_dir, "calib2wfs_Mab.npy"))
        Mda_p = os.path.join(out_dir, "calib2wfs_Mda_virt.npy")
        Mda_m = np.load(Mda_p) if os.path.exists(Mda_p) else None
        kshow = min(30, Mdb_m.shape[0], Mdb_m.shape[1], Mab_m.shape[0], Mab_m.shape[1])
        t_mdb = np.abs(Mdb_m[:kshow, :kshow])
        t_mdb = t_mdb / max(float(np.percentile(t_mdb, 99.5)), 1e-9)
        t_mab = np.abs(Mab_m[:kshow, :kshow])
        t_mab = t_mab / max(float(np.percentile(t_mab, 99.5)), 1e-9)
        gap = np.full((kshow, 2), np.nan)
        if Mda_m is not None and Mda_m.shape[0] >= kshow and Mda_m.shape[1] >= kshow:
            t_mda = np.abs(Mda_m[:kshow, :kshow])
            t_mda = t_mda / max(float(np.percentile(t_mda, 99.5)), 1e-9)
            mosaic = np.hstack([t_mdb, gap, t_mab, gap, t_mda])
            x_ticks = [kshow * 0.5, kshow * 1.5 + 2, kshow * 2.5 + 4]
            x_lbls = ["|Mdb| (DM2→B)", "|Mab| (A→B)", "|Mda_virt| (DM2→A)"]
        else:
            mosaic = np.hstack([t_mdb, gap, t_mab])
            x_ticks = [kshow * 0.5, kshow * 1.5 + 2]
            x_lbls = ["|Mdb| (DM2→B)", "|Mab| (A→B)"]
        cmap_m = plt.get_cmap("magma").copy()
        cmap_m.set_bad(color="#ffffff")
        im10 = ax10.imshow(np.clip(mosaic, 0.0, 1.0), origin="lower", cmap=cmap_m, aspect="auto")
        ax10.set_xticks(x_ticks)
        ax10.set_xticklabels(x_lbls, fontsize=9.0, fontweight="bold")
        ax10.set_ylabel(f"Output Mode Index (0..{kshow - 1})")
        geom_note = ""
        if "geom_col_cos_med" in c2d_plot:
            geom_note = f"\nDM2→DM1 Geom Cos = {float(c2d_plot['geom_col_cos_med']):.3f}"
        ax10.set_title(
            f"Calibrated Response Matrices (Normalized |M|, top {kshow} modes){geom_note}",
            fontsize=9.6,
            fontweight="bold",
        )
        fig2w.colorbar(im10, ax=ax10, fraction=0.032, pad=0.02, label="Relative |M|")

        # Panel (1,1): Held-out contiguous temporal cross-validation R^2 per mode
        ax11 = axes2w[1, 1]
        r2_bw = np.load(os.path.join(out_dir, "calib2wfs_r2_b_w.npy")).ravel()
        r2_ol = np.load(os.path.join(out_dir, "calib2wfs_r2_ol_raw.npy")).ravel()
        r2_ar = np.load(os.path.join(out_dir, "calib2wfs_r2_a_raw.npy")).ravel()
        n_ov = min(len(r2_bw), len(r2_ar))
        xm = np.arange(n_ov)
        ax11.plot(
            xm,
            np.clip(r2_ar[:n_ov], -0.2, 1.0),
            color="#059669",
            lw=1.7,
            label=f"Virtual Upstream A = Mba B − Mda_virt D (med R² = {float(c2d_plot.get('r2_a_raw_med', 0)):.3f})",
        )
        ax11.plot(
            xm,
            np.clip(r2_ol[:n_ov], -0.2, 1.0),
            color="#ea580c",
            lw=1.4,
            ls="--",
            label=f"Pseudo-OL (B − Mdb D) vs Mab A (med R² = {float(c2d_plot.get('r2_ol_raw_med', 0)):.3f})",
        )
        ax11.plot(
            xm,
            np.clip(r2_bw[:n_ov], -0.2, 1.0),
            color="#2563eb",
            lw=1.4,
            alpha=0.85,
            label=f"Whitened Forward W(z)[B] (med R² = {float(c2d_plot.get('r2_b_w_med', 0)):.3f})",
        )
        ax11.axhline(0.0, color="#64748b", lw=0.8, ls=":")
        ax11.set_xlim(0, max(1, n_ov - 1))
        ax11.set_ylim(-0.15, 1.08)
        ax11.set_xlabel("Modal Index")
        ax11.set_ylabel("Held-Out Temporal CV R²")
        ax11.set_title(
            f"Out-of-Sample Contiguous Validation "
            f"(Train = {int(c2d_plot.get('n_train', 0))}, Test = {int(c2d_plot.get('n_test', 0))})",
            fontsize=10.2,
            fontweight="bold",
        )
        ax11.grid(True, alpha=0.28)
        ax11.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

        fig2w.savefig(os.path.join(out_dir, "calib_2wfs1dm_summary_2x2.png"), dpi=180)
        plt.close(fig2w)

    def _signed_maxpool_2d(sl, n_grid):
        h, w = sl.shape
        if h <= n_grid and w <= n_grid:
            return sl
        out = np.zeros((n_grid, n_grid), dtype=np.float64)
        for bi in range(n_grid):
            i0 = (bi * h) // n_grid
            i1 = max(i0 + 1, ((bi + 1) * h) // n_grid)
            for bj in range(n_grid):
                j0 = (bj * w) // n_grid
                j1 = max(j0 + 1, ((bj + 1) * w) // n_grid)
                blk = sl[i0:i1, j0:j1]
                idx = int(np.argmax(np.abs(blk)))
                out[bi, bj] = float(blk.ravel()[idx])
        return out

    def _load_eof_stage_tensors(pc_d):
        stages = []
        b_cfg = int(pc_d.get("pf_blocksize", 128))
        p_cfg = int(pc_d.get("pf_order", 8))
        for stg_i, stg_k, stg_lbl, rate_hz in (
            (1, "stage1", "Stage 1 (AO3k, 1.0 kHz)", 1000.0),
            (2, "stage2", "Stage 2 (SCExAO, 2.0 kHz)", 2000.0),
        ):
            fp = os.path.join(out_dir, f"pf_eofmat_stg{stg_i}.npy")
            if not os.path.exists(fp):
                continue
            fmat = np.load(fp).astype(np.float64)
            st_pc = pc_d.get(stg_k, {})
            if st_pc.get("trans_mode") or int(pc_d.get("pf_trans", 0)):
                continue
            b_sz = max(1, int(st_pc.get("blocksize", b_cfg)))
            p_o = max(1, int(st_pc.get("tap_order", p_cfg)))
            n_m, pb = fmat.shape
            if pb < p_o * b_sz:
                p_o = max(1, pb // b_sz)
            if pb < p_o * b_sz or b_sz <= 3:
                continue
            b0 = min(b_sz, n_m)
            sub0 = fmat[:b0, : p_o * b_sz].reshape(b0, p_o, b_sz)[:, :, :b0]
            stages.append((stg_i, stg_k, stg_lbl, rate_hz, n_m, b_sz, p_o, sub0, st_pc))
        return stages

    eof_pc = data.get("predictive_control")
    if (
        (_want_plot(18) or _want_plot(19))
        and isinstance(eof_pc, dict)
        and eof_pc.get("enabled")
        and str(eof_pc.get("pf_mode", "")).lower() == "eof"
    ):
        eof_stages = _load_eof_stage_tensors(eof_pc)
        if eof_stages and _want_plot(18):
            p_blk_e = int(eof_pc.get("pf_blocksize", 128))
            p_ord_e = int(eof_pc.get("pf_order", 8))
            fig3d = plt.figure(figsize=(17.2, 10.6))
            nrows_e = len(eof_stages)
            gs3 = GridSpec(
                nrows_e,
                3,
                figure=fig3d,
                width_ratios=[1.24, 1.02, 0.96],
                hspace=0.35,
                wspace=0.36,
                top=0.89,
                bottom=0.06,
                left=0.03,
                right=0.97,
            )
            fig3d.suptitle(
                f"Subaru {tel_d:.2f} m AO3k + SCExAO — 3D Modal Predictive Matrix "
                f"PF[out_i, lag_k, in_j] (Block-EOF B={p_blk_e}, P={p_ord_e})\n"
                f"(Block 0 Volumetric Tensor Slices, Cross-Mode L2 Coupling Norm "
                f"& Spatial-Block / Temporal-Lag Energy Structure)",
                fontsize=12.0,
                fontweight="bold",
            )
            cmap3 = plt.get_cmap("RdBu_r")
            for r_i, (stg_i, stg_k, stg_lbl, rate_hz, n_m, b_sz, p_o, sub0, st_pc) in enumerate(
                eof_stages
            ):
                b0 = sub0.shape[0]
                vmax3 = max(float(np.max(np.abs(sub0))), 0.1)
                norm3 = SymLogNorm(linthresh=0.015, linscale=0.6, vmin=-vmax3, vmax=vmax3)
                n_grid = min(b0, 32)
                edges = np.linspace(0.0, float(b0), n_grid + 1)
                xg, yg = np.meshgrid(edges, edges)

                ax3d = fig3d.add_subplot(gs3[r_i, 0], projection="3d")
                for k_i in range(p_o):
                    sl_pool = _signed_maxpool_2d(sub0[:, k_i, :], n_grid)
                    fc = cmap3(norm3(sl_pool))
                    mag = np.clip(np.abs(sl_pool) / vmax3, 0.0, 1.0)
                    fc[:, :, 3] = np.where(mag > 0.008, 0.16 + 0.80 * np.sqrt(mag), 0.045)
                    zg = np.full_like(xg, float(k_i))
                    ax3d.plot_surface(
                        xg,
                        yg,
                        zg,
                        facecolors=fc,
                        rstride=1,
                        cstride=1,
                        shade=False,
                        antialiased=False,
                        edgecolor="none",
                    )
                    ax3d.plot(
                        [0.0, b0, b0, 0.0, 0.0],
                        [0.0, 0.0, b0, b0, 0.0],
                        [float(k_i)] * 5,
                        color="#64748b",
                        lw=0.45,
                        alpha=0.42,
                    )
                ax3d.set_xlim(0.0, float(b0))
                ax3d.set_ylim(0.0, float(b0))
                ax3d.set_zlim(-0.35, float(p_o) - 0.65)
                ax3d.set_zticks(list(range(p_o)))
                ax3d.view_init(elev=23, azim=-53)
                for pan in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
                    pan.set_facecolor((0.97, 0.98, 1.0, 0.65))
                    pan.set_edgecolor("#cbd5e1")
                ax3d.set_xlabel("Input Mode j", fontsize=8.5, labelpad=4)
                ax3d.set_ylabel("Output Mode i", fontsize=8.5, labelpad=4)
                ax3d.set_zlabel("Lag k [fr]", fontsize=8.5, labelpad=6)
                ax3d.tick_params(labelsize=7.5)
                dt_ms = 1000.0 / rate_hz
                ax3d.set_title(
                    f"{stg_lbl} — 3D PF Tensor ({b0}x{p_o}x{b0})\n"
                    f"k=0..{p_o-1} (0..{(p_o-1)*dt_ms:.1f} ms), "
                    f"PFlat={st_pc.get('pflatency_fr', 0):.2f} fr",
                    fontsize=9.8,
                    fontweight="bold",
                    pad=4,
                )
                sm3 = ScalarMappable(norm=norm3, cmap=cmap3)
                sm3.set_array([])
                cb3 = fig3d.colorbar(sm3, ax=ax3d, fraction=0.032, pad=0.13, shrink=0.72)
                cb3.ax.tick_params(labelsize=7.5)
                cb3.set_label("F[i, k, j]", fontsize=8.2)

                ax2d = fig3d.add_subplot(gs3[r_i, 1])
                c0_norm = np.maximum(np.sqrt(np.sum(sub0**2, axis=1)), 1e-4)
                im2 = ax2d.imshow(
                    c0_norm,
                    origin="lower",
                    cmap="magma",
                    norm=LogNorm(vmin=3e-3, vmax=max(1.0, float(c0_norm.max()))),
                    aspect="equal",
                )
                cb2 = fig3d.colorbar(im2, ax=ax2d, fraction=0.044, pad=0.03, shrink=0.88)
                cb2.ax.tick_params(labelsize=7.5)
                cb2.set_label("‖F[i, :, j]‖₂", fontsize=8.5)
                ax2d.set_xlabel("Input Mode j (Past History)", fontsize=8.8)
                ax2d.set_ylabel("Predicted Output Mode i", fontsize=8.8)
                off_b_list = st_pc.get("offdiag_by_block") or []
                b0_off_pct = off_b_list[0] * 100.0 if off_b_list else 0.0
                ax2d.set_title(
                    f"{stg_lbl} — Block 0 L2 Coupling (Off-Diag = {b0_off_pct:.1f}%)",
                    fontsize=9.8,
                    fontweight="bold",
                )
                top_p = st_pc.get("blk0_top_pairs") or []
                if top_p:
                    p_txt = ", ".join(f"({p[0]}<-{p[1]}:{p[2]:.2f})" for p in top_p[:4])
                    ax2d.text(
                        0.97,
                        0.03,
                        f"Top off-diag: {p_txt}",
                        transform=ax2d.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=7.0,
                        color="#f8fafc",
                        bbox={
                            "boxstyle": "round,pad=0.28",
                            "fc": "#0f172a",
                            "ec": "#334155",
                            "alpha": 0.86,
                        },
                    )

                gs_sub = gs3[r_i, 2].subgridspec(2, 1, hspace=0.48)
                ax_blk = fig3d.add_subplot(gs_sub[0, 0])
                off_pcts = [v * 100.0 for v in off_b_list] if off_b_list else [0.0]
                xb = np.arange(len(off_pcts))
                ax_blk.bar(xb, off_pcts, color="#d97706", alpha=0.85, edgecolor="#78350f", lw=0.6)
                ax_blk.axhline(
                    st_pc.get("offdiag_frac", 0.0) * 100.0,
                    color="#0f172a",
                    ls="--",
                    lw=1.1,
                    label=f"Global: {st_pc.get('offdiag_frac', 0.0)*100.0:.1f}%",
                )
                ax_blk.set_xlim(-0.6, max(0.6, len(off_pcts) - 0.4))
                ax_blk.set_ylim(0.0, max(max(off_pcts) * 1.25, 10.0))
                ax_blk.set_xlabel("Spatial Mode Block Index", fontsize=8.0)
                ax_blk.set_ylabel("Off-Diag [%]", fontsize=8.0)
                ax_blk.tick_params(labelsize=7.5)
                ax_blk.set_title(
                    f"Off-Diagonal Energy vs Block ({len(off_pcts)} blocks, {n_m} modes)",
                    fontsize=8.8,
                    fontweight="bold",
                )
                ax_blk.grid(axis="y", alpha=0.25)
                ax_blk.legend(loc="upper left", fontsize=7.2, framealpha=0.88)

                ax_lag = fig3d.add_subplot(gs_sub[1, 0])
                le_pcts = [v * 100.0 for v in (st_pc.get("lag_energy_frac") or [])]
                lo_pcts = [v * 100.0 for v in (st_pc.get("lag_offdiag_frac") or [])]
                if not le_pcts:
                    e_k = np.array([np.sum(sub0[:, k_i, :] ** 2) for k_i in range(p_o)])
                    o_k = np.array(
                        [np.sum(sub0[:, k_i, :] ** 2) - np.sum(np.diag(sub0[:, k_i, :]) ** 2)
                         for k_i in range(p_o)]
                    )
                    le_pcts = (e_k / max(float(np.sum(e_k)), 1e-30) * 100.0).tolist()
                    lo_pcts = (o_k / np.maximum(e_k, 1e-30) * 100.0).tolist()
                xk = np.arange(len(le_pcts))
                ax_lag.bar(xk - 0.18, le_pcts, width=0.35, color="#2563eb", label="Lag Energy %")
                ax_lag.bar(xk + 0.18, lo_pcts, width=0.35, color="#059669", label="Off-Diag % in Lag")
                ax_lag.set_xticks(xk)
                ax_lag.set_xlim(-0.6, max(0.6, len(xk) - 0.4))
                ax_lag.set_ylim(0.0, 124.0)
                ax_lag.set_yticks([0, 20, 40, 60, 80, 100])
                ax_lag.set_xlabel("Lookback Lag k [frames]", fontsize=8.0)
                ax_lag.set_ylabel("Share [%]", fontsize=8.0)
                ax_lag.tick_params(labelsize=7.5)
                ax_lag.set_title(
                    "Per-Lag Energy Share & Cross-Mode Fraction", fontsize=8.8, fontweight="bold"
                )
                ax_lag.grid(axis="y", alpha=0.25)
                ax_lag.legend(loc="upper center", fontsize=7.0, ncol=2, framealpha=0.88)

            fig3d.savefig(os.path.join(out_dir, "eof_pf_matrix_3d.png"), dpi=180)
            plt.close(fig3d)

        if eof_stages and _want_plot(19):
            p_o_max = max(st[6] for st in eof_stages)
            lag_idxs = (
                list(range(p_o_max))
                if p_o_max <= 8
                else [int(round(x)) for x in np.linspace(0, p_o_max - 1, 8)]
            )
            n_cols_s = len(lag_idxs)
            n_rows_s = len(eof_stages)
            figsl, axessl = plt.subplots(
                n_rows_s,
                n_cols_s,
                figsize=(max(9.0, 2.25 * n_cols_s + 1.2), 2.75 * n_rows_s + 0.85),
                squeeze=False,
                constrained_layout=True,
            )
            p_blk_e = int(eof_pc.get("pf_blocksize", 128))
            p_ord_e = int(eof_pc.get("pf_order", 8))
            figsl.suptitle(
                f"3D Modal Predictive Matrix PF[out_i, k, in_j] — Signed Block-0 Lag Slices "
                f"(Block-EOF B={p_blk_e}, P={p_ord_e})",
                fontsize=11.5,
                fontweight="bold",
            )
            vmax_s = max(max(float(np.max(np.abs(st[7]))) for st in eof_stages), 0.1)
            norm_s = SymLogNorm(linthresh=0.015, linscale=0.6, vmin=-vmax_s, vmax=vmax_s)
            last_im = None
            for r_i, (stg_i, stg_k, stg_lbl, rate_hz, n_m, b_sz, p_o, sub0, st_pc) in enumerate(
                eof_stages
            ):
                dt_ms = 1000.0 / rate_hz
                lo_list = st_pc.get("lag_offdiag_frac") or []
                for c_i, k_idx in enumerate(lag_idxs):
                    ax_s = axessl[r_i, c_i]
                    if k_idx >= p_o:
                        ax_s.axis("off")
                        continue
                    sl = sub0[:, k_idx, :]
                    last_im = ax_s.imshow(
                        sl,
                        origin="lower",
                        cmap="RdBu_r",
                        norm=norm_s,
                        aspect="equal",
                    )
                    off_k = (
                        lo_list[k_idx] * 100.0
                        if k_idx < len(lo_list)
                        else (
                            (np.sum(sl**2) - np.sum(np.diag(sl) ** 2))
                            / max(float(np.sum(sl**2)), 1e-30)
                            * 100.0
                        )
                    )
                    ax_s.set_title(
                        f"k={k_idx} (t-{k_idx*dt_ms:.1f}ms)\nOff={off_k:.0f}%",
                        fontsize=8.3,
                        fontweight="bold",
                    )
                    ax_s.tick_params(labelsize=7.0)
                    if r_i == n_rows_s - 1:
                        ax_s.set_xlabel("Input Mode j", fontsize=7.8)
                    if c_i == 0:
                        short_s = "Stg1" if stg_i == 1 else "Stg2"
                        ax_s.set_ylabel(f"{short_s} Out i", fontsize=8.0)
            if last_im is not None:
                cb_s = figsl.colorbar(last_im, ax=axessl, fraction=0.018, pad=0.02, shrink=0.90)
                cb_s.set_label("Signed EOF Weight F[out_i, k, in_j]", fontsize=8.8)
            figsl.savefig(os.path.join(out_dir, "eof_pf_lag_slices.png"), dpi=180)
            plt.close(figsl)

    pyrwfs_tlm = data.get("pyrwfs_telemetry")
    if isinstance(pyrwfs_tlm, dict) and pyrwfs_tlm.get("stages") and (
        _want_plot(21) or _want_plot(22) or _want_plot(23)
    ):
        _pcols = list(pyrwfs_tlm.get("plot_columns") or [])
        _pidx = {c: i for i, c in enumerate(_pcols)}
        _pstgs = []
        for _si, _sk, _scol in ((1, "stage1", "#1d4ed8"), (2, "stage2", "#d97706")):
            _sd = pyrwfs_tlm["stages"].get(_sk)
            _ts_p = os.path.join(out_dir, f"pyrwfs_ts_stg{_si}.npy")
            if isinstance(_sd, dict) and os.path.isfile(_ts_p):
                _arr = np.load(_ts_p)
                _xc_p = os.path.join(out_dir, f"pyrwfs_xcheck_stg{_si}.npy")
                _xc = np.load(_xc_p) if os.path.isfile(_xc_p) else None
                _pstgs.append((_si, _sk, _scol, _sd, _arr, _xc))

        if _pstgs and _want_plot(21):
            figp, axp = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
            figp.suptitle(
                "Pyramid WFS Telemetry — Flux Partitioning, Defocus-Invariant Strehl Proxy & Nonlinearity",
                fontsize=11.8,
                fontweight="bold",
            )
            # (0,0): Zone flux budget grouped bar (Ref vs Closed-Loop Mean +/- 1sigma)
            ax00 = axp[0, 0]
            _zlabels = ["Pupils\n(f_pup)", "Diamond\n(f_diam)", "H-Bridge\n(f_bH)", "V-Bridge\n(f_bV)", "Outer\n(f_out)"]
            _zkeys = ["f_pup", "f_diam", "f_bH", "f_bV", "f_out"]
            _zx = np.arange(len(_zlabels), dtype=np.float64)
            _nbar = len(_pstgs) * 2
            _bw = 0.78 / max(_nbar, 1)
            _bpos = 0
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _fl = _sd.get("flux") or {}
                _rb = _sd.get("ref_zones_budget") or {}
                _ref_vals = [100.0 * float(_rb.get(k, _sd.get("f_pup0", 0.0) if k == "f_pup" else 0.0)) for k in _zkeys]
                _cl_vals = [100.0 * float(_fl.get(f"{k}_mean", 0.0)) for k in _zkeys]
                _cl_errs = [
                    100.0 * float(_fl.get("f_pup_std", 0.0)),
                    100.0 * float(_fl.get("f_diam_std", 0.0)),
                    0.0, 0.0, 0.0,
                ]
                _off_r = (_bpos - 0.5 * (_nbar - 1)) * _bw
                _bpos += 1
                _off_c = (_bpos - 0.5 * (_nbar - 1)) * _bw
                _bpos += 1
                _tag = f"Stg{_si}"
                if _rb:
                    ax00.bar(
                        _zx + _off_r, _ref_vals, width=_bw * 0.92,
                        color=_scol, alpha=0.32, edgecolor=_scol, hatch="///", lw=0.8,
                        label=f"{_tag} Flat-WF Ref",
                    )
                ax00.bar(
                    _zx + _off_c, _cl_vals, width=_bw * 0.92,
                    yerr=_cl_errs, capsize=2.5,
                    color=_scol, alpha=0.85, edgecolor="#0f172a", lw=0.6,
                    label=f"{_tag} Closed-Loop",
                )
            ax00.set_xticks(_zx)
            ax00.set_xticklabels(_zlabels, fontsize=8.4)
            ax00.set_ylabel("Fraction of Net Camera Flux [%]", fontsize=8.8)
            _y00_lo, _y00_hi = ax00.get_ylim()
            ax00.set_ylim(0.0, _y00_hi * 1.18)
            ax00.set_title("Packed-Zone Flux Budget: Flat-WF Ref vs. Closed-Loop", fontsize=9.8, fontweight="bold")
            ax00.grid(axis="y", alpha=0.25)
            ax00.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.9)

            # (0,1): df_pup(t) vs true residual WFE
            ax01 = axp[0, 1]
            ax01_r = ax01.twinx()
            _lns01 = []
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _df = _arr[:, _pidx["df_pup"]] * 100.0
                _ln, = ax01.plot(
                    _t, _df, color=_scol, lw=1.15, alpha=0.92,
                    label=f"Stg{_si} Δf_pup (mean={float((_sd.get('flux') or {}).get('df_pup_mean', 0.0))*100:+.2f}%)",
                )
                _lns01.append(_ln)
                if _xc is not None and _xc.shape[0] == _arr.shape[0]:
                    _ln2, = ax01_r.plot(
                        _xc[:, 0], _xc[:, 1], color=_scol, lw=0.9, ls="--", alpha=0.55,
                        label=f"Stg{_si} True WFE [nm]",
                    )
                    _lns01.append(_ln2)
            ax01.axhline(0.0, color="#64748b", ls=":", lw=0.9)
            ax01.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax01.set_ylabel("Δf_pup = f_pup − f_pup0 [%]", fontsize=8.8)
            ax01_r.set_ylabel("True Residual WFE [nm RMS]", fontsize=8.6, color="#475569")
            _yl01_lo, _yl01_hi = ax01.get_ylim()
            ax01.set_ylim(_yl01_lo, _yl01_hi + 0.30 * max(_yl01_hi - _yl01_lo, 2.0))
            _yr01_lo, _yr01_hi = ax01_r.get_ylim()
            ax01_r.set_ylim(_yr01_lo, _yr01_hi + 0.30 * max(_yr01_hi - _yr01_lo, 50.0))
            ax01.set_title("Defocus-Invariant Flux Shift Δf_pup(t) vs. True WFE", fontsize=9.8, fontweight="bold")
            ax01.grid(alpha=0.25)
            ax01.legend(_lns01, [l.get_label() for l in _lns01], loc="upper right", fontsize=7.2, ncol=2, framealpha=0.92)

            # (1,0): Scatter df_pup vs 1 - S_Mar(lambda_WFS)
            ax10 = axp[1, 0]
            _any_sc = False
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                if _xc is not None and _xc.shape[0] == _arr.shape[0]:
                    _any_sc = True
                    _omS = _xc[:, 3]
                    _df = _arr[:, _pidx["df_pup"]] * 100.0
                    _step_sc = max(1, len(_omS) // 400)
                    _r_val = (_sd.get("crosscheck") or {}).get("corr_dfpup_vs_1mS")
                    _r_txt = f"r={_r_val:+.2f}" if _r_val is not None else "r=N/A"
                    _lam = float(_sd.get("lambda_um", 1.0))
                    ax10.scatter(
                        _omS[::_step_sc], _df[::_step_sc], s=10, alpha=0.45, color=_scol,
                        edgecolors="none", label=f"Stg{_si} ({_lam:.2f} µm, {_r_txt})",
                    )
                    if np.std(_omS) > 1e-5:
                        _pfit = np.polyfit(_omS, _df, 1)
                        _xs = np.linspace(float(np.min(_omS)), float(np.max(_omS)), 50)
                        ax10.plot(_xs, np.polyval(_pfit, _xs), color=_scol, lw=1.6)
            if not _any_sc:
                for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                    _t = _arr[:, _pidx["t_phys_s"]]
                    ax10.plot(_t, _arr[:, _pidx["f_pup"]] * 100.0, color=_scol, lw=1.1, label=f"Stg{_si} f_pup [%]")
                ax10.set_xlabel("Physical Time [s]", fontsize=8.8)
                ax10.set_ylabel("f_pup [%]", fontsize=8.8)
                ax10.set_title("In-Pupil Flux Fraction f_pup(t)", fontsize=9.8, fontweight="bold")
            else:
                ax10.axhline(0.0, color="#64748b", ls=":", lw=0.9)
                ax10.set_xlabel("True Strehl Loss 1 − S_Mar(λ_WFS)", fontsize=8.8)
                ax10.set_ylabel("Δf_pup = f_pup − f_pup0 [%]", fontsize=8.8)
                ax10.set_title("Strehl-Proxy Calibration: Δf_pup vs. 1 − S_Mar(λ_WFS)", fontsize=9.8, fontweight="bold")
            ax10.grid(alpha=0.25)
            ax10.legend(loc="best", fontsize=7.8, framealpha=0.9)

            # (1,1): Bridge Anisotropy & Nonlinearity Ratio
            ax11 = axp[1, 1]
            ax11_r = ax11.twinx()
            _lns11 = []
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _ln1, = ax11.plot(
                    _t, _arr[:, _pidx["aniso"]], color=_scol, lw=1.0, alpha=0.88,
                    label=f"Stg{_si} Bridge Aniso (bH−bV)/(bH+bV)",
                )
                _ln2, = ax11_r.plot(
                    _t, _arr[:, _pidx["nl_ratio"]], color=_scol, lw=1.0, ls="--", alpha=0.65,
                    label=f"Stg{_si} Even-Mode NL Ratio",
                )
                _lns11.extend([_ln1, _ln2])
            ax11.axhline(0.0, color="#64748b", ls=":", lw=0.9)
            ax11.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax11.set_ylabel("Bridge Anisotropy", fontsize=8.8)
            ax11_r.set_ylabel("Even-Mode Nonlinearity Ratio", fontsize=8.6, color="#475569")
            _yl11_lo, _yl11_hi = ax11.get_ylim()
            ax11.set_ylim(_yl11_lo, _yl11_hi + 0.30 * max(_yl11_hi - _yl11_lo, 0.1))
            _yr11_lo, _yr11_hi = ax11_r.get_ylim()
            ax11_r.set_ylim(_yr11_lo, _yr11_hi + 0.30 * max(_yr11_hi - _yr11_lo, 0.1))
            ax11.set_title("Diffraction Bridge Anisotropy & Even-Mode Nonlinearity", fontsize=9.8, fontweight="bold")
            ax11.grid(alpha=0.25)
            ax11.legend(_lns11, [l.get_label() for l in _lns11], loc="upper right", fontsize=7.1, ncol=2, framealpha=0.92)

            figp.savefig(os.path.join(out_dir, "pyrwfs_flux_strehl_2x2.png"), dpi=180)
            plt.close(figp)

        if _pstgs and _want_plot(22):
            figa, axa = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
            figa.suptitle(
                "Pyramid WFS Telemetry — 6-DOF Pupil Registration, Quad-Cell Jitter, Scintillation & Spider LWE",
                fontsize=11.6,
                fontweight="bold",
            )
            # (0,0): 6-DOF pupil shifts dx, dy, ds + corr
            ax00 = axa[0, 0]
            ax00_r = ax00.twinx()
            _lns00 = []
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _l1, = ax00.plot(_t, _arr[:, _pidx["pup_dx"]], color=_scol, lw=1.1, label=f"Stg{_si} dx [pix]")
                _l2, = ax00.plot(_t, _arr[:, _pidx["pup_dy"]], color=_scol, lw=1.0, ls="--", label=f"Stg{_si} dy [pix]")
                _l3, = ax00.plot(_t, _arr[:, _pidx["pup_ds"]], color=_scol, lw=0.9, ls=":", label=f"Stg{_si} ds [pix]")
                _l4, = ax00_r.plot(_t, _arr[:, _pidx["pup_corr"]], color=_scol, lw=0.85, alpha=0.40, label=f"Stg{_si} ZNCC")
                _lns00.extend([_l1, _l2, _l3, _l4])
            ax00.axhline(0.0, color="#64748b", ls=":", lw=0.8)
            ax00.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax00.set_ylabel("Pupil Shift [pix]", fontsize=8.8)
            ax00_r.set_ylabel("Min 4-Pupil Edge ZNCC", fontsize=8.4, color="#475569")
            _yl00_lo, _yl00_hi = ax00.get_ylim()
            ax00.set_ylim(_yl00_lo, _yl00_hi + 0.34 * max(_yl00_hi - _yl00_lo, 0.1))
            ax00_r.set_ylim(0.0, 1.40)
            ax00_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax00.set_title("Edge-Based 6-DOF Pupil Registration Drift & Confidence", fontsize=9.8, fontweight="bold")
            ax00.grid(alpha=0.25)
            ax00.legend(_lns00, [l.get_label() for l in _lns00], loc="upper center", fontsize=6.8, ncol=4, framealpha=0.92)

            # (0,1): Quad-cell centering & TT jitter RMS
            ax01 = axa[0, 1]
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _qtt = np.hypot(_arr[:, _pidx["qx_rms"]], _arr[:, _pidx["qy_rms"]])
                ax01.plot(_t, _qtt, color=_scol, lw=1.25, label=f"Stg{_si} TT Jitter RMS √(qx²+qy²)")
                ax01.plot(_t, _arr[:, _pidx["qx_mean"]], color=_scol, lw=0.85, ls="--", alpha=0.65, label=f"Stg{_si} qx_mean")
                ax01.plot(_t, _arr[:, _pidx["qy_mean"]], color=_scol, lw=0.85, ls=":", alpha=0.65, label=f"Stg{_si} qy_mean")
            ax01.axhline(0.0, color="#64748b", ls=":", lw=0.8)
            ax01.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax01.set_ylabel("Quad-Cell Signal (Normalized)", fontsize=8.8)
            _yl01a_lo, _yl01a_hi = ax01.get_ylim()
            ax01.set_ylim(_yl01a_lo, _yl01a_hi + 0.34 * max(_yl01a_hi - _yl01a_lo, 0.05))
            ax01.set_title("Quad-Cell Tip/Tilt Centering & High-Freq Jitter RMS", fontsize=9.8, fontweight="bold")
            ax01.grid(alpha=0.25)
            ax01.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.92)

            # (1,0): Scintillation index (raw + noise-debiased) & Slope Curl/Div ratio
            ax10 = axa[1, 0]
            ax10_r = ax10.twinx()
            _lns10 = []
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _l1, = ax10.plot(_t, _arr[:, _pidx["scint_idx"]], color=_scol, lw=1.0, alpha=0.55, label=f"Stg{_si} Scint (raw)")
                _lns10.append(_l1)
                if "scint_debias" in _pidx:
                    _sdb = _arr[:, _pidx["scint_debias"]]
                    if np.any(np.isfinite(_sdb)):
                        _l1d, = ax10.plot(_t, _sdb, color=_scol, lw=1.45, label=f"Stg{_si} Scint (debiased)")
                        _lns10.append(_l1d)
                _l2, = ax10_r.plot(_t, _arr[:, _pidx["curl_ratio"]], color=_scol, lw=0.95, ls="--", alpha=0.72, label=f"Stg{_si} Curl/Div")
                _lns10.append(_l2)
            ax10.axhline(0.0, color="#64748b", ls=":", lw=0.75, alpha=0.55)
            ax10.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax10.set_ylabel("Pupil Scintillation Index σ²/Ī²", fontsize=8.8)
            ax10_r.set_ylabel("Slope Curl / Divergence RMS", fontsize=8.6, color="#475569")
            _yl10_lo, _yl10_hi = ax10.get_ylim()
            ax10.set_ylim(_yl10_lo, _yl10_hi + 0.34 * max(_yl10_hi - _yl10_lo, 0.01))
            _yr10_lo, _yr10_hi = ax10_r.get_ylim()
            ax10_r.set_ylim(_yr10_lo, _yr10_hi + 0.34 * max(_yr10_hi - _yr10_lo, 0.05))
            ax10.set_title("Pupil Scintillation (Raw vs. Noise-Debiased) & Slope Curl", fontsize=9.8, fontweight="bold")
            ax10.grid(alpha=0.25)
            ax10.legend(_lns10, [l.get_label() for l in _lns10], loc="upper right", fontsize=6.9, ncol=2, framealpha=0.92)

            # (1,1): Spider LWE / Petaling Metric vs True Thermal Petaling
            ax11 = axa[1, 1]
            _pert_p = os.path.join(out_dir, "ts_perturb_plot.npy")
            _lns11 = []
            for _si, _sk, _scol, _sd, _arr, _xc in _pstgs:
                _t = _arr[:, _pidx["t_phys_s"]]
                _r_lw = (_sd.get("crosscheck") or {}).get("corr_lwe_vs_petal")
                _r_s = f" (r={_r_lw:+.2f})" if _r_lw is not None else ""
                _l1, = ax11.plot(_t, _arr[:, _pidx["lwe_metric"]], color=_scol, lw=1.2, label=f"Stg{_si} Spider LWE{_r_s}")
                _lns11.append(_l1)
            ax11_r = None
            if os.path.isfile(_pert_p):
                _pm = np.load(_pert_p)
                if _pm.ndim == 2 and _pm.shape[1] >= 12 and float(np.max(_pm[:, 10])) > 1e-2:
                    ax11_r = ax11.twinx()
                    _lp, = ax11_r.plot(_pm[:, 1], _pm[:, 10], color="#dc2626", lw=1.0, ls="--", alpha=0.7, label="True Petal OPD [nm]")
                    ax11_r.set_ylabel("True Thermal Petaling RMS [nm]", fontsize=8.6, color="#b91c1c")
                    _lns11.append(_lp)
            ax11.set_xlabel("Physical Time [s]", fontsize=8.8)
            ax11.set_ylabel("Spider-Flanking LWE Metric", fontsize=8.8)
            _yl11a_lo, _yl11a_hi = ax11.get_ylim()
            ax11.set_ylim(_yl11a_lo, _yl11a_hi + 0.30 * max(_yl11a_hi - _yl11a_lo, 0.05))
            if ax11_r is not None:
                _yr11a_lo, _yr11a_hi = ax11_r.get_ylim()
                ax11_r.set_ylim(_yr11a_lo, _yr11a_hi + 0.30 * max(_yr11a_hi - _yr11a_lo, 50.0))
            ax11.set_title("Spider-Flanking LWE / Petaling Telemetry vs. Ground Truth", fontsize=9.8, fontweight="bold")
            ax11.grid(alpha=0.25)
            ax11.legend(_lns11, [l.get_label() for l in _lns11], loc="upper right", fontsize=7.3, ncol=2 if len(_lns11) >= 3 else 1, framealpha=0.92)

            figa.savefig(os.path.join(out_dir, "pyrwfs_align_jitter_2x2.png"), dpi=180)
            plt.close(figa)

        if _pstgs and _want_plot(23):
            _nrows_m = len(_pstgs)
            figm, axesm = plt.subplots(
                _nrows_m, 4, figsize=(15.2, 3.85 * _nrows_m + 0.9), squeeze=False, constrained_layout=True
            )
            figm.suptitle(
                "Pyramid WFS 2D Diagnostic Maps — Zone Geometry, Registered 4-Pupil Sum, Scintillation & Local Variance",
                fontsize=11.6,
                fontweight="bold",
            )
            for _ri, (_si, _sk, _scol, _sd, _arr, _xc) in enumerate(_pstgs):
                _s_lbl = _sd.get("short_label", f"Stage {_si}")
                _ref_p = os.path.join(out_dir, f"pyrwfs_map_ref_stg{_si}.npy")
                _zon_p = os.path.join(out_dir, f"pyrwfs_map_zones_stg{_si}.npy")
                _isu_p = os.path.join(out_dir, f"pyrwfs_map_isum_stg{_si}.npy")
                _sci_p = os.path.join(out_dir, f"pyrwfs_map_scint_stg{_si}.npy")
                _lvr_p = os.path.join(out_dir, f"pyrwfs_map_lvar_stg{_si}.npy")
                _pg_p = os.path.join(out_dir, f"pyrwfs_map_pupgeom_stg{_si}.npy")

                # Col 0: Flat-WF Ref + detected circles + zone boundaries
                ax0 = axesm[_ri, 0]
                if os.path.isfile(_ref_p):
                    _rim = np.load(_ref_p)
                    _bg0 = float((_sd.get("ref_zones_budget") or {}).get("bg_mean", np.percentile(_rim, 5.0)))
                    _rnet = np.maximum(_rim - _bg0, 0.0)
                    _vmax0 = max(float(np.percentile(_rnet, 99.5)), 1.0)
                    _im0 = ax0.imshow(_rnet, origin="lower", cmap="inferno", vmin=0.0, vmax=_vmax0)
                    figm.colorbar(_im0, ax=ax0, fraction=0.046, pad=0.03)
                    if os.path.isfile(_zon_p):
                        _zraw = np.rint(np.load(_zon_p)).astype(np.int32)
                        _zc = _zraw & 0x0F
                        ax0.contour(_zc == 5, levels=[0.5], colors=["#38bdf8"], linewidths=0.9)
                        ax0.contour((_zc == 6) | (_zc == 7), levels=[0.5], colors=["#facc15"], linewidths=0.7, linestyles="--")
                    if os.path.isfile(_pg_p):
                        _pg = np.load(_pg_p)
                        for _qi in range(min(4, _pg.shape[0])):
                            ax0.add_patch(
                                Circle((float(_pg[_qi, 0]), float(_pg[_qi, 1])), float(_pg[_qi, 2]),
                                       fill=False, edgecolor="#4ade80", lw=1.1)
                            )
                else:
                    ax0.text(0.5, 0.5, "No ref FITS", ha="center", va="center", transform=ax0.transAxes)
                ax0.set_title(f"{_s_lbl}\nRef + Detected Pupils & Zones", fontsize=8.8, fontweight="bold")
                ax0.set_xlabel("x [pix]", fontsize=7.8)
                ax0.set_ylabel("y [pix]", fontsize=7.8)
                ax0.tick_params(labelsize=7.0)

                # Col 1: Converged Registered 4-Pupil Sum Isum (also defines pupil mask for Col 2/3)
                ax1 = axesm[_ri, 1]
                _pup_mask = None
                if os.path.isfile(_isu_p):
                    _isu = np.load(_isu_p)
                    _pos = _isu[_isu > 0]
                    _med_pos = float(np.median(_pos)) if _pos.size > 0 else 1.0
                    _v1 = max(float(np.percentile(_pos, 99.0)) if _pos.size > 0 else 1.0, 1e-3)
                    _im1 = ax1.imshow(np.maximum(_isu, 0.0), origin="lower", cmap="viridis", vmin=0.0, vmax=_v1)
                    figm.colorbar(_im1, ax=ax1, fraction=0.046, pad=0.03)
                    _ny_m, _nx_m = _isu.shape
                    _yy_m, _xx_m = np.indices((_ny_m, _nx_m), dtype=np.float64)
                    _rr_m = np.hypot(_xx_m - 0.5 * (_nx_m - 1), _yy_m - 0.5 * (_ny_m - 1))
                    _rmax_m = 0.5 * min(_nx_m, _ny_m) - 2.0
                    _pup_mask = (_isu > 0.18 * _med_pos) & (_rr_m <= _rmax_m)
                else:
                    ax1.text(0.5, 0.5, "No Isum FITS", ha="center", va="center", transform=ax1.transAxes)
                ax1.set_title("Registered 4-Pupil Sum (Isum)", fontsize=8.8, fontweight="bold")
                ax1.set_xlabel("u [pix]", fontsize=7.8)
                ax1.tick_params(labelsize=7.0)

                # Col 2: Scintillation Map (prefer noise-debiased map when available)
                ax2 = axesm[_ri, 2]
                _scid_p = os.path.join(out_dir, f"pyrwfs_map_scint_debias_stg{_si}.npy")
                _wf_sd = _sd.get("wavefront") or {}
                _has_deb_map = os.path.isfile(_scid_p)
                _use_sci_p = _scid_p if _has_deb_map else _sci_p
                if os.path.isfile(_use_sci_p):
                    _sci = np.load(_use_sci_p).astype(np.float64)
                    _sci_disp = np.where(_pup_mask, _sci, np.nan) if _pup_mask is not None else _sci
                    _fin2 = _sci_disp[np.isfinite(_sci_disp)]
                    _v2 = max(float(np.percentile(_fin2, 98.0)) if _fin2.size > 0 else 0.05, 1e-3)
                    _cm2 = plt.get_cmap("magma").copy()
                    _cm2.set_bad(color="#e2e8f0")
                    _im2 = ax2.imshow(np.clip(_sci_disp, 0.0, _v2), origin="lower", cmap=_cm2, vmin=0.0, vmax=_v2)
                    figm.colorbar(_im2, ax=ax2, fraction=0.046, pad=0.03)
                else:
                    ax2.text(0.5, 0.5, "No Scint FITS", ha="center", va="center", transform=ax2.transAxes)
                if _wf_sd.get("scint_debias_mean") is not None:
                    ax2.set_title(
                        f"Scintillation Debiased σ²/Ī²\ndeb={float(_wf_sd['scint_debias_mean']):.4f} (raw={float(_wf_sd.get('scint_idx_mean', 0.0)):.4f})",
                        fontsize=8.5, fontweight="bold",
                    )
                else:
                    ax2.set_title(
                        f"Scintillation σ²/Ī² (mean={float(_wf_sd.get('scint_idx_mean', 0.0)):.3f})",
                        fontsize=8.8, fontweight="bold",
                    )
                ax2.set_xlabel("u [pix]", fontsize=7.8)
                ax2.tick_params(labelsize=7.0)

                # Col 3: Local Phase-Variance / Illumination-Loss Map (masked to pupil disk)
                ax3 = axesm[_ri, 3]
                if os.path.isfile(_lvr_p):
                    _lvr = np.load(_lvr_p).astype(np.float64)
                    if _pup_mask is not None:
                        _ny_l, _nx_l = _lvr.shape
                        _yy_l, _xx_l = np.indices((_ny_l, _nx_l), dtype=np.float64)
                        _rr_l = np.hypot(_xx_l - 0.5 * (_nx_l - 1), _yy_l - 0.5 * (_ny_l - 1))
                        _disk_l = _rr_l <= (0.5 * min(_nx_l, _ny_l) - 1.5)
                        _lvr_disp = np.where(_disk_l, _lvr, np.nan)
                    else:
                        _lvr_disp = _lvr
                    _fin3 = np.abs(_lvr_disp[np.isfinite(_lvr_disp)])
                    _lim3 = max(float(np.percentile(_fin3, 98.0)) if _fin3.size > 0 else 0.1, 0.05)
                    _cm3 = plt.get_cmap("RdBu_r").copy()
                    _cm3.set_bad(color="#e2e8f0")
                    _im3 = ax3.imshow(_lvr_disp, origin="lower", cmap=_cm3, vmin=-_lim3, vmax=_lim3)
                    figm.colorbar(_im3, ax=ax3, fraction=0.046, pad=0.03)
                else:
                    ax3.text(0.5, 0.5, "No Lvar FITS", ha="center", va="center", transform=ax3.transAxes)
                ax3.set_title("Local Norm Diff (Ī_sum − I_sum,0)", fontsize=8.8, fontweight="bold")
                ax3.set_xlabel("u [pix]", fontsize=7.8)
                ax3.tick_params(labelsize=7.0)

            figm.savefig(os.path.join(out_dir, "pyrwfs_pupil_maps_2x4.png"), dpi=180)
            plt.close(figm)

    adc_d = data.get("adc_dispersion")
    if _want_plot(24) and isinstance(adc_d, dict) and adc_d.get("curves"):
        _acfg = adc_d.get("config", {})
        _ast = adc_d.get("state", {})
        _abnd = adc_d.get("bands", {})
        _acrv = adc_d.get("curves", {})
        _ashr = adc_d.get("chrom_shear", {})
        _lam = np.asarray(_acrv["lambda_um"], dtype=float)
        _atm = np.asarray(_acrv["atm_mas"], dtype=float)
        _adc = np.asarray(_acrv["adc_mas"], dtype=float)
        _rpar = np.asarray(_acrv["res_par_mas"], dtype=float)
        _rperp = np.asarray(_acrv["res_perp_mas"], dtype=float)
        _rtot = np.hypot(_rpar, _rperp)

        fig_a, axes_a = plt.subplots(1, 3, figsize=(16.8, 5.4), constrained_layout=True)
        _dep_lbl = (
            f"ADC {_acfg.get('mode', 'lut').upper()} ({_acfg.get('preset', 'ao188')}, "
            f"opt={_acfg.get('opt_band', 'whole')}, ψ={_ast.get('psi_deg', 0.0):.1f}°)"
            if _acfg.get("deployed")
            else "ADC RETRACTED (Uncorrected Sky Dispersion)"
        )
        fig_a.suptitle(
            f"Maunakea Atmospheric Dispersion & Subaru AO188 ADC — "
            f"z = {_acfg.get('zenith_deg', 0.0):.1f}°, PA = {_acfg.get('disp_pa_deg', 0.0):.1f}° "
            f"({_acfg.get('imr_mode', 'pupil_track')}) | {_dep_lbl}",
            fontsize=11.8,
            fontweight="bold",
        )

        _bshade = [
            (0.675, 0.825, "#3b82f6", "Vis"),
            (1.130, 1.310, "#d97706", "J"),
            (1.500, 1.780, "#dc2626", "H"),
            (2.030, 2.370, "#7c3aed", "K"),
        ]

        # Panel 1: Full broadband atmospheric vs ADC vs residual curve
        ax0 = axes_a[0]
        for _l0, _l1, _col, _lbl in _bshade:
            ax0.axvspan(_l0, _l1, color=_col, alpha=0.10)
        ax0.axhline(0.0, color="#94a3b8", lw=0.9, ls="--")
        ax0.plot(_lam, _atm, color="#dc2626", lw=2.2, label="Atmosphere (Pre-ADC)")
        if _acfg.get("deployed"):
            ax0.plot(_lam, -_adc, color="#2563eb", lw=1.9, ls="--", label="−AO188 ADC Curve")
        ax0.plot(_lam, _rpar, color="#059669", lw=2.3, label="Post-ADC Residual (∥)")
        if float(np.max(np.abs(_rperp))) > 0.2:
            ax0.plot(_lam, _rperp, color="#9333ea", lw=1.6, ls=":", label="Post-ADC Residual (⊥ PA err)")
        ax0.set_xlim(0.45, 2.40)
        ax0.set_xlabel("Wavelength λ [µm]", fontsize=9.8)
        ax0.set_ylabel(
            f"Differential Sky Dispersion [mas] (ref {_acfg.get('ref_lam_um', 1.65):.2f} µm)",
            fontsize=9.6,
        )
        ax0.set_title("Broadband Dispersion Balance (0.45–2.40 µm)", fontsize=10.4, fontweight="bold")
        ax0.grid(True, alpha=0.28)
        ax0.legend(loc="upper right", fontsize=8.1, framealpha=0.92)

        # Panel 2: Zoomed Post-ADC residual vs diffraction scales
        ax1 = axes_a[1]
        _m_z = (_lam >= 0.60) & (_lam <= 2.38)
        for _l0, _l1, _col, _lbl in _bshade:
            ax1.axvspan(_l0, _l1, color=_col, alpha=0.10)
            ax1.text(
                0.5 * (_l0 + _l1),
                0.96,
                _lbl,
                transform=ax1.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8.3,
                fontweight="bold",
                color=_col,
            )
        ax1.axhline(0.0, color="#64748b", lw=0.9, ls="--")
        ax1.plot(_lam[_m_z], _rpar[_m_z], color="#059669", lw=2.2, label="Residual ∥ [mas]")
        if float(np.max(np.abs(_rperp[_m_z]))) > 0.15:
            ax1.plot(_lam[_m_z], _rperp[_m_z], color="#9333ea", lw=1.7, ls=":", label="Residual ⊥ [mas]")
            ax1.plot(_lam[_m_z], _rtot[_m_z], color="#0f172a", lw=1.4, ls="-.", label="|Residual| [mas]")
        _ld_vis = float((_abnd.get("vis") or {}).get("ld_mas", 19.5))
        _ld_h = float((_abnd.get("h") or {}).get("ld_mas", 42.8))
        ax1.axhspan(-0.5 * _ld_vis, 0.5 * _ld_vis, color="#0ea5e9", alpha=0.07, label=f"±0.5 λ/D @ Vis (±{0.5*_ld_vis:.1f} mas)")
        ax1.set_xlim(0.60, 2.38)
        _ymax_z = max(float(np.max(np.abs(_rpar[_m_z]))), float(np.max(np.abs(_rperp[_m_z]))), 5.0)
        ax1.set_ylim(-1.18 * _ymax_z, 1.18 * _ymax_z)
        ax1.set_xlabel("Wavelength λ [µm]", fontsize=9.8)
        ax1.set_ylabel("Post-ADC Residual Dispersion [mas]", fontsize=9.6)
        ax1.set_title("Residual Chromatic Shift vs Diffraction Scale", fontsize=10.4, fontweight="bold")
        ax1.grid(True, alpha=0.28)
        ax1.legend(loc="lower right", fontsize=7.9, framealpha=0.92)

        # Panel 3: Band dispersion spans (Pre-ADC vs Post-ADC) + telemetry summary box
        ax2 = axes_a[2]
        _bkeys = [("vis", "Vis\n0.75µm"), ("j", "J\n1.22µm"), ("h", "H\n1.65µm"), ("vis_to_h", "Vis–H\nShift")]
        _x = np.arange(len(_bkeys))
        _w = 0.36
        _v_atm = [float((_abnd.get(k) or {}).get("atm_mas", 0.0)) for k, _ in _bkeys]
        _v_res = [float((_abnd.get(k) or {}).get("res_mas", 0.0)) for k, _ in _bkeys]
        _b1 = ax2.bar(_x - 0.5 * _w, _v_atm, width=_w, color="#ef4444", alpha=0.82, label="Pre-ADC (Sky)")
        _b2 = ax2.bar(_x + 0.5 * _w, _v_res, width=_w, color="#10b981", alpha=0.88, label="Post-ADC")
        ax2.set_yscale("log")
        _y_top = max(max(_v_atm + _v_res + [1.0]) * 40.0, 200.0)
        ax2.set_ylim(0.1, _y_top)
        for _bars in (_b1, _b2):
            for _bar in _bars:
                _h = _bar.get_height()
                if _h >= 0.05:
                    ax2.text(
                        _bar.get_x() + 0.5 * _bar.get_width(),
                        _h * 1.15,
                        f"{_h:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="bold",
                    )
        ax2.set_xticks(_x)
        ax2.set_xticklabels([lbl for _, lbl in _bkeys], fontsize=8.8)
        ax2.set_ylabel("Dispersion Span / Shift [mas] (log)", fontsize=9.6)
        ax2.set_title("Band-Integrated Dispersion & AO188 Telemetry", fontsize=10.4, fontweight="bold")
        ax2.grid(True, axis="y", which="both", alpha=0.25)
        ax2.legend(loc="upper left", fontsize=8.1, framealpha=0.92)
        _vtt = adc_d.get("vis_pyrwfs_ttm") if isinstance(adc_d.get("vis_pyrwfs_ttm"), dict) else None
        _vtt_line = (
            f"\nVis-TTM ({_vtt.get('mode', 'closed')}): "
            f"({float(_vtt.get('cmd_x_mas', 0.0)):+.1f}, {float(_vtt.get('cmd_y_mas', 0.0)):+.1f}) mas"
            if _vtt is not None
            else ""
        )
        _tlm_txt = (
            f"θ₁={_ast.get('theta1_deg', 0.0):+.2f}°  θ₂={_ast.get('theta2_deg', 0.0):+.2f}°  ψ={_ast.get('psi_deg', 0.0):.2f}°\n"
            f"P={_acfg.get('pressure_hpa', 615.0):.0f} hPa  T={_acfg.get('temp_c', 2.0):.1f}°C  RH={_acfg.get('rh_pct', 20.0):.0f}%\n"
            f"LUT err: sc={_acfg.get('lut_scale_err', 0.0)*100:+.1f}%, PA={_acfg.get('lut_pa_err_deg', 0.0):+.1f}° | {_acfg.get('mech', 'ideal')}\n"
            f"ChromTurb: {'ON' if _ashr.get('enabled') else 'OFF'} (Δr_16km={_ashr.get('max_layer_shear_cm', 0.0):.1f} cm)"
            f"{_vtt_line}"
        )
        ax2.text(
            0.97,
            0.97,
            _tlm_txt,
            transform=ax2.transAxes,
            fontsize=7.0,
            family="monospace",
            va="top",
            ha="right",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.92),
        )

        fig_a.savefig(os.path.join(out_dir, "adc_dispersion_summary.png"), dpi=180)
        plt.close(fig_a)

    petal_d = data.get("petal_ctrl")
    if _want_plot(25) and isinstance(petal_d, dict) and petal_d.get("enabled"):
        _ema_p = os.path.join(out_dir, "petal_ema_ts.npy")
        _cmd_p = os.path.join(out_dir, "petal_cmd_waves.npy")
        _res_p = os.path.join(out_dir, "petal_res_opd_ts.npy")
        _dm6_p = os.path.join(out_dir, "petal_dm06.npy")
        _pert_p = os.path.join(out_dir, "ts_perturb_plot.npy")
        _wf_p = os.path.join(out_dir, "ts_wf_plot.npy")
        _cmeta = petal_d.get("calib_meta") or {}
        _peq_um = float(_cmeta.get("p_eq_um", 1.2054))
        _peq_nm = _peq_um * 1000.0
        _csep = float(_cmeta.get("chrom_sep", 0.0))
        _wcorr = float(_cmeta.get("wfsref_corr", 0.0))
        _th_ev = float(petal_d.get("th_even", 0.58))
        _th_sg = float(petal_d.get("th_sign", 0.35))
        _th_adj = float(petal_d.get("th_adj", 0.85))
        _waves = petal_d.get("waves_enws") or [0, 0, 0, 0]
        _n_jmp = int(petal_d.get("n_jumps", 0))
        _n_abt = int(petal_d.get("n_aborts", 0))
        _n_rbk = int(petal_d.get("n_rollbacks", 0))
        _use_sg = int(petal_d.get("use_sign", 1))
        _mode_lbl = (
            f"Fused-Silica Chromatic Sign (chrom_sep={_csep:+.3f})"
            if _use_sg
            else "Even-Only Trial-and-Verify"
        )
        _status_lbl = (
            "0 CORRECTIONS TRIGGERED (Phased Lock)"
            if _n_jmp == 0
            else f"{_n_jmp} CORRECTION{'S' if _n_jmp != 1 else ''} APPLIED (aborts={_n_abt}, rollbacks={_n_rbk})"
        )
        _p_cols = ("#2563eb", "#16a34a", "#dc2626", "#9333ea")
        _p_names = ("East (E)", "North (N)", "West (W)", "South (S)")
        _t_max = max(phys_t_top, 0.1)

        fig_pc, ax_pc = plt.subplots(3, 2, figsize=(14.6, 11.4), constrained_layout=True)
        fig_pc.suptitle(
            f"Subaru {tel_d:.2f} m AO3k — Stage-1 Passive Petal-Unwrap Control: Measurements & Corrections (petal-1 → dm01disp06)\n"
            f"{_mode_lbl} | p_eq={_peq_um:.3f} µm | {_status_lbl} | "
            f"Waves(E,N,W,S)=({int(_waves[0]):+d},{int(_waves[1]):+d},{int(_waves[2]):+d},{int(_waves[3]):+d})",
            fontsize=10.6,
            fontweight="bold",
        )

        _jump_ts = []
        _jevts = petal_d.get("jump_events") or []
        if _jevts:
            _jump_ts = [
                _t_max * float(ev["frame"]) / max(float(ev.get("n_frames", 10000) - 1), 1.0)
                for ev in _jevts
            ]
        elif os.path.isfile(_ema_p):
            _ema_tmp = np.load(_ema_p)
            _n_tmp = max(_ema_tmp.shape[0] - 1, 1)
            _jump_ts = [_t_max * float(j) / float(_n_tmp) for j in (petal_d.get("jump_frames_in_science") or [])]

        _inj_spec = str(petal_d.get("test_inject") or "").strip()
        _inj_t = None
        _inj_lbl = ""
        if _inj_spec and ":" in _inj_spec:
            try:
                _ipw = _inj_spec.split("@")[0]
                _it_s = _inj_spec.split("@")[1] if "@" in _inj_spec else "0.0"
                _ip_i = int(_ipw.split(":")[0])
                _iw_f = float(_ipw.split(":")[1])
                _inj_t = float(_it_s)
                _p_short = ("E", "N", "W", "S")[_ip_i] if 0 <= _ip_i < 4 else f"P{_ip_i}"
                _inj_lbl = f"Injected {_p_short} {_iw_f:+g}λ @ {_inj_t:.1f}s"
            except Exception:
                _inj_t = None

        # --- ROW 1: PASSIVE PYWFS1 MEASUREMENTS ---
        if os.path.isfile(_ema_p):
            _ema = np.load(_ema_p)
            _t_ema = np.linspace(0.0, _t_max, _ema.shape[0])

            ax00 = ax_pc[0, 0]
            ax00.axhspan(-_th_ev, _th_ev, color="#10b981", alpha=0.09, label=f"No-trigger deadband (±{_th_ev:.2f} λ)")
            ax00.axhline(_th_ev, color="#dc2626", lw=0.95, ls="--", alpha=0.80, label=f"±th_even (±{_th_ev:.2f} λ)")
            ax00.axhline(-_th_ev, color="#dc2626", lw=0.95, ls="--", alpha=0.80)
            ax00.axhline(_th_adj, color="#7c3aed", lw=0.85, ls=":", alpha=0.75, label=f"±th_adj (±{_th_adj:.2f} λ)")
            ax00.axhline(-_th_adj, color="#7c3aed", lw=0.85, ls=":", alpha=0.75)
            ax00.axhline(0.0, color="#64748b", lw=0.7, alpha=0.45)
            ax00.plot(_t_ema, _ema[:, 0], color="#2563eb", lw=1.45, label="ev_sn (S−N)")
            ax00.plot(_t_ema, _ema[:, 1], color="#d97706", lw=1.35, label="ev_ew (E−W)")
            ax00.plot(_t_ema, _ema[:, 2], color="#7c3aed", lw=1.25, alpha=0.90, label="ev_adj (Adj)")
            if _inj_t is not None:
                ax00.axvline(_inj_t, color="#dc2626", lw=1.35, ls="--", alpha=0.88, label=_inj_lbl)
            for _ji, _jt in enumerate(_jump_ts):
                ax00.axvline(_jt, color="#111827", lw=1.15, ls="-.", alpha=0.80, label="Correction Trigger" if _ji == 0 else None)
            ax00.set_title("1. Measurement: Passive PyWFS1 Even Phase-Wrap Signal (EMA)", fontsize=10.1, fontweight="bold")
            ax00.set_xlabel("Physical Time t [s]")
            ax00.set_ylabel("Even Wrap Signal [λ_J waves]")
            ax00.set_xlim(0.0, _t_max)
            _y00 = max(float(np.max(np.abs(_ema[:, :3]))), _th_adj) * 1.18
            ax00.set_ylim(-_y00, _y00 * 1.50)
            ax00.grid(True, alpha=0.26)
            ax00.legend(loc="upper right", fontsize=7.4, ncol=2, framealpha=0.92)

            ax01 = ax_pc[0, 1]
            ax01.axhspan(-_th_sg, _th_sg, color="#94a3b8", alpha=0.10)
            ax01.axhline(_th_sg, color="#475569", lw=0.9, ls="--", alpha=0.78, label=f"±th_sign (±{_th_sg:.2f} λ)")
            ax01.axhline(-_th_sg, color="#475569", lw=0.9, ls="--", alpha=0.78)
            ax01.axhline(0.0, color="#64748b", lw=0.7, alpha=0.45)
            for _pi in range(4):
                ax01.plot(_t_ema, _ema[:, 3 + _pi], color=_p_cols[_pi], lw=1.35, label=f"sg_{_p_names[_pi][0].lower()} ({_p_names[_pi]})")
            if _inj_t is not None:
                ax01.axvline(_inj_t, color="#dc2626", lw=1.35, ls="--", alpha=0.88)
            for _jt in _jump_ts:
                ax01.axvline(_jt, color="#111827", lw=1.15, ls="-.", alpha=0.80)
            ax01.set_title("2. Measurement: Fused-Silica Chromatic Odd Sign Signal (EMA)", fontsize=10.1, fontweight="bold")
            ax01.set_xlabel("Physical Time t [s]")
            ax01.set_ylabel("Chromatic Odd Sign [λ_J waves]")
            ax01.set_xlim(0.0, _t_max)
            _y01p_lo, _y01p_hi = ax01.get_ylim()
            ax01.set_ylim(_y01p_lo, _y01p_hi + 0.28 * max(_y01p_hi - _y01p_lo, 0.5))
            ax01.grid(True, alpha=0.26)
            ax01.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92)
        else:
            for _ax_m, _t_m in (
                (ax_pc[0, 0], "1. Measurement: Even Phase-Wrap Signal"),
                (ax_pc[0, 1], "2. Measurement: Chromatic Odd Sign Signal"),
            ):
                _ax_m.text(0.5, 0.5, "No aol1_petal_ema telemetry cube saved", ha="center", va="center", transform=_ax_m.transAxes)
                _ax_m.set_title(_t_m, fontsize=10.1, fontweight="bold")

        # --- ROW 2: CONTROLLER CORRECTIONS (TIME SERIES + FINAL DM1 MAP) ---
        ax10 = ax_pc[1, 0]
        if os.path.isfile(_cmd_p):
            _cmd = np.load(_cmd_p)
            _t_cmd = np.linspace(0.0, _t_max, _cmd.shape[0])
        else:
            _t_cmd = np.linspace(0.0, _t_max, 200)
            _cmd = np.zeros((200, 4), dtype=np.float32)
            for _pi in range(4):
                _cmd[:, _pi] = float(_waves[_pi])

        ax10.axhline(0.0, color="#64748b", lw=0.8, ls="-", alpha=0.45)
        for _pi in range(4):
            # Tiny vertical stagger only when overlapping at 0 so all 4 traces remain visually distinct
            _off = (_pi - 1.5) * 0.015 if _n_jmp == 0 else 0.0
            ax10.step(
                _t_cmd,
                _cmd[:, _pi] + _off,
                where="post",
                color=_p_cols[_pi],
                lw=2.1,
                alpha=0.92,
                label=f"w_{_p_names[_pi][0]} ({_p_names[_pi]}: final {int(_waves[_pi]):+d}λ)",
            )
        _w_abs_max = max(float(np.max(np.abs(_cmd))), 1.0)
        _yl_w = max(1.45, _w_abs_max + 0.55)
        ax10.set_ylim(-_yl_w, _yl_w)
        ax10.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax10_r = ax10.twinx()
        ax10_r.set_ylim(-_yl_w * _peq_nm, _yl_w * _peq_nm)
        ax10_r.set_ylabel("Applied Island Step OPD [nm]", color="#334155")
        ax10.set_xlim(0.0, _t_max)
        ax10.set_xlabel("Physical Time t [s]")
        ax10.set_ylabel("Applied Unwrap Command [λ_J waves]")
        ax10.set_title("3. Correction: Applied Petal-Unwrap Commands on dm01disp06 vs. Time", fontsize=10.1, fontweight="bold")
        ax10.grid(True, alpha=0.28)
        _leg10_loc = (
            "lower right"
            if (_n_jmp > 0 and float(np.max(_cmd)) >= abs(float(np.min(_cmd))))
            else "upper right"
        )
        ax10.legend(loc=_leg10_loc, fontsize=7.6, ncol=2, framealpha=0.92)

        if _inj_t is not None:
            ax10.axvline(_inj_t, color="#dc2626", lw=1.35, ls="--", alpha=0.88)
            _inj_y = _yl_w * 0.72 if _leg10_loc == "lower right" else -_yl_w * 0.78
            ax10.text(
                min(_inj_t + 0.14, _t_max * 0.68),
                _inj_y,
                _inj_lbl,
                fontsize=7.6,
                fontweight="bold",
                color="#991b1b",
                va="center",
                zorder=7,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fee2e2", edgecolor="#dc2626", alpha=0.92),
            )
        if _n_jmp == 0:
            _ri = petal_d.get("residual_island_opd_nm") or {}
            _ri_txt = (
                f"\nLinear AO3k kept all 4 islands phased (res RMS={_ri['rms_total_nm']:.1f} nm, max={_ri['max_abs_any_nm']:.0f} nm)"
                if _ri
                else "\nAll 4 islands remained phased within ±0.5 λ_J"
            )
            ax10.text(
                0.50,
                0.22,
                f"NO CORRECTIONS TRIGGERED (0 jumps, dm01disp06 ≡ 0 nm){_ri_txt}",
                transform=ax10.transAxes,
                ha="center",
                va="center",
                fontsize=7.9,
                fontweight="bold",
                color="#065f46",
                bbox=dict(boxstyle="round,pad=0.38", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.3, alpha=0.95),
            )
        else:
            for _ji, _ev in enumerate(_jevts):
                _jt = _t_max * float(_ev["frame"]) / max(float(_ev.get("n_frames", 10000) - 1), 1.0)
                ax10.axvline(_jt, color="#111827", lw=1.15, ls="-.", alpha=0.78)
                _dw_v = _ev.get("delta_enws") or [0, 0, 0, 0]
                _wa_v = _ev.get("waves_after") or [0, 0, 0, 0]
                _main_p = int(np.argmax(np.abs(_dw_v)))
                _y_pt = float(_wa_v[_main_p])
                ax10.scatter([_jt], [_y_pt], color="#111827", s=44, zorder=6)
                if _y_pt >= 0.5:
                    _dy_txt = -0.45
                elif _y_pt <= -0.5:
                    _dy_txt = 0.45
                else:
                    _dy_txt = 0.35 if (_ji % 2 == 0) else -0.40
                _xt = min(_jt + 0.50, _t_max * 0.80) if _jt < _t_max * 0.72 else max(_jt - 1.85, 0.25)
                ax10.annotate(
                    f"J{_ji+1} @ {_jt:.2f}s\n{_ev.get('label', '')}",
                    xy=(_jt, _y_pt),
                    xytext=(_xt, max(-_yl_w + 0.30, min(_yl_w - 0.30, _y_pt + _dy_txt))),
                    fontsize=7.7,
                    fontweight="bold",
                    color="#0f172a",
                    va="center",
                    zorder=8,
                    arrowprops=dict(arrowstyle="->", color="#111827", lw=1.0),
                    bbox=dict(boxstyle="round,pad=0.24", facecolor="#fef3c7", edgecolor="#d97706", alpha=0.96),
                )

        # Panel (1,1): Final DM1 petal channel dm01disp06 (64x64)
        ax11 = ax_pc[1, 1]
        if os.path.isfile(_dm6_p):
            _dm6 = np.load(_dm6_p)
            _dm6_max = float(np.max(np.abs(_dm6)))
            _vmax = max(_dm6_max, 0.10)
            _im11 = ax11.imshow(_dm6, origin="lower", cmap="RdBu_r", vmin=-_vmax, vmax=_vmax)
            _cb11 = fig_pc.colorbar(_im11, ax=ax11, fraction=0.046, pad=0.03)
            _cb11.set_label("DM1 Surface Offset [µm]")
            _ny6, _nx6 = _dm6.shape
            for _ix, _iy, _ilbl in (
                (0.84 * _nx6, 0.50 * _ny6, f"E\n{int(_waves[0]):+d}λ"),
                (0.50 * _nx6, 0.80 * _ny6, f"N\n{int(_waves[1]):+d}λ"),
                (0.16 * _nx6, 0.50 * _ny6, f"W\n{int(_waves[2]):+d}λ"),
                (0.50 * _nx6, 0.24 * _ny6, f"S\n{int(_waves[3]):+d}λ"),
            ):
                ax11.text(
                    _ix,
                    _iy,
                    _ilbl,
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#ffffff", edgecolor="#64748b", alpha=0.88),
                )
            if _dm6_max < 1e-5:
                ax11.text(
                    0.50,
                    0.50,
                    "dm01disp06 ≡ 0\n(No Steps Applied)",
                    transform=ax11.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    fontweight="bold",
                    color="#065f46",
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.2, alpha=0.92),
                )
        else:
            ax11.text(0.5, 0.5, "dm01disp06.fits not present", ha="center", va="center", transform=ax11.transAxes)
        ax11.set_title("4. Correction: Final DM1 Petal Channel Map (dm01disp06, 64×64)", fontsize=10.1, fontweight="bold")
        ax11.set_xlabel("DM1 Actuator X")
        ax11.set_ylabel("DM1 Actuator Y")
        _pc_box = (
            f"alpha={float(petal_d.get('alpha', 0.0008)):.4g}  warmup={int(petal_d.get('min_warmup', 1500))}fr  at={petal_d.get('enable_at', 'warmup')}\n"
            f"wfsref_corr={_wcorr:.5f}  step={float(_cmeta.get('dm_step_surface_um', 0.6027)):.4f} µm surf\n"
            f"DM06 RMS={float(petal_d.get('dm06_rms_um', 0.0)):.3f} µm  PTV={float(petal_d.get('dm06_ptv_um', 0.0)):.3f} µm"
        )
        ax11.text(
            0.02,
            0.02,
            _pc_box,
            transform=ax11.transAxes,
            fontsize=7.3,
            family="monospace",
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#94a3b8", alpha=0.92),
        )

        # --- ROW 3: GROUND-TRUTH INCOMING PERTURBATION VS. POST-AO3K RESIDUAL ISLAND OPD ---
        ax20 = ax_pc[2, 0]
        _has_res = os.path.isfile(_res_p)
        _res_arr = np.load(_res_p) if _has_res else None
        _t_res = np.linspace(0.0, _t_max, _res_arr.shape[0]) if _has_res else None

        if os.path.isfile(_pert_p):
            _pm = np.load(_pert_p)
            if _pm.ndim == 2 and _pm.shape[0] > 4 and _pm.shape[1] >= 16:
                _tp = _pm[:, 1]
                for _pi in range(4):
                    ax20.plot(
                        _tp,
                        _pm[:, 12 + _pi],
                        color=_p_cols[_pi],
                        lw=1.15,
                        ls="--",
                        alpha=0.58,
                    )
                ax20.plot([], [], color="#475569", lw=1.2, ls="--", label="Incoming LWE (dashed)")
        if _has_res:
            for _pi in range(4):
                ax20.plot(
                    _t_res,
                    _res_arr[:, _pi],
                    color=_p_cols[_pi],
                    lw=1.95,
                    alpha=0.95,
                    label=f"Res {_p_names[_pi]}",
                )
        ax20.axhline(_peq_nm, color="#991b1b", lw=0.9, ls=":", alpha=0.75, label=f"±1 λ_J (±{_peq_nm:.0f} nm)")
        ax20.axhline(-_peq_nm, color="#991b1b", lw=0.9, ls=":", alpha=0.75)
        ax20.axhline(0.5 * _peq_nm, color="#b45309", lw=0.75, ls=":", alpha=0.55, label=f"±0.5 λ_J (±{0.5*_peq_nm:.0f} nm)")
        ax20.axhline(-0.5 * _peq_nm, color="#b45309", lw=0.75, ls=":", alpha=0.55)
        ax20.axhline(0.0, color="#64748b", lw=0.7, alpha=0.45)
        if _inj_t is not None:
            ax20.axvline(_inj_t, color="#dc2626", lw=1.35, ls="--", alpha=0.88, label=_inj_lbl)
        for _jt in _jump_ts:
            ax20.axvline(_jt, color="#111827", lw=1.15, ls="-.", alpha=0.78)
        ax20.set_title("5. Impact: Incoming Petaling (dashed) vs. Post-AO3k Residual (solid)", fontsize=9.8, fontweight="bold")
        ax20.set_xlabel("Physical Time t [s]")
        ax20.set_ylabel("Differential Island OPD [nm]")
        ax20.set_xlim(0.0, _t_max)
        _y20_lo, _y20_hi = ax20.get_ylim()
        ax20.set_ylim(_y20_lo, _y20_hi + 0.24 * max(_y20_hi - _y20_lo, 200.0))
        ax20.grid(True, alpha=0.26)
        ax20.legend(loc="upper right", fontsize=7.2, ncol=3, framealpha=0.92)

        # Panel (2,1): Zoomed Post-AO3k Residual Island OPD + Total Pupil WFE RMS
        ax21 = ax_pc[2, 1]
        _lns21 = []
        if _has_res:
            for _pi in range(4):
                _ln, = ax21.plot(
                    _t_res,
                    _res_arr[:, _pi],
                    color=_p_cols[_pi],
                    lw=1.45,
                    alpha=0.92,
                    label=f"Res {_p_names[_pi][0]} (σ={float(np.std(_res_arr[:, _pi])):.0f} nm)",
                )
                _lns21.append(_ln)
            _rlim = max(float(np.max(np.abs(_res_arr))) * 1.25, 80.0)
            ax21.set_ylim(-_rlim, _rlim * 1.38)
            ax21.axhline(0.0, color="#64748b", lw=0.75, alpha=0.5)
        if os.path.isfile(_wf_p):
            _wfa = np.load(_wf_p)
            if _wfa.ndim == 2 and _wfa.shape[0] > 4 and _wfa.shape[1] >= 4:
                ax21_r = ax21.twinx()
                _twf = _wfa[:, 1]
                _w1 = _wfa[:, 3]
                _ln_w, = ax21_r.plot(_twf, _w1, color="#0f172a", lw=1.15, alpha=0.55, label=f"Total WFE RMS (mean={float(np.mean(_w1)):.0f} nm)")
                ax21_r.set_ylabel("Post-AO3k Total Pupil WFE RMS [nm]", color="#0f172a")
                ax21_r.set_ylim(0.0, max(float(np.nanpercentile(_w1, 99.5)) * 1.62, 220.0))
                _lns21.append(_ln_w)
        if _inj_t is not None:
            ax21.axvline(_inj_t, color="#dc2626", lw=1.35, ls="--", alpha=0.88)
        for _jt in _jump_ts:
            ax21.axvline(_jt, color="#111827", lw=1.15, ls="-.", alpha=0.78)
        ax21.set_title("6. Residual Zoom: Post-AO3k Island Piston OPD & Total Pupil WFE RMS", fontsize=10.0, fontweight="bold")
        ax21.set_xlabel("Physical Time t [s]")
        ax21.set_ylabel("Residual Island Piston OPD [nm]")
        ax21.set_xlim(0.0, _t_max)
        ax21.grid(True, alpha=0.26)
        if _lns21:
            ax21.legend(_lns21, [l.get_label() for l in _lns21], loc="upper right", fontsize=7.4, ncol=2, framealpha=0.92)

        fig_pc.savefig(os.path.join(out_dir, "petal_ctrl_summary_3x2.png"), dpi=180)
        plt.close(fig_pc)

    wl_d = data.get("windlayers")
    if _want_plot(26) and isinstance(wl_d, dict) and wl_d.get("enabled"):
        _vk_p = os.path.join(out_dir, "wl1_vmapk.npy")
        _vi_p = os.path.join(out_dir, "wl1_vmapi.npy")
        _vx_p = os.path.join(out_dir, "wl1_vmapx.npy")
        _vmax = float(wl_d.get("vmax_mps", 50.0) or 50.0)
        _ksign = int(wl_d.get("ksign", 1) or 1)
        _lays = wl_d.get("layers") or []
        _gt_lays = wl_d.get("ground_truth_layers") or []
        _mov_lays = [l for l in _lays if not l.get("is_static")]
        _max_spd = max(
            [24.0]
            + [float(l.get("speed_mps", 0.0)) for l in _mov_lays]
            + [float(g.get("speed_mps", 0.0)) for g in _gt_lays]
        )
        _vlim = min(_vmax, max(28.0, 1.30 * _max_spd))

        fig_wl, ax_wl = plt.subplots(2, 2, figsize=(13.8, 10.2), constrained_layout=True)
        _fres_lbl = wl_d.get("atmturb_fresnel_label", "fresnel=0")
        _sw = wl_d.get("snapshot_window") if isinstance(wl_d.get("snapshot_window"), dict) else {}
        _is_tv = bool(wl_d.get("is_time_varying"))
        _gt_nom = wl_d.get("ground_truth_nominal_layers") or []
        if _is_tv and _sw:
            _rid_s = str(_sw.get("regime_id") or "")
            _rlbl_s = str(_sw.get("regime_label") or _rid_s)
            _t0_s = float(_sw.get("t_start_s") or 0.0)
            _t1_s = float(_sw.get("t_end_s") or 0.0)
            _tavg_s = float(wl_d.get("tavg_s") or _sw.get("tavg_s") or 0.0)
            _snap_hdr = (
                f"End-of-Run Rolling Snapshot ({_rid_s}: {_rlbl_s}, t ≈ {_t0_s:.1f}–{_t1_s:.1f} s, "
                f"tavg={_tavg_s:.1f} s, tint={float(wl_d.get('tint_s', 0.0)):.2f} s)"
            )
            _gt_leg_lbl = f"Realized {_rid_s} Truth (diam ∝ √Cn²)"
        else:
            _snap_hdr = f"N={int(wl_d.get('nframes', 0))} fr (tint={float(wl_d.get('tint_s', 0.0)):.1f} s)"
            _gt_leg_lbl = "Maunakea Truth (diam ∝ √Cn²)"
        fig_wl.suptitle(
            f"Stage-1 Pyramid WFS Atmospheric Wind Layers Reconstruction (mlt-windlayers)\n"
            f"{_snap_hdr}\n"
            f"{wl_d.get('wfs_stream', 'csim_wfs_nir')} + {wl_d.get('pha_stream', 'aol1_dmC')} | "
            f"{_fres_lbl} | D_pix={float(wl_d.get('diampix', 0.0)):.1f}, "
            f"bg={float(wl_d.get('bg_adu', 0.0)):.1f} ADU, dx={float(wl_d.get('dx_m', 0.0)):.4f} m | "
            f"{int(wl_d.get('n_moving_layers', 0))} moving ({int(wl_d.get('n_matched_gt', 0))} matched truth)",
            fontsize=10.1,
            fontweight="bold",
        )

        def _draw_vmap(ax, npy_path, title, cmap_name="inferno", symmetric=False, sign=1.0):
            if os.path.isfile(npy_path):
                vm = np.load(npy_path).astype(np.float64) * sign
                ext = [-_vmax, _vmax, -_vmax, _vmax]
                if symmetric:
                    lim = max(float(np.percentile(np.abs(vm), 99.6)), 1e-6)
                    im = ax.imshow(vm, origin="lower", extent=ext, cmap=cmap_name, vmin=-lim, vmax=lim, aspect="equal")
                else:
                    vhi = max(float(np.percentile(vm, 99.7)), 1e-6)
                    vlo = max(float(np.percentile(vm, 10.0)), 0.0)
                    if vlo >= vhi * 0.8:
                        vlo = 0.0
                    im = ax.imshow(vm, origin="lower", extent=ext, cmap=cmap_name, vmin=vlo, vmax=vhi, aspect="equal")
                fig_wl.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            else:
                ax.text(0.5, 0.5, "Velocity map FITS not present", ha="center", va="center", transform=ax.transAxes)
            # Speed rings
            for rad in (10.0, 20.0, 30.0):
                if rad <= _vlim * 1.15:
                    ax.add_patch(Circle((0.0, 0.0), rad, fill=False, edgecolor="#94a3b8", ls=":", lw=0.75, alpha=0.65))
            ax.axhline(0.0, color="#94a3b8", lw=0.6, alpha=0.5)
            ax.axvline(0.0, color="#94a3b8", lw=0.6, alpha=0.5)
            # Faint nominal R0 reference markers when time-varying so regime shift is visible
            if _is_tv and _gt_nom:
                for g0 in _gt_nom:
                    _g0f = max(0.0, float(g0.get("cn2_frac") or 0.0))
                    ax.scatter(
                        float(g0["vx_mps"]),
                        float(g0["vy_mps"]),
                        s=max(10.0, 420.0 * _g0f),
                        marker="d",
                        facecolors="none",
                        edgecolors="#94a3b8",
                        linewidths=0.85,
                        linestyle="--",
                        alpha=0.55,
                        zorder=4,
                    )
            # Window-aligned realized ground-truth layers (diam ∝ WFE amp = sqrt(cn2_frac))
            for gi, g in enumerate(_gt_lays):
                _gfrac = max(0.0, float(g.get("cn2_frac") or 0.0))
                sz = max(12.0, 560.0 * _gfrac)
                ax.scatter(
                    float(g["vx_mps"]),
                    float(g["vy_mps"]),
                    s=sz,
                    marker="D",
                    facecolors="none",
                    edgecolors="#facc15" if symmetric else "#ffffff",
                    linewidths=1.35,
                    zorder=5,
                )
            # Reconstructed moving layers (diam ∝ WFE amp = sqrt(frac_k) -> area s ∝ frac_k)
            for li, l in enumerate(_mov_lays):
                _lfrac = max(0.0, float(l.get("frac_k") or 0.0))
                lsz = max(12.0, 560.0 * _lfrac)
                ax.scatter(
                    float(l["vx_mps"]),
                    float(l["vy_mps"]),
                    s=lsz,
                    marker="o",
                    facecolors="none",
                    edgecolors="#22d3ee" if not symmetric else "#0f172a",
                    linewidths=1.8,
                    zorder=6,
                )
                ax.annotate(
                    f"L{l['index']}",
                    (float(l["vx_mps"]), float(l["vy_mps"])),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#22d3ee" if not symmetric else "#0f172a",
                    zorder=7,
                )
            ax.set_xlim(-_vlim, _vlim)
            ax.set_ylim(-_vlim, _vlim)
            ax.set_xlabel("vx [m/s]", fontsize=8.8)
            ax.set_ylabel("vy [m/s]", fontsize=8.8)
            ax.set_title(title, fontsize=9.6, fontweight="bold")
            _vm_handles = []
            if _gt_lays:
                _vm_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="D",
                        linestyle="none",
                        markersize=7.0,
                        markerfacecolor="none",
                        markeredgecolor="#facc15" if symmetric else "#64748b",
                        markeredgewidth=1.4,
                        label=_gt_leg_lbl,
                    )
                )
            if _is_tv and _gt_nom:
                _vm_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="d",
                        linestyle="none",
                        markersize=6.0,
                        markerfacecolor="none",
                        markeredgecolor="#94a3b8",
                        markeredgewidth=0.9,
                        label="Nominal R0 Reference",
                    )
                )
            if _mov_lays:
                _vm_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="none",
                        markersize=7.0,
                        markerfacecolor="none",
                        markeredgecolor="#0891b2" if not symmetric else "#0f172a",
                        markeredgewidth=1.6,
                        label="Reconstructed (diam ∝ √frac_k)",
                    )
                )
            if _vm_handles:
                ax.legend(handles=_vm_handles, loc="upper right", fontsize=7.0, framealpha=0.88)

        _draw_vmap(ax_wl[0, 0], _vk_p, "Curvature / Phase-Space Velocity Map (vmapk)", cmap_name="inferno", symmetric=False)
        _draw_vmap(ax_wl[0, 1], _vi_p, "4-Pupil Sum Intensity / Scintillation Velocity Map (vmapi)", cmap_name="viridis", symmetric=False)
        _draw_vmap(ax_wl[1, 0], _vx_p, "Phase–Scintillation Cross-Correlation Map (vmapx)", cmap_name="RdBu_r", symmetric=True, sign=-float(_ksign))

        # (1,1): Reconstructed vs Window-Aligned Ground-Truth Altitude z_LOS [km] vs Wind Speed [m/s]
        ax_p = ax_wl[1, 1]
        _p_handles = []
        if _gt_lays:
            _gx = [float(g["speed_mps"]) for g in _gt_lays]
            _gy = [float(g["z_los_m"]) / 1000.0 for g in _gt_lays]
            _gs = [max(10.0, 800.0 * max(0.0, float(g.get("cn2_frac") or 0.0))) for g in _gt_lays]
            ax_p.scatter(
                _gx,
                _gy,
                s=_gs,
                marker="D",
                color="#f59e0b",
                edgecolors="#78350f",
                linewidths=1.1,
                alpha=0.85,
                zorder=4,
            )
            _p_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    linestyle="none",
                    markersize=7.5,
                    markerfacecolor="#f59e0b",
                    markeredgecolor="#78350f",
                    markeredgewidth=1.1,
                    label=_gt_leg_lbl,
                )
            )
            for g in _gt_lays:
                if g["index"] in (0, 3, 4, 5, 6):
                    _rshort = (
                        "BL" if g["regime"] == "Boundary Layer"
                        else ("Jet" if "Jet" in g["regime"] else "Free Atm")
                    )
                    _glbl = f"GT{g['index']} ({_rshort})"
                    if g["index"] == 0:
                        _gxy = (-8, -14)
                        _gha = "right"
                    elif g["index"] == 3:
                        _gxy = (-8, 6)
                        _gha = "right"
                    elif g["index"] == 4:
                        _gxy = (-7, 7)
                        _gha = "right"
                    elif float(g["speed_mps"]) < 6.0:
                        _gxy = (8, -2)
                        _gha = "left"
                    else:
                        _gxy = (-7, 6)
                        _gha = "right"
                    ax_p.annotate(
                        _glbl,
                        (float(g["speed_mps"]), float(g["z_los_m"]) / 1000.0),
                        xytext=_gxy,
                        textcoords="offset points",
                        ha=_gha,
                        fontsize=7.2,
                        color="#92400e",
                    )
        _rec_pts = [l for l in _mov_lays if l.get("z_m") is not None]
        if _rec_pts:
            _rx = [float(l["speed_mps"]) for l in _rec_pts]
            _ry = [float(l["z_m"]) / 1000.0 for l in _rec_pts]
            _re = [float(l["zerr_m"]) / 1000.0 if l.get("zerr_m") is not None else 0.0 for l in _rec_pts]
            _rs = [max(10.0, 800.0 * max(0.0, float(l.get("frac_k") or 0.0))) for l in _rec_pts]
            ax_p.errorbar(
                _rx,
                _ry,
                yerr=_re,
                fmt="none",
                ecolor="#1d4ed8",
                elinewidth=1.35,
                capsize=3.5,
                zorder=5,
            )
            ax_p.scatter(
                _rx,
                _ry,
                s=_rs,
                marker="o",
                color="#2563eb",
                edgecolors="#ffffff",
                linewidths=1.2,
                zorder=6,
            )
            _p_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markersize=7.5,
                    markerfacecolor="#2563eb",
                    markeredgecolor="#ffffff",
                    markeredgewidth=1.2,
                    label="Reconstructed (diam ∝ √frac_k, ±zerr)",
                )
            )
            _placed_p4 = []
            for _li_p, l in enumerate(_rec_pts):
                _coh = l.get("coh")
                _cstr = f", coh={float(_coh):.2f}" if _coh is not None else ""
                _spd_l = float(l["speed_mps"])
                _z_km = float(l["z_m"]) / 1000.0
                _ha = "right" if _spd_l > 18.0 else "left"
                _dx_off = -9 if _ha == "right" else 9
                _dy_off = -3 if (_z_km < 0.5 or _spd_l > 18.0) else 4
                # Avoid horizontal label clash when two reconstructed layers share similar altitude
                for _pspd, _pz in _placed_p4:
                    if abs(_z_km - _pz) < 1.3 and abs(_spd_l - _pspd) < 5.0:
                        if _spd_l < _pspd and _spd_l >= 7.0:
                            _ha = "right"
                            _dx_off = -9
                        else:
                            _dy_off = 12 if (_li_p % 2 == 1) else -13
                            _dx_off = 5
                _placed_p4.append((_spd_l, _z_km))
                ax_p.annotate(
                    f"L{l['index']} ({float(l['dir_deg']):.0f}°{_cstr})",
                    (_spd_l, _z_km),
                    xytext=(_dx_off, _dy_off),
                    textcoords="offset points",
                    ha=_ha,
                    fontsize=7.3,
                    fontweight="bold",
                    color="#1e3a8a",
                )
        ax_p.axhline(0.0, color="#64748b", ls=":", lw=0.8)
        _ymin_z = min(
            [-2.5]
            + [float(l["z_m"]) / 1000.0 - 0.9 for l in _rec_pts if -8000.0 < float(l["z_m"]) < 0.0]
        )
        _ymax_z = max(
            [24.5]
            + [float(g["z_los_m"]) / 1000.0 + 2.0 for g in _gt_lays]
            + [float(l["z_m"]) / 1000.0 + 2.0 for l in _rec_pts if float(l["z_m"]) < 40000.0]
        )
        ax_p.set_xlim(0.0, max(28.0, _max_spd * 1.22))
        ax_p.set_ylim(max(_ymin_z, -4.5), min(_ymax_z, 35.0))
        ax_p.set_xlabel("Wind Speed [m/s]", fontsize=8.8)
        ax_p.set_ylabel(f"Line-of-Sight Distance z_LOS [km] (zenith={float(wl_d.get('zenith_deg', 30.0)):.0f}°)", fontsize=8.8)
        ax_p.set_title("Atmospheric Wind Speed & Line-of-Sight Altitude Profile", fontsize=9.6, fontweight="bold")
        ax_p.grid(True, alpha=0.25)
        if _p_handles:
            ax_p.legend(handles=_p_handles, loc="upper right", fontsize=7.3, framealpha=0.92)
        if int(wl_d.get("atmturb_fresnel", 0)) == 0:
            ax_p.text(
                0.03,
                0.95,
                "Geometric atmturb (fresnel=0):\nno atmospheric scintillation (z ≈ 0 m).\nRun --atmturb-fresnel 2 for 3D altitude.",
                transform=ax_p.transAxes,
                ha="left",
                va="top",
                fontsize=7.5,
                color="#92400e",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.92),
            )

        fig_wl.savefig(os.path.join(out_dir, "pyrwfs_windlayers_2x2.png"), dpi=180)
        plt.close(fig_wl)

        # 26b. Time-Varying Atmospheric Wind Evolution & Live mlt-windlayers Tracking (2x2)
        _evo = wl_d.get("evolution") if isinstance(wl_d.get("evolution"), dict) else None
        if _evo and isinstance(_evo.get("ground_truth_trace"), dict) and (_evo["ground_truth_trace"].get("t_s") or []):
            _gtt = _evo["ground_truth_trace"]
            _rct = _evo.get("reconstructed_trace") if isinstance(_evo.get("reconstructed_trace"), dict) else {}
            _lpts = _evo.get("layer_points") if isinstance(_evo.get("layer_points"), list) else []
            _rsegs = _evo.get("regime_segments") if isinstance(_evo.get("regime_segments"), list) else []
            _tm = _evo.get("tracking_metrics") if isinstance(_evo.get("tracking_metrics"), dict) else {}
            _esrc = str(_evo.get("source") or "")

            _t_gt = np.asarray(_gtt["t_s"], dtype=np.float64)
            _sci_m = [i for i, p in enumerate(_rct.get("phase") or []) if p == "science"]
            _t_rc = np.asarray([_rct["t_s"][i] for i in _sci_m], dtype=np.float64) if _sci_m else np.array([])
            _rc_vx = np.asarray([_rct["vbar_x"][i] for i in _sci_m], dtype=np.float64) if _sci_m else np.array([])
            _rc_vy = np.asarray([_rct["vbar_y"][i] for i in _sci_m], dtype=np.float64) if _sci_m else np.array([])
            _rc_spd = np.asarray([_rct["vbar_speed_mps"][i] for i in _sci_m], dtype=np.float64) if _sci_m else np.array([])
            _rc_dir = np.asarray([_rct["vbar_dir_deg"][i] for i in _sci_m], dtype=np.float64) if _sci_m else np.array([])
            _rc_reg = [str(_rct["regime"][i]) for i in _sci_m] if _sci_m else []

            def _break_wrap(t_arr, ang_arr, thresh=170.0):
                a = np.asarray(ang_arr, dtype=np.float64).copy()
                if a.size < 2:
                    return t_arr, a
                diffs = np.abs(np.diff(a))
                idx_b = np.where(diffs > thresh)[0]
                if idx_b.size == 0:
                    return t_arr, a
                t_out = np.insert(t_arr, idx_b + 1, np.nan)
                a_out = np.insert(a, idx_b + 1, np.nan)
                return t_out, a_out

            _reg_fills = {"R0": "#dbeafe", "R1": "#fef3c7", "R2": "#d1fae5", "Pre": "#dbeafe", "Post": "#fef3c7"}
            _reg_cols = {"R0": "#2563eb", "R1": "#d97706", "R2": "#059669", "Pre": "#2563eb", "Post": "#d97706"}

            def _decorate_time_ax(ax, show_labels=False, label_snap=False):
                for _seg in _rsegs:
                    _rid = str(_seg.get("id") or "")
                    _t0 = float(_seg.get("t_start_s") or 0.0)
                    _t1 = float(_seg.get("t_end_s") or 0.0)
                    ax.axvspan(_t0, _t1, color=_reg_fills.get(_rid, "#f1f5f9"), alpha=0.35, zorder=0)
                    if _t0 > 0.05:
                        ax.axvline(_t0, color="#64748b", ls="--", lw=0.9, alpha=0.75, zorder=1)
                    if show_labels:
                        _rtxt = f"{_rid} ({float(_seg.get('wind_spd_scale', 1.0)):.2f}x, {float(_seg.get('wind_rot_deg', 0.0)):+.0f}°)"
                        ax.text(
                            0.5 * (_t0 + _t1),
                            0.97,
                            _rtxt,
                            transform=ax.get_xaxis_transform(),
                            ha="center",
                            va="top",
                            fontsize=7.3,
                            fontweight="bold",
                            color=_reg_cols.get(_rid, "#334155"),
                            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.78),
                            zorder=6,
                        )
                # Mark final snapshot rolling window
                if _sw and _sw.get("t_start_s") is not None and _sw.get("t_end_s") is not None:
                    ax.axvspan(
                        float(_sw["t_start_s"]),
                        float(_sw["t_end_s"]),
                        color="#6366f1",
                        alpha=0.18,
                        label="Final snapshot window" if label_snap else None,
                        zorder=1,
                    )
                ax.set_xlim(float(_t_gt[0]), float(_t_gt[-1]))
                ax.grid(True, alpha=0.25)

            fig_ev, ax_ev = plt.subplots(2, 2, figsize=(14.0, 9.6), constrained_layout=True)
            _src_desc = (
                "Full per-layer live history (wl1_history.csv)"
                if _esrc == "wl1_history"
                else (
                    "Live mlt-windlayers bulk descriptor (eof_regime_trace_stg1.csv)"
                    if _esrc == "eof_regime_trace"
                    else "Realized ground-truth wind trajectory"
                )
            )
            _bdv_txt = (
                f" | Mean bulk |Δv| = {float(_tm['bulk_dv_mean_mps']):.2f} m/s"
                if _tm.get("bulk_dv_mean_mps") is not None
                else ""
            )
            fig_ev.suptitle(
                f"Time-Varying Atmospheric Wind Layers & Live mlt-windlayers Tracking\n"
                f"Profile: {wl_d.get('regime_profile', 'dynamic')} | "
                f"tavg={float(wl_d.get('tavg_s', 0.0)):.1f} s, tupdate={float(wl_d.get('tupdate_s', 0.5)):.2f} s | "
                f"{_src_desc}{_bdv_txt}",
                fontsize=10.3,
                fontweight="bold",
            )

            # (0,0): Bulk Wind Vector Components (vx, vy) vs Time
            ax00 = ax_ev[0, 0]
            _decorate_time_ax(ax00, show_labels=True, label_snap=True)
            ax00.plot(_t_gt, _gtt["vbar_x"], color="#2563eb", ls="--", lw=1.6, alpha=0.85, label="True Cn²-mean v_x")
            ax00.plot(_t_gt, _gtt["vbar_y"], color="#dc2626", ls="--", lw=1.6, alpha=0.85, label="True Cn²-mean v_y")
            if _t_rc.size > 0:
                ax00.plot(_t_rc, _rc_vx, color="#1d4ed8", lw=2.0, label="mlt-windlayers v̄_x")
                ax00.plot(_t_rc, _rc_vy, color="#b91c1c", lw=2.0, label="mlt-windlayers v̄_y")
            ax00.axhline(0.0, color="#64748b", ls=":", lw=0.7)
            _y00_lo, _y00_hi = ax00.get_ylim()
            ax00.set_ylim(_y00_lo, _y00_hi + 0.16 * max(1.0, _y00_hi - _y00_lo))
            ax00.set_xlabel("Science Time t [s]", fontsize=8.8)
            ax00.set_ylabel("Bulk Wind Velocity [m/s]", fontsize=8.8)
            ax00.set_title("Bulk Wind Vector Tracking (v̄_x, v̄_y) vs Time", fontsize=9.6, fontweight="bold")
            ax00.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.90)

            # (0,1): Layer & Bulk Wind Speed vs Time
            ax01 = ax_ev[0, 1]
            _decorate_time_ax(ax01, show_labels=True)
            ax01.plot(_t_gt, _gtt["jet_speed_mps"], color="#d97706", ls="--", lw=1.7, label="True Jet (GT4)")
            ax01.plot(_t_gt, _gtt["fa_mid_speed_mps"], color="#ea580c", ls=":", lw=1.3, alpha=0.85, label="True Free Atm (GT5)")
            ax01.plot(_t_gt, _gtt["bl_speed_mps"], color="#0891b2", ls="--", lw=1.5, label="True Boundary Layer (GT0)")
            ax01.plot(_t_gt, _gtt["vbar_speed_mps"], color="#475569", ls="-.", lw=1.3, alpha=0.8, label="True Bulk |v̄|")
            if _lpts:
                _lp_t = np.asarray([float(p["t_s"]) for p in _lpts], dtype=np.float64)
                _lp_s = np.asarray([float(p["speed_mps"]) for p in _lpts], dtype=np.float64)
                _lp_z = np.asarray([float(p["z_m"]) / 1000.0 if p.get("z_m") is not None else 0.0 for p in _lpts], dtype=np.float64)
                _lp_sz = np.asarray([max(12.0, 220.0 * max(0.0, float(p.get("frac_k") or 0.05))) for p in _lpts], dtype=np.float64)
                sc_ev = ax01.scatter(_lp_t, _lp_s, s=_lp_sz, c=np.clip(_lp_z, 0.0, 15.0), cmap="plasma", alpha=0.78, edgecolors="#ffffff", linewidths=0.45, zorder=4, label="Reconstructed layers (size ∝ frac_k)")
                cb_ev = fig_ev.colorbar(sc_ev, ax=ax01, fraction=0.042, pad=0.02)
                cb_ev.set_label("z_LOS [km]", fontsize=7.6)
            elif _t_rc.size > 0:
                ax01.plot(_t_rc, _rc_spd, color="#1d4ed8", lw=2.0, label="mlt-windlayers |v̄|")
            _y01_lo, _y01_hi = ax01.get_ylim()
            ax01.set_ylim(0.0, _y01_hi * 1.18)
            ax01.set_xlabel("Science Time t [s]", fontsize=8.8)
            ax01.set_ylabel("Wind Speed [m/s]", fontsize=8.8)
            ax01.set_title("Atmospheric Layer & Bulk Speed Evolution", fontsize=9.6, fontweight="bold")
            ax01.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), fontsize=7.0, framealpha=0.92)

            # (1,0): Wind Direction vs Time
            ax10 = ax_ev[1, 0]
            _decorate_time_ax(ax10, show_labels=False)
            _tj, _dj = _break_wrap(_t_gt, _gtt["jet_dir_deg"])
            _tb, _db = _break_wrap(_t_gt, _gtt["bl_dir_deg"])
            _tv, _dv = _break_wrap(_t_gt, _gtt["vbar_dir_deg"])
            ax10.plot(_tj, _dj, color="#d97706", ls="--", lw=1.6, label="True Jet Dir (GT4)")
            ax10.plot(_tb, _db, color="#0891b2", ls="--", lw=1.5, label="True BL Dir (GT0)")
            ax10.plot(_tv, _dv, color="#475569", ls="-.", lw=1.3, alpha=0.8, label="True Bulk Dir")
            if _lpts:
                _lp_t = np.asarray([float(p["t_s"]) for p in _lpts], dtype=np.float64)
                _lp_d = np.asarray([float(p["dir_deg"]) for p in _lpts], dtype=np.float64)
                _lp_z = np.asarray([float(p["z_m"]) / 1000.0 if p.get("z_m") is not None else 0.0 for p in _lpts], dtype=np.float64)
                _lp_sz = np.asarray([max(12.0, 220.0 * max(0.0, float(p.get("frac_k") or 0.05))) for p in _lpts], dtype=np.float64)
                ax10.scatter(_lp_t, _lp_d, s=_lp_sz, c=np.clip(_lp_z, 0.0, 15.0), cmap="plasma", alpha=0.78, edgecolors="#ffffff", linewidths=0.45, zorder=4, label="Reconstructed layers")
            elif _t_rc.size > 0:
                _tr, _dr = _break_wrap(_t_rc, _rc_dir)
                ax10.plot(_tr, _dr, color="#1d4ed8", lw=2.0, label="mlt-windlayers Bulk Dir")
            ax10.set_ylim(0.0, 360.0)
            ax10.set_yticks([0, 90, 180, 270, 360])
            ax10.set_xlabel("Science Time t [s]", fontsize=8.8)
            ax10.set_ylabel("Pattern Motion Direction [deg]", fontsize=8.8)
            ax10.set_title("Wind Heading Evolution (0° → +55° → -50° + Meandering)", fontsize=9.6, fontweight="bold")
            ax10.legend(loc="lower left", fontsize=7.1, ncol=2, framealpha=0.90)

            # (1,1): 2D Bulk Wind Hodograph Trajectory across Regimes
            ax11 = ax_ev[1, 1]
            ax11.axhline(0.0, color="#94a3b8", lw=0.7, alpha=0.6)
            ax11.axvline(0.0, color="#94a3b8", lw=0.7, alpha=0.6)
            for rad in (5.0, 10.0, 15.0):
                ax11.add_patch(Circle((0.0, 0.0), rad, fill=False, edgecolor="#cbd5e1", ls=":", lw=0.8))
            ax11.plot(_gtt["vbar_x"], _gtt["vbar_y"], color="#64748b", ls="--", lw=1.4, alpha=0.75, label="True bulk trajectory")
            if _t_rc.size > 0:
                ax11.plot(_rc_vx, _rc_vy, color="#94a3b8", lw=1.0, alpha=0.6)
                for _seg in _rsegs:
                    _rid = str(_seg.get("id") or "")
                    _col = _reg_cols.get(_rid, "#2563eb")
                    _m = [i for i, r in enumerate(_rc_reg) if r == _rid]
                    if _m:
                        ax11.scatter(_rc_vx[_m], _rc_vy[_m], s=26, color=_col, alpha=0.78, edgecolors="#ffffff", linewidths=0.4, zorder=4, label=f"Rec {_rid} (n={len(_m)})")
                if not _rsegs:
                    ax11.scatter(_rc_vx, _rc_vy, s=26, color="#2563eb", alpha=0.78, edgecolors="#ffffff", linewidths=0.4, zorder=4, label="Rec bulk trajectory")
            # Regime centroid markers (True diamond vs Rec star)
            _info_lines = []
            for _pr in _tm.get("per_regime") or []:
                _rid = str(_pr.get("id") or "")
                _col = _reg_cols.get(_rid, "#2563eb")
                if _pr.get("gt_vbar_speed_mps") is not None and _pr.get("gt_vbar_dir_deg") is not None:
                    _ga = float(np.deg2rad(float(_pr["gt_vbar_dir_deg"])))
                    _gs_m = float(_pr["gt_vbar_speed_mps"])
                    ax11.scatter([_gs_m * float(np.cos(_ga))], [_gs_m * float(np.sin(_ga))], s=110, marker="D", facecolors="none", edgecolors=_col, linewidths=2.0, zorder=6)
                if _pr.get("rec_vbar_speed_mps") is not None and _pr.get("rec_vbar_dir_deg") is not None:
                    _ra = float(np.deg2rad(float(_pr["rec_vbar_dir_deg"])))
                    _rs_m = float(_pr["rec_vbar_speed_mps"])
                    ax11.scatter([_rs_m * float(np.cos(_ra))], [_rs_m * float(np.sin(_ra))], s=125, marker="*", color=_col, edgecolors="#0f172a", linewidths=0.7, zorder=7)
                    _info_lines.append(
                        f"{_rid}: |Δv|={float(_pr.get('mean_bulk_dv_mps') or 0.0):.2f} m/s, "
                        f"Δdir={float(_pr.get('dir_err_deg') or 0.0):+.1f}°"
                    )
            if _info_lines:
                ax11.text(
                    0.03,
                    0.97,
                    "Settled Per-Regime Tracking:\n" + "\n".join(_info_lines),
                    transform=ax11.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.4,
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
                    zorder=8,
                )
            _all_vx = [float(x) for x in _gtt["vbar_x"] if x is not None] + (list(_rc_vx) if _t_rc.size > 0 else [])
            _all_vy = [float(y) for y in _gtt["vbar_y"] if y is not None] + (list(_rc_vy) if _t_rc.size > 0 else [])
            if _all_vx and _all_vy:
                _pad_v = max(2.5, 0.25 * max(max(_all_vx) - min(_all_vx), max(_all_vy) - min(_all_vy)))
                _cx_v = 0.5 * (min(_all_vx) + max(_all_vx))
                _cy_v = 0.5 * (min(_all_vy) + max(_all_vy))
                _half_y = max(6.5, 0.5 * (max(_all_vy) - min(_all_vy)) + _pad_v)
                _half_x = max(_half_y * 1.25, 0.5 * (max(_all_vx) - min(_all_vx)) + _pad_v)
                ax11.set_xlim(_cx_v - _half_x, _cx_v + _half_x)
                ax11.set_ylim(_cy_v - _half_y, _cy_v + _half_y)
            ax11.set_aspect("equal", adjustable="box")
            ax11.set_xlabel("Bulk v̄_x [m/s]", fontsize=8.8)
            ax11.set_ylabel("Bulk v̄_y [m/s]", fontsize=8.8)
            ax11.set_title("2D Bulk Wind Trajectory Across Regimes (◇ Truth, ★ Rec Mean)", fontsize=9.6, fontweight="bold")
            ax11.grid(True, alpha=0.25)
            ax11.legend(loc="lower right", fontsize=7.0, framealpha=0.90)

            fig_ev.savefig(os.path.join(out_dir, "pyrwfs_windlayers_evolution.png"), dpi=180)
            plt.close(fig_ev)

        # 26c. Per-Regime Velocity Map Comparison (1xN) when multi-regime vmapk snapshots exist
        _rsnaps = [
            s for s in (wl_d.get("regime_snapshots") or [])
            if isinstance(s, dict) and os.path.isfile(os.path.join(out_dir, f"wl1_vmapk_{s.get('id')}.npy"))
        ]
        if len(_rsnaps) >= 2:
            n_rs = len(_rsnaps)
            _rs_max_spd = max(
                [26.0]
                + [
                    float(g.get("speed_mps", 0.0))
                    for sp in _rsnaps
                    for g in (sp.get("ground_truth_layers") or [])
                ]
                + [
                    float(l.get("speed_mps", 0.0))
                    for sp in _rsnaps
                    for l in (sp.get("layers") or [])
                    if not l.get("is_static")
                ]
            )
            _vlim_rs = min(_vmax, max(_vlim, 1.18 * _rs_max_spd))
            fig_rs, axes_rs = plt.subplots(1, n_rs, figsize=(4.9 * n_rs, 5.45), constrained_layout=True)
            if n_rs == 1:
                axes_rs = [axes_rs]
            fig_rs.suptitle(
                "Per-Regime Curvature Velocity Map Snapshots (mlt-windlayers vmapk vs Realized Truth)",
                fontsize=10.6,
                fontweight="bold",
            )
            for _ri, (ax_r, sp) in enumerate(zip(axes_rs, _rsnaps)):
                sid = str(sp["id"])
                vm = np.load(os.path.join(out_dir, f"wl1_vmapk_{sid}.npy")).astype(np.float64)
                vhi = max(float(np.percentile(vm, 99.7)), 1e-6)
                vlo = max(float(np.percentile(vm, 10.0)), 0.0)
                if vlo >= vhi * 0.8:
                    vlo = 0.0
                ax_r.imshow(vm, origin="lower", extent=[-_vmax, _vmax, -_vmax, _vmax], cmap="inferno", vmin=vlo, vmax=vhi, aspect="equal")
                for rad in (10.0, 20.0, 30.0):
                    if rad <= _vlim_rs * 1.08:
                        ax_r.add_patch(Circle((0.0, 0.0), rad, fill=False, edgecolor="#94a3b8", ls=":", lw=0.7, alpha=0.65))
                ax_r.axhline(0.0, color="#94a3b8", lw=0.6, alpha=0.5)
                ax_r.axvline(0.0, color="#94a3b8", lw=0.6, alpha=0.5)
                for g in sp.get("ground_truth_layers") or []:
                    gf = max(0.0, float(g.get("cn2_frac") or 0.0))
                    ax_r.scatter(float(g["vx_mps"]), float(g["vy_mps"]), s=max(12.0, 480.0 * gf), marker="D", facecolors="none", edgecolors="#ffffff", linewidths=1.3, zorder=5)
                for l in sp.get("layers") or []:
                    if l.get("is_static"):
                        continue
                    lf = max(0.0, float(l.get("frac_k") or 0.0))
                    ax_r.scatter(float(l["vx_mps"]), float(l["vy_mps"]), s=max(12.0, 480.0 * lf), marker="o", facecolors="none", edgecolors="#22d3ee", linewidths=1.7, zorder=6)
                    ax_r.annotate(f"L{l['index']}", (float(l["vx_mps"]), float(l["vy_mps"])), xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#22d3ee", zorder=7)
                ax_r.set_xlim(-_vlim_rs, _vlim_rs)
                ax_r.set_ylim(-_vlim_rs, _vlim_rs)
                ax_r.set_xlabel("vx [m/s]", fontsize=8.8)
                ax_r.set_ylabel("vy [m/s]", fontsize=8.8)
                if _ri == 0:
                    ax_r.legend(
                        handles=[
                            Line2D([0], [0], marker="D", linestyle="none", markersize=6.5, markerfacecolor="none", markeredgecolor="#64748b", markeredgewidth=1.3, label="Realized Truth (diam ∝ √Cn²)"),
                            Line2D([0], [0], marker="o", linestyle="none", markersize=6.5, markerfacecolor="none", markeredgecolor="#0891b2", markeredgewidth=1.6, label="Reconstructed (diam ∝ √frac_k)"),
                        ],
                        loc="upper left",
                        fontsize=7.0,
                        framealpha=0.88,
                    )
                ax_r.set_title(
                    f"{sid}: {sp.get('label', '')}\n"
                    f"t={float(sp.get('t_phys_s', 0.0)):.1f} s | {int(sp.get('n_matched_gt', 0))}/{int(sp.get('n_moving_layers', 0))} matched"
                    + (f" (mean Δv={float(sp['mean_dv_mps']):.2f} m/s)" if sp.get("mean_dv_mps") is not None else ""),
                    fontsize=8.8,
                    fontweight="bold",
                )
            fig_rs.savefig(os.path.join(out_dir, "pyrwfs_windlayers_regimes_1x3.png"), dpi=180, bbox_inches="tight", pad_inches=0.10)
            plt.close(fig_rs)

    # 27. EOF/MEM + EOF/REG multi-regime cluster library & memory diagnostics (3x2)
    if _want_plot(27):
        from ao_report.eof_regime import plot_eof_mem_reg_summary

        plot_eof_mem_reg_summary(out_dir, data)

    # 28. Closed-loop modal whiteness audit (cacao-fpsexec-modalwhite, 2x2)
    if _want_plot(28):
        from ao_report.modalwhite_plots import plot_modalwhite_summary

        plot_modalwhite_summary(out_dir, data)

    # 29. Real-time modal residual variance breakdown time trace (cacao-modalbudget, 3x2)
    if _want_plot(29):
        from ao_report.modalbudget_plots import plot_modalbudget_timetrace

        plot_modalbudget_timetrace(out_dir, data)

    # 30. Per-mode budget, Time x Mode waterfall & kx>=0 half-plane 2D maps (cacao-modalbudget)
    if _want_plot(30):
        from ao_report.modalbudget_plots import plot_modalbudget_modal_2d

        plot_modalbudget_modal_2d(out_dir, data)

