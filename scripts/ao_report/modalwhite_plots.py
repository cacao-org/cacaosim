# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Diagnostic 2x2 plot generator for cacao-fpsexec-modalwhite closed-loop whiteness audits."""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np


def _decode_alert_flags(flags: int, short: bool = False) -> str:
    if flags == 0:
        return "CLEAN" if short else "CLEAN (0x0)"
    tags = []
    if flags & 0x1:
        tags.append("lag" if short else "Lag")
    if flags & 0x2:
        tags.append("ring" if short else "Ringing")
    if flags & 0x4:
        tags.append("xmode" if short else "Cross-Mode")
    if flags & 0x8:
        tags.append("WFS-DM" if short else "WFS-DM/ZPO")
    return f"{','.join(tags)} (0x{flags:x})" if short else f"{', '.join(tags)} (0x{flags:x})"


def _compute_acf_biased(x: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Biased sample variance and autocorrelation rho[0..max_lag, M] matching modalwhite.c."""
    n, _m = x.shape
    xm = x - np.mean(x, axis=0, keepdims=True)
    nfft = 1 << int(math.ceil(math.log2(n + max_lag + 1)))
    fx = np.fft.rfft(xm, n=nfft, axis=0)
    ac = np.fft.irfft(fx.real**2 + fx.imag**2, n=nfft, axis=0)[: max_lag + 1] / float(n)
    var = np.maximum(ac[0].copy(), 0.0)
    rho = np.zeros_like(ac)
    valid = var > 1e-24
    rho[:, valid] = ac[:, valid] / var[None, valid]
    return var, rho


def _oos_fold_ar(
    y_tr: np.ndarray,
    x_tr: np.ndarray,
    y_te: np.ndarray,
    x_te: np.ndarray,
    d: int,
    p_ord: int,
    lam_rel: float = 0.01,
) -> tuple[float, float]:
    """Exact 1D chronological split-half Ridge-AR(p_ord) matching modalwhite.c mwhite_oos_fold."""
    t0 = d + p_ord - 1
    n_tr, n_te = len(y_tr), len(y_te)
    if n_tr <= t0 + p_ord + 2 or n_te <= t0 + 2:
        return 0.0, 0.0
    yt_tr = y_tr[t0:] - float(np.mean(y_tr[t0:]))
    xc_tr = x_tr - float(np.mean(x_tr))
    X_tr = np.column_stack([xc_tr[t0 - (d + k) : n_tr - (d + k)] for k in range(p_ord)])
    G = X_tr.T @ X_tr
    rhs = X_tr.T @ yt_tr
    tr = float(np.trace(G)) / float(p_ord)
    reg = lam_rel * max(tr, 1e-24)
    G[np.diag_indices(p_ord)] += reg
    try:
        w = np.linalg.solve(G, rhs)
    except np.linalg.LinAlgError:
        w = np.zeros(p_ord, dtype=np.float64)

    yt_te = y_te[t0:] - float(np.mean(y_te[t0:]))
    xc_te = x_te - float(np.mean(x_te))
    X_te = np.column_stack([xc_te[t0 - (d + k) : n_te - (d + k)] for k in range(p_ord)])
    err = yt_te - X_te @ w
    return float(np.mean(yt_te**2)), float(np.mean(err**2))


def _compute_stage_profile_from_telemetry(
    out_dir: str,
    stage_idx: int,
    st_meta: dict,
    max_lag: int = 20,
    max_modes: int = 256,
) -> dict | None:
    """Compute exact modalwhite per-lag ACF and per-mode profiles from saved telemetry cubes."""
    tdir = os.path.join(out_dir, "telemetry")
    if not os.path.isdir(tdir):
        return None
    wf_paths = sorted(glob.glob(os.path.join(tdir, f"aol{stage_idx}_modevalWFS_*.fits")))
    if not wf_paths:
        return None
    try:
        from astropy.io import fits
    except Exception:
        return None

    def _load_tail(paths: list[str], n_want: int, m_cap: int) -> np.ndarray | None:
        chunks = []
        tot = 0
        for p in reversed(paths):
            try:
                a = np.asarray(fits.getdata(p), dtype=np.float64)
            except Exception:
                continue
            if a.ndim == 3:
                a = a.reshape(a.shape[0], -1)
            if a.ndim != 2 or a.shape[0] == 0:
                continue
            chunks.append(a[:, :m_cap])
            tot += a.shape[0]
            if tot >= n_want:
                break
        if not chunks:
            return None
        cat = np.concatenate(list(reversed(chunks)), axis=0)
        return cat[-n_want:] if cat.shape[0] > n_want else cat

    n_want = max(256, int(st_meta.get("n_samples", 4096) or 4096))
    wc = _load_tail(wf_paths, n_want, max_modes)
    if wc is None or wc.shape[0] < 96:
        return None

    n, m_cnt = wc.shape
    lat = float(st_meta.get("latency_fr", 2.5) or 2.5)
    d = max(1, int(st_meta.get("causal_lag", math.ceil(lat - 1e-4)) or math.ceil(lat - 1e-4)))
    k_lags = min(16, max(1, 64 - d))
    k_acf = max(max_lag, d + k_lags)
    var_w, rho_w = _compute_acf_biased(wc, k_acf)

    v_m = 1.0 + 2.0 * np.sum(rho_w[1:d] ** 2, axis=0)
    ks = np.arange(d, d + k_lags, dtype=np.float64)
    lbw = (float(n) * float(n + 2)) / (float(n) - ks)
    q_mode = np.sum(lbw[:, None] * (rho_w[d : d + k_lags] ** 2), axis=0) / (
        float(k_lags) * np.maximum(v_m, 1e-12)
    )

    mid = n // 2
    p_rec = 8
    prf_m = np.zeros(m_cnt, dtype=np.float64)
    recov_nm = np.zeros(m_cnt, dtype=np.float64)
    for mi in range(m_cnt):
        wm = wc[:, mi]
        vy1, ve1 = _oos_fold_ar(wm[:mid], wm[:mid], wm[mid:], wm[mid:], d, p_rec, 0.01)
        vy2, ve2 = _oos_fold_ar(wm[mid:], wm[mid:], wm[:mid], wm[:mid], d, p_rec, 0.01)
        vy = 0.5 * (vy1 + vy2)
        ve = 0.5 * (ve1 + ve2)
        prf = (1.0 - ve / vy) if vy > 1e-24 else 0.0
        prf_m[mi] = prf
        recov_nm[mi] = 1000.0 * math.sqrt(max(prf, 0.0) * vy)

    b0 = min(m_cnt, int(st_meta.get("blocksize", 32) or 32))
    vb0 = var_w[:b0]
    svb0 = float(np.sum(vb0))
    if svb0 > 1e-24:
        rho_b0_signed = (rho_w[1 : max_lag + 1, :b0] @ vb0) / svb0
        rho_b0_rms = np.sqrt(((rho_w[1 : max_lag + 1, :b0] ** 2) @ vb0) / svb0)
        v_b0_mean = float((v_m[:b0] @ vb0) / svb0)
    else:
        rho_b0_signed = np.zeros(max_lag, dtype=np.float64)
        rho_b0_rms = np.zeros(max_lag, dtype=np.float64)
        v_b0_mean = 1.0

    return {
        "n_samples": n,
        "n_modes": m_cnt,
        "blocksize": b0,
        "causal_lag": d,
        "lags": list(range(1, max_lag + 1)),
        "rho_b0_signed": rho_b0_signed.tolist(),
        "rho_b0_rms": rho_b0_rms.tolist(),
        "v_b0_mean": v_b0_mean,
        "tcorr_mode": q_mode.tolist(),
        "acf_lagd_mode": rho_w[d].tolist(),
        "pred_mode_nm": recov_nm.tolist(),
        "wfs_rms_mode_nm": (1000.0 * np.sqrt(var_w)).tolist(),
    }


def _load_or_compute_profiles(out_dir: str, mw_sec: dict, data: dict) -> dict[str, dict]:
    """Load modalwhite_profiles.json if present; otherwise compute from telemetry if available."""
    prof_p = os.path.join(out_dir, "modalwhite_profiles.json")
    if os.path.isfile(prof_p):
        try:
            with open(prof_p, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict) and isinstance(raw.get("stages"), dict) and raw["stages"]:
                return raw["stages"]
        except Exception:
            pass

    pc_sec = data.get("predictive_control") if isinstance(data, dict) else {}
    blk_cfg = int((pc_sec or {}).get("pf_blocksize") or 32)
    stages = mw_sec.get("stages") or {}
    out: dict[str, dict] = {}
    for sk, idx in (("stage1", 1), ("stage2", 2)):
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        st_ext = dict(st)
        st_ext.setdefault("blocksize", blk_cfg)
        prof = _compute_stage_profile_from_telemetry(out_dir, idx, st_ext)
        if prof is not None:
            out[sk] = prof
    return out


def _plot_phase_map(ax, stages: dict) -> None:
    """Plot signed (acf_lagd_b0, wfs_dm_corr_lo20) plant-mismatch phase-space map."""
    from matplotlib.patches import Rectangle

    ax.axhline(0.0, color="#94a3b8", lw=0.8, ls="-", zorder=1)
    ax.axvline(0.0, color="#94a3b8", lw=0.8, ls="-", zorder=1)
    ax.add_patch(
        Rectangle(
            (-0.08, -0.15),
            0.16,
            0.30,
            facecolor="#dcfce7",
            edgecolor="#16a34a",
            lw=1.1,
            ls="--",
            alpha=0.65,
            zorder=1,
            label="Safe box (|acf_lagd|≤0.08, |wfs_dm_corr|≤0.15)",
        )
    )

    xs = [0.16, -0.16]
    ys = [0.24, -0.24]
    st_styles = {
        "stage1": ("#2563eb", "o", "Stage 1 (AO3k 1 kHz)"),
        "stage2": ("#059669", "s", "Stage 2 (SCExAO 2 kHz)"),
    }
    for sk, (col, mk, lbl) in st_styles.items():
        st = stages.get(sk)
        if not isinstance(st, dict):
            continue
        rx = float(st.get("acf_lagd_b0", 0.0) or 0.0)
        ry = float(st.get("wfs_dm_corr_lo20", 0.0) or 0.0)
        qwu = float(st.get("wfs_dm_leak_lo20", 0.0) or 0.0)
        flags = int(st.get("alert_flags", 0) or 0)
        xs.append(rx)
        ys.append(ry)
        ax.scatter(
            [rx],
            [ry],
            s=95,
            color=col,
            marker=mk,
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=5,
            label=f"{lbl} [{_decode_alert_flags(flags)}]",
        )
        xlim = max(0.22, 1.48 * max(abs(v) for v in xs))
        ylim = max(0.28, 1.45 * max(abs(v) for v in ys))
        dx = -8 if rx > 0.12 else (8 if rx >= 0 else -8)
        ha = "right" if rx > 0.12 else ("left" if rx >= 0 else "right")
        dy = 10 if ry < -0.15 else (8 if sk == "stage1" else -12)
        ax.annotate(
            f"Stg{sk[-1]}\nleak={qwu:.1f}",
            (rx, ry),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold",
            color=col,
            ha=ha,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.88, lw=0.7),
            zorder=6,
        )

    xlim = max(0.22, 1.48 * max(abs(v) for v in xs))
    ylim = max(0.28, 1.45 * max(abs(v) for v in ys))
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.text(
        xlim * 0.96,
        -ylim * 0.92,
        "Lag / Under-Gain\n/ ZPO Ramp (0x1, 0x8)",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#b45309",
        style="italic",
    )
    ax.text(
        -xlim * 0.96,
        ylim * 0.92,
        "Over-Gain / Ringing\n(0x2)",
        ha="left",
        va="top",
        fontsize=7.0,
        color="#dc2626",
        style="italic",
    )
    ax.set_xlabel("Signed Block-0 Lag-d Autocorrelation (acf_lagd_b0)", fontsize=8.6)
    ax.set_ylabel("Signed WFS–DM Lag-d Correlation (wfs_dm_corr_lo20)", fontsize=8.6)
    ax.set_title("(d) WFS–DM Leakage & Ringing Phase Space", fontsize=9.4, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.90)


def plot_modalwhite_summary(out_dir: str, data: dict) -> str | None:
    """Render modalwhite_summary_2x2.png from profiles/telemetry (rich) or stats JSON (scalar)."""
    mw_sec = data.get("modalwhite") if isinstance(data, dict) else None
    if not isinstance(mw_sec, dict) or not mw_sec.get("stages"):
        mw_p = os.path.join(out_dir, "modalwhite_stats.json")
        if os.path.isfile(mw_p):
            try:
                with open(mw_p, "r", encoding="utf-8") as fh:
                    mw_sec = json.load(fh)
            except Exception:
                return None
    if not isinstance(mw_sec, dict) or not isinstance(mw_sec.get("stages"), dict) or not mw_sec["stages"]:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = mw_sec["stages"]
    profiles = _load_or_compute_profiles(out_dir, mw_sec, data or {})
    pc_sec = (data or {}).get("predictive_control") or {}
    p_ctrl = int(pc_sec.get("pf_order") or 24)
    blk_sz = int(pc_sec.get("pf_blocksize") or 32)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), constrained_layout=True)
    ax00, ax01 = axes[0, 0], axes[0, 1]
    ax10, ax11 = axes[1, 0], axes[1, 1]

    c_s1, c_s2 = "#2563eb", "#059669"
    stage_order = [(sk, lbl, col) for sk, lbl, col in (("stage1", "Stage 1 (AO3k)", c_s1), ("stage2", "Stage 2 (SCExAO)", c_s2)) if isinstance(stages.get(sk), dict)]

    if profiles:
        # ---------------- RICH TELEMETRY / PROFILE MODE ----------------
        # (a) Block-0 ACF & post-latency drop
        d_ref = max(int(stages[sk].get("causal_lag", 3) or 3) for sk, _, _ in stage_order)
        ax00.axvspan(0.5, d_ref - 0.5, color="#e2e8f0", alpha=0.55, label=f"Causal blind window (k < d={d_ref})")
        ax00.axvline(d_ref - 0.5, color="#0f172a", ls="--", lw=1.2, label=f"Post-latency cutoff (k ≥ {d_ref})")
        ax00.axhline(0.0, color="#64748b", lw=0.7)
        for sk, lbl, col in stage_order:
            pr = profiles.get(sk)
            st = stages[sk]
            if not pr:
                continue
            lags = np.asarray(pr["lags"], dtype=np.float64)
            rs = np.asarray(pr["rho_b0_signed"], dtype=np.float64)
            rr = np.asarray(pr["rho_b0_rms"], dtype=np.float64)
            clf = float(st.get("lag_drop_b0", 0.0) or 0.0)
            ax00.plot(lags, rs, "-o", color=col, lw=1.8, ms=4.2, label=f"{lbl} signed ρ̄ (drop {clf:.2f}×)")
            ax00.plot(lags, rr, "--", color=col, lw=1.1, alpha=0.65, label=f"{lbl} RMS ‖ρ‖_B0")
            env = 2.0 * math.sqrt(max(float(pr.get("v_b0_mean", 1.0)), 1.0) / max(float(pr["n_samples"]), 1.0))
            if sk == stage_order[0][0]:
                ax00.fill_between(
                    lags[lags >= d_ref],
                    -env,
                    env,
                    color="#94a3b8",
                    alpha=0.22,
                    label=f"95% MA(d−1) noise band ±2√(v/N) ≈ ±{env:.3f}",
                )
        ax00.set_xlim(0.7, max(18.3, float(len(next(iter(profiles.values()))["lags"])) + 0.3))
        ax00.set_xlabel("Lag k [frames]", fontsize=8.6)
        ax00.set_ylabel("Block-0 Autocorrelation ρ_B0(k)", fontsize=8.6)
        ax00.set_title(f"(a) Closed-Loop Post-Latency Autocorrelation Drop (B0 = {blk_sz} modes)", fontsize=9.4, fontweight="bold")
        ax00.grid(True, alpha=0.25)
        ax00.legend(loc="upper right", fontsize=6.9, framealpha=0.90)

        # (b) Per-mode post-latency temporal correlation score
        ax01.axhline(1.0, color="#16a34a", ls="-", lw=1.1, label="Ideal MA(d−1) floor (score = 1.0)")
        ax01.axhline(2.061, color="#d97706", ls="--", lw=1.0, label="3σ noise threshold (K=16: 2.06)")
        ax01.axhline(10.0, color="#dc2626", ls=":", lw=1.1, label="Lag alert threshold (tcorr_b0 > 10)")
        ax01.axvline(blk_sz - 0.5, color="#475569", ls="-.", lw=0.9, label=f"Block-0 boundary (m={blk_sz})")
        for sk, lbl, col in stage_order:
            pr = profiles.get(sk)
            st = stages[sk]
            if not pr:
                continue
            qm = np.maximum(np.asarray(pr.get("tcorr_mode", pr.get("q_mode", [])), dtype=np.float64), 0.1)
            ms = np.arange(len(qm))
            ax01.semilogy(
                ms,
                qm,
                lw=1.3,
                color=col,
                alpha=0.85,
                label=f"{lbl}: tcorr_b0={float(st.get('tcorr_b0', 0)):.2f}, xmode={float(st.get('xmode_b0', 0)):.2f}",
            )
        ax01.set_xlabel("Spatial Mode Index m", fontsize=8.6)
        ax01.set_ylabel("Per-Mode Temporal Correlation Score (log)", fontsize=8.6)
        ax01.set_title("(b) Per-Mode Post-Latency Temporal Correlation Score (lags k ≥ d)", fontsize=9.4, fontweight="bold")
        ax01.grid(True, which="both", alpha=0.22)
        ax01.legend(loc="upper right", fontsize=6.9, framealpha=0.90)

        # (c) Cumulative & Per-Mode Held-Out Predictable Residual WFE [nm]
        for sk, lbl, col in stage_order:
            pr = profiles.get(sk)
            st = stages[sk]
            if not pr:
                continue
            rm = np.asarray(pr.get("pred_mode_nm", pr.get("recov_mode_nm", [])), dtype=np.float64)
            ms = np.arange(len(rm))
            cum_nm = np.sqrt(np.cumsum(rm**2))
            ax10.plot(
                ms,
                cum_nm,
                lw=2.0,
                color=col,
                label=(
                    f"{lbl} cum ΔWFE: {float(st.get('pred_wfe_nm', 0)):.2f} nm "
                    f"({float(st.get('pred_var_pct', 0)):.2f}% var | DM-pred {float(st.get('dm_pred_wfe_nm', 0)):.2f} nm)"
                ),
            )
            ax10.fill_between(ms, 0.0, rm, color=col, alpha=0.18)
        ax10.axvline(blk_sz - 0.5, color="#475569", ls="-.", lw=0.9, label=f"Block-0 boundary (m={blk_sz})")
        ax10.set_xlabel("Spatial Mode Index m", fontsize=8.6)
        ax10.set_ylabel("Predictable Residual WFE [nm] (per-mode & cumulative)", fontsize=8.6)
        ax10.set_title("(c) Held-Out Predictable Residual WFE Spectrum (2-Fold, P=8)", fontsize=9.4, fontweight="bold")
        ax10.grid(True, alpha=0.25)
        ax10.legend(loc="upper left", fontsize=7.0, framealpha=0.90)

        # (d) Signed WFS-DM Phase Map
        _plot_phase_map(ax11, stages)

        subtitle_mode = f"Per-Mode & Lag-Resolved Telemetry Audit (B0={blk_sz}, P_ctrl={p_ctrl})"
    else:
        # ---------------- SCALAR FALLBACK MODE (modalwhite_stats.json) ----------------
        # (a) Post-latency correlation scores across zones
        q_keys = [
            ("tcorr_all", "Temporal\n(all)"),
            ("tcorr_b0", "Temporal\n(B0)"),
            ("tcorr_lo20", "Temporal\n(lo20)"),
            ("tcorr_longlag_b0", "Long-Lag\n(B0)"),
            ("xmode_b0", "Cross-Mode\n(B0)"),
            ("xblk_b01", "Cross-Blk\n(B0×B1)"),
            ("wfs_dm_leak_lo20", "WFS–DM\nLeak (lo20)"),
        ]
        x = np.arange(len(q_keys), dtype=np.float64)
        w = 0.36 if len(stage_order) > 1 else 0.52
        for si, (sk, lbl, col) in enumerate(stage_order):
            st = stages[sk]
            vals = [max(float(st.get(k, 0.0) or 0.0), 0.1) for k, _ in q_keys]
            offs = (si - 0.5 * (len(stage_order) - 1)) * w
            bars = ax00.bar(x + offs, vals, width=w * 0.92, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.6, label=lbl)
            for b, v in zip(bars, vals):
                ax00.text(b.get_x() + b.get_width() / 2.0, v * 1.08, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)
        ax00.set_yscale("log")
        max_q_val = max(
            [12.0] + [float(stages[sk].get(k, 0.0) or 0.0) for sk, _, _ in stage_order for k, _ in q_keys]
        )
        ax00.set_ylim(0.6, max_q_val * 3.2)
        ax00.axhline(1.0, color="#16a34a", ls="-", lw=1.1, label="Ideal floor = 1.0")
        ax00.axhline(2.5, color="#d97706", ls="--", lw=1.0, label="Cross-mode gate (2.5)")
        ax00.axhline(6.0, color="#ea580c", ls="-.", lw=0.9, label="WFS–DM leak gate (6.0)")
        ax00.axhline(10.0, color="#dc2626", ls=":", lw=1.1, label="Lag alert gate (10.0)")
        ax00.set_xticks(x)
        ax00.set_xticklabels([lbl for _, lbl in q_keys], fontsize=7.6)
        ax00.set_ylabel("Normalized Correlation Score (log)", fontsize=8.6)
        ax00.set_title("(a) Post-Latency Temporal, Cross-Mode & WFS–DM Correlation Scores", fontsize=9.4, fontweight="bold")
        ax00.grid(True, axis="y", which="both", alpha=0.22)
        ax00.legend(loc="upper center", fontsize=6.6, ncol=3, framealpha=0.90)

        # (b) WFE & Held-Out Predictable Residual WFE Budget
        w_keys = [
            ("wfs_rms_nm", "Closed-Loop\nWFS RMS"),
            ("pred_wfe_nm", "Predictable\n(all modes)"),
            ("b0_pred_wfe_nm", "Predictable\n(Block 0)"),
            ("dm_pred_wfe_nm", "DM-Predictable\n(WFS from DM)"),
        ]
        xw = np.arange(len(w_keys), dtype=np.float64)
        max_w_val = max(
            [1.0] + [float(stages[sk].get(k, 0.0) or 0.0) for sk, _, _ in stage_order for k, _ in w_keys]
        )
        for si, (sk, lbl, col) in enumerate(stage_order):
            st = stages[sk]
            vals = [float(st.get(k, 0.0) or 0.0) for k, _ in w_keys]
            offs = (si - 0.5 * (len(stage_order) - 1)) * w
            bars = ax01.bar(xw + offs, vals, width=w * 0.92, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.6, label=lbl)
            for idx_b, (b, v) in enumerate(zip(bars, vals)):
                extra = f"\n({float(st.get('pred_var_pct', 0.0)):.1f}%)" if idx_b == 1 else ""
                ax01.text(b.get_x() + b.get_width() / 2.0, v + max_w_val * 0.02, f"{v:.2f}{extra}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
        ax01.set_ylim(0.0, max_w_val * 1.24)
        ax01.set_xticks(xw)
        ax01.set_xticklabels([lbl for _, lbl in w_keys], fontsize=7.9)
        ax01.set_ylabel("Modal Wavefront Error [nm RMS]", fontsize=8.6)
        ax01.set_title("(b) Residual WFS RMS vs. Held-Out Predictable Residual WFE", fontsize=9.4, fontweight="bold")
        ax01.grid(True, axis="y", alpha=0.25)
        ax01.legend(loc="upper right", fontsize=7.4, framealpha=0.90)

        # (c) Post-Latency Drop & Cross-Mode Scorecard
        m_keys = [
            ("lag_drop_b0", "Lag Drop Ratio\n|ρ(d−1)|/|ρ(d)|"),
            ("xmode_b0", "Cross-Mode\n(B0)"),
            ("xblk_b01", "Cross-Block\n(B0×B1)"),
            ("causal_lag", "Causal Cutoff\nd = ceil(τ)"),
        ]
        xm = np.arange(len(m_keys), dtype=np.float64)
        max_m_val = max(
            [3.5] + [float(stages[sk].get(k, 0.0) or 0.0) for sk, _, _ in stage_order for k, _ in m_keys]
        )
        for si, (sk, lbl, col) in enumerate(stage_order):
            st = stages[sk]
            vals = [float(st.get(k, 0.0) or 0.0) for k, _ in m_keys]
            offs = (si - 0.5 * (len(stage_order) - 1)) * w
            bars = ax10.bar(xm + offs, vals, width=w * 0.92, color=col, alpha=0.88, edgecolor="#0f172a", lw=0.6, label=lbl)
            for b, v in zip(bars, vals):
                ax10.text(b.get_x() + b.get_width() / 2.0, v + max_m_val * 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)
        ax10.set_ylim(0.0, max_m_val * 1.18)
        ax10.axhline(1.0, color="#16a34a", ls="--", lw=1.0, label="Ideal / Unity reference (1.0)")
        ax10.axhline(2.5, color="#d97706", ls=":", lw=1.0, label="Cross-mode alert gate (2.5)")
        ax10.set_xticks(xm)
        ax10.set_xticklabels([lbl for _, lbl in m_keys], fontsize=7.9)
        ax10.set_ylabel("Dimensionless Ratio / Score", fontsize=8.6)
        ax10.set_title("(c) Post-Latency Drop, Cross-Mode Isolation & Latency Horizon", fontsize=9.4, fontweight="bold")
        ax10.grid(True, axis="y", alpha=0.25)
        ax10.legend(loc="upper right", fontsize=7.0, framealpha=0.90)

        # (d) Signed WFS-DM Phase Map
        _plot_phase_map(ax11, stages)

        subtitle_mode = "Closed-Loop Scalar Diagnostic Summary (from modalwhite_stats.json)"

    st_summary = "  |  ".join(
        f"Stg{sk[-1]}: N={int(stages[sk].get('n_samples', 0))}, τ={float(stages[sk].get('latency_fr', 0)):.2f} fr (d={int(stages[sk].get('causal_lag', 0))}), "
        f"pred={float(stages[sk].get('pred_wfe_nm', 0)):.2f} nm ({float(stages[sk].get('pred_var_pct', 0)):.1f}%), "
        f"{_decode_alert_flags(int(stages[sk].get('alert_flags', 0) or 0), short=True)}"
        for sk, _, _ in stage_order
    )
    fig.suptitle(
        f"Closed-Loop Modal Whiteness Audit (cacao-fpsexec-modalwhite) — {subtitle_mode}\n{st_summary}",
        fontsize=9.6,
        fontweight="bold",
    )

    out_png = os.path.join(out_dir, "modalwhite_summary_2x2.png")
    fig.savefig(out_png, dpi=175)
    plt.close(fig)
    return out_png
