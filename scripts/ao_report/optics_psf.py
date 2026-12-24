# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""PSF radial profiles, von Karman seeing, Moffat/sinc FWHM, and coronagraph/LOWFS analysis."""

import json
import math
import os

import numpy as np
from astropy.io import fits

from ao_report.constants import BANDS, RAD2MAS, SPEC_DL_UM, SPEC_MAX_UM, SPEC_MIN_UM, SPEC_NSPEC, TEL_DIAM_M
from ao_report.optics_chrom import _sample_band_exact

def radial_profile(img, cx, cy, dr=0.5, return_std=False):
    ny, nx = img.shape
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    rr = np.hypot(xx - cx, yy - cy)
    rmax = min(cx, cy, nx - 2.0 - cx, ny - 2.0 - cy)
    nbins = max(int(rmax / dr), 2)
    centers = np.linspace(0.0, nbins * dr, nbins + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False)
    xs = cx + centers[:, None] * np.cos(thetas)[None, :]
    ys = cy + centers[:, None] * np.sin(thetas)[None, :]
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    wx = xs - x0
    wy = ys - y0
    vals = (
        (1.0 - wx) * (1.0 - wy) * img[y0, x0]
        + wx * (1.0 - wy) * img[y0, x0 + 1]
        + (1.0 - wx) * wy * img[y0 + 1, x0]
        + wx * wy * img[y0 + 1, x0 + 1]
    )
    prof = np.mean(vals, axis=1)
    if return_std:
        pstd = np.std(vals, axis=1, ddof=1)
        return centers, prof, pstd, rr
    return centers, prof, rr


def build_aperture_mask_2d(
    nwf,
    pup_diam,
    outer_frac,
    obs_frac,
    nspider,
    spider_w,
    spider_deg,
    spider_offset,
):
    dpix = float(pup_diam) * float(nwf)
    p0 = 0.5 * float(nwf - 1)
    sub = (np.arange(4, dtype=np.float64) + 0.5) / 4.0 - 0.5
    coords = (np.arange(nwf, dtype=np.float64)[:, None] + sub[None, :]).ravel() - p0
    xx = coords[None, :] / dpix
    yy = coords[:, None] / dpix
    rr = np.hypot(xx, yy)
    inside = rr <= (0.5 * float(outer_frac))
    if obs_frac > 0.0:
        inside &= rr >= (0.5 * float(obs_frac))
    hw = 0.5 * float(spider_w)
    if nspider > 0 and hw > 0.0:
        if nspider == 4 and abs(spider_offset) > 1.0e-6:
            off = float(spider_offset)
            ang = math.radians(float(spider_deg))
            ca, sa = math.cos(ang), math.sin(ang)
            for sx, ca_s in ((+off, +ca), (-off, -ca)):
                dx = xx - sx
                for sa_s in (+sa, -sa):
                    t_par = dx * ca_s + yy * sa_s
                    d_perp = np.abs(-dx * sa_s + yy * ca_s)
                    inside &= ~((t_par >= -hw) & (d_perp <= hw))
        else:
            ang0 = math.radians(float(spider_deg))
            for k in range(nspider):
                ang = ang0 + k * math.pi / float(nspider)
                d_perp = np.abs(-xx * math.sin(ang) + yy * math.cos(ang))
                inside &= d_perp > hw
    return inside.reshape(nwf, 4, nwf, 4).mean(axis=(1, 3))


MAUNAKEA_CN2_RAW = (5.32, 1.47, 1.08, 2.11, 1.83, 1.48, 0.697)
MAUNAKEA_L0_M = (25.0, 25.0, 25.0, 25.0, 100.0, 100.0, 100.0)


def _kv_5_6(x):
    """Evaluate modified Bessel K_{5/6}(x) in pure NumPy (matches milkatmturb)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    flat = x.ravel()
    oflat = out.ravel()
    pos = flat > 1e-12
    xv = flat[pos]
    u = np.linspace(0.0, 1.0, 65)
    tmax = np.arccosh(np.maximum(30.0 / xv, 1.0))
    tt = tmax[:, None] * u[None, :]
    integ = np.exp(-xv[:, None] * np.cosh(tt)) * np.cosh((5.0 / 6.0) * tt)
    dt = tmax / 64.0
    oflat[pos] = dt * (0.5 * (integ[:, 0] + integ[:, -1]) + np.sum(integ[:, 1:-1], axis=1))
    return out


def _sf_vonkarman(r_m, r0_m, l0_m):
    """Continuous von Karman (or Kolmogorov if l0_m <= 0) phase structure function [rad^2]."""
    r_m = np.asarray(r_m, dtype=np.float64)
    if l0_m <= 0.0 or not math.isfinite(l0_m):
        return 6.883877 * (r_m / r0_m) ** (5.0 / 3.0)
    x = 2.0 * math.pi * r_m / l0_m
    g56 = math.gamma(5.0 / 6.0)
    c_vk = 0.172529795
    xv = np.maximum(x, 1e-9)
    bracket = 1.0 - (2.0 ** (1.0 / 6.0) / g56) * (xv ** (5.0 / 6.0)) * _kv_5_6(xv)
    return np.where(
        x < 1e-6,
        6.883877 * (r_m / r0_m) ** (5.0 / 3.0),
        c_vk * ((l0_m / r0_m) ** (5.0 / 3.0)) * bracket,
    )


def _j0_numpy(x):
    """Evaluate Bessel J0(x) in pure NumPy via 48-point periodic trapezoid rule."""
    x = np.asarray(x, dtype=np.float64)
    t = np.linspace(0.0, 0.5 * math.pi, 49)
    c = np.cos(np.abs(x)[..., None] * np.sin(t))
    dt = (0.5 * math.pi) / 48.0
    return (2.0 / math.pi) * dt * (0.5 * (c[..., 0] + c[..., -1]) + np.sum(c[..., 1:-1], axis=-1))


def solve_r0_for_seeing(seeing_arcsec_500nm, l0_weights=None):
    """Solve r0(0.50 um) [m] so exact multi-layer von Karman FWHM(0.50 um) == seeing.

    Matches `atmturb_solve_r0_for_seeing()` in milkatmturb (`atmturb_seeing.c`).
    """
    seeing_rad = max(float(seeing_arcsec_500nm), 1e-3) * (math.pi / (180.0 * 3600.0))
    lam_ref = 0.50e-6
    r0_kolm = 0.97586 * lam_ref / seeing_rad
    if not l0_weights or all(l0 <= 0.0 for l0 in l0_weights):
        return float(r0_kolm)

    n = 256
    r_max = 10.0 * r0_kolm
    dr = r_max / float(n)
    r = (np.arange(n, dtype=np.float64) + 0.5) * dr
    sf_unit = np.zeros(n, dtype=np.float64)
    for l0_val, w in l0_weights.items():
        if l0_val <= 0.0:
            sf_unit += w * 6.883877 * (r ** (5.0 / 3.0))
        else:
            x = (2.0 * math.pi * r) / l0_val
            g56 = math.gamma(5.0 / 6.0)
            fac = (2.0 ** (1.0 / 6.0)) / g56
            xv = np.maximum(x, 1e-9)
            br = 1.0 - fac * (xv ** (5.0 / 6.0)) * _kv_5_6(xv)
            sf_unit += w * np.where(
                x < 1e-6,
                6.883877 * (r ** (5.0 / 3.0)),
                0.172529795 * (l0_val ** (5.0 / 3.0)) * br,
            )
    wj = r * (_j0_numpy((math.pi * seeing_rad / lam_ref) * r) - 0.5) * dr

    def _f_root(a_val):
        return float(np.sum(np.exp(-0.5 * a_val * sf_unit) * wj))

    a_kolm = r0_kolm ** (-5.0 / 3.0)
    a_lo = 0.95 * a_kolm
    a_hi = 2.0 * a_kolm
    while _f_root(a_hi) < 0.0 and a_hi < a_kolm * 1e6:
        a_hi *= 2.0
    while _f_root(a_lo) > 0.0 and a_lo > a_kolm * 1e-6:
        a_lo *= 0.5
    for _ in range(48):
        a_mid = 0.5 * (a_lo + a_hi)
        if _f_root(a_mid) < 0.0:
            a_lo = a_mid
        else:
            a_hi = a_mid
    return float((0.5 * (a_lo + a_hi)) ** (-0.6))


def compute_expected_seeing_fwhm(
    seeing_arcsec_500nm, tel_diam_m=TEL_DIAM_M, cobs=0.307, bands=None
):
    """Compute matched (r0, L0) pair and theoretical infinite-exposure seeing FWHMs [mas]."""
    if bands is None:
        bands = {k: v["lam_um"] for k, v in BANDS.items()}
    w_tot = sum(MAUNAKEA_CN2_RAW)
    l0_weights = {}
    for c_val, l0_val in zip(MAUNAKEA_CN2_RAW, MAUNAKEA_L0_M):
        l0_weights[l0_val] = l0_weights.get(l0_val, 0.0) + c_val / w_tot
    l0_eff = (sum(w * (l0 ** (-1.0 / 3.0)) for l0, w in l0_weights.items())) ** (-3.0)
    r0_500 = solve_r0_for_seeing(seeing_arcsec_500nm, l0_weights=l0_weights)
    seeing_rad = max(float(seeing_arcsec_500nm), 1e-3) * (math.pi / (180.0 * 3600.0))
    r0_kolm_500 = 0.97586 * 0.50e-6 / seeing_rad

    n = 512
    dx = float(tel_diam_m) / 120.0
    yy, xx = np.indices((n, n), dtype=np.float64)
    rr_p = np.hypot(xx - 60.0, yy - 60.0) * dx
    pup = (
        (rr_p <= 0.5 * float(tel_diam_m)) & (rr_p >= 0.5 * float(tel_diam_m) * float(cobs))
    ).astype(np.float64)
    fpup = np.fft.fft2(pup)
    otf_tel = np.fft.ifft2(np.abs(fpup) ** 2).real
    otf_tel /= max(float(otf_tel[0, 0]), 1e-30)
    f1 = np.fft.fftfreq(n) * n * dx
    rx, ry = np.meshgrid(f1, f1)
    rr_lag = np.hypot(rx, ry)

    r_tab = np.linspace(0.0, float(rr_lag.max()), 512)
    d_vk_tab = np.zeros_like(r_tab)
    for l0_val, w in l0_weights.items():
        d_vk_tab += w * _sf_vonkarman(r_tab, r0_500, l0_val)
    d_vk_500 = np.interp(rr_lag, r_tab, d_vk_tab)
    d_kolm_500 = 6.883877 * ((rr_lag / r0_kolm_500) ** (5.0 / 3.0))

    def _fwhm_from_d(d_500, lam_um):
        scale = (0.50 / float(lam_um)) ** 2
        otf = otf_tel * np.exp(-0.5 * d_500 * scale)
        psf = np.fft.fftshift(np.fft.ifft2(otf).real)
        dth_mas = (float(lam_um) * 1e-6 / (n * dx)) * RAD2MAS
        c = n // 2
        prof = psf[c, c:]
        half = 0.5 * float(prof[0])
        below = np.where(prof < half)[0]
        if len(below) == 0 or int(below[0]) == 0:
            return 0.0
        k = int(below[0]) - 1
        frac = (half - prof[k]) / (prof[k + 1] - prof[k]) if prof[k] > prof[k + 1] else 0.0
        return float(2.0 * (k + frac) * dth_mas)

    return {
        "r0_500nm_m": float(r0_500),
        "l0_eff_m": float(l0_eff),
        "ref_500nm": {
            "kolm_mas": _fwhm_from_d(d_kolm_500, 0.50),
            "vk_mas": _fwhm_from_d(d_vk_500, 0.50),
        },
        "bands": {
            bkey: {
                "kolm_mas": _fwhm_from_d(d_kolm_500, lam_um),
                "vk_mas": _fwhm_from_d(d_vk_500, lam_um),
            }
            for bkey, lam_um in bands.items()
        },
    }


def _estimate_fwhm_azimuthal_pix(img, cx, cy, r_limit=None):
    ny, nx = img.shape
    rmax = min(cx, cy, nx - 2.0 - cx, ny - 2.0 - cy)
    if r_limit is not None:
        rmax = min(rmax, float(r_limit))
    if rmax <= 0.5:
        return 1.0
    r_grid = np.linspace(0.0, rmax, max(int(rmax * 20), 20) + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    xx = cx + r_grid[:, None] * np.cos(thetas)[None, :]
    yy = cy + r_grid[:, None] * np.sin(thetas)[None, :]
    x0 = np.floor(xx).astype(int)
    y0 = np.floor(yy).astype(int)
    wx = xx - x0
    wy = yy - y0
    vals = (
        (1.0 - wx) * (1.0 - wy) * img[y0, x0]
        + wx * (1.0 - wy) * img[y0, x0 + 1]
        + (1.0 - wx) * wy * img[y0 + 1, x0]
        + wx * wy * img[y0 + 1, x0 + 1]
    )
    prof = np.mean(vals, axis=1)
    if prof[0] <= 0.0:
        return 0.0
    half = 0.5 * prof[0]
    below = np.where(prof < half)[0]
    if len(below) == 0:
        return float(2.0 * r_grid[-1])
    k = max(int(below[0]) - 1, 0)
    if k < len(prof) - 1 and prof[k] > prof[k + 1]:
        frac = (half - prof[k]) / (prof[k + 1] - prof[k])
        r_half = r_grid[k] + frac * (r_grid[k + 1] - r_grid[k])
    else:
        r_half = r_grid[k]
    return float(2.0 * r_half)


def _estimate_fwhm_core_sinc_pix(img, peak_xy=None, up=8):
    """Measure diffraction/AO core FWHM via 8x zero-padded FFT (sinc) upsampling."""
    ny, nx = img.shape
    if peak_xy is None:
        idx = int(np.argmax(img))
        py, px = divmod(idx, nx)
    else:
        px, py = int(peak_xy[0]), int(peak_xy[1])
    if float(img[py, px]) <= 0.0:
        return 0.0
    hw = min(16, px, py, nx - 1 - px, ny - 1 - py)
    if hw < 4:
        return None
    x0 = px - hw
    y0 = py - hw
    patch = np.asarray(img[y0 : y0 + 2 * hw, x0 : x0 + 2 * hw], dtype=np.float64)
    n = patch.shape[0]
    fp = np.fft.fftshift(np.fft.fft2(patch))
    m = n * up
    fpad = np.zeros((m, m), dtype=np.complex128)
    s = (m - n) // 2
    fpad[s : s + n, s : s + n] = fp
    up_img = np.fft.ifft2(np.fft.ifftshift(fpad)).real * float(up * up)

    c_x = (px - x0) * up
    c_y = (py - y0) * up
    w = 2 * up
    y_lo, y_hi = max(0, c_y - w), min(m, c_y + w + 1)
    x_lo, x_hi = max(0, c_x - w), min(m, c_x + w + 1)
    sub = up_img[y_lo:y_hi, x_lo:x_hi]
    sy, sx = divmod(int(np.argmax(sub)), sub.shape[1])
    ucx = float(x_lo + sx)
    ucy = float(y_lo + sy)

    rmax = min(ucx, ucy, m - 2.0 - ucx, m - 2.0 - ucy, 8.0 * up)
    if rmax <= float(up):
        return None
    r_grid = np.linspace(0.0, rmax, int(rmax * 4) + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    gx = ucx + r_grid[:, None] * np.cos(thetas)[None, :]
    gy = ucy + r_grid[:, None] * np.sin(thetas)[None, :]
    ix = np.floor(gx).astype(int)
    iy = np.floor(gy).astype(int)
    wx = gx - ix
    wy = gy - iy
    vals = (
        (1.0 - wx) * (1.0 - wy) * up_img[iy, ix]
        + wx * (1.0 - wy) * up_img[iy, ix + 1]
        + (1.0 - wx) * wy * up_img[iy + 1, ix]
        + wx * wy * up_img[iy + 1, ix + 1]
    )
    prof = np.mean(vals, axis=1)
    if prof[0] <= 0.0:
        return 0.0
    half = 0.5 * prof[0]
    below = np.where(prof < half)[0]
    if len(below) == 0:
        return None
    k = max(int(below[0]) - 1, 0)
    if k < len(prof) - 1 and prof[k] > prof[k + 1]:
        frac = (half - prof[k]) / (prof[k + 1] - prof[k])
        r_half_up = r_grid[k] + frac * (r_grid[k + 1] - r_grid[k])
    else:
        r_half_up = r_grid[k]
    return float(2.0 * r_half_up / float(up))


def _fit_moffat_2d_fwhm_pix(img, max_iter=40):
    """Fit a circular 2D Moffat PSF via pure-NumPy Levenberg-Marquardt.

    Avoids the downward single-pixel speckle bias of peak-anchored half-maximum
    measurements on finitely-averaged seeing-limited PSFs.
    """
    ny, nx = img.shape
    w = np.maximum(np.asarray(img, dtype=np.float64), 0.0)
    wsum = float(np.sum(w))
    if wsum <= 0.0:
        return None
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    cx = float(np.sum(w * xx) / wsum)
    cy = float(np.sum(w * yy) / wsum)
    rr2 = (xx - cx) ** 2 + (yy - cy) ** 2

    r_flat = np.sqrt(rr2).ravel()
    w_flat = w.ravel()
    order = np.argsort(r_flat)
    csum = np.cumsum(w_flat[order])
    r50 = max(float(r_flat[order[int(np.searchsorted(csum, 0.5 * csum[-1]))]]), 1.5)

    win = rr2 <= (2.5 * r50) ** 2
    w_win = float(np.sum(w[win]))
    if w_win > 0.0:
        cx = float(np.sum(w[win] * xx[win]) / w_win)
        cy = float(np.sum(w[win] * yy[win]) / w_win)
        rr2 = (xx - cx) ** 2 + (yy - cy) ** 2

    beta = 3.0
    alpha = max(r50 / math.sqrt(2.0 ** (1.0 / (beta - 1.0)) - 1.0), 1.5)
    core = rr2 <= max(4.0, (0.25 * r50) ** 2)
    amp = max(float(np.mean(w[core])) if np.any(core) else float(np.max(w)), 1e-12)

    fit_r = max(3.5 * r50, 32.0)
    sel = rr2 <= fit_r * fit_r
    x = xx[sel]
    y = yy[sel]
    z = w[sel]
    if z.size < 16:
        return None

    p = np.array([amp, cx, cy, alpha, beta], dtype=np.float64)
    lam_lm = 1e-3

    def _eval(pv):
        a_v, x0_v, y0_v, al_v, be_v = pv
        dx = x - x0_v
        dy = y - y0_v
        r2 = dx * dx + dy * dy
        u = 1.0 + r2 / (al_v * al_v)
        f = a_v * (u ** (-be_v))
        return f - z, dx, dy, r2, u, f

    res, dx, dy, r2, u, f = _eval(p)
    cost = float(np.dot(res, res))

    for _ in range(max_iter):
        a_v, _, _, al_v, be_v = p
        inv_u = 1.0 / u
        d_a = f / a_v
        fac = 2.0 * be_v * f * inv_u / (al_v * al_v)
        d_x0 = fac * dx
        d_y0 = fac * dy
        d_al = (2.0 * be_v * f * inv_u * r2) / (al_v ** 3)
        d_be = -f * np.log(u)
        jac = np.column_stack([d_a, d_x0, d_y0, d_al, d_be])
        jtj = jac.T @ jac
        jtr = jac.T @ res
        diag = np.maximum(np.diag(jtj), 1e-12)
        try:
            step = -np.linalg.solve(jtj + lam_lm * np.diag(diag), jtr)
        except np.linalg.LinAlgError:
            break
        p_new = p + step
        p_new[0] = max(p_new[0], 1e-12)
        p_new[1] = min(max(p_new[1], 1.0), nx - 2.0)
        p_new[2] = min(max(p_new[2], 1.0), ny - 2.0)
        p_new[3] = min(max(abs(p_new[3]), 0.3), float(max(nx, ny)))
        p_new[4] = min(max(p_new[4], 1.15), 60.0)
        res_n, dx_n, dy_n, r2_n, u_n, f_n = _eval(p_new)
        cost_n = float(np.dot(res_n, res_n))
        if cost_n < cost:
            rel_imp = (cost - cost_n) / max(cost, 1e-30)
            p = p_new
            res, dx, dy, r2, u, f = res_n, dx_n, dy_n, r2_n, u_n, f_n
            cost = cost_n
            lam_lm = max(lam_lm * 0.3, 1e-9)
            if rel_imp < 1e-8 and float(np.linalg.norm(step)) < 1e-5:
                break
        else:
            lam_lm = min(lam_lm * 5.0, 1e8)

    ss_tot = float(np.sum((z - float(np.mean(z))) ** 2))
    r2_fit = 1.0 - cost / max(ss_tot, 1e-30)
    if not math.isfinite(r2_fit) or r2_fit < 0.25:
        return None
    _, x0_f, y0_f, al_f, be_f = p
    fwhm_pix = 2.0 * al_f * math.sqrt(2.0 ** (1.0 / be_f) - 1.0)
    if not math.isfinite(fwhm_pix) or fwhm_pix <= 0.0:
        return None
    return {
        "fwhm_pix": float(fwhm_pix),
        "beta": float(be_f),
        "r2": float(r2_fit),
        "cx": float(x0_f),
        "cy": float(y0_f),
    }


def estimate_fwhm_pix(img, peak_xy=None, method="auto", return_info=False):
    ny, nx = img.shape
    if peak_xy is None:
        idx = int(np.argmax(img))
        py, px = divmod(idx, nx)
    else:
        px, py = int(peak_xy[0]), int(peak_xy[1])
    peak_val = float(img[py, px])
    if peak_val <= 0.0:
        return (0.0, {"method": "empty"}) if return_info else 0.0

    if method == "moffat":
        mfit = _fit_moffat_2d_fwhm_pix(img)
        if mfit is not None:
            info = {
                "method": "moffat_2d",
                "moffat_beta": mfit["beta"],
                "moffat_r2": mfit["r2"],
            }
            return (mfit["fwhm_pix"], info) if return_info else mfit["fwhm_pix"]
        w = np.maximum(np.asarray(img, dtype=np.float64), 0.0)
        wsum = float(np.sum(w))
        yy, xx = np.indices((ny, nx), dtype=np.float64)
        cx = float(np.sum(w * xx) / wsum) if wsum > 0.0 else float(px)
        cy = float(np.sum(w * yy) / wsum) if wsum > 0.0 else float(py)
        fw = _estimate_fwhm_azimuthal_pix(img, cx, cy)
        return (fw, {"method": "centroid_azimuthal"}) if return_info else fw

    fw_sinc = _estimate_fwhm_core_sinc_pix(img, (px, py))
    if method == "core":
        if fw_sinc is not None:
            return (fw_sinc, {"method": "sinc_core"}) if return_info else fw_sinc
        fw = _estimate_fwhm_azimuthal_pix(img, float(px), float(py))
        return (fw, {"method": "peak_azimuthal"}) if return_info else fw

    # method == "auto": use 8x sinc core for narrow/AO cores; 2D Moffat for broad seeing PSFs
    if fw_sinc is not None and fw_sinc <= 5.0:
        return (fw_sinc, {"method": "sinc_core"}) if return_info else fw_sinc
    mfit = _fit_moffat_2d_fwhm_pix(img)
    if mfit is not None:
        info = {
            "method": "moffat_2d",
            "moffat_beta": mfit["beta"],
            "moffat_r2": mfit["r2"],
        }
        return (mfit["fwhm_pix"], info) if return_info else mfit["fwhm_pix"]
    fw = fw_sinc if fw_sinc is not None else _estimate_fwhm_azimuthal_pix(img, float(px), float(py))
    return (fw, {"method": "peak_azimuthal"}) if return_info else fw


def analyze_band_stage(img, dl_sum, cfg, tel_diam_m=TEL_DIAM_M, stage=None):
    ny, nx = img.shape
    c0 = nx // 2
    ld_mas = (cfg["lam_um"] * 1e-6 / tel_diam_m) * RAD2MAS
    pix_mas = ld_mas / cfg["pixscale_ld"]

    peak_idx = int(np.argmax(img))
    py, px = divmod(peak_idx, nx)
    strehl_peak = float(img[py, px])
    strehl_axis = float(img[c0, c0])

    if stage == "raw":
        fwhm_mode = "moffat"
    elif stage in ("dl", "stg1", "final"):
        fwhm_mode = "core"
    else:
        fwhm_mode = "auto"
    fwhm_pix, fwhm_info = estimate_fwhm_pix(img, (px, py), method=fwhm_mode, return_info=True)
    fwhm_mas = fwhm_pix * pix_mas
    fwhm_ld = fwhm_mas / ld_mas

    # Center radial profile & encircled energy on the PSF core peak for AO/DL PSFs so static
    # chromatic/optic tilts (e.g. tilted SiO2 plates) do not collapse EE(1.22 l/D); keep the
    # geometric image center for broad seeing-limited open-loop speckle clouds.
    ee_cx, ee_cy = float(c0), float(c0)
    if stage != "raw" and 1 <= px < nx - 1 and 1 <= py < ny - 1:
        patch = np.maximum(
            np.asarray(img[py - 1 : py + 2, px - 1 : px + 2], dtype=np.float64),
            0.0,
        )
        psum = float(np.sum(patch))
        if psum > 0.0:
            py_g, px_g = np.indices((3, 3), dtype=np.float64)
            ee_cx = float(px - 1 + np.sum(patch * px_g) / psum)
            ee_cy = float(py - 1 + np.sum(patch * py_g) / psum)
        else:
            ee_cx, ee_cy = float(px), float(py)

    centers_pix, prof, rr_pix = radial_profile(img, ee_cx, ee_cy, dr=0.5)
    rr_ld = rr_pix / cfg["pixscale_ld"]
    rr_mas = rr_pix * pix_mas

    norm_denom = dl_sum if dl_sum > 0.0 else float(np.sum(img))
    ee_core = float(np.sum(img[rr_ld <= 1.22]) / norm_denom)
    ee_50mas = float(np.sum(img[rr_mas <= 50.0]) / norm_denom)
    ee_100mas = float(np.sum(img[rr_mas <= 100.0]) / norm_denom)

    radii_mas_grid = np.linspace(0.5 * pix_mas, 1500.0, 400)
    ee_curve = np.array(
        [float(np.sum(img[rr_mas <= r]) / norm_denom) for r in radii_mas_grid]
    )
    idx50 = int(np.searchsorted(ee_curve, 0.50))
    ee50_rad_mas = (
        float(radii_mas_grid[idx50]) if idx50 < len(radii_mas_grid) else float("nan")
    )

    zone1 = (rr_ld >= 2.0) & (rr_ld <= cfg["stg1_ctrl_ld"])
    zone2 = (rr_ld >= 2.0) & (rr_ld <= cfg["stg2_ctrl_ld"])
    contrast_2_30ld = float(np.mean(img[zone1])) if np.any(zone1) else 0.0
    contrast_2_23ld = float(np.mean(img[zone2])) if np.any(zone2) else 0.0

    out_m = {
        "strehl_peak": strehl_peak,
        "strehl_axis": strehl_axis,
        "fwhm_pix": fwhm_pix,
        "fwhm_mas": fwhm_mas,
        "fwhm_ld": fwhm_ld,
        "fwhm_method": fwhm_info.get("method", "auto"),
        "ee_1p22ld": ee_core,
        "ee_50mas": ee_50mas,
        "ee_100mas": ee_100mas,
        "ee50_radius_mas": ee50_rad_mas,
        "contrast_2_23ld": contrast_2_23ld,
        "contrast_2_30ld": contrast_2_30ld,
        "pixscale_mas": pix_mas,
        "ld_mas": ld_mas,
        "rad_mas": (centers_pix * pix_mas).tolist(),
        "rad_ld": (centers_pix / cfg["pixscale_ld"]).tolist(),
        "rad_prof": prof.tolist(),
        "ee_grid_mas": radii_mas_grid[::4].tolist(),
        "ee_grid_val": ee_curve[::4].tolist(),
    }
    if "moffat_beta" in fwhm_info:
        out_m["moffat_beta"] = fwhm_info["moffat_beta"]
        out_m["moffat_r2"] = fwhm_info["moffat_r2"]
    return out_m


def analyze_coronagraph_and_lowfs(
    out_dir,
    chrom_info,
    psf_metrics,
    stage2_info,
    stage3_info,
    tel_diam_m,
    tmp_npys,
):
    coro_dl_p = os.path.join(out_dir, "psf_nir_coro_dl.fits")
    coro_cl_p = os.path.join(out_dir, "psf_nir_coro.fits")
    if not (os.path.isfile(coro_dl_p) and os.path.isfile(coro_cl_p)):
        return None

    bcfg = (chrom_info or {}).get("bench", {})
    coros = (chrom_info or {}).get("coros", [])
    wfes = (chrom_info or {}).get("wfes", [])
    sensors = (chrom_info or {}).get("sensors", [])
    cnode = coros[0] if coros else {}
    s_coro = next((s for s in sensors if s["id"] == "nir_coro"), {})
    s_lowfs = next((s for s in sensors if s["id"] == "wfs_lowfs"), {})
    w_defoc = next((w for w in wfes if abs(w.get("defocus_nm", 0.0)) > 0.0), {})

    nwf = int(bcfg.get("nwf", 256))
    pup_diam = float(bcfg.get("pup_diam", 0.9375))
    cobs = float(bcfg.get("cobs", 0.307))
    nspider = int(bcfg.get("nspider", 4))
    spider_w = float(bcfg.get("spider_w", 0.02314))
    spider_deg = float(bcfg.get("spider_deg", 51.75))
    spider_offset = float(bcfg.get("spider_offset", 0.08289))

    pup_p = next(
        (
            p
            for p in (
                os.path.join(out_dir, "csim_pup.fits"),
                os.path.join(out_dir, "wf_pupil_mask.fits"),
            )
            if os.path.isfile(p)
        ),
        None,
    )
    if pup_p is not None:
        pup_amp = np.asarray(fits.getdata(pup_p), dtype=np.float64)
        nwf = int(pup_amp.shape[0])
    else:
        pup_amp = build_aperture_mask_2d(
            nwf, pup_diam, 1.0, cobs, nspider, spider_w, spider_deg, spider_offset
        )

    lyot_outer = float(cnode.get("lyot_outer", 0.85))
    lyot_obs = float(cnode.get("lyot_obs", 0.38))
    lyot_nsp = int(cnode.get("lyot_nspider", nspider))
    lyot_sw = float(cnode.get("lyot_spider_w", 0.040))
    lyot_sdeg = float(cnode.get("lyot_spider_deg", spider_deg))
    lyot_soff = float(cnode.get("lyot_spider_offset", spider_offset))
    lyot_amp = build_aperture_mask_2d(
        nwf, pup_diam, lyot_outer, lyot_obs, lyot_nsp, lyot_sw, lyot_sdeg, lyot_soff
    )

    eff_lyot = pup_amp * lyot_amp
    pup_power = max(float(np.sum(pup_amp**2)), 1.0e-12)
    pup_sum_amp = max(float(np.sum(pup_amp)), 1.0e-12)
    t_lyot_int = float(np.sum(eff_lyot**2)) / pup_power
    eta_planet_peak = (float(np.sum(eff_lyot)) / pup_sum_amp) ** 2

    # Save [2, nwf, nwf] pupil + Lyot mask array for plotting (plus wide-FOV Lyot if active)
    pup_lyot_npy = os.path.join(out_dir, "coro_pup_lyot.npy")
    np.save(pup_lyot_npy, np.stack([pup_amp, lyot_amp], axis=0).astype(np.float32))
    tmp_npys.append(pup_lyot_npy)

    lowfs_pup_diam = float(cnode.get("lowfs_pup_diam", 1.0))
    wide_lyot_scale = (
        lowfs_pup_diam
        if (str(cnode.get("lowfs_mode", "")) == "lyot_refl" and lowfs_pup_diam > 1.001)
        else 1.0
    )
    if wide_lyot_scale > 1.001:
        lyot_wide_amp = build_aperture_mask_2d(
            nwf,
            pup_diam / wide_lyot_scale,
            lyot_outer,
            lyot_obs,
            lyot_nsp,
            lyot_sw,
            lyot_sdeg,
            lyot_soff,
        )
        lyot_wide_npy = os.path.join(out_dir, "coro_lyot_wide.npy")
        np.save(lyot_wide_npy, lyot_wide_amp.astype(np.float32))
        tmp_npys.append(lyot_wide_npy)
    else:
        lyot_wide_amp = lyot_amp

    lam_um = float(s_coro.get("lambda0_um", cnode.get("lambda_um", 1.65)))
    bw_frac = float(s_coro.get("bw_frac", cnode.get("bw_frac", 0.18)))
    pixscale_ld = float(s_coro.get("pixscale_ld", 2.50))
    spot_ld = float(cnode.get("spot_radius_ld", 3.0))
    ld_mas = (lam_um * 1.0e-6 / tel_diam_m) * RAD2MAS
    pix_mas = ld_mas / pixscale_ld

    img_dl = np.asarray(fits.getdata(coro_dl_p), dtype=np.float64)
    img_cl = np.asarray(fits.getdata(coro_cl_p), dtype=np.float64)
    unocc_dl_p = os.path.join(out_dir, "psf_nir_dl.fits")
    unocc_cl_p = os.path.join(out_dir, "psf_nir_final.fits")
    img_unocc_dl = (
        np.asarray(fits.getdata(unocc_dl_p), dtype=np.float64)
        if os.path.isfile(unocc_dl_p)
        else None
    )
    img_unocc_cl = (
        np.asarray(fits.getdata(unocc_cl_p), dtype=np.float64)
        if os.path.isfile(unocc_cl_p)
        else None
    )

    for stem, arr in (("psf_nir_coro_dl", img_dl), ("psf_nir_coro", img_cl)):
        p_npy = os.path.join(out_dir, f"{stem}.npy")
        np.save(p_npy, arr.astype(np.float32))
        tmp_npys.append(p_npy)
    if img_unocc_dl is not None:
        p_udl = os.path.join(out_dir, "psf_nir_unocc_dl.npy")
        np.save(p_udl, img_unocc_dl.astype(np.float32))
        tmp_npys.append(p_udl)
    if img_unocc_cl is not None:
        p_ucl = os.path.join(out_dir, "psf_nir_unocc_cl.npy")
        np.save(p_ucl, img_unocc_cl.astype(np.float32))
        tmp_npys.append(p_ucl)

    sr_nir_final = float(
        psf_metrics.get("nir", {}).get("final", {}).get("strehl_peak", 1.0)
    )
    unocc_dl_sum = (
        float(np.sum(img_unocc_dl)) if img_unocc_dl is not None else 1.0
    )

    c0 = img_cl.shape[1] // 2
    r_pix_dl, prof_dl, std_dl, rr_pix = radial_profile(
        img_dl, float(c0), float(c0), dr=0.5, return_std=True
    )
    _, prof_cl, std_cl, _ = radial_profile(
        img_cl, float(c0), float(c0), dr=0.5, return_std=True
    )
    if img_unocc_dl is not None and img_unocc_dl.shape == img_dl.shape:
        _, prof_unocc_dl, _ = radial_profile(img_unocc_dl, float(c0), float(c0), dr=0.5)
    else:
        prof_unocc_dl = np.zeros_like(prof_dl)
    if img_unocc_cl is not None and img_unocc_cl.shape == img_cl.shape:
        _, prof_unocc, _ = radial_profile(img_unocc_cl, float(c0), float(c0), dr=0.5)
    else:
        prof_unocc = np.zeros_like(prof_cl)

    r_ld = r_pix_dl / pixscale_ld
    r_mas = r_pix_dl * pix_mas
    denom_dl = max(eta_planet_peak, 1.0e-6)
    denom_cl = max(sr_nir_final * eta_planet_peak, 1.0e-6)

    sep_knots_ld = [3.0, 5.0, 10.0, 15.0, 20.0]
    sep_table = []
    for s_ld in sep_knots_ld:
        c_dl = float(np.interp(s_ld, r_ld, prof_dl))
        s_dl_v = float(np.interp(s_ld, r_ld, std_dl))
        c_cl = float(np.interp(s_ld, r_ld, prof_cl))
        s_cl_v = float(np.interp(s_ld, r_ld, std_cl))
        c_un = float(np.interp(s_ld, r_ld, prof_unocc))
        sep_table.append(
            {
                "sep_ld": s_ld,
                "sep_mas": s_ld * ld_mas,
                "dl_raw_contrast": c_dl,
                "dl_planet_contrast": c_dl / denom_dl,
                "dl_5sigma_planet_contrast": (5.0 * s_dl_v) / denom_dl,
                "cl_raw_contrast": c_cl,
                "cl_planet_contrast": c_cl / denom_cl,
                "cl_5sigma_planet_contrast": (5.0 * s_cl_v) / denom_cl,
                "unocc_cl_intensity": c_un,
                "coro_suppression_factor": c_un / max(c_cl, 1.0e-12) if c_un > 0 else 0.0,
            }
        )

    rr_2d_ld = rr_pix / pixscale_ld
    z_3_10 = (rr_2d_ld >= 3.0) & (rr_2d_ld <= 10.0)
    z_5_20 = (rr_2d_ld >= 5.0) & (rr_2d_ld <= 20.0)

    lowfs_dl_p = os.path.join(out_dir, "det_wfs_lowfs_dl.fits")
    lowfs_cl_p = os.path.join(out_dir, "det_wfs_lowfs.fits")
    imwfs3_p = os.path.join(out_dir, "aol3_imWFS2.fits")
    lowfs_rate = float(s_lowfs.get("rate_hz", 500.0))
    lowfs_qe = float(s_lowfs.get("qe", 0.85))
    lowfs_bw = float(s_lowfs.get("bw_frac", 0.18))
    lowfs_lam = float(s_lowfs.get("lambda0_um", 1.65))
    lowfs_nlam = int(s_lowfs.get("eff_nlam", 3))
    lowfs_refl = float(cnode.get("lowfs_refl", 0.95))
    coro_tput = float(cnode.get("tput", 0.92))
    defoc_tput = float(w_defoc.get("tput", 0.98))
    tput_tel_val = float(bcfg.get("tput_tel", 0.20))

    lowfs_info = {
        "sensor_id": s_lowfs.get("id", "wfs_lowfs"),
        "detector": f"{s_lowfs.get('ncam', 64)}x{s_lowfs.get('ncam', 64)}",
        "rate_hz": lowfs_rate,
        "lambda0_um": lowfs_lam,
        "bw_frac": lowfs_bw,
        "qe": lowfs_qe,
        "defocus_nm": float(w_defoc.get("defocus_nm", 200.0)),
        "clear_ref_phe_per_frame": float(s_lowfs.get("flux_ph_per_frame", 0.0)),
        "flux_ph_per_frame": float(s_lowfs.get("flux_ph_per_frame", 0.0)),
        "enabled_closed_loop": bool((stage3_info or {}).get("enabled", True)),
        "n_zernike_modes": int((stage3_info or {}).get("n_cm_modes", 14)),
        "dm3_stroke_rms_nm": float((stage3_info or {}).get("dm_rms_um", 0.0)) * 1000.0,
        "wfs3_sig_rms": float((stage3_info or {}).get("wfs_rms", 0.0)),
        "stg2_zpo_dm_rms_nm": float((stage2_info or {}).get("zpo_dm_rms_um", 0.0)) * 1000.0,
        "stg2_zpo_wfs_rms": float((stage2_info or {}).get("zpo_wfs_rms", 0.0)),
    }
    if os.path.isfile(lowfs_cl_p):
        det_lo = np.asarray(fits.getdata(lowfs_cl_p), dtype=np.float64)
        lowfs_info["cl_max_adu"] = float(np.max(det_lo))
        lowfs_info["cl_net_sum_adu"] = float(np.sum(np.maximum(det_lo - 100.0, 0.0)))
        lo_npy = os.path.join(out_dir, "det_wfs_lowfs.npy")
        np.save(lo_npy, det_lo.astype(np.float32))
        tmp_npys.append(lo_npy)
    if os.path.isfile(lowfs_dl_p):
        det_lo_dl = np.asarray(fits.getdata(lowfs_dl_p), dtype=np.float64)
        lowfs_info["dl_net_sum_adu"] = float(np.sum(np.maximum(det_lo_dl - 100.0, 0.0)))
        lo_dl_npy = os.path.join(out_dir, "det_wfs_lowfs_dl.npy")
        np.save(lo_dl_npy, det_lo_dl.astype(np.float32))
        tmp_npys.append(lo_dl_npy)
    if os.path.isfile(imwfs3_p):
        im3 = np.asarray(fits.getdata(imwfs3_p), dtype=np.float64)
        im3_npy = os.path.join(out_dir, "aol3_imWFS2.npy")
        np.save(im3_npy, im3.astype(np.float32))
        tmp_npys.append(im3_npy)

    # Compute H-band (1.50..1.80 um) photon rates along the bench & LOWFS light-fraction budget
    beams_dict = (chrom_info or {}).get("beams", {})
    dl_bin = float((chrom_info or {}).get("spec_dl_um", SPEC_DL_UM))

    def _beam_hband_ph_s(bname):
        entry = beams_dict.get(bname)
        if not entry or "ph_s_per_um" not in entry:
            return 0.0
        sp = [float(v) * dl_bin for v in entry["ph_s_per_um"]]
        ph_s, _, _, _ = _sample_band_exact(sp, lowfs_lam, lowfs_bw, lowfs_nlam, 1.0, 1.0)
        return float(ph_s)

    root_bname = bcfg.get("out_beam", "b_pup") or "b_pup"
    coro_in_bname = cnode.get("in_beam", "b_nir_sci") or "b_nir_sci"
    ph_s_pup_h = _beam_hband_ph_s(root_bname)
    ph_s_sky_h = ph_s_pup_h / max(tput_tel_val, 1.0e-9)
    ph_s_coro_in_h = _beam_hband_ph_s(coro_in_bname)
    if ph_s_coro_in_h <= 0.0:
        ph_s_coro_in_h = ph_s_pup_h
    ph_s_pup_broad = float(beams_dict.get(root_bname, {}).get("total_ph_s", 0.0))
    upstream_h_tput = ph_s_coro_in_h / max(ph_s_pup_h, 1.0e-12) if ph_s_pup_h > 0 else 1.0
    relay_lo_tput = coro_tput * defoc_tput

    def _eval_pre_lyot_regime(fits_path, npy_stem, net_cam_adu):
        if not os.path.isfile(fits_path):
            return None
        with fits.open(fits_path) as hdul:
            arr_pre = np.asarray(hdul[0].data, dtype=np.float64)
            hdr = hdul[0].header
            kw_f_lo = hdr.get("F_LOWFS")
            kw_f_pre = hdr.get("F_PRELYO")
            kw_f_tr = hdr.get("F_LYOTTR")
        np.save(os.path.join(out_dir, f"{npy_stem}.npy"), arr_pre.astype(np.float32))
        tmp_npys.append(os.path.join(out_dir, f"{npy_stem}.npy"))

        l2 = lyot_wide_amp**2
        e_in_pow = max(pup_power, 1.0e-12)
        f_pre_map = float(np.sum(arr_pre)) / e_in_pow
        f_tr_map = float(np.sum(l2 * arr_pre)) / e_in_pow
        f_blk_map = float(np.sum(np.maximum(0.0, 1.0 - l2) * arr_pre)) / e_in_pow
        f_lo_map = (lowfs_refl**2) * f_blk_map

        f_pre = float(kw_f_pre) if (kw_f_pre is not None and kw_f_pre > 0) else f_pre_map
        f_tr = float(kw_f_tr) if (kw_f_tr is not None and kw_f_tr > 0) else f_tr_map
        f_blk = max(0.0, f_pre - f_tr)
        f_lo = float(kw_f_lo) if (kw_f_lo is not None and kw_f_lo > 0) else f_lo_map
        f_fpm_abs = max(0.0, 1.0 - f_pre)

        # Fraction of coro-input H-band photons reaching LOWFS focal plane (full plane vs 64x64 FOV)
        f_cam_inf_coro = f_lo * relay_lo_tput
        ref_clear_phe = max(lowfs_info["clear_ref_phe_per_frame"], 1.0e-12)
        if net_cam_adu is not None and net_cam_adu > 0.0 and ref_clear_phe > 1.0:
            fov_ratio = min(1.0, float(net_cam_adu) / (ref_clear_phe * max(f_lo, 1.0e-9)))
        else:
            fov_ratio = 0.96
        f_cam_fov_coro = f_cam_inf_coro * fov_ratio
        f_cam_fov_pup_h = f_cam_fov_coro * upstream_h_tput
        f_cam_fov_sky_h = f_cam_fov_pup_h * tput_tel_val
        f_cam_inf_pup_h = f_cam_inf_coro * upstream_h_tput
        f_cam_inf_sky_h = f_cam_inf_pup_h * tput_tel_val

        ph_s_cam_fov = ph_s_coro_in_h * f_cam_fov_coro
        phe_s_cam_fov = ph_s_cam_fov * lowfs_qe
        ph_fr_cam_fov = ph_s_cam_fov / max(lowfs_rate, 1.0)
        phe_fr_cam_fov = phe_s_cam_fov / max(lowfs_rate, 1.0)
        f_cam_fov_broad = ph_s_cam_fov / max(ph_s_pup_broad, 1.0e-12) if ph_s_pup_broad > 0 else 0.0

        return {
            "frac_coro_in_fpm_absorbed": f_fpm_abs,
            "frac_coro_in_incident_on_lyot": f_pre,
            "frac_coro_in_lyot_transmitted_raw": f_tr,
            "frac_coro_in_lyot_transmitted_sci": f_tr * coro_tput,
            "frac_coro_in_lyot_blocked": f_blk,
            "frac_coro_in_reflected_to_lowfs_beam": f_lo,
            "frac_coro_in_incident_lowfs_focal_plane": f_cam_inf_coro,
            "lowfs_64x64_fov_capture_fraction": fov_ratio,
            "frac_coro_in_reaching_lowfs_cam_fov": f_cam_fov_coro,
            "frac_entrance_pup_h_reaching_lowfs_focal": f_cam_inf_pup_h,
            "frac_entrance_pup_h_reaching_lowfs_cam_fov": f_cam_fov_pup_h,
            "frac_sky_h_reaching_lowfs_cam_fov": f_cam_fov_sky_h,
            "frac_entrance_broadband_reaching_lowfs_cam_fov": f_cam_fov_broad,
            "frac_entrance_pup_h_detected_phe": f_cam_fov_pup_h * lowfs_qe,
            "lowfs_cam_incident_ph_s": ph_s_cam_fov,
            "lowfs_cam_incident_ph_per_frame": ph_fr_cam_fov,
            "lowfs_cam_detected_phe_s": phe_s_cam_fov,
            "lowfs_cam_detected_phe_per_frame": phe_fr_cam_fov,
            "pre_lyot_peak_intensity": float(np.max(arr_pre)),
        }

    pre_dl_p = os.path.join(out_dir, "coro_pre_lyot_dl.fits")
    pre_cl_p = os.path.join(out_dir, "coro_pre_lyot.fits")
    pre_inst_p = os.path.join(out_dir, "coro_pre_lyot_inst.fits")
    if os.path.isfile(pre_inst_p):
        arr_pi = np.asarray(fits.getdata(pre_inst_p), dtype=np.float32)
        pi_npy = os.path.join(out_dir, "coro_pre_lyot_inst.npy")
        np.save(pi_npy, arr_pi)
        tmp_npys.append(pi_npy)

    bud_dl = _eval_pre_lyot_regime(
        pre_dl_p, "coro_pre_lyot_dl", lowfs_info.get("dl_net_sum_adu")
    )
    bud_cl = _eval_pre_lyot_regime(
        pre_cl_p, "coro_pre_lyot", lowfs_info.get("cl_net_sum_adu")
    )
    if bud_cl:
        # Expose true post-diffraction photon flux per frame on wfs_lowfs
        lowfs_info["flux_ph_per_frame"] = bud_cl["lowfs_cam_detected_phe_per_frame"]
        lowfs_info["incident_ph_per_frame"] = bud_cl["lowfs_cam_incident_ph_per_frame"]

    lo_ts_csv = os.path.join(out_dir, "lowfs_light_timeseries.csv")
    lo_ts_stats = None
    if os.path.isfile(lo_ts_csv):
        try:
            ts_data = np.genfromtxt(lo_ts_csv, delimiter=",", skip_header=1)
            if ts_data.ndim == 1 and ts_data.size >= 8:
                ts_data = ts_data[None, :]
            if ts_data.ndim == 2 and ts_data.shape[0] >= 1 and ts_data.shape[1] >= 8:
                ts_npy = os.path.join(out_dir, "lowfs_light_ts.npy")
                np.save(ts_npy, ts_data.astype(np.float32))
                tmp_npys.append(ts_npy)
                f_lo_i = ts_data[:, 3]
                f_pre_i = ts_data[:, 5]
                fov_r = bud_cl["lowfs_64x64_fov_capture_fraction"] if bud_cl else 0.96
                scale_cam_coro = relay_lo_tput * fov_r
                scale_cam_pup = scale_cam_coro * upstream_h_tput
                lo_ts_stats = {
                    "csv_file": "lowfs_light_timeseries.csv",
                    "n_samples": int(ts_data.shape[0]),
                    "frac_coro_in_lowfs_beam_mean": float(np.mean(f_lo_i)),
                    "frac_coro_in_lowfs_beam_median": float(np.median(f_lo_i)),
                    "frac_coro_in_lowfs_beam_std": float(np.std(f_lo_i)),
                    "frac_coro_in_lowfs_beam_p05": float(np.percentile(f_lo_i, 5.0)),
                    "frac_coro_in_lowfs_beam_p95": float(np.percentile(f_lo_i, 95.0)),
                    "frac_coro_in_lowfs_beam_min": float(np.min(f_lo_i)),
                    "frac_coro_in_lowfs_beam_max": float(np.max(f_lo_i)),
                    "frac_pre_lyot_mean": float(np.mean(f_pre_i)),
                    "frac_coro_in_cam_fov_mean": float(np.mean(f_lo_i) * scale_cam_coro),
                    "frac_pup_h_cam_fov_mean": float(np.mean(f_lo_i) * scale_cam_pup),
                }
        except (OSError, ValueError):
            pass

    lowfs_budget = {
        "tput_tel": tput_tel_val,
        "upstream_ao_h_tput": upstream_h_tput,
        "coro_relay_tput": coro_tput,
        "lowfs_refl_amp": lowfs_refl,
        "lowfs_refl_power": lowfs_refl**2,
        "defocus_wfe_tput": defoc_tput,
        "lowfs_qe": lowfs_qe,
        "hband_sky_ph_s": ph_s_sky_h,
        "hband_entrance_pupil_ph_s": ph_s_pup_h,
        "hband_coro_input_ph_s": ph_s_coro_in_h,
        "broadband_entrance_pupil_ph_s": ph_s_pup_broad,
        "diffraction_limited": bud_dl,
        "closed_loop": bud_cl,
        "timeseries": lo_ts_stats,
    }

    return {
        "coro_id": cnode.get("id", "coro_nir"),
        "coro_type": cnode.get("type", "lyot_spot"),
        "lambda_um": lam_um,
        "bw_frac": bw_frac,
        "nlambda": int(s_coro.get("eff_nlam", cnode.get("nlambda", 3))),
        "pixscale_ld": pixscale_ld,
        "pixscale_mas": pix_mas,
        "ld_mas": ld_mas,
        "spot_radius_ld": spot_ld,
        "spot_iwa_mas": spot_ld * ld_mas,
        "fpm_preset": cnode.get("fpm_preset", ""),
        "fpm_mat": cnode.get("fpm_mat", "IP-S"),
        "fpm_f_num": float(cnode.get("fpm_f_num", 28.33)),
        "fpm_diam_um": float(cnode.get("fpm_diam_um", 170.0)),
        "fpm_cone_h_um": float(cnode.get("fpm_cone_h_um", 7.37)),
        "fpm_ped_h_um": float(cnode.get("fpm_ped_h_um", 6.0)),
        "fpm_apex_rad_um": float(cnode.get("fpm_apex_rad_um", 1.0)),
        "fpm_rough_nm": float(cnode.get("fpm_rough_nm", 7.5)),
        "lowfs_mode": cnode.get("lowfs_mode", "lyot_refl"),
        "lowfs_pup_diam": lowfs_pup_diam,
        "wide_lyot_scale": wide_lyot_scale,
        "lowfs_refl": float(cnode.get("lowfs_refl", 0.95)),
        "lyot_stop": {
            "outer": lyot_outer,
            "obs": lyot_obs,
            "nspider": lyot_nsp,
            "spider_w": lyot_sw,
            "spider_deg": lyot_sdeg,
            "spider_offset": lyot_soff,
            "intensity_throughput": t_lyot_int,
            "planet_peak_throughput": eta_planet_peak,
        },
        "dl": {
            "on_axis_raw_contrast": float(img_dl[c0, c0]),
            "peak_raw_contrast": float(np.max(img_dl)),
            "total_leakage_frac": float(np.sum(img_dl)) / max(unocc_dl_sum, 1.0e-12),
            "mean_raw_contrast_3_10ld": float(np.mean(img_dl[z_3_10])),
            "mean_raw_contrast_5_20ld": float(np.mean(img_dl[z_5_20])),
        },
        "closed_loop": {
            "nir_unocculted_strehl": sr_nir_final,
            "on_axis_raw_contrast": float(img_cl[c0, c0]),
            "peak_raw_contrast": float(np.max(img_cl)),
            "total_leakage_frac": float(np.sum(img_cl)) / max(unocc_dl_sum, 1.0e-12),
            "mean_raw_contrast_3_10ld": float(np.mean(img_cl[z_3_10])),
            "mean_raw_contrast_5_20ld": float(np.mean(img_cl[z_5_20])),
            "mean_planet_contrast_3_10ld": float(np.mean(img_cl[z_3_10])) / denom_cl,
            "mean_planet_contrast_5_20ld": float(np.mean(img_cl[z_5_20])) / denom_cl,
        },
        "contrast_table": sep_table,
        "profiles": {
            "rad_ld": r_ld.tolist(),
            "rad_mas": r_mas.tolist(),
            "unocc_dl": prof_unocc_dl.tolist(),
            "dl_raw": prof_dl.tolist(),
            "dl_planet": (prof_dl / denom_dl).tolist(),
            "cl_raw": prof_cl.tolist(),
            "cl_planet": (prof_cl / denom_cl).tolist(),
            "cl_5sigma_planet": ((5.0 * std_cl) / denom_cl).tolist(),
            "unocc_cl": prof_unocc.tolist(),
        },
        "llowfs": lowfs_info,
        "lowfs_light_budget": lowfs_budget,
    }


