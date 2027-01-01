# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""GUI screenshot / video hooks, reproducibility metadata, and REPORT.md emitter."""

import glob
import json
import math
import os
import shutil
import subprocess
import sys

from ao_report.constants import BANDS, STAGES, TEL_DIAM_M
from ao_report.optics_psf import compute_expected_seeing_fwhm

def ensure_gui_screenshots(work_dir, out_dir):
    bench_cands = []
    if os.path.isdir(out_dir):
        local_benches = sorted(
            f for f in os.listdir(out_dir) if f.endswith(".bench")
        )
        for fb in local_benches:
            if fb != "csim_active.bench":
                bench_cands.append(os.path.join(out_dir, fb))
        for fb in local_benches:
            if fb == "csim_active.bench":
                bench_cands.append(os.path.join(out_dir, fb))

    env_bench = os.environ.get("CACAOSIM_BENCH_FILE", "")
    if env_bench:
        bench_cands.append(env_bench)
    shm_dir = os.environ.get("MILK_SHM_DIR", "")
    if shm_dir and shm_dir != "/milk/shm":
        bench_cands.append(os.path.join(shm_dir, "csim_active.bench"))
    if work_dir:
        bench_cands.append(os.path.join(work_dir, "csim", "csim_active.bench"))

    cacao_root = os.environ.get("CACAO_WORK_ROOT", "")
    if cacao_root:
        bench_cands.append(
            os.path.join(cacao_root, "benches", "ao3k_scexao", "ao3k_scexao.bench")
        )
    cur = os.path.abspath(out_dir)
    for _ in range(4):
        cand = os.path.join(cur, "benches", "ao3k_scexao", "ao3k_scexao.bench")
        bench_cands.append(cand)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent

    src_bench = next((p for p in bench_cands if p and os.path.isfile(p)), None)
    if src_bench is None:
        return None

    base_name = os.path.basename(src_bench)
    if base_name == "csim_active.bench":
        base_name = "ao3k_scexao.bench"
    staged_bench = os.path.join(out_dir, base_name)
    if os.path.abspath(src_bench) != os.path.abspath(staged_bench):
        if not os.path.isfile(staged_bench):
            shutil.copy2(src_bench, staged_bench)

    gui_pngs = (
        "cacaosim_gui_schematic.png",
        "cacaosim_gui_builder.png",
        "cacaosim_gui_tables.png",
        "cacaosim_gui_status.png",
    )
    if all(os.path.isfile(os.path.join(out_dir, gp)) for gp in gui_pngs):
        return os.path.basename(staged_bench)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    shot_cands = [
        shutil.which("cacaosim-gui-screenshot") or "",
        os.path.join(script_dir, "cacaosim-gui-screenshot"),
        os.path.join(
            os.environ.get("MILK_INSTALL_ROOT", ""), "bin", "cacaosim-gui-screenshot"
        ),
        os.path.join(os.environ.get("MILK_ROOT", ""), "bin", "cacaosim-gui-screenshot"),
    ]
    shot_bin = next(
        (p for p in shot_cands if p and os.path.isfile(p) and os.access(p, os.X_OK)),
        None,
    )
    if shot_bin is not None:
        try:
            subprocess.run(
                [
                    sys.executable,
                    shot_bin,
                    "--outdir",
                    out_dir,
                    "--keep-existing",
                    staged_bench,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            pass
    return os.path.basename(staged_bench)


def ensure_telemetry_video(out_dir, realtime=False):
    tlm_cands = [
        os.environ.get("CACAOSIM_TELEMETRY_DIR", ""),
        os.path.join(out_dir, "telemetry"),
    ]
    tlm_dir = next(
        (
            d
            for d in tlm_cands
            if d
            and os.path.isdir(d)
            and glob.glob(os.path.join(d, "csim_wfs_vis_*.fits*"))
            and glob.glob(os.path.join(d, "psf_vis_final_*.fits*"))
        ),
        None,
    )
    vid_base = "wfs_psf_full_evolution" if realtime else "wfs_psf_short_evolution"
    mp4_path = os.path.join(out_dir, f"{vid_base}.mp4")
    meta_cache = os.path.join(out_dir, f"{vid_base}_meta.json")
    reuse_existing = os.environ.get("CACAOSIM_REUSE_VIDEO", "") in ("1", "true", "yes")

    if tlm_dir is not None and not (
        reuse_existing and os.path.isfile(mp4_path) and os.path.isfile(meta_cache)
    ):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        vid_cands = [
            shutil.which("cacaosim-telemetry-video") or "",
            os.path.join(script_dir, "cacaosim-telemetry-video"),
            os.path.join(
                os.environ.get("MILK_INSTALL_ROOT", ""), "bin", "cacaosim-telemetry-video"
            ),
            os.path.join(
                os.environ.get("MILK_ROOT", ""), "bin", "cacaosim-telemetry-video"
            ),
        ]
        vid_bin = next(
            (p for p in vid_cands if p and os.path.isfile(p)),
            None,
        )
        if vid_bin is not None:
            is_native = False
            try:
                with open(vid_bin, "rb") as _bf:
                    magic = _bf.read(4)
                is_native = magic == b"\x7fELF" or magic.startswith(b"#!")
            except OSError:
                is_native = False
            if is_native and os.access(vid_bin, os.X_OK):
                cmd = [vid_bin]
            else:
                cmd = [sys.executable, vid_bin]
            cmd.extend(
                [
                    "--telemetry-dir",
                    tlm_dir,
                    "--report-dir",
                    out_dir,
                    "--out",
                    mp4_path,
                    "--meta-out",
                    meta_cache,
                ]
            )
            if realtime:
                cmd.append("--realtime")
            try:
                subprocess.run(cmd, check=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(
                    f"[cacaosim-ao-report] Warning: telemetry video render failed: {exc}",
                    file=sys.stderr,
                )

    if os.path.isfile(mp4_path) and os.path.isfile(meta_cache):
        try:
            with open(meta_cache, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            pass
    if os.path.isfile(mp4_path):
        return {
            "video_file": f"{vid_base}.mp4",
            "size_bytes": int(os.path.getsize(mp4_path)),
        }
    return None


REPO_SPECS = [
    (
        "cacao-work",
        "CACAO_WORK_ROOT",
        "https://github.com/cacao-org/cacao-work",
        "main",
        "Integration workspace, AO3k+SCExAO bench/runner, pytest suite & web report publisher",
    ),
    (
        "cacaosim",
        "CACAOSIM_SRC_DIR",
        "https://github.com/cacao-org/cacaosim",
        "main",
        "GPU-fused & modular polychromatic AO hardware simulator, TUI & report engine",
    ),
    (
        "cacao",
        "CACAO_SRC_DIR",
        "https://github.com/cacao-org/cacao",
        "feat/bash-engine",
        "Compute and Control for Adaptive Optics (acquireWFS, mlat, Hadamard RM, SVD CM, mfilt)",
    ),
    (
        "milk",
        "MILK_SRC_DIR",
        "https://github.com/milk-org/milk",
        "feat/bash-engine",
        "Core FPS shared-memory engine, milk-script orchestrator, streamFITSlog & milk-perf-report",
    ),
    (
        "ImageStreamIO",
        "",
        "https://github.com/milk-org/ImageStreamIO",
        "dev",
        "Low-latency POSIX/CUDA shared-memory image stream transport (milk submodule)",
    ),
    (
        "milk-mltools",
        "MILK_MLTOOLS_SRC_DIR",
        "https://github.com/milk-org/milk-mltools",
        "main",
        "C telemetry indexing/sync, @calc JIT extensions, AO loop optimizer & polychromatic PSFR",
    ),
    (
        "AtmosphericTurbulenceSimul",
        "ATMTURB_SRC_DIR",
        "https://github.com/oguyon/AtmosphericTurbulenceSimul",
        "feat/bash-engine",
        "Multi-layer Maunakea frozen-flow & boiling atmospheric phase generator (milkatmturb)",
    ),
    (
        "OpticsMaterials",
        "OPTICSMAT_SRC_DIR",
        "https://github.com/milk-org/OpticsMaterials",
        "feat/bash-engine",
        "Optical material dispersion & air refractive-index library for milk",
    ),
    (
        "WFpropagate",
        "WFPROP_SRC_DIR",
        "https://github.com/milk-org/WFpropagate",
        "feat/bash-engine",
        "Fresnel & angular-spectrum wavefront propagation library for milk",
    ),
]


def _git_query(repo_dir, *args):
    try:
        res = subprocess.run(
            ["git", "-C", repo_dir, *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except OSError:
        pass
    return ""


def collect_reproducibility_info(out_dir, summary, bench_filename=None):
    cacao_work_hint = os.environ.get("CACAO_WORK_ROOT", "")
    if not cacao_work_hint:
        cur = os.path.abspath(out_dir)
        for _ in range(4):
            if os.path.isfile(os.path.join(cur, "env.sh")):
                cacao_work_hint = cur
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    src_parent = (
        os.path.dirname(os.path.abspath(cacao_work_hint))
        if cacao_work_hint
        else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )

    repos_out = []
    for name, env_key, def_url, def_branch, role in REPO_SPECS:
        cands = []
        if env_key and os.environ.get(env_key):
            cands.append(os.environ[env_key])
        if name == "ImageStreamIO":
            milk_d = os.environ.get("MILK_SRC_DIR") or os.path.join(src_parent, "milk")
            cands.append(os.path.join(milk_d, "src", "engine", "ImageStreamIO"))
        cands.extend(
            [
                os.path.join(src_parent, name),
                os.path.expanduser(f"~/src/{name}"),
            ]
        )
        rdir = next(
            (
                d
                for d in cands
                if d
                and (
                    os.path.isdir(os.path.join(d, ".git"))
                    or os.path.isfile(os.path.join(d, ".git"))
                )
            ),
            None,
        )
        url = def_url
        branch = def_branch
        sha = ""
        dirty = None
        if rdir:
            raw_url = _git_query(rdir, "remote", "get-url", "origin")
            if raw_url:
                if raw_url.startswith("git@github.com:"):
                    raw_url = "https://github.com/" + raw_url[len("git@github.com:") :]
                if raw_url.endswith(".git"):
                    raw_url = raw_url[:-4]
                url = raw_url
            br = _git_query(rdir, "rev-parse", "--abbrev-ref", "HEAD")
            if br and br != "HEAD":
                branch = br
            sha = _git_query(rdir, "rev-parse", "HEAD")
            if sha:
                # True when the run used tracked files that differ from the recorded commit
                dirty = bool(
                    _git_query(rdir, "status", "--porcelain", "--untracked-files=no")
                )
        repos_out.append(
            {
                "name": name,
                "url": url,
                "branch": branch,
                "commit": sha,
                "short_commit": sha[:7] if sha else "",
                "dirty": dirty,
                "role": role,
            }
        )

    ropts = {}
    ropts_path = os.path.join(out_dir, "run_options.json")
    if os.path.isfile(ropts_path):
        try:
            with open(ropts_path, "r", encoding="utf-8") as rfh:
                loaded_ropts = json.load(rfh)
            if isinstance(loaded_ropts, dict) and isinstance(
                loaded_ropts.get("options"), dict
            ):
                ropts = loaded_ropts["options"]
        except (OSError, json.JSONDecodeError):
            ropts = {}

    sa = summary.get("star_and_atmosphere", {})
    lps = summary.get("loops", {})
    l1 = lps.get("stage1_ao3k", {})
    l2 = lps.get("stage2_scexao", {})
    l3 = lps.get("stage3_llowfs", {})
    vid = summary.get("short_timescale_video")
    ov_k = int(sa.get("oversample", 4))
    tlm_mode = vid.get("telemetry_mode", "speckle") if isinstance(vid, dict) else "none"
    tlm_flag = f" --save-telemetry {tlm_mode}" if tlm_mode != "none" else ""
    svd1 = l1.get("svdlim", 0.004)
    svd2 = l2.get("svdlim", 0.004)

    preset_name = str(ropts.get("preset") or "").strip()
    preset_flag = f" --preset {preset_name}" if preset_name else ""

    star_mag_val = ropts.get("star_mag")
    if star_mag_val is None and sa.get("star_mV") is not None:
        if abs(float(sa["star_mV"]) - 8.0) > 1e-3:
            star_mag_val = sa["star_mV"]
    star_mag_flag = (
        f" --star-mag {float(star_mag_val):g}" if star_mag_val is not None else ""
    )

    disturb_spd = ropts.get("disturb_speed")
    disturb_flag = (
        f" --disturb-speed {float(disturb_spd):g}"
        if disturb_spd is not None and abs(float(disturb_spd) - 1.0) > 1e-4
        else ""
    )

    cm1_basis = str(ropts.get("cm1_basis") or "").strip()
    cm2_basis = str(ropts.get("cm2_basis") or "").strip()
    cm_basis_flags = ""
    if cm1_basis and cm2_basis and cm1_basis == cm2_basis:
        if cm1_basis != "auto":
            cm_basis_flags = f" --cm-basis {cm1_basis}"
    else:
        if cm1_basis and cm1_basis != "auto":
            cm_basis_flags += f" --cm1-basis {cm1_basis}"
        if cm2_basis and cm2_basis != "auto":
            cm_basis_flags += f" --cm2-basis {cm2_basis}"

    cmodes_flags = ""
    if ropts.get("cmodes_enable"):
        cmodes_flags += " --cmodes"
        if ropts.get("cmodes_stage2"):
            cmodes_flags += " --cmodes-stage2"
    elif isinstance(summary.get("cmodes"), dict) and summary["cmodes"].get("enabled"):
        cmodes_flags += " --cmodes"

    preshaper_val = str(ropts.get("dm1_preshaper") or "").strip()
    preshaper_flag = ""
    if preshaper_val:
        if cacao_work_hint:
            cw_prefix = os.path.abspath(cacao_work_hint).rstrip(os.sep) + os.sep
            if preshaper_val.startswith(cw_prefix):
                preshaper_val = preshaper_val[len(cw_prefix) :]
        preshaper_flag = f" --dm1-preshaper {preshaper_val}"

    l3_flags = ""
    if l3:
        if not l3.get("enabled", True):
            l3_flags = " --no-lowfs"
        else:
            svd3 = l3.get("svdlim", 0.02)
            l3_flags = (
                f" --gain3 {l3.get('gain', 0.20):.2f}"
                f" --mult3 {l3.get('mult', 0.995):.3f}"
                f" --svdlim3 {svd3}"
            )

    pc_rep = summary.get("predictive_control")
    pf_flags = ""
    if isinstance(pc_rep, dict) and pc_rep.get("enabled"):
        pf_flags = " --predictive"
        if abs(float(pc_rep.get("pf_mix", 0.90)) - 0.90) > 1e-4:
            pf_flags += f" --pf-mix {float(pc_rep['pf_mix']):.2f}"
        if int(pc_rep.get("pf_order", 8)) != 8:
            pf_flags += f" --pf-order {int(pc_rep['pf_order'])}"

    c2d_rep = summary.get("calib_2wfs1dm")
    c2d_flags = ""
    if isinstance(c2d_rep, dict) and c2d_rep.get("enabled"):
        c2d_flags = " --calib-2wfs1dm"
        if int(c2d_rep.get("dim_b", 40)) != 40:
            c2d_flags += f" --sysid-modes {int(c2d_rep['dim_b'])}"
        if int(c2d_rep.get("whiten_order", 4)) != 4:
            c2d_flags += f" --sysid-whiten-order {int(c2d_rep['whiten_order'])}"

    fft_flags = ""
    fft_rep = summary.get("pywfsfft")
    if isinstance(fft_rep, dict) and fft_rep.get("enabled"):
        w1r = str(fft_rep.get("wfs1_recon", "mvm"))
        w2r = str(fft_rep.get("wfs2_recon", "mvm"))
        if w1r == "fft" and w2r == "fft":
            fft_flags = " --wfs-recon fft"
        else:
            if w1r == "fft":
                fft_flags += " --wfs1-recon fft"
            if w2r == "fft":
                fft_flags += " --wfs2-recon fft"
        fft_flags += (
            f" --fft-hotstart {int(fft_rep.get('fft_hotstart', 0))}"
            f" --fft-lap1 {float(fft_rep.get('fft_lap1', 2.2)):g}"
            f" --fft-lap2 {float(fft_rep.get('fft_lap2', 2.2)):g}"
            f" --fft-alpha-ema {float(fft_rep.get('fft_alpha_ema', 0.04)):g}"
        )
        reg_mode = ropts.get("fft_reg_mode")
        if reg_mode is None:
            reg_mode = fft_rep.get("fft_reg_mode")
        if reg_mode is not None:
            fft_flags += f" --fft-reg-mode {int(reg_mode)}"
            if int(reg_mode) == 1:
                lam_null = ropts.get("fft_lam_null")
                if lam_null is None:
                    lam_null = fft_rep.get("fft_lam_null")
                if lam_null is not None:
                    fft_flags += f" --fft-lam-null {float(lam_null):g}"

    out_base = os.path.basename(os.path.abspath(out_dir))
    out_flag = f" --outdir _work/{out_base}" if out_base != "ao3k_scexao" else ""

    run_cmd = (
        f"./scripts/run-ao3k-scexao.sh{preset_flag}"
        f" --seeing {sa.get('seeing_arcsec_500nm', 0.6):.2f}{star_mag_flag}{disturb_flag}"
        f" --phys-time {sa.get('physical_time_s', 10.0):.1f}"
        f" --oversample {ov_k}"
        f" --bench-mode fused"
        f" --gain1 {l1.get('gain', 0.35):.2f}"
        f" --gain2 {l2.get('gain', 0.35):.2f}"
        f" --mult1 {l1.get('mult', 0.98):.2f}"
        f" --mult2 {l2.get('mult', 0.98):.2f}"
        f" --mgain-alpha {l1.get('mgain_alpha', 0.8):.2f}"
        f" --mgain-floor {l1.get('mgain_floor', 0.10):.2f}"
        f" --mgain-tt {l1.get('mgain_tt_factor', 1.0):.2f}"
        f" --svdlim1 {svd1}"
        f" --svdlim2 {svd2}{cm_basis_flags}{cmodes_flags}{preshaper_flag}"
        f"{l3_flags}{pf_flags}{c2d_flags}{fft_flags}"
        f" --save-rm _work/ao3k_scexao_rm{out_flag}{tlm_flag}"
    )

    return {
        "bench_file": bench_filename or "ao3k_scexao.bench",
        "metrics_file": "ao3k_scexao_metrics.json",
        "run_command": run_cmd,
        "telemetry_mode": tlm_mode,
        "repositories": repos_out,
    }


def write_ao_report_md(out_dir, s, bench_filename=None):
    tel = s.get("telescope", {})
    sa = s.get("star_and_atmosphere", {})
    lps = s.get("loops", {})
    l1 = lps.get("stage1_ao3k", {})
    l2 = lps.get("stage2_scexao", {})
    l3 = lps.get("stage3_llowfs", {})
    pm = s.get("psf_metrics", {})
    wm = s.get("wavefront_metrics")
    coro_m = s.get("coronagraph_metrics")

    chrom = s.get("chromaticity", {})
    tinfo = s.get("timing") or chrom.get("timing", {})
    outer_hz = float(tinfo.get("outer_master_hz", sa.get("master_rate_phys_hz", 2000.0)))
    outer_khz = outer_hz / 1000.0
    outer_dt_ms = float(tinfo.get("outer_dt_ms", 1000.0 / max(outer_hz, 1.0)))
    ov_k = max(1, int(tinfo.get("oversample", sa.get("oversample", 4))))
    int_hz = float(tinfo.get("internal_bench_hz", outer_hz * ov_k))
    int_khz = int_hz / 1000.0
    int_dt_ms = float(tinfo.get("internal_dt_ms", 1000.0 / max(int_hz, 1.0)))
    int_dt_us = float(tinfo.get("internal_dt_us", 1.0e6 / max(int_hz, 1.0)))
    n_outer_ticks = int(sa.get("master_ticks_integrated", 0))
    n_sub_ticks = n_outer_ticks * ov_k
    diam_top = float(tel.get("diameter_m", 7.95))
    cobs_top = float(tel.get("cobs", 0.307)) * 100.0
    tput_top = float(tel.get("tput_tel", 0.20)) * 100.0
    sdeg_top = float(tel.get("spider_deg", 51.75))
    soff_m = float(tel.get("spider_offset", 0.08289)) * diam_top
    seeing_md = float(sa.get("seeing_arcsec_500nm", 0.60))
    r0_md_m = float(
        sa.get(
            "r0_500nm_m",
            0.98 * 0.50e-6 / (max(seeing_md, 1e-3) * math.pi / (180.0 * 3600.0)),
        )
    )
    l0_eff_md = float(sa.get("outer_scale_eff_m", 35.0))
    l0_short_md = str(sa.get("outer_scale_short", "L0=25/100 m"))

    lines = [
        f"# AO Optical & Control Report: {s.get('configuration', 'AO3k + SCExAO')}",
        "",
        "End-to-end closed-loop adaptive optics hardware-in-the-loop simulation coupling "
        "[cacao](https://github.com/cacao-org/cacao) real-time control, "
        "[milk](https://github.com/milk-org/milk) shared-memory pipelines "
        "(`fpspipe` / `milk-script`), "
        "[cacaosim](https://github.com/cacao-org/cacaosim) GPU polychromatic sub-stepping optics, "
        "[milkatmturb](https://github.com/oguyon/AtmosphericTurbulenceSimul) Maunakea turbulence, "
        "and [milk-mltools](https://github.com/milk-org/milk-mltools) telemetry & PSF "
        "reconstruction, orchestrated by [cacao-work](https://github.com/cacao-org/cacao-work).",
        "",
        f"- **Telescope & Throughput**: Subaru Nasmyth-IR `D = {diam_top:.2f} m` "
        f"(`cobs = {cobs_top:.1f}%`, `4` V-spiders at `+/-{sdeg_top:.2f} deg` / "
        f"`{soff_m:.3f} m` offset), optical throughput **`{tput_top:.0f}%`** (`tput_tel`)",
        f"- **Seeing**: `{seeing_md:.2f}\"` FWHM at `0.50 um` "
        f"(von Karman matched `r0 = {r0_md_m*100:.1f} cm`, `{l0_short_md}`, "
        f"`L0_eff = {l0_eff_md:.0f} m`) | "
        f"**Star**: mV={sa.get('star_mV', 8):.1f}, mH={sa.get('star_mH', 8):.1f}",
    ]
    pert_md = (s.get("timeseries_metrics") or {}).get("perturbations")
    if isinstance(pert_md, dict) and pert_md:
        p_parts = []
        if pert_md.get("wind_active"):
            p_parts.append(
                f"wind `{pert_md['wind_scale_min']:.2f}..{pert_md['wind_scale_max']:.2f}x` / "
                f"`{pert_md['wind_deg_min']:+.0f}..{pert_md['wind_deg_max']:+.0f} deg`"
            )
        if pert_md.get("burst_active"):
            p_parts.append(
                f"gust bursts (peak env `{pert_md['burst_peak']:.2f}`, "
                f"max Cn2 `{pert_md['cn2_scale_max']:.2f}x`)"
            )
        if pert_md.get("vib_active"):
            _vf_md = 1.0
            _ropt_md_p = os.path.join(out_dir, "run_options.json")
            if os.path.isfile(_ropt_md_p):
                try:
                    with open(_ropt_md_p, "r", encoding="utf-8") as _rfh:
                        _ro_md = (json.load(_rfh) or {}).get("options") or {}
                    _vfm = _ro_md.get("vib_freq_scale")
                    if _vfm is None:
                        _vfm = _ro_md.get("disturb_speed")
                    if isinstance(_vfm, (int, float)) and float(_vfm) > 1e-3:
                        _vf_md = float(_vfm)
                except Exception:
                    _vf_md = 1.0
            _vlo_s = f"{14.5 * _vf_md:.2g}" if abs(_vf_md - 1.0) > 1e-3 else "14.5"
            _vhi_s = f"{138.0 * _vf_md:.3g}" if abs(_vf_md - 1.0) > 1e-3 else "138"
            p_parts.append(
                f"vibrations `{pert_md['vib_rms_nm_quad']:.1f} nm` RMS ({_vlo_s}..{_vhi_s} Hz)"
            )
        if pert_md.get("petal_active"):
            p_parts.append(
                f"thermal petaling `{pert_md['petal_rms_nm_mean']:.0f} nm` RMS "
                f"(PTV up to `{pert_md['petal_ptv_nm_max']:.0f} nm`)"
            )
        if p_parts:
            lines.append(f"- **Realistic Perturbations**: {'; '.join(p_parts)}")
    reg_md = (s.get("timeseries_metrics") or {}).get("regimes")
    if isinstance(reg_md, dict) and reg_md.get("science_segments"):
        _rsegs = reg_md["science_segments"]
        _rdesc = ", ".join(
            f"{sg.get('id', '?')} ({float(sg.get('seeing_arcsec', 0.8)):.2f}\", "
            f"{float(sg.get('wind_spd_scale', 1.0)):.2f}x, "
            f"{float(sg.get('wind_rot_deg', 0.0)):+.0f} deg)"
            for sg in _rsegs
            if isinstance(sg, dict)
        )
        lines.append(
            f"- **Matched Atmospheric Regime Schedule** (`{reg_md.get('profile', 'standard')}`, "
            f"C1 cosine ramp `{float(reg_md.get('ramp_s', 0.5)):.2f} s`, "
            f"warmup `{float(reg_md.get('warmup_sec', 0.0)):.0f} s` -> "
            f"science `{float(reg_md.get('science_sec', 0.0)):.0f} s`): {_rdesc}"
        )
    adc_md = s.get("adc_dispersion")
    if isinstance(adc_md, dict) and adc_md.get("config"):
        _ac = adc_md["config"]
        _as = adc_md.get("state", {})
        _ab = adc_md.get("bands", {})
        _ash = adc_md.get("chrom_shear", {})
        _h_pre = float((_ab.get("h") or {}).get("atm_mas", 0.0))
        _h_res = float((_ab.get("h") or {}).get("res_mas", 0.0))
        _v_pre = float((_ab.get("vis") or {}).get("atm_mas", 0.0))
        _v_res = float((_ab.get("vis") or {}).get("res_mas", 0.0))
        _adc_st_s = (
            f"AO188 `{_ac.get('mode', 'lut')}` (`{_ac.get('preset', 'ao188')}`, "
            f"`opt={_ac.get('opt_band', 'whole')}`, `psi={_as.get('psi_deg', 0.0):.2f} deg`, "
            f"mech `{_ac.get('mech', 'ideal')}`)"
            if _ac.get("deployed")
            else "AO188 **RETRACTED**"
        )
        _ash_lams = str(_ash.get("lambdas_um", "0.65,0.75,1.22,1.65,1.85"))
        _ash_nwl = len([x for x in _ash_lams.split(",") if x.strip()])
        _ct_s = (
            f"{_ash_nwl}-wl chromatic shear ON (`{_ash_lams} um`, "
            f"`dr_16km={_ash.get('max_layer_shear_cm', 0.0):.1f} cm`)"
            if _ash.get("enabled")
            else "chromatic shear OFF"
        )
        _vtt_md = adc_md.get("vis_pyrwfs_ttm") if isinstance(adc_md.get("vis_pyrwfs_ttm"), dict) else None
        _vtt_s = (
            f"; Vis PyWFS TTM (`{_vtt_md.get('mode', 'closed')}`): "
            f"`({float(_vtt_md.get('cmd_x_mas', 0.0)):+.1f}, {float(_vtt_md.get('cmd_y_mas', 0.0)):+.1f}) mas`"
            if _vtt_md is not None
            else ""
        )
        lines.append(
            f"- **Atmospheric Dispersion & AO188 ADC**: Maunakea `z = {_ac.get('zenith_deg', 0.0):.1f} deg`, "
            f"`PA = {_ac.get('disp_pa_deg', 0.0):.1f} deg` (`{_ac.get('imr_mode', 'pupil_track')}`), "
            f"{_adc_st_s} -> H-band `{_h_pre:.1f} -> {_h_res:.2f} mas`, "
            f"Vis `{_v_pre:.1f} -> {_v_res:.1f} mas`; {_ct_s}{_vtt_s}"
        )
    pet_md = s.get("petal_ctrl")
    if isinstance(pet_md, dict) and pet_md.get("enabled"):
        _pw = pet_md.get("waves_enws") or [0, 0, 0, 0]
        _pcm = pet_md.get("calib_meta") or {}
        lines.append(
            f"- **Stage-1 Passive Petal-Unwrap Control**: JIT `petal-1` (`aol1_imWFS2` -> `dm01disp06`, "
            f"`use_sign={int(pet_md.get('use_sign', 1))}`, `alpha={float(pet_md.get('alpha', 0.0008)):.4g}`, "
            f"`p_eq={float(_pcm.get('p_eq_um', 1.2054)):.4f} um` OPD) -> "
            f"**`{int(pet_md.get('n_jumps', 0))}` jumps** "
            f"(`{int(pet_md.get('n_aborts', 0))}` aborts, `{int(pet_md.get('n_rollbacks', 0))}` rollbacks), "
            f"final waves `(E,N,W,S)=({int(_pw[0]):+d},{int(_pw[1]):+d},{int(_pw[2]):+d},{int(_pw[3]):+d})`"
        )
    _sens_by_id = {sn["id"]: sn for sn in (chrom or {}).get("sensors", [])}
    _nch_nir_wfs = int((_sens_by_id.get("wfs_nir") or {}).get("eff_nlam", 5))
    _nch_vis_wfs = int((_sens_by_id.get("wfs_vis") or {}).get("eff_nlam", 5))
    _nch_vis_cam = int((_sens_by_id.get("vis_final") or {}).get("eff_nlam", 7))
    _nch_nir_cam = int((_sens_by_id.get("nir_final") or {}).get("eff_nlam", 5))
    _nch_lowfs = int((_sens_by_id.get("wfs_lowfs") or {}).get("eff_nlam", 5))
    lines.extend([
        f"- **Internal Optical-Bench Clock**: **`{int_khz:.1f} kHz` "
        f"(`dt = {int_dt_ms:.3f} ms = {int_dt_us:.0f} us`), i.e., "
        f"`{ov_k}` sub-samples per `{outer_dt_ms:.2f} ms` (`{outer_khz:.1f} kHz`) outer tick**",
        f"- **Integration**: `{sa.get('physical_time_s', 0):.2f} s` physical "
        f"(`{n_outer_ticks}` outer ticks @ `{outer_khz:.1f} kHz` = "
        f"`{n_sub_ticks}` internal sub-ticks @ `{int_khz:.1f} kHz`, "
        f"`{sa.get('wall_elapsed_s', 0):.2f} s` wall-clock)",
        f"- **Stage 1 (AO3k)**: `{l1.get('dm_grid', '64x64')}` DM (D="
        f"{l1.get('dm_pupil_diam_act', 60)}), `{l1.get('wfs_detector', '160x160')}` "
        f"polychromatic J-band PyWFS (`1.22 um, 20% BW, N={_nch_nir_wfs}ch, /{2*ov_k} sub-ticks`), "
        f"`{l1.get('n_cm_modes', 0)}` CM modes",
        f"- **Stage 2 (SCExAO)**: `{l2.get('dm_grid', '50x50')}` DM (D="
        f"{l2.get('dm_pupil_diam_act', 46)}), `{l2.get('wfs_detector', '120x120')}` "
        f"polychromatic Vis PyWFS (`0.75 um, 20% BW, N={_nch_vis_wfs}ch, /{ov_k} sub-ticks`), "
        f"`{l2.get('n_cm_modes', 0)}` CM modes",
    ])
    if l3:
        st3_mode = "Closed-loop" if l3.get("enabled", True) else "Open-loop"
        lines.append(
            f"- **Stage 3 (Reflective-Lyot LLOWFS)**: {st3_mode} `{l3.get('n_cm_modes', 14)}` "
            f"Zernike modes (`Z2..Z15`) on `dm02disp04` with real-time `zpo-2` zero-point offset "
            f"into Stage-2 PyWFS, driven by `{l3.get('wfs_detector', '64x64')}` H-band "
            f"defocused (`200 nm` Z4) Lyot-stop reflection camera @ `500 Hz`"
        )
    pc_md = s.get("predictive_control")
    if isinstance(pc_md, dict) and pc_md.get("enabled"):
        p_mode_m = str(pc_md.get("pf_mode", "ar")).lower()
        p_blk_m = int(pc_md.get("pf_blocksize", 128))
        p_o = int(pc_md.get("pf_order", 8))
        p_mx = float(pc_md.get("pf_mix", 0.90))
        ps1 = pc_md.get("stage1", {})
        ps2 = pc_md.get("stage2", {})
        if p_mode_m == "eof":
            lines.append(
                f"- **PSOL Predictive Control (`Block-EOF(B={p_blk_m}, P={p_o})`, "
                "`mkEOFPF` + `applyEOFPF` + `mfilt`)**: Online 3D cross-mode transition tensor "
                f"predictors (`mix = {p_mx:.2f}`) driven by `testOL`-calibrated "
                "pseudo-open-loop telemetry (`Stage 1`: lag "
                f"`{ps1.get('pflatency_fr', 0):.2f} fr`, "
                f"`-{ps1.get('var_red_pct', 0):.1f}%` lag variance, "
                f"`{ps1.get('offdiag_frac', 0)*100:.1f}%` off-diag; `Stage 2`: lag "
                f"`{ps2.get('pflatency_fr', 0):.2f} fr`, `-{ps2.get('var_red_pct', 0):.1f}%` lag "
                f"variance, `{ps2.get('offdiag_frac', 0)*100:.1f}%` off-diag; `0` RT timeouts)"
            )
        else:
            lines.append(
                f"- **PSOL Predictive Control (`mkARPF` + `applyARPF` + `mfilt`)**: Online "
                f"regularized `AR({p_o})` modal predictors (`mix = {p_mx:.2f}`) driven by "
                f"`testOL`-calibrated pseudo-open-loop telemetry (`Stage 1`: lag "
                f"`{ps1.get('pflatency_fr', 0):.2f} fr`, `-{ps1.get('var_red_pct', 0):.1f}%` lag "
                f"variance; `Stage 2`: lag `{ps2.get('pflatency_fr', 0):.2f} fr`, "
                f"`-{ps2.get('var_red_pct', 0):.1f}%` lag variance; `0` real-time timeouts)"
            )
    c2d_md = s.get("calib_2wfs1dm")
    if isinstance(c2d_md, dict) and c2d_md.get("enabled"):
        w_o = int(c2d_md.get("whiten_order", 4))
        lines.append(
            f"- **Two-WFS + Inter-Stage DM Calibration (`mlt.calib2wfs1dm` / `mlt.sysid`)**: "
            f"Probe-free calibration of `B = Mab A + Mdb D + b0` and virtual upstream "
            f"`A = Mba B - Mda_virt D + a0` on `{int(c2d_md.get('nframes', 0))}` aligned frames "
            f"using shared `AR({w_o})` whitening `W(z)` (`eta_D`: "
            f"`{float(c2d_md.get('eta_d_raw_med', 0)):.3f}` -> "
            f"`{float(c2d_md.get('eta_d_white_med', 0)):.3f}`, "
            f"`diag(Mdb)` = `{float(c2d_md.get('mdb_diag_med', 0)):.3f}`, "
            f"virtual `A` held-out `R^2` = `{float(c2d_md.get('r2_a_raw_med', 0)):.3f}`)"
        )
    fft_md = s.get("pywfsfft")
    if isinstance(fft_md, dict) and fft_md.get("enabled"):
        _hs_names = {0: "Cold TURBO", 1: "PSOL-DM RTI", 2: "EOF-Guided RTI", 3: "Temporal RTI"}
        _hs_lbl = _hs_names.get(int(fft_md.get("fft_hotstart", 0)), str(fft_md.get("fft_hotstart")))
        _reg_mode = int(fft_md.get("fft_reg_mode", 0))
        _reg_lbl = (
            f"R_null `lam_null={fft_md.get('fft_lam_null', 0.35)}`"
            if _reg_mode == 1
            else f"`lam_lap={fft_md.get('fft_lap1')}/{fft_md.get('fft_lap2')}`"
        )
        _f_parts = []
        for _sk, _tag in (("stage1", "Stg1"), ("stage2", "Stg2")):
            _fs = fft_md.get(_sk)
            if isinstance(_fs, dict) and int(_fs.get("nframes", 0)) > 0:
                _rg_str = (
                    f", `recgain={float(_fs['recgain_med']):.3f}`"
                    if _reg_mode == 1 and "recgain_med" in _fs
                    else ""
                )
                _f_parts.append(
                    f"{_tag}: `chi2={float(_fs.get('chi2', 0.0)):.2f}`, "
                    f"`cohSR={float(_fs.get('coh_sr', 1.0)):.3f}`{_rg_str}, "
                    f"`cold={float(_fs.get('sci_cold_pct', 0.0)):.1f}%`, "
                    f"`dt={float(_fs.get('dt_us', 0.0)):.0f} us`"
                )
        if _f_parts:
            lines.append(
                f"- **Nonlinear Fourier PyWFS Reconstructor (`Cal-FFT-GN`, `cacao-fpsexec-pywfsfft`)**: "
                f"{_hs_lbl} (`{int(fft_md.get('fft_threads', 6))}` AVX-512 threads, "
                f"{_reg_lbl}, "
                f"joint coherent+incoherent halo `alpha_ema={fft_md.get('fft_alpha_ema', 0.04)}`): "
                f"{' | '.join(_f_parts)} ([pywfsfft_stats.json](pywfsfft_stats.json))"
            )
    pyr_md = s.get("pyrwfs_telemetry")
    if isinstance(pyr_md, dict) and pyr_md.get("stages"):
        p_parts = []
        for _sk, _tag in (("stage1", "Stg1"), ("stage2", "Stg2")):
            _sd = pyr_md["stages"].get(_sk)
            if isinstance(_sd, dict):
                _fl = _sd.get("flux") or {}
                _al = _sd.get("alignment") or {}
                p_parts.append(
                    f"{_tag}: `f_pup={float(_fl.get('f_pup_mean', 0.0))*100:.1f}%` "
                    f"(`df_pup={float(_fl.get('df_pup_mean', 0.0))*100:+.2f}%`, "
                    f"`|dx,dy|<={max(float(_al.get('pup_dx_max_abs', 0.0)), float(_al.get('pup_dy_max_abs', 0.0))):.2f} pix`)"
                )
        if p_parts:
            lines.append(
                f"- **Pyramid WFS Live Telemetry (`cacao-fpsexec-pyrwfstlm`)**: "
                f"{' | '.join(p_parts)} — see dedicated [Pyramid WFS](pyrwfs.html) sub-page "
                f"and [pyrwfs_tlm_summary.json](pyrwfs_tlm_summary.json)"
            )
    wl_md = s.get("windlayers")
    if isinstance(wl_md, dict) and wl_md.get("enabled"):
        _wmov = [l for l in (wl_md.get("layers") or []) if not l.get("is_static")]
        _wtop = ", ".join(
            f"{float(l['speed_mps']):.1f} m/s @ {float(l['dir_deg']):.0f} deg"
            + (f" (z={float(l['z_m'])/1000.0:.1f} km)" if l.get("z_m") is not None else "")
            for l in _wmov[:4]
        )
        _wsw = wl_md.get("snapshot_window") if isinstance(wl_md.get("snapshot_window"), dict) else {}
        _wtv = bool(wl_md.get("is_time_varying"))
        _wctx = ""
        if _wtv and _wsw:
            _rid = str(_wsw.get("regime_id") or "")
            _t0 = float(_wsw.get("t_start_s") or 0.0)
            _t1 = float(_wsw.get("t_end_s") or 0.0)
            _tavg = float(wl_md.get("tavg_s") or _wsw.get("tavg_s") or 0.0)
            _wctx = f"end-of-run `{_rid}` rolling window `t={_t0:.1f}-{_t1:.1f} s` (`tavg={_tavg:.1f} s`), "
            _evo = wl_md.get("evolution") if isinstance(wl_md.get("evolution"), dict) else {}
            _tm = _evo.get("tracking_metrics") if isinstance(_evo.get("tracking_metrics"), dict) else {}
            if _tm.get("bulk_dv_mean_mps") is not None:
                _wctx += f"live tracking mean `|dv_bulk|={float(_tm['bulk_dv_mean_mps']):.2f} m/s`, "
        lines.append(
            f"- **Atmospheric Wind Layers Reconstruction (`milk-fpsexec-mlt-windlayers`)**: "
            f"`{int(wl_md.get('n_moving_layers', len(_wmov)))}` moving layers "
            f"(`{int(wl_md.get('n_matched_gt', 0))}` matched realized truth; "
            f"{_wctx}`{wl_md.get('atmturb_fresnel_label', '')}`, `D_pix={float(wl_md.get('diampix', 0.0)):.1f}`, "
            f"`bg={float(wl_md.get('bg_adu', 0.0)):.1f} ADU`): {_wtop or 'none'} — "
            f"see [Wind Layers Reconstruction](pyrwfs.html#wind-layers-reconstruction) "
            f"and [windlayers_summary.json](windlayers_summary.json)"
        )
    if coro_m:
        if str(coro_m.get("coro_type", "")) == "cone_pedestal":
            _fpm_short = (
                f"`D={coro_m.get('fpm_diam_um', 170.0):.0f} um` "
                f"{coro_m.get('fpm_mat', 'IP-S')} cone-on-pedestal FPM "
                f"(`{coro_m['spot_radius_ld']:.2f} l/D`)"
            )
        else:
            _fpm_short = f"`{coro_m.get('spot_radius_ld', 3.0):.1f} l/D` spot"
        coro_cam_note = (
            f", plus post-Lyot H-band coronagraphic dark-hole camera (`nir_coro`, {_fpm_short})"
        )
    else:
        coro_cam_note = ""
    lines.extend(
        [
            "- **Science Cameras**: Polychromatic Soummer-MFT PSFs in Visible I-band "
            f"(`0.75 um, 15% BW, N={_nch_vis_cam}ch`) & Near-IR H-band "
            f"(`1.65 um, 18% BW, N={_nch_nir_cam}ch`) with "
            f"focal `lambda/D` scaling{coro_cam_note}",
            "",
            "> Companion systems & optimization report: [COMPUTE_REPORT.md](COMPUTE_REPORT.md) "
            "| GitHub repos & CLI/AI reproduction recipe: "
            "[Reproducibility & GitHub Provenance](#reproducibility-github-provenance)",
        ]
    )

    schem_png = os.path.join(out_dir, "cacaosim_gui_schematic.png")
    has_extra_gui = any(
        os.path.isfile(os.path.join(out_dir, fn))
        for fn in (
            "cacaosim_gui_builder.png",
            "cacaosim_gui_tables.png",
            "cacaosim_gui_status.png",
        )
    )
    if os.path.isfile(schem_png) or bench_filename:
        lines.extend(["", "## Optical Bench & Hardware Configuration (`cacaosim-CTRL`)", ""])
        if bench_filename and os.path.isfile(os.path.join(out_dir, bench_filename)):
            nwf_v = tel.get("nwf", 256)
            diam_v = tel.get("diameter_m", 7.95)
            cobs_pct = tel.get("cobs", 0.307) * 100.0
            pscale_v = tel.get("pupil_scale_m_pix", diam_v / 240.0)
            lines.append(
                f"- **Declarative Bench**: [{bench_filename}]({bench_filename}) "
                f"(`{nwf_v}x{nwf_v}` grid, `D = {diam_v:.2f} m`, "
                f"`cobs = {cobs_pct:.1f}%`, `tput_tel = {tput_top:.0f}%`, "
                f"`{pscale_v:.4f} m/pix`, `{outer_khz:.1f} kHz` outer `x{ov_k}` = "
                f"`{int_khz:.1f} kHz` / `{int_dt_us:.0f} us` internal)"
            )
        if coro_m:
            if str(coro_m.get("coro_type", "")) == "cone_pedestal":
                _coro_relay_str = (
                    f"`D={coro_m.get('fpm_diam_um', 170.0):.0f} um` "
                    f"{coro_m.get('fpm_mat', 'IP-S')} cone-on-pedestal coronagraph "
                    f"(`{coro_m['spot_radius_ld']:.2f} l/D`)"
                )
            else:
                _coro_relay_str = (
                    f"`{coro_m.get('spot_radius_ld', 3.0):.1f} l/D` Lyot coronagraph"
                )
            h_arm_desc = (
                f"H-band science beam (`b_nir_sci`) -> unocculted `nir_final` monitor + "
                f"{_coro_relay_str} (`T` -> `nir_coro`; `Lyot R` -> `200 nm` Z4 defocus -> "
                "`64x64` `wfs_lowfs` @ `500 Hz`)"
            )
        else:
            h_arm_desc = "`1.65 um` H-band camera"
        _adc_relay = ""
        if chrom and chrom.get("adcs"):
            _a0 = chrom["adcs"][0]
            _adc_relay = (
                f" -> AO188 ADC (`{_a0['id']}`, `{_a0['mode']}`/`{_a0['opt_band']}` -> "
                f"`{_a0['out_beam']}`)"
            )
        _has_vis_ttm = any(
            d.get("kind") == "ttm" and "vis" in str(d.get("id", "")).lower()
            for d in ((chrom or {}).get("timing") or {}).get("dms", [])
        )
        _vis_ttm_relay = "Vis PyWFS TTM (`dm_vis_pyrwfs_tt`) -> " if _has_vis_ttm else ""
        lines.append(
            f"- **Optical Relay**: Entrance pupil (`b_pup`){_adc_relay} -> Stage-1 AO3k "
            f"`{l1.get('dm_grid', '64x64')}` DM (`dm01disp`) -> `1.22 um` J-band dichroic "
            f"(`R` -> `{l1.get('wfs_detector', '160x160')}` NIR PyWFS @ `1 kHz`; `T` -> Stage-2) "
            f"-> Stage-2 SCExAO `{l2.get('dm_grid', '50x50')}` DM (`dm02disp`) -> `1.00 um` LP "
            f"dichroic (`T` -> {h_arm_desc}; `R` -> `90/10` Vis splitter -> {_vis_ttm_relay}"
            f"`{l2.get('wfs_detector', '120x120')}` Vis PyWFS @ `2 kHz` + `0.75 um` Vis camera)"
        )
        if has_extra_gui:
            lines.append(
                "- **Interactive Simulator Views**: Builder inspector, hardware audit tables, "
                "and live SHM telemetry in "
                "[Hardware Simulator GUI (`cacaosim-CTRL`)](#hardware-simulator-gui-cacaosim-ctrl)"
            )
        if os.path.isfile(schem_png):
            lines.extend(
                [
                    "",
                    "![cacaosim-CTRL 2D Optical Bench Schematic, Entrance Pupil & "
                    "32-Bin Polychromatic Spectra (F3:SCHEMATIC)](cacaosim_gui_schematic.png)",
                ]
            )

    dms_t = tinfo.get("dms", [])
    dm1_t = next((d for d in dms_t if d["id"] == "ao3k"), dms_t[0] if dms_t else None)
    dm2_t = next((d for d in dms_t if d["id"] == "scexao"), dms_t[1] if len(dms_t) > 1 else None)
    dm1_note = (
        f"delay `{dm1_t['delay_us']:.0f} us` (`{dm1_t['delay_subticks']:.0f}` sub-ticks), "
        f"RC `tau = {dm1_t['tau_us']:.0f} us`"
        if dm1_t
        else f"stepped every `{int_dt_us:.0f} us` sub-tick"
    )
    dm2_note = (
        f"delay `{dm2_t['delay_us']:.0f} us` (`{dm2_t['delay_subticks']:.0f}` sub-ticks), "
        f"RC `tau = {dm2_t['tau_us']:.0f} us`"
        if dm2_t
        else f"stepped every `{int_dt_us:.0f} us` sub-tick"
    )
    wf_nfr = (
        int(wm["n_frames"])
        if wm and "n_frames" in wm
        else int(sa.get("physical_time_s", 10) * outer_hz)
    )
    n_sci_cams = 7 if coro_m else 6
    lines.extend(
        [
            "",
            f"### Internal Multi-Rate Timing & Sub-Stepping "
            f"(`{int_khz:.1f} kHz` / `{int_dt_us:.0f} us`)",
            "",
            f"> **Internal Timing Architecture**: The fused GPU optical bench (`csim_htsim`) "
            f"ran at **`{int_khz:.1f} kHz` (`dt = {int_dt_ms:.3f} ms = {int_dt_us:.0f} us`)**, "
            f"i.e., **`{ov_k}` sub-samples per `{outer_dt_ms:.2f} ms` "
            f"(`{outer_khz:.1f} kHz`) outer tick** (`master_hz = {outer_hz:.0f}`, "
            f"`oversample = {ov_k}`).",
            "",
            "| Component | Physical Rate | Sub-Tick Cadence | Sub-Step Integration & Physics |",
            "| :--- | :--- | :---: | :--- |",
            f"| **Internal Bench Clock (`htsim`)** | `{int_khz:.1f} kHz` (`{int_dt_ms:.3f} ms`) | "
            f"`1` (`{int_dt_us:.0f} us`) | `{ov_k}` sub-samples per `{outer_dt_ms:.2f} ms` "
            f"(`{outer_khz:.1f} kHz`) outer tick |",
            f"| **Turbulence (`atmturb` + `htsim`)** | "
            f"`{outer_khz:.1f} kHz` (`{outer_dt_ms:.2f} ms`) | `{1}:{ov_k}` lockstep | "
            f"New screen every `{outer_dt_ms:.2f} ms`, GPU-interpolated across "
            f"`{ov_k}` sub-ticks |",
            f"| **Stage-1 DM (`dm.ao3k`)** | `{int_khz:.1f} kHz` (`{int_dt_us:.0f} us`) | "
            f"every sub-tick | Servo & FIFO stepped at `{int_khz:.1f} kHz`: {dm1_note} |",
            f"| **Stage-2 DM (`dm.scexao`)** | `{int_khz:.1f} kHz` (`{int_dt_us:.0f} us`) | "
            f"every sub-tick | Servo & FIFO stepped at `{int_khz:.1f} kHz`: {dm2_note} |",
            f"| **Stage-2 Vis PyWFS (`wfs_vis`)** | `2.0 kHz` (`0.50 ms`) | "
            f"`2000 (/{ov_k})` | Propagated every sub-tick (`stride = 1`): `{ov_k}` sub-samples "
            f"`x {_nch_vis_wfs}ch x 16` pts |",
            f"| **Stage-1 NIR PyWFS (`wfs_nir`)** | `1.0 kHz` (`1.00 ms`) | "
            f"`1000 (/{2*ov_k})` | Propagated every sub-tick (`stride = 1`): "
            f"`{2*ov_k}` sub-samples `x {_nch_nir_wfs}ch x 16` pts |",
        ]
    )
    if coro_m:
        lines.append(
            f"| **Stage-3 Lyot LLOWFS (`wfs_lowfs`)** | `500 Hz` (`2.00 ms`) | "
            f"`500 (/{4*ov_k})` | Defocused (`200 nm` Z4) Lyot-stop reflection camera: "
            f"`{4*ov_k}` sub-samples `x {_nch_lowfs}ch` |"
        )
    lines.extend(
        [
            f"| **Science Cameras (`fpcam.*`, {n_sci_cams}x)** | `100 Hz` (`10.0 ms`) | "
            f"`100 (/{20*ov_k})` | `stride = {ov_k}` (staggered `0..{ov_k-1}`): `20` evals "
            f"(`{outer_khz:.1f} kHz`) `x {_nch_nir_cam}/{_nch_vis_cam}ch` / frame |",
            f"| **Wavefront OPD Stats (`wfstat`)** | "
            f"`{outer_khz:.1f} kHz` (`{outer_dt_ms:.2f} ms`) | every `{ov_k}` sub-ticks | "
            f"Sampled once per `{outer_dt_ms:.2f} ms` outer tick "
            f"(`{wf_nfr}` frames in `{sa.get('physical_time_s', 10):.1f} s`) |",
        ]
    )

    if chrom and chrom.get("sensors"):
        lines.extend(
            [
                "",
                "## Polychromatic Passbands, Sub-Band Sampling & Flux Scaling",
                "",
                "| Sensor (`out_cam`) | Beam | Bandpass [um] (`dL/L0`) | Slices `N` | "
                "Sub-Band `lambda_c` [um] (`w_c`) | Focal `L0/Lc` Scale | "
                "Rate [Hz] (/Sub) | Flux [ph/fr] |",
                "| :--- | :--- | :---: | ---: | :--- | :---: | :---: | ---: |",
            ]
        )
        for sn in chrom["sensors"]:
            ch_desc = ", ".join(
                f"{lc:.3f} ({w * 100:.0f}%)"
                for lc, w in zip(sn["chan_lam_um"], sn["chan_weight"])
            )
            fsc = sn["focal_scale_lam0_over_lam"]
            sc_desc = (
                f"{fsc[0]:.3f}x"
                if len(fsc) == 1
                else f"{min(fsc):.3f}..{max(fsc):.3f}x"
            )
            nsub_s = int(sn.get("navg_subticks", max(1, round(int_hz / max(sn["rate_hz"], 0.1)))))
            rate_desc = f"{sn['rate_hz']:.0f} (/{nsub_s})"
            lines.append(
                f"| `{sn['id']}` (`{sn['out_cam']}`) | `{sn['in_beam']}` | "
                f"{sn['lambda_min_um']:.3f}-{sn['lambda_max_um']:.3f} "
                f"(`{sn['bw_frac']*100:.0f}%`) | {sn['eff_nlam']} | {ch_desc} | "
                f"{sc_desc} | {rate_desc} | {sn['flux_ph_per_frame']:.2e} |"
            )
        chrom_png = os.path.join(out_dir, "chromatic_passbands_2x1.png")
        if os.path.isfile(chrom_png):
            lines.extend(
                [
                    "",
                    "![Optical Bench 32-Bin Spectra & Polychromatic Sensor Sub-Band "
                    "Sampling (2x1)](chromatic_passbands_2x1.png)",
                ]
            )

    if isinstance(adc_md, dict) and adc_md.get("config"):
        _ac = adc_md["config"]
        _as = adc_md.get("state", {})
        _ab = adc_md.get("bands", {})
        _ash = adc_md.get("chrom_shear", {})
        lines.extend(
            [
                "",
                "## Atmospheric Dispersion, Chromatic Turbulence & AO188 ADC",
                "",
                "> Calibrated against Subaru AO188 ADC Specification Document (S. Egner, 17 April 2009) "
                "using Ciddor (1996) Maunakea moist-air refractivity and spherical-atmosphere refraction.",
                "",
                "| Parameter | Value | Notes |",
                "| :--- | :--- | :--- |",
                f"| **Zenith Angle / Dispersion PA** | `z = {_ac.get('zenith_deg', 0.0):.2f} deg`, "
                f"`PA = {_ac.get('disp_pa_deg', 0.0):.2f} deg` | IMR `{_ac.get('imr_mode', 'pupil_track')}`, "
                f"drift `{_ac.get('parallactic_rate_dps', 0.0):+.4f} deg/s` |",
                f"| **Maunakea Atmosphere** | `P = {_ac.get('pressure_hpa', 615.0):.1f} hPa`, "
                f"`T = {_ac.get('temp_c', 2.0):.1f} C`, `RH = {_ac.get('rh_pct', 20.0):.0f}%` | "
                f"Altitude `{_ac.get('site_alt_m', 4205.0):.0f} m`, ref `{_ac.get('ref_lam_um', 1.65):.2f} um` |",
                f"| **AO188 ADC Preset / Mode** | `{_ac.get('preset', 'ao188')}` / "
                f"`{_ac.get('mode', 'lut')}` (opt `{_ac.get('opt_band', 'whole')}`) | "
                f"{'Deployed' if _ac.get('deployed') else 'RETRACTED'} "
                f"(Tput `{_ac.get('tput_base', 0.96)*100:.0f}%`, mech `{_ac.get('mech', 'ideal')}`) |",
                f"| **Prism Angles (`th1`, `th2`, `psi`)** | "
                f"`{_as.get('theta1_deg', 0.0):+.2f} deg`, `{_as.get('theta2_deg', 0.0):+.2f} deg`, "
                f"`psi = {_as.get('psi_deg', 0.0):.2f} deg` | "
                f"LUT err: scale `{_ac.get('lut_scale_err', 0.0)*100:+.1f}%`, "
                f"PA `{_ac.get('lut_pa_err_deg', 0.0):+.2f} deg` |",
                f"| **Chromatic Turbulence Shear** | "
                f"`{'ON' if _ash.get('enabled') else 'OFF'}` (`{_ash.get('lambdas_um', '0.65,0.75,1.22,1.65,1.85')} um`) | "
                f"0.75 vs 1.65 um ray shear: `Cn2`-weighted `{_ash.get('cn2_weighted_shear_cm', 0.0):.2f} cm`, "
                f"16 km layer `{_ash.get('max_layer_shear_cm', 0.0):.2f} cm` |",
            ]
        )
        _vtt_tbl = adc_md.get("vis_pyrwfs_ttm") if isinstance(adc_md.get("vis_pyrwfs_ttm"), dict) else None
        if _vtt_tbl is not None:
            lines.append(
                f"| **Vis PyWFS Tip-Tilt Mount** | `{_vtt_tbl.get('mode', 'closed')}` "
                f"(`g = {float(_vtt_tbl.get('gain', 0.0)):.3f}`) | "
                f"TTM `({float(_vtt_tbl.get('cmd_x_mas', 0.0)):+.2f}, {float(_vtt_tbl.get('cmd_y_mas', 0.0)):+.2f}) mas` "
                f"(`|cmd| = {float(_vtt_tbl.get('cmd_tot_mas', 0.0)):.2f} mas`), "
                f"res `dm02disp04` TT `({float(_vtt_tbl.get('res_dm02_tt_x_mas', 0.0)):+.2f}, "
                f"{float(_vtt_tbl.get('res_dm02_tt_y_mas', 0.0)):+.2f}) mas` |"
            )
        lines.extend(
            [
                "",
                "| Band / Metric | Pre-ADC Sky [mas] (`l/D`) | Post-ADC Residual [mas] (`l/D`) | Suppression |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for _bk in ("vis", "j", "h", "k", "broadband", "vis_to_h"):
            _br = _ab.get(_bk)
            if not _br:
                continue
            _sup_s = (
                f"`{_br['suppression_factor']:.1f}x`"
                if _br["suppression_factor"] < 9000.0
                else "`>1000x`"
            )
            lines.append(
                f"| {_br['label']} | `{_br['atm_mas']:.2f}` (`{_br['atm_ld']:.2f}`) | "
                f"`{_br['res_mas']:.2f}` (`{_br['res_ld']:.2f}`) | {_sup_s} |"
            )
        adc_png = os.path.join(out_dir, "adc_dispersion_summary.png")
        if os.path.isfile(adc_png):
            lines.extend(
                [
                    "",
                    "![Atmospheric Dispersion, Chromatic Shear & AO188 ADC Residual Summary (1x3)]"
                    "(adc_dispersion_summary.png)",
                ]
            )

    lines.extend(
        [
            "",
            "## Long-Exposure PSF Summary",
            "",
            "| Band | Stage | Strehl Peak | FWHM [mas] | FWHM [l/D] | EE(1.22 l/D) | r50 [mas] |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bkey, bcfg in BANDS.items():
        bm = pm.get(bkey, {})
        for skey, slabel in STAGES:
            m = bm.get(skey)
            if not m:
                continue
            lines.append(
                f"| {bcfg['label']} | {slabel} | {m['strehl_peak']*100:.2f}% | "
                f"{m['fwhm_mas']:.2f} | {m['fwhm_ld']:.2f} | {m['ee_1p22ld']*100:.1f}% | "
                f"{m['ee50_radius_mas']:.1f} |"
            )

    exp_md = sa.get("expected_fwhm_mas")
    if not isinstance(exp_md, dict) or "vis" not in exp_md or "nir" not in exp_md:
        exp_calc = compute_expected_seeing_fwhm(
            seeing_md, tel_diam_m=diam_top, cobs=cobs_top / 100.0
        )
        exp_md = exp_calc["bands"]
    vis_vk_m = float(exp_md["vis"]["vk_mas"])
    vis_k_m = float(exp_md["vis"]["kolm_mas"])
    nir_vk_m = float(exp_md["nir"]["vk_mas"])
    nir_k_m = float(exp_md["nir"]["kolm_mas"])
    lines.extend(
        [
            "",
            f"> **FWHM Estimator & Outer-Scale Note**: Diffraction-limited and AO-corrected core "
            f"FWHMs use `8x` Fourier (sinc) upsampling around the peak; seeing-limited "
            f"uncorrected FWHMs use a 2D Moffat fit to avoid single-pixel speckle bias. "
            f"`milkatmturb` solves the `(r0, L0)` pair (`r0 = {r0_md_m*100:.1f} cm` at `0.50 um` "
            f"for 7-layer Maunakea `{l0_short_md}`, `L0_eff = {l0_eff_md:.0f} m`) so that the "
            f"long-exposure atmospheric FWHM at `0.50 um` equals `{seeing_md:.2f}\"` exactly; "
            f"at the science bands, the theoretical infinite-exposure open-loop FWHM is "
            f"`{vis_vk_m:.0f} mas` at `0.75 um` (`{vis_k_m:.0f} mas` pure Kolmogorov) and "
            f"`{nir_vk_m:.0f} mas` at `1.65 um` (`{nir_k_m:.0f} mas` pure Kolmogorov); finite "
            f"`{sa.get('physical_time_s', 10):.1f} s` averaging further narrows the measured "
            f"FWHM slightly.",
        ]
    )

    if coro_m:
        ly_s = coro_m["lyot_stop"]
        lo_s = coro_m["llowfs"]
        cl_c = coro_m["closed_loop"]
        dl_c = coro_m["dl"]
        lo_ctrl_txt = (
            f"**LOOP CLOSED**, controlling `{lo_s['n_zernike_modes']}` Zernike modes "
            f"(`Z2..Z15`) on `dm02disp04` (`aol3_dmC` stroke RMS = "
            f"`{lo_s['dm3_stroke_rms_nm']:.1f} nm`) with real-time Stage-2 zero-point "
            f"offset (`aol2_wfszpo` RMS = `{lo_s['stg2_zpo_wfs_rms']*1e4:.2f}e-4`)"
            if lo_s.get("enabled_closed_loop", True)
            else f"**LOOP OPEN (`--no-lowfs`)**, passive `500 Hz` telemetry only "
            f"(`aol3_dmC` = `0.0 nm`, `aol2_wfszpo` = `0.0`)"
        )
        is_cone_md = str(coro_m.get("coro_type", "")) == "cone_pedestal"
        if is_cone_md:
            fpm_desc_md = (
                f"transparent {coro_m.get('fpm_mat', 'IP-S')} cone-on-pedestal FPM "
                f"(`D = {coro_m.get('fpm_diam_um', 170.0):.0f} um`, "
                f"`h = {coro_m.get('fpm_cone_h_um', 7.37):.2f} + "
                f"{coro_m.get('fpm_ped_h_um', 6.0):.1f} um` @ `f/{coro_m.get('fpm_f_num', 28.33):.2f}`, "
                f"radius **`{coro_m['spot_radius_ld']:.2f} l/D` (`{coro_m['spot_iwa_mas']:.1f} mas`)**)"
            )
            fpm_loss_row = (
                f"Diffracted Beyond Reflective Lyot Stop (`D_stop = "
                f"{coro_m.get('lowfs_pup_diam', 2.2222):.2f} D_pup`) + Polymer Loss"
            )
        else:
            fpm_desc_md = (
                f"circular occulting spot of radius **`{coro_m['spot_radius_ld']:.1f} l/D` "
                f"(`{coro_m['spot_iwa_mas']:.1f} mas`)**"
            )
            fpm_loss_row = f"Absorbed by `{coro_m['spot_radius_ld']:.1f} l/D` Focal Spot"
        lines.extend(
            [
                "",
                "## Lyot Coronagraph & Reflective-Lyot LLOWFS Performance",
                "",
                f"- **Coronagraph Masking (`coro_nir`)**: Polychromatic H-band "
                f"(`{coro_m['lambda_um']:.2f} um`, `{coro_m['bw_frac']*100:.0f}%` BW, "
                f"`N={coro_m['nlambda']}ch`) {fpm_desc_md} "
                f"paired with an undersized Subaru V-spider Lyot stop (`outer = "
                f"{ly_s['outer']:.2f}`, `obs = {ly_s['obs']:.2f}`, `spider_w = "
                f"{ly_s['spider_w']:.3f}`): clear-pupil intensity throughput "
                f"**`T_Lyot = {ly_s['intensity_throughput']*100:.1f}%`**, off-axis planet PSF "
                f"peak factor **`eta_peak = {ly_s['planet_peak_throughput']*100:.1f}%`**",
                f"- **Reflective-Lyot Defocused LLOWFS (`wfs_lowfs` + `aol3`)**: Light rejected "
                f"by the Lyot stop (`lowfs_mode = \"{coro_m['lowfs_mode']}\"`, `r = "
                f"{coro_m['lowfs_refl']:.2f}`) passes through **`+{lo_s['defocus_nm']:.0f} nm` "
                f"RMS Z4 defocus** onto a `{lo_s['detector']}` detector @ "
                f"`{lo_s['rate_hz']:.0f} Hz` (`{lo_s['flux_ph_per_frame']:.2e} e-/fr`): "
                f"{lo_ctrl_txt}",
                f"- **Integrated Starlight Suppression**: Total focal-plane leakage reduced to "
                f"**`{cl_c['total_leakage_frac']*100:.2f}%`** closed-loop "
                f"(`{dl_c['total_leakage_frac']*100:.3f}%` diffraction-limited); mean planet "
                f"contrast **`{cl_c['mean_planet_contrast_3_10ld']:.2e}`** (`3..10 l/D`) and "
                f"**`{cl_c['mean_planet_contrast_5_20ld']:.2e}`** (`5..20 l/D`)",
                "",
                "| Separation | Unocc CL PSF | Coro DL Raw | Coro CL Raw | "
                "Coro CL Planet Contrast | Coro CL 5-sigma Speckle | Suppression |",
                "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in coro_m.get("contrast_table", []):
            lines.append(
                f"| `{row['sep_ld']:.0f} l/D` (`{row['sep_mas']:.0f} mas`) | "
                f"`{row['unocc_cl_intensity']:.2e}` | "
                f"`{row['dl_raw_contrast']:.2e}` | "
                f"`{row['cl_raw_contrast']:.2e}` | "
                f"`{row['cl_planet_contrast']:.2e}` | "
                f"`{row['cl_5sigma_planet_contrast']:.2e}` | "
                f"`{row['coro_suppression_factor']:.1f}x` |"
            )

        lbud = coro_m.get("lowfs_light_budget") or {}
        bdl_md = lbud.get("diffraction_limited") or {}
        bcl_md = lbud.get("closed_loop") or {}
        if bdl_md and bcl_md:
            up_md = float(lbud.get("upstream_ao_h_tput", 0.867))
            tp_md = float(lbud.get("tput_tel", 0.20))
            ph_ci = float(lbud.get("hband_coro_input_ph_s", 0.0))
            lo_hz = max(float(lo_s.get("rate_hz", 500.0)), 1.0)
            lines.extend(
                [
                    "",
                    "### Coronagraph & LOWFS Light-Fraction Budget",
                    "",
                    "| Optical Stage / Plane | Coro-In H (`DL` / `CL`) | "
                    "Telescope-Exit H (`DL` / `CL`) | Sky H (`DL` / `CL`) | "
                    "CL Flux @ `500 Hz` |",
                    "| :--- | :---: | :---: | :---: | ---: |",
                ]
            )
            bud_rows = [
                (
                    "Coronagraph Input (`b_nir_sci`)",
                    1.0,
                    1.0,
                    "`ph/fr`",
                    ph_ci / lo_hz,
                ),
                (
                    fpm_loss_row,
                    bdl_md["frac_coro_in_fpm_absorbed"],
                    bcl_md["frac_coro_in_fpm_absorbed"],
                    "`ph/fr`",
                    ph_ci * bcl_md["frac_coro_in_fpm_absorbed"] / lo_hz,
                ),
                (
                    "Incident on Lyot Stop (`coro_pre_lyot`)",
                    bdl_md["frac_coro_in_incident_on_lyot"],
                    bcl_md["frac_coro_in_incident_on_lyot"],
                    "`ph/fr`",
                    ph_ci * bcl_md["frac_coro_in_incident_on_lyot"] / lo_hz,
                ),
                (
                    "Transmitted Past Lyot Stop (`nir_coro`)",
                    bdl_md["frac_coro_in_lyot_transmitted_sci"],
                    bcl_md["frac_coro_in_lyot_transmitted_sci"],
                    "`ph/fr`",
                    ph_ci * bcl_md["frac_coro_in_lyot_transmitted_sci"] / lo_hz,
                ),
                (
                    "Reflected by Lyot Stop (`b_lowfs`)",
                    bdl_md["frac_coro_in_reflected_to_lowfs_beam"],
                    bcl_md["frac_coro_in_reflected_to_lowfs_beam"],
                    "`ph/fr`",
                    ph_ci * bcl_md["frac_coro_in_reflected_to_lowfs_beam"] / lo_hz,
                ),
                (
                    "**Reaching `wfs_lowfs` `64x64` FOV**",
                    bdl_md["frac_coro_in_reaching_lowfs_cam_fov"],
                    bcl_md["frac_coro_in_reaching_lowfs_cam_fov"],
                    "`ph/fr`",
                    bcl_md["lowfs_cam_incident_ph_per_frame"],
                ),
            ]
            for stg_lbl, f_d, f_c, unit_s, flx_c in bud_rows:
                lines.append(
                    f"| {stg_lbl} | `{f_d*100:.2f}%` / **`{f_c*100:.2f}%`** | "
                    f"`{f_d*up_md*100:.2f}%` / **`{f_c*up_md*100:.2f}%`** | "
                    f"`{f_d*up_md*tp_md*100:.2f}%` / **`{f_c*up_md*tp_md*100:.2f}%`** | "
                    f"`{flx_c:.2e}` {unit_s} |"
                )
            ts_md = lbud.get("timeseries")
            if ts_md:
                sc_ci = (
                    bcl_md["frac_coro_in_reaching_lowfs_cam_fov"]
                    / max(bcl_md["frac_coro_in_reflected_to_lowfs_beam"], 1e-9)
                )
                lines.append(
                    f"\n- **`500 Hz` Tracked LOWFS Camera Fraction** "
                    f"([{ts_md['csv_file']}]({ts_md['csv_file']}), "
                    f"`N={ts_md['n_samples']}` samples): "
                    f"**`{ts_md['frac_coro_in_cam_fov_mean']*100:.2f}% +/- "
                    f"{ts_md['frac_coro_in_lowfs_beam_std']*sc_ci*100:.2f}%`** of coro-input "
                    f"H-band light (`P05-P95 = "
                    f"{ts_md['frac_coro_in_lowfs_beam_p05']*sc_ci*100:.2f}%-"
                    f"{ts_md['frac_coro_in_lowfs_beam_p95']*sc_ci*100:.2f}%`), corresponding to "
                    f"**`{ts_md['frac_pup_h_cam_fov_mean']*100:.2f}%`** of telescope-exit H-band "
                    f"light (`{bcl_md['frac_entrance_broadband_reaching_lowfs_cam_fov']*100:.2f}%` "
                    f"of `0.40-2.40 um` entrance-pupil photons; "
                    f"`{bcl_md['lowfs_cam_detected_phe_per_frame']:.2e} e-/fr` @ "
                    f"`QE={lbud['lowfs_qe']*100:.0f}%`)."
                )

        for alt_c, fn_c in (
            (
                "H-Band Focal-Plane PSF Before vs After Lyot Coronagraph (2x3)",
                "coro_before_after_psf.png",
            ),
            (
                "Light Incident on Pupil-Plane Lyot Stop & LOWFS Power Budget (2x3)",
                "coro_lyot_stop_illumination.png",
            ),
            (
                "Subaru Lyot Coronagraph & Reflective-Lyot Defocused LLOWFS Summary (2x3)",
                "coro_lowfs_summary.png",
            ),
        ):
            if os.path.isfile(os.path.join(out_dir, fn_c)):
                lines.extend(["", f"![{alt_c}]({fn_c})"])

    if wm and wm.get("locations"):
        lines.extend(
            [
                "",
                f"## Wavefront OPD Statistics ({wm.get('n_frames', 0)} frames, "
                f"{wm.get('phys_time_recorded_s', 0):.2f} s)",
                "",
                "| Optical Plane | Total RMS [nm] | Mean Map RMS [nm] | Temporal Std RMS [nm] | "
                "Marechal SR (750 nm / 1.65 um) |",
                "| :--- | ---: | ---: | ---: | :---: |",
            ]
        )
        for k in ("raw", "stg1", "final"):
            loc = wm["locations"].get(k)
            if loc:
                lines.append(
                    f"| {loc['label']} | {loc['quad_total_rms_nm']:.1f} | "
                    f"{loc['mean_map_rms_nm']:.1f} | {loc['std_map_rms_nm']:.1f} | "
                    f"{loc['marechal_sr_vis_750nm']*100:.1f}% / "
                    f"{loc['marechal_sr_nir_1650nm']*100:.1f}% |"
                )

    pc_sec = s.get("predictive_control")
    if isinstance(pc_sec, dict) and pc_sec.get("enabled"):
        p_mode_s = str(pc_sec.get("pf_mode", "ar")).lower()
        p_blk_s = int(pc_sec.get("pf_blocksize", 128))
        p_ord_s = int(pc_sec.get("pf_order", 8))
        p_mix_s = float(pc_sec.get("pf_mix", 0.90))
        p_reg_s = float(pc_sec.get("pf_reg", 0.005))
        if p_mode_s == "eof":
            lines.extend(
                [
                    "",
                    f"## PSOL Predictive Control Performance (`Block-EOF(B={p_blk_s}, "
                    f"P={p_ord_s})`, `mkEOFPF` + `applyEOFPF` + `mfilt`)",
                    "",
                    "- **Architecture**: `mfilt` reconstructs per-frame pseudo-open-loop (PSOL) "
                    "modal wavefronts `aolN_modevalOL[t] = WFSfact * modevalWFS[t] - "
                    "modevalDM[t - d]` using fractional lag `d` and optical gain `WFSfact` "
                    "identified in-loop by `mfilt.testOL`. Sliding `aolN_modevalOL_buff` buffers "
                    "feed `cacaopc.mkEOFPF`, which bootstraps via diagonal `AR(16)` before "
                    f"solving per-block 3D cross-mode `VAR({p_ord_s})` transition tensors "
                    f"`PF[out_i, lag_k, in_j]` (`B = {p_blk_s}` modes/block, "
                    f"`reg_damping = {p_reg_s}`). "
                    "`cacaopc.applyEOFPF` evaluates `aolN_modevalPF` in real time via "
                    f"OpenMP + SIMD and synchronizes with `mfilt` (`PF.mixcoeff = {p_mix_s:.2f}` "
                    "weighted by modal `mPFmixfact`).",
                    "",
                    "| Loop Stage | Modes | Rate [Hz] | PSOL Lag [fr / ms] | `WFSfact` | "
                    "Updates (`N_train` / `N_eff`) | OL / ZOH / Pred RMS | In-Win / OOS Var Red. | "
                    "Overfit | Regimes (`K`, `sw`) | Off-Diag | Timeouts |",
                    "| :--- | ---: | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: |",
                ]
            )
            for st_lbl, st_k in (
                ("Stage 1 (`AO3k`)", "stage1"),
                ("Stage 2 (`SCExAO`)", "stage2"),
            ):
                stp = pc_sec.get(st_k, {})
                if not stp:
                    continue
                _eff_s = float(stp.get("eff_samples", 0.0))
                _ns_str = (
                    f"`{stp.get('n_samples', 0)}` / `{_eff_s:.0f}`"
                    if _eff_s > 0.0
                    else f"`{stp.get('n_samples', 0)}`"
                )
                _vr_oos = float(stp.get("var_red_oos_pct", 0.0))
                _ovr = float(stp.get("overfit_ratio", 0.0))
                _vr_str = (
                    f"**`{stp.get('var_red_pct', 0):.1f}%`** / **`{_vr_oos:.1f}%`**"
                    if float(stp.get("rms_pred_oos", 0.0)) > 0.0
                    else f"**`{stp.get('var_red_pct', 0):.1f}%`**"
                )
                _ovr_str = f"`{_ovr:.3f}`" if _ovr > 0.0 else "`-`"
                _rk = int(stp.get("regime_k", 0))
                _rck = int(stp.get("regime_cur_k", -1))
                _sw = int(stp.get("wl_switches", 0))
                _reg_str = (
                    f"`K={_rk}` (`@{_rck}`, `sw={_sw}`)"
                    if _rk > 0
                    else f"`off` (`sw={_sw}`)"
                )
                lines.append(
                    f"| {st_lbl} | `{stp.get('n_modes', 0)}` | "
                    f"`{stp.get('loop_rate_hz', 0):.0f}` | "
                    f"`{stp.get('pflatency_fr', 0):.2f}` / "
                    f"`{stp.get('pflatency_ms', 0):.2f}` | "
                    f"`{stp.get('wfsfact', 1.0):.3f}` | "
                    f"`{stp.get('n_updates', 0)}` ({_ns_str}) | "
                    f"`{stp.get('rms_ol', 0):.4f}` / `{stp.get('rms_zoh', 0):.4f}` / "
                    f"**`{stp.get('rms_pred', 0):.4f}`** | "
                    f"{_vr_str} | {_ovr_str} | {_reg_str} | "
                    f"`{stp.get('offdiag_frac', 0)*100:.1f}%` | "
                    f"`{stp.get('timeout_cnt', 0)}` |"
                )
            _hl1 = int(pc_sec.get("pf_gram_halflife", 0) or 0)
            _hl2 = int(pc_sec.get("pf_gram_halflife2", 0) or 0)
            _kmax = int(pc_sec.get("pf_regime_kmax", 0) or 0)
            if _hl1 > 0 or _kmax > 0:
                lines.append("")
                lines.append(
                    f"- **Extended Memory & Regime Library (`EOF/MEM` + `EOF/REG`)**: "
                    f"`gram_halflife = {_hl1}` fr (Stg1) / `{_hl2}` fr (Stg2), "
                    f"`regime_kmax = {_kmax}`, `kappa = {float(pc_sec.get('pf_regime_kappa', 0.03)):.3g}`, "
                    f"`bw = {float(pc_sec.get('pf_regime_bw', 2.5)):.2g}`, "
                    f"`rlim = {float(pc_sec.get('pf_regime_rlim', 3.0)):.2g}`, "
                    f"`zoh_ridge = {pc_sec.get('pf_zoh_ridge', 'ON')}` / `{pc_sec.get('pf_zoh_ridge2', 'OFF')}`."
                )
            _reg_tbl = (s.get("timeseries_metrics") or {}).get("regimes")
            if isinstance(_reg_tbl, dict) and _reg_tbl.get("science_segments"):
                lines.extend(
                    [
                        "",
                        "### Per-Regime Closed-Loop Performance & Post-Switch Recovery",
                        "",
                        "| Regime | Window [s] | Conditions (Seeing / Wind) | "
                        "Stg1 WFE [nm] (2s Trans / Steady) | Final WFE [nm] (2s Trans / Steady) | "
                        "Vis Strehl (2s Trans) | H-Band Strehl (2s Trans) |",
                        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
                    ]
                )
                def _fmt_nm(v):
                    return f"{float(v):.1f}" if v is not None else "-"

                def _fmt_sr(v):
                    return f"{float(v)*100:.1f}%" if v is not None else "-"

                for _sg in _reg_tbl["science_segments"]:
                    if not isinstance(_sg, dict):
                        continue
                    _win = f"`{float(_sg.get('t_start_s', 0)):.1f}..{float(_sg.get('t_end_s', 0)):.1f}`"
                    _cond = (
                        f"{float(_sg.get('seeing_arcsec', 0.8)):.2f}\", "
                        f"{float(_sg.get('wind_spd_scale', 1.0)):.2f}x, "
                        f"{float(_sg.get('wind_rot_deg', 0.0)):+.0f} deg"
                    )
                    _s1_str = (
                        f"**`{_fmt_nm(_sg.get('wfe_stg1_rms_nm'))}`** "
                        f"(`{_fmt_nm(_sg.get('trans_2s_stg1_rms_nm'))}` / "
                        f"`{_fmt_nm(_sg.get('steady_stg1_rms_nm'))}`)"
                    )
                    _fn_str = (
                        f"**`{_fmt_nm(_sg.get('wfe_final_rms_nm'))}`** "
                        f"(`{_fmt_nm(_sg.get('trans_2s_final_rms_nm'))}` / "
                        f"`{_fmt_nm(_sg.get('steady_final_rms_nm'))}`)"
                    )
                    _vs_str = (
                        f"**`{_fmt_sr(_sg.get('vis_final_sr_mean'))}`** "
                        f"(`{_fmt_sr(_sg.get('trans_2s_vis_final_sr'))}`)"
                    )
                    _ns_str = (
                        f"**`{_fmt_sr(_sg.get('nir_final_sr_mean'))}`** "
                        f"(`{_fmt_sr(_sg.get('trans_2s_nir_final_sr'))}`)"
                    )
                    lines.append(
                        f"| **{_sg.get('id', '?')}** ({_sg.get('label', '')}) | {_win} | "
                        f"{_cond} | {_s1_str} | {_fn_str} | {_vs_str} | {_ns_str} |"
                    )
            eof_reg_fig_p = os.path.join(out_dir, "eof_mem_reg_summary_3x2.png")
            if os.path.isfile(eof_reg_fig_p):
                lines.extend(
                    [
                        "",
                        "- **EOF/MEM & EOF/REG Multi-Regime Diagnostics**: See dedicated "
                        "[EOF Predictor](eof.html) sub-page and raw telemetry summary "
                        "[eof_regime_summary.json](eof_regime_summary.json).",
                        "",
                        "![EOF/MEM & EOF/REG Multi-Regime Cluster Library, Retrieval Proportions, "
                        "Effective Memory & OOS Gain (3x2)](eof_mem_reg_summary_3x2.png)",
                    ]
                )
            pc_fig_p = os.path.join(out_dir, "predictive_control_summary_2x2.png")
            if os.path.isfile(pc_fig_p):
                lines.extend(
                    [
                        "",
                        "![PSOL Block-EOF Predictive Control Filter & "
                        "Modal Residual Summary (2x2)](predictive_control_summary_2x2.png)",
                    ]
                )
            eof_3d_p = os.path.join(out_dir, "eof_pf_matrix_3d.png")
            if os.path.isfile(eof_3d_p):
                lines.extend(
                    [
                        "",
                        "![3D Modal Predictive Matrix PF(out_i, lag_k, in_j) — Volumetric "
                        "Slices, Cross-Mode Coupling & Block/Lag Structure (2x3)]"
                        "(eof_pf_matrix_3d.png)",
                    ]
                )
            eof_sl_p = os.path.join(out_dir, "eof_pf_lag_slices.png")
            if os.path.isfile(eof_sl_p):
                lines.extend(
                    [
                        "",
                        "![3D Modal Predictive Matrix PF — Signed 2D Cross-Mode Lag Slices "
                        "Across Lookback Taps (2x8)](eof_pf_lag_slices.png)",
                    ]
                )
        else:
            lines.extend(
                [
                    "",
                    f"## PSOL Predictive Control Performance (`AR({p_ord_s})`, "
                    "`mkARPF` + `applyARPF` + `mfilt`)",
                    "",
                    "- **Architecture**: `mfilt` reconstructs per-frame pseudo-open-loop (PSOL) "
                    "modal wavefronts `aolN_modevalOL[t] = WFSfact * modevalWFS[t] - "
                    "modevalDM[t - d]` using fractional lag `d` and optical gain `WFSfact` "
                    "identified in-loop by `mfilt.testOL`. Double-buffered `aolN_modevalOL_buff` "
                    f"slices (`256` frames) feed `cacaopc.mkARPF`, which solves per-mode "
                    f"regularized `AR({p_ord_s})` predictors (`reg_damping = {p_reg_s}`, "
                    "strict DC stability cap `|sum(w)| <= 0.985` and L2 noise-gain bound "
                    "`||w||_2^2 <= 1.35`). `cacaopc.applyARPF` evaluates forward-predicted "
                    "`aolN_modevalPF` in `< 1 us`/frame and synchronizes with `mfilt` "
                    f"(`PF.mixcoeff = {p_mix_s:.2f}` weighted by modal `mPFmixfact`).",
                    "",
                    "| Loop Stage | Modes | Rate [Hz] | PSOL Lag [fr / ms] | `WFSfact` | "
                    "Updates (`N_train`) | OL / ZOH / Pred RMS | Lag Var Red. | Timeouts |",
                    "| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: |",
                ]
            )
            for st_lbl, st_k in (
                ("Stage 1 (`AO3k`)", "stage1"),
                ("Stage 2 (`SCExAO`)", "stage2"),
            ):
                stp = pc_sec.get(st_k, {})
                if not stp:
                    continue
                lines.append(
                    f"| {st_lbl} | `{stp.get('n_modes', 0)}` | "
                    f"`{stp.get('loop_rate_hz', 0):.0f}` | "
                    f"`{stp.get('pflatency_fr', 0):.2f}` / "
                    f"`{stp.get('pflatency_ms', 0):.2f}` | "
                    f"`{stp.get('wfsfact', 1.0):.3f}` | "
                    f"`{stp.get('n_updates', 0)}` (`{stp.get('n_samples', 0)}`) | "
                    f"`{stp.get('rms_ol', 0):.4f}` / `{stp.get('rms_zoh', 0):.4f}` / "
                    f"**`{stp.get('rms_pred', 0):.4f}`** | "
                    f"**`{stp.get('var_red_pct', 0):.1f}%`** | "
                    f"`{stp.get('timeout_cnt', 0)}` |"
                )
            pc_fig_p = os.path.join(out_dir, "predictive_control_summary_2x2.png")
            if os.path.isfile(pc_fig_p):
                lines.extend(
                    [
                        "",
                        "![PSOL Auto-Regressive Predictive Control Filter & "
                        "Modal Residual Summary (2x2)](predictive_control_summary_2x2.png)",
                    ]
                )

    mw_sec = s.get("modalwhite")
    if isinstance(mw_sec, dict) and mw_sec.get("stages"):
        _mw_hdr = (
            "### Closed-Loop Modal Whiteness Audit (`cacao-fpsexec-modalwhite`)"
            if (isinstance(pc_sec, dict) and pc_sec.get("enabled"))
            else "## Closed-Loop Modal Whiteness Audit (`cacao-fpsexec-modalwhite`)"
        )
        lines.extend(
            [
                "",
                _mw_hdr,
                "",
                "| Loop Stage | `N` | Causal Lag `d` | Temporal Corr (`tcorr_b0`) | Cross-Mode (`xmode_b0`) | Lag-d ACF (`acf_lagd_b0`) | WFS–DM Leak (`wfs_dm_leak_lo20`) | Predictable WFE [nm] (`% var`) | Alerts |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
            ]
        )
        for _mlbl, _mk in (("Stage 1 (`AO3k`)", "stage1"), ("Stage 2 (`SCExAO`)", "stage2")):
            _ms = mw_sec["stages"].get(_mk)
            if not isinstance(_ms, dict):
                continue
            lines.append(
                f"| {_mlbl} | `{int(_ms.get('n_samples', 0))}` | `{int(_ms.get('causal_lag', 0))}` | "
                f"`{float(_ms.get('tcorr_b0', 0.0)):.2f}` | `{float(_ms.get('xmode_b0', 0.0)):.2f}` | "
                f"`{float(_ms.get('acf_lagd_b0', 0.0)):+.4f}` | `{float(_ms.get('wfs_dm_leak_lo20', 0.0)):.2f}` | "
                f"`{float(_ms.get('pred_wfe_nm', 0.0)):.1f} nm` (`{float(_ms.get('pred_var_pct', 0.0)):.1f}%`) | "
                f"`{int(_ms.get('alert_flags', 0))}` |"
            )
        mw_fig_p = os.path.join(out_dir, "modalwhite_summary_2x2.png")
        if os.path.isfile(mw_fig_p):
            lines.extend(
                [
                    "",
                    "![Closed-Loop Modal Whiteness Audit (cacao-fpsexec-modalwhite) (2x2)]"
                    "(modalwhite_summary_2x2.png)",
                ]
            )

    mb_sec = s.get("modalbudget")
    if isinstance(mb_sec, dict) and mb_sec.get("stages"):
        _mb_hdr = (
            "### Real-Time Modal Residual Variance Breakdown (`cacao-modalbudget`)"
            if (isinstance(pc_sec, dict) and pc_sec.get("enabled"))
            else "## Real-Time Modal Residual Variance Breakdown (`cacao-modalbudget`)"
        )
        lines.extend(
            [
                "",
                _mb_hdr,
                "",
                "| Loop Stage | Modes / Rate | Total Sky [nm] | Photon [nm] | RON [nm] | Lag / Pred [nm] | DC / Leak [nm] | Vib [nm] | No-PF [nm] (`ΔVar`) | Closure | `Emp/Fisher` | C Solve [ms/sl] |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for _mlbl, _mk in (("Stage 1 (`AO3k`)", "stage1"), ("Stage 2 (`SCExAO`)", "stage2")):
            _ms = mb_sec["stages"].get(_mk)
            if not isinstance(_ms, dict):
                continue
            lines.append(
                f"| {_mlbl} | `{int(_ms.get('n_modes', 0))} @ {float(_ms.get('fs_hz', 0.0)):.0f} Hz` | "
                f"**`{float(_ms.get('tot_sky_nm', 0.0)):.2f}`** | "
                f"`{float(_ms.get('phot_nm', 0.0)):.2f}` | "
                f"`{float(_ms.get('ron_nm', 0.0)):.2f}` | "
                f"`{float(_ms.get('lag_pred_nm', 0.0)):.2f}` | "
                f"`{float(_ms.get('dc_leak_nm', 0.0)):.2f}` | "
                f"`{float(_ms.get('vib_nm', 0.0)):.2f}` | "
                f"`{float(_ms.get('nopf_tot_nm', 0.0)):.2f}` (`-{float(_ms.get('pf_var_red_pct', 0.0)):.1f}%`) | "
                f"`{float(_ms.get('closure_ratio', 1.0)):.4f}` | "
                f"`{float(_ms.get('emp_vs_fisher', 0.0)):.3f}` | "
                f"`{float(_ms.get('solve_ms_med', 0.0)):.2f}` |"
            )
        mb_tt_p = os.path.join(out_dir, "modalbudget_timetrace_3x2.png")
        if os.path.isfile(mb_tt_p):
            lines.extend(
                [
                    "",
                    "![Real-Time Modal Residual Variance Time Trace (cacao-modalbudget) (3x2)]"
                    "(modalbudget_timetrace_3x2.png)",
                ]
            )
        mb_2d_p = os.path.join(out_dir, "modalbudget_modal_2d.png")
        if os.path.isfile(mb_2d_p):
            lines.extend(
                [
                    "",
                    "![Per-Mode Budget, Time x Mode Bottleneck & Half-Plane 2D Spatial-Frequency Maps (cacao-modalbudget)]"
                    "(modalbudget_modal_2d.png)",
                ]
            )

    fft_sec = s.get("pywfsfft")
    if isinstance(fft_sec, dict) and fft_sec.get("enabled"):
        _hs_map = {
            0: "Cold TURBO (2x2 coarse -> fine)",
            1: "PSOL-DM Hot-Start RTI + chi2 rescue",
            2: "EOF-Guided Hot-Start RTI + chi2 rescue",
            3: "Temporal Hot-Start RTI + chi2 rescue",
        }
        _hs_desc = _hs_map.get(int(fft_sec.get("fft_hotstart", 0)), str(fft_sec.get("fft_hotstart")))
        _reg_mode = int(fft_sec.get("fft_reg_mode", 0))
        if _reg_mode == 1:
            _reg_alg_desc = (
                "null-space-projected Laplacian regularization (`R_null = P_perp^T L_sp P_perp`, "
                "zero in-band bias across all controlled modes with explicit `wfsRecGain`/`wfsRecVar` telemetry)"
            )
            _reg_exec_desc = (
                f"`reg_mode = 1 (R_null)`, `lam_null = {fft_sec.get('fft_lam_null', 0.35)}`, "
                f"`flux_conserve = {fft_sec.get('fft_flux_conserve', 1)}`"
            )
        else:
            _reg_alg_desc = "spider-bridged symmetric 2D Laplacian regularization"
            _reg_exec_desc = f"`lam_lap = {fft_sec.get('fft_lap1')} / {fft_sec.get('fft_lap2')}`"
        lines.extend(
            [
                "",
                "## Nonlinear Fourier PyWFS Reconstructor (`Cal-FFT-GN`, `cacao-fpsexec-pywfsfft`)",
                "",
                f"- **Algorithm**: Allocation-free C11 + AVX-512 2D-FFT Gauss-Newton phase retrieval "
                f"replacing the linear modal MVM (`wfs2cmodeval-{{1,2}}`) with exact Poisson+RON Fisher "
                f"weighting, {_reg_alg_desc}, and a closed-form "
                f"joint coherent + incoherent super-Nyquist halo model (`I_hat = flux * [(1-alpha)*I_coh(phi) + alpha*I_inc]`, "
                f"causal EMA `alpha_ema = {float(fft_sec.get('fft_alpha_ema', 0.04)):.2f}`).",
                f"- **Execution Mode**: **{_hs_desc}** (`{int(fft_sec.get('fft_threads', 6))}` worker threads/stage, "
                f"{_reg_exec_desc}, "
                f"`lam_l2 = {fft_sec.get('fft_l2')}`, `RTI = {fft_sec.get('fft_ngn_rti')}x{fft_sec.get('fft_ncg_rti')}`, "
                f"`chi2_thr = {fft_sec.get('fft_chi2_thr')}`, `eof_beta = {fft_sec.get('fft_eof_beta')}`)",
                "",
                "| Loop Stage | Grid (`N_f / N_c`) | Calib `flat_corr` | `chi2_pred` / `chi2` | Halo `coh_sr (1-a)` | `recgain_med` | Phase RMS [rad] | Cold Rescue (`%`) | Mean `dt` [us] |"
                if _reg_mode == 1
                else "| Loop Stage | Grid (`N_f / N_c`) | Calib `flat_corr` | `chi2_pred` / `chi2` | Halo `coh_sr (1-a)` | Phase RMS [rad] | Cold Rescue (`%`) | Mean `dt` [us] |",
                "| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |"
                if _reg_mode == 1
                else "| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _flbl, _fk in (("Stage 1 (`AO3k`, J-band 1.22 um)", "stage1"), ("Stage 2 (`SCExAO`, Vis 0.75 um)", "stage2")):
            _fs = fft_sec.get(_fk)
            if not isinstance(_fs, dict) or int(_fs.get("nframes", 0)) <= 0:
                continue
            _fc = _fs.get("calib") or {}
            _grid = (
                f"`{int(_fc.get('n_fft_f', 0))}` / `{int(_fc.get('n_fft_c', 0))}`"
                if _fc.get("n_fft_f")
                else "—"
            )
            _fcorr = f"`{float(_fc['corr_flat_f']):.5f}`" if "corr_flat_f" in _fc else "—"
            _rg_col = f" **`{float(_fs.get('recgain_med', 1.0)):.4f}`** |" if _reg_mode == 1 else ""
            lines.append(
                f"| {_flbl} | {_grid} | {_fcorr} | "
                f"`{float(_fs.get('chi2_pred', 0.0)):.2f}` / **`{float(_fs.get('chi2', 0.0)):.2f}`** | "
                f"**`{float(_fs.get('coh_sr', 1.0)):.3f}`** |{_rg_col} "
                f"`{float(_fs.get('rms_rad', 0.0)):.3f}` | "
                f"`{int(_fs.get('sci_cold_frames', 0))}/{int(_fs.get('sci_frames', 0))}` (`{float(_fs.get('sci_cold_pct', 0.0)):.1f}%`) | "
                f"**`{float(_fs.get('dt_us', 0.0)):.0f}`** |"
            )

    pet_sec = s.get("petal_ctrl")
    if isinstance(pet_sec, dict) and pet_sec.get("enabled"):
        _pw = pet_sec.get("waves_enws") or [0, 0, 0, 0]
        _pe = pet_sec.get("final_ema") or {}
        _pcm = pet_sec.get("calib_meta") or {}
        _pmode_txt = (
            f"Fused-Silica Chromatic Sign (`chrom_sep = {float(_pcm.get('chrom_sep', 0.0)):+.3f}`)"
            if int(pet_sec.get("use_sign", 1))
            else "Even-Only Trial-and-Verify"
        )
        _nj_md = int(pet_sec.get("n_jumps", 0))
        _jev_md = pet_sec.get("jump_events") or []
        _phys_t_md = float(sa.get("physical_time_s", 10.0))
        if _nj_md == 0:
            _action_md = "**0 corrections triggered** (phased lock maintained; `dm01disp06 = 0`)"
        elif _jev_md:
            _ev_strs = [
                f"`t={_phys_t_md * float(e['frame']) / max(float(e.get('n_frames', 10000) - 1), 1.0):.2f}s` ({e.get('label', 'step')})"
                for e in _jev_md[:6]
            ]
            _action_md = f"**{_nj_md} correction(s) applied**: " + ", ".join(_ev_strs)
        else:
            _action_md = f"**{_nj_md} correction(s) applied** (`aborts={int(pet_sec.get('n_aborts', 0))}`, `rollbacks={int(pet_sec.get('n_rollbacks', 0))}`)"
        _ri_md = pet_sec.get("residual_island_opd_nm")
        lines.extend(
            [
                "",
                "## Stage-1 Passive Petal-Unwrap Control (`petal-1` -> `dm01disp06`)",
                "",
                f"- **Controller Architecture**: Real-time `milk-fpsexec-milk-calc` JIT unit (`petal-1`, "
                f"triggered on 1 kHz `aol1_imWFS2`) projects each ref-subtracted J-band PyWFS frame onto "
                f"a 7-row nuisance-orthogonalized filter (`3` Even phase-wrap rows `ev_sn, ev_ew, ev_adj` + "
                f"`4` fused-silica chromatic Odd sign rows `sg_e, sg_n, sg_w, sg_s`), applies an unbiased "
                f"causal EMA (`alpha = {float(pet_sec.get('alpha', 0.0008)):.4g}`, warmup "
                f"`{int(pet_sec.get('min_warmup', 1500))}` fr), and injects integer `±1 lambda_J` Voronoi "
                f"island steps (`p_eq = {float(_pcm.get('p_eq_um', 1.2054)):.4f} um` OPD = "
                f"`{float(_pcm.get('dm_step_surface_um', 0.6027)):.4f} um` DM1 surface) into free DM1 channel "
                f"`dm01disp06` with a 2-stage post-jump verifier (400 ms abort snap + 800 ms rollback guard).",
                "",
                "| Metric | Value | Notes |",
                "| :--- | :---: | :--- |",
                f"| Controller Action Status | {_action_md} | Aborts `{int(pet_sec.get('n_aborts', 0))}`, rollbacks `{int(pet_sec.get('n_rollbacks', 0))}`, runtime err `'{pet_sec.get('unit_error', '')}'` |",
                f"| Sign / Detection Mode | **{_pmode_txt}** | `th_even={float(pet_sec.get('th_even', 0.58)):.2f}`, `th_sign={float(pet_sec.get('th_sign', 0.35)):.2f}`, `enable_at={pet_sec.get('enable_at', 'warmup')}` |",
                f"| Calibration Fidelity (`calib_petal_ctrl.py`) | `wfsref_corr = {float(_pcm.get('wfsref_corr', 0.0)):.6f}` | `p_eq = {float(_pcm.get('p_eq_um', 1.2054)):.4f} um` OPD (`N={int(_pcm.get('nlambda', 5))}ch`, `mod={float(_pcm.get('mod_rad_ld', 0.0)):g} l/D`) |",
                f"| Final Unwrapped Waves `(E, N, W, S)` | **`({int(_pw[0]):+d}, {int(_pw[1]):+d}, {int(_pw[2]):+d}, {int(_pw[3]):+d}) lambda_J`** | `dm01disp06` RMS `{float(pet_sec.get('dm06_rms_um', 0.0)):.3f} um`, PTV `{float(pet_sec.get('dm06_ptv_um', 0.0)):.3f} um` |",
                f"| Final Even EMA `(ev_sn, ev_ew, ev_adj)` | `({float(_pe.get('ev_sn', 0.0)):+.3f}, {float(_pe.get('ev_ew', 0.0)):+.3f}, {float(_pe.get('ev_adj', 0.0)):+.3f}) lambda_J` | Steady-state Even RMS `{float(pet_sec.get('steady_ev_rms', 0.0)):.3f} lambda_J` |",
                f"| Final Odd Sign EMA `(sg_e, sg_n, sg_w, sg_s)` | `({float(_pe.get('sg_e', 0.0)):+.3f}, {float(_pe.get('sg_n', 0.0)):+.3f}, {float(_pe.get('sg_w', 0.0)):+.3f}, {float(_pe.get('sg_s', 0.0)):+.3f}) lambda_J` | Chromatic direction discriminator |",
            ]
        )
        if isinstance(_ri_md, dict) and _ri_md.get("std_enws"):
            _st = _ri_md["std_enws"]
            _mx = _ri_md["max_abs_enws"]
            lines.append(
                f"| Post-AO3k Residual Island OPD (E, N, W, S) | **RMS `{_ri_md['rms_total_nm']:.1f} nm`** (max `{_ri_md['max_abs_any_nm']:.0f} nm`) | "
                f"Std `({_st[0]:.1f}, {_st[1]:.1f}, {_st[2]:.1f}, {_st[3]:.1f}) nm`, "
                f"Max `({_mx[0]:.0f}, {_mx[1]:.0f}, {_mx[2]:.0f}, {_mx[3]:.0f}) nm` |"
            )
        _tinj_md = str(pet_sec.get("test_inject") or "").strip()
        if _tinj_md:
            lines.append(
                f"| Sudden Petal Step Test Injection | **`{_tinj_md}`** (entrance-pupil LWE input) | "
                f"Deterministic `±lambda_J` step (`petal:waves@t_sec`) added directly onto the thermal LWE input (`petal_off0..3_nm`) |"
            )
        pet_png = os.path.join(out_dir, "petal_ctrl_summary_3x2.png")
        if os.path.isfile(pet_png):
            lines.extend(
                [
                    "",
                    "![Stage-1 Passive Petal-Unwrap Control: PyWFS1 Measurements, Applied Corrections & Residual Island OPD (3x2)]"
                    "(petal_ctrl_summary_3x2.png)",
                ]
            )

    c2d_sec = s.get("calib_2wfs1dm")
    if isinstance(c2d_sec, dict) and c2d_sec.get("enabled"):
        w_ord_s = int(c2d_sec.get("whiten_order", 4))
        taps_s = c2d_sec.get("ar_taps") or []
        taps_fmt = ", ".join(f"{float(v):+.3f}" for v in taps_s)
        lines.extend(
            [
                "",
                "## Two-WFS + Inter-Stage DM Telemetry Calibration "
                "(`B = Mab A + Mdb D`, `mlt.sysid`)",
                "",
                "- **Method**: Synchronizes upstream Stage-1 WFS `A` (`aol1_modevalWFS`, "
                f"`{int(c2d_sec.get('dim_a', 60))}` modes), downstream Stage-2 WFS `B` "
                f"(`aol2_modevalWFS`, `{int(c2d_sec.get('dim_b', 40))}` modes), and inter-stage "
                f"DM `D` (`aol2_modevalDM`, `{int(c2d_sec.get('dim_d', 40))}` modes) onto the "
                "common `1 kHz` exposure window using `mlt.tlmsync` (`window` + piecewise-ZOH "
                f"`expint` at auto-identified lags `lag_DB = {float(c2d_sec.get('lag_db_fr', 2.5)):.2f} fr`, "
                f"`lag_AB = {float(c2d_sec.get('lag_ab_fr', 0.0)):+.2f} fr`). Applying the identical "
                f"scalar causal `AR({w_ord_s})` whitening filter `W(z)` (taps `[{taps_fmt}]`) to "
                "`(A, B, D)` preserves `Mab` and `Mdb` exactly while breaking low-frequency "
                "closed-loop collinearity (`D ≈ -Mdb^+ Mab A`), enabling unbiased block-regularized "
                "Coupled block identification of `Mdb`, DM-free open-loop refinement of `Mab`, "
                "and virtual upstream `DM2 -> WFS A` (`Mda_virt = -Mda`) calibration for "
                "`DM2 -> DM1` offloading.",
                "",
                "| Calibration Metric | Unwhitened Baseline | "
                f"AR({w_ord_s})-Whitened `W(z)` Coupled Solver |",
                "| :--- | ---: | ---: |",
                f"| Aligned Frames (`Train` / `Test`) | `{int(c2d_sec.get('nframes', 0))}` "
                f"(`{int(c2d_sec.get('n_train', 0))}` / `{int(c2d_sec.get('n_test', 0))}`) | "
                f"CV Ridge `reg_A = {float(c2d_sec.get('reg_a_opt', 0)):.1e}`, "
                f"`reg_D = {float(c2d_sec.get('reg_d_opt', 0)):.1e}` |",
                f"| Conditional DM Excitation `eta_D = S_D / Sigma_DD` (med) | "
                f"`{float(c2d_sec.get('eta_d_raw_med', 0)):.3f}` | "
                f"**`{float(c2d_sec.get('eta_d_white_med', 0)):.3f}`** |",
                f"| Recovered `DM2 -> WFS B` Gain `diag(Mdb)` (med / IQR) | "
                f"`{float(c2d_sec.get('mdb_diag_raw_med', 0)):.3f}` | "
                f"**`{float(c2d_sec.get('mdb_diag_med', 0)):.3f}`** "
                f"(IQR `{float(c2d_sec.get('mdb_diag_iqr', 0)):.3f}`, "
                f"off-diag RMS `{float(c2d_sec.get('mdb_offdiag_rms', 0)):.4f}`) |",
            ]
        )
        if c2d_sec.get("has_selfrm") and float(c2d_sec.get("selfrm_og_med", 0.0)) > 0.0:
            lines.append(
                f"| Independent Active `selfRM` On-Sky Optical Gain Cross-Check | "
                f"`{float(c2d_sec.get('selfrm_og_med', 0)):.3f}` (active probe) | "
                f"Relative Error **`{float(c2d_sec.get('selfrm_rel_err', 0))*100:.2f}%`** "
                "(probe-free) |"
            )
        lines.extend(
            [
                f"| Held-Out Forward Whitened `W(z)[B]` `R^2` (med) | &mdash; | "
                f"`{float(c2d_sec.get('r2_b_w_med', 0)):.3f}` |",
                f"| Held-Out Pseudo-OL `R^2` (`B - Mdb D` vs `Mab A`, med) | &mdash; | "
                f"**`{float(c2d_sec.get('r2_ol_raw_med', 0)):.3f}`** |",
                f"| Held-Out Virtual Upstream `A = Mba B - Mda_virt D` `R^2` (med) | &mdash; | "
                f"**`{float(c2d_sec.get('r2_a_raw_med', 0)):.3f}`** (enables `DM2 -> DM1` offload) |",
                f"| Algebraic Cross-Consistency `||Mab Mda_virt - Mdb||_F / ||Mdb||_F` | &mdash; | "
                f"`{float(c2d_sec.get('cross_rel_err', 0)):.3f}` |",
                f"| Static Inter-Stage Differential NCPA `b0` RMS | &mdash; | "
                f"`{float(c2d_sec.get('b0_rms', 0)):.3e}` |",
            ]
        )
        if "geom_col_cos_med" in c2d_sec:
            lines.append(
                f"| Independent Geometric `DM2 -> DM1` Modal Overlap (`Mda_virt` vs `M_geom`) | "
                f"&mdash; | Median Col. Cosine **`{float(c2d_sec['geom_col_cos_med']):.3f}`** "
                f"(Matrix Corr `{float(c2d_sec.get('geom_matrix_corr', 0)):.3f}`) |"
            )
        c2d_fig_p = os.path.join(out_dir, "calib_2wfs1dm_summary_2x2.png")
        if os.path.isfile(c2d_fig_p):
            lines.extend(
                [
                    "",
                    "![Two-WFS + Inter-Stage DM Telemetry Calibration Summary (2x2)]"
                    "(calib_2wfs1dm_summary_2x2.png)",
                ]
            )

    tsm = s.get("timeseries_metrics")
    samples = wm.get("samples", []) if wm else []
    if tsm or samples:
        wf_ts = tsm.get("wf_rms_nm", {}) if tsm else {}
        sr_ts = tsm.get("strehl", {}) if tsm else {}
        if wf_ts or sr_ts or samples:
            lines.extend(["", "## Temporal Evolution Summary"])
        if wf_ts:
            lines.extend(
                [
                    "",
                    "### Pupil RMS Wavefront Error vs Time",
                    "",
                    "| Optical Plane | Frames | Mean [nm] | Median [nm] | Std [nm] | "
                    "P05-P95 [nm] | Min-Max [nm] |",
                    "| :--- | ---: | ---: | ---: | ---: | :---: | :---: |",
                ]
            )
            loc_labels = {
                "raw": "Before Stage 1 (Entrance Pupil)",
                "stg1": "Between Stages 1 & 2 (Post-AO3k)",
                "final": "After Stage 2 (Post-SCExAO)",
            }
            for k in ("raw", "stg1", "final"):
                m = wf_ts.get(k)
                if m:
                    lines.append(
                        f"| {loc_labels[k]} | {m['n_frames']} | {m['mean_nm']:.1f} | "
                        f"{m['median_nm']:.1f} | {m['std_nm']:.1f} | "
                        f"{m['p05_nm']:.1f}-{m['p95_nm']:.1f} | "
                        f"{m['min_nm']:.1f}-{m['max_nm']:.1f} |"
                    )
        if sr_ts:
            lines.extend(
                [
                    "",
                    "### Optical Strehl Ratio vs Time",
                    "",
                    "| Band | Stage | Exposures | Mean Short SR | Median Short SR | "
                    "P05-P95 Short SR | Final Long SR |",
                    "| :--- | :--- | ---: | ---: | ---: | :---: | ---: |",
                ]
            )
            for bkey, bcfg in BANDS.items():
                bsr = sr_ts.get(bkey, {})
                for skey, slabel in STAGES[1:]:
                    m = bsr.get(skey)
                    if m:
                        lines.append(
                            f"| {bcfg['label']} | {slabel} | {m['n_exposures']} | "
                            f"{m['inst_mean']*100:.2f}% | {m['inst_median']*100:.2f}% | "
                            f"{m['inst_p05']*100:.2f}%-{m['inst_p95']*100:.2f}% | "
                            f"{m['long_final']*100:.2f}% |"
                        )
        if samples:
            lines.extend(
                [
                    "",
                    f"### Sampled Snapshot Instants (S1-S{len(samples)})",
                    "",
                    "| Sample | Time [s] | Frame | Raw WFE [nm] | Stg1 WFE [nm] | "
                    "Final WFE [nm] | DM1 / DM2 OPD [nm] | "
                    "Vis Short SR (Stg1 / Final) | NIR Short SR (Stg1 / Final) |",
                    "| :---: | ---: | ---: | ---: | ---: | ---: | "
                    ":---: | :---: | :---: |",
                ]
            )
            for idx_s, sm in enumerate(samples):
                ex = sm.get("extra", {})
                dm1_opd = ex.get("dm_opd_stg1", {}).get("rms_nm")
                dm2_opd = ex.get("dm_opd_stg2", {}).get("rms_nm")
                if dm1_opd is not None and dm2_opd is not None:
                    dm_str = f"{dm1_opd:.1f} / {dm2_opd:.1f}"
                else:
                    dm_str = "-"
                ip = sm.get("inst_psf", {})
                v1 = ip.get("vis", {}).get("stg1", {}).get("strehl_peak")
                vf = ip.get("vis", {}).get("final", {}).get("strehl_peak")
                vs_str = (
                    f"{v1 * 100:.1f}% / {vf * 100:.1f}%"
                    if v1 is not None and vf is not None
                    else "-"
                )
                n1 = ip.get("nir", {}).get("stg1", {}).get("strehl_peak")
                nf = ip.get("nir", {}).get("final", {}).get("strehl_peak")
                ns_str = (
                    f"{n1 * 100:.1f}% / {nf * 100:.1f}%"
                    if n1 is not None and nf is not None
                    else "-"
                )
                raw_w = sm.get("raw", {}).get("rms_nm", 0.0)
                s1_w = sm.get("stg1", {}).get("rms_nm", 0.0)
                fn_w = sm.get("final", {}).get("rms_nm", 0.0)
                lines.append(
                    f"| S{idx_s + 1} | {sm.get('t_phys_s', 0.0):.2f} | "
                    f"{sm.get('frame', 0)} | {raw_w:.1f} | {s1_w:.1f} | "
                    f"{fn_w:.1f} | {dm_str} | {vs_str} | {ns_str} |"
                )
        csv_links = []
        for cname in ("wf_timeseries.csv", "strehl_timeseries.csv", "perturb_timeseries.csv"):
            if os.path.isfile(os.path.join(out_dir, cname)):
                csv_links.append(f"[{cname}]({cname})")
        if csv_links:
            lines.extend(["", f"- Time-series CSVs: {', '.join(csv_links)}"])

    for vid_key, vid_heading, def_fname, is_rt in (
        (
            "short_timescale_video",
            "### Short-Timescale WFS & PSF Evolution (Video)",
            "wfs_psf_short_evolution.mp4",
            False,
        ),
        (
            "full_duration_video",
            "### Full-Duration Real-Time WFS & PSF Evolution (Video)",
            "wfs_psf_full_evolution.mp4",
            True,
        ),
    ):
        vid_meta = s.get(vid_key)
        vid_fname = (
            vid_meta.get("video_file", def_fname)
            if isinstance(vid_meta, dict)
            else def_fname
        )
        if not os.path.isfile(os.path.join(out_dir, vid_fname)):
            continue
        lines.extend(["", vid_heading, ""])
        if isinstance(vid_meta, dict) and "t_start_s" in vid_meta and "n_frames" in vid_meta:
            vt0 = float(vid_meta["t_start_s"])
            vt1 = float(vid_meta["t_end_s"])
            vdur = float(vid_meta["duration_ms"])
            vnfr = int(vid_meta["n_frames"])
            vdt = float(vid_meta["dt_step_ms"])
            vfps = int(vid_meta["fps"])
            vslow = float(vid_meta["slowdown_factor"])
            vp_s1 = float(vid_meta.get("psf_stg1_rate_hz", 2000.0))
            vp_fn = float(vid_meta.get("psf_final_rate_hz", 2000.0))
            vsub = vnfr * ov_k
            psf_cad_str = (
                f"`{vp_fn/1e3:.1f} kHz` (`{1e3/max(vp_fn, 1.0):.2f} ms` speckle)"
                if vp_fn >= 500.0
                else f"`{vp_fn:.0f} Hz` (`{1e3/max(vp_fn, 1.0):.1f} ms` short-exposure)"
            )
            stg1_note = (
                ""
                if abs(vp_s1 - vp_fn) < 1.0
                else f" (Post-AO3k at `{vp_s1:.0f} Hz`)"
            )
            wf_in_src = str(vid_meta.get("wf_in_source", ""))
            psol_src = str(vid_meta.get("psol_source", ""))
            dm1_src = str(vid_meta.get("dm1_source", ""))
            has_wfdm = bool(vid_meta.get("has_wf_dm_row", False))
            has_psol = bool(vid_meta.get("has_psol_wf", False))
            has_diff = bool(vid_meta.get("has_wf_psol_diff", False))
            has_res_wf = bool(vid_meta.get("has_residual_wf", False))
            psol_tag = (
                "aol1_modevalOL + petal"
                if psol_src == "aol1_modevalOL+petal"
                else "aol1_modevalOL"
            )
            wfdm_desc = ""
            if has_wfdm:
                if has_diff:
                    wf_src_tag = (
                        "b_pup"
                        if wf_in_src in ("wf_clip", "wf_full", "b_pup")
                        else wf_in_src
                    )
                    wf_lbl = (
                        f"Incoming Pupil WF (`{wf_src_tag}`) + "
                        f"PSOL Recon. WF (`{psol_tag}`) + "
                        f"Diff (`{wf_src_tag} - PSOL`)"
                    )
                elif wf_in_src in ("wf_clip", "wf_full", "b_pup"):
                    wf_lbl = "Incoming Pupil WF (`b_pup`)"
                elif wf_in_src == "outarraypha":
                    wf_lbl = "Incoming Atm WF (`outarraypha`)"
                elif has_psol or wf_in_src == "psol":
                    wf_lbl = f"PSOL Recon. WF (`{psol_tag}`)"
                else:
                    wf_lbl = "Incoming Pupil WF"
                dm_lbl = (
                    "DM1 & DM2 physical pupil shapes (`csim_dm01/02_opd`)"
                    if dm1_src in ("dm_clip", "dm_full", "csim_dm01_opd")
                    else "DM1 & DM2 pupil shapes (`dm01/02` -> pupil OPD)"
                )
                res_lbl = " + Final Residual WF (`b_post_stg2`)" if has_res_wf else ""
                wfdm_desc = f"{wf_lbl} + {dm_lbl}{res_lbl} + "
            alt_prefix = "Full-Duration Real-Time" if is_rt else "Short-Timescale"
            vid_alt = (
                f"{alt_prefix} Incoming WF, PSOL, Diff, DM Shapes, PyWFS & Speckle PSF Evolution"
                if has_diff
                else (
                    f"{alt_prefix} Incoming WF, DM Shapes, PyWFS & Speckle PSF Evolution"
                    if has_wfdm
                    else f"{alt_prefix} PyWFS & Speckle PSF Evolution"
                )
            )
            wf_rms_note = ""
            if has_diff and "wf_psol_diff_rms_mean_nm" in vid_meta:
                rms_lbl = "Full WF RMS" if is_rt else "Clip WF RMS"
                wf_rms_note = (
                    f" | {rms_lbl}: Incoming `{vid_meta.get('wf_in_rms_mean_nm', 0):.0f} nm`, "
                    f"PSOL `{vid_meta.get('psol_rms_mean_nm', 0):.0f} nm`, "
                    f"Diff `{vid_meta.get('wf_psol_diff_rms_mean_nm', 0):.1f} nm`"
                )
            if is_rt:
                vdur_s = vdur * 1.0e-3
                win_line = (
                    f"- **Physical Window**: `t = {vt0:.2f} .. {vt1:.2f} s` "
                    f"(full `{vdur_s:.2f} s` simulation, `{vnfr}` frames @ `{vdt:.1f} ms` / "
                    f"`{vfps} Hz` real-time cadence; bench master `{outer_khz:.1f} kHz` / "
                    f"internal `{int_khz:.1f} kHz`)"
                )
                play_rate_str = "**`1.0x` real-time**"
                alt_span = (
                    f"t = {vt0:.2f}..{vt1:.2f} s, {vdur_s:.1f} s @ {vfps} fps, 1.0x Real-Time"
                )
                sr_lbl = "Mean Strehl"
            else:
                win_line = (
                    f"- **Physical Window**: `t = {vt0:.4f} .. {vt1:.4f} s` "
                    f"(`{vdur:.1f} ms` span, `{vnfr}` frames @ `{vdt:.2f} ms` / "
                    f"`{outer_khz:.1f} kHz` outer tick = `{vsub}` internal sub-ticks @ "
                    f"`{int_khz:.1f} kHz` / `{int_dt_us:.0f} us`), "
                    "shaded in green on the time-series figure below"
                )
                play_rate_str = f"**`{vslow:.1f}x` slow-motion**"
                alt_span = (
                    f"t = {vt0:.2f}..{vt1:.2f} s, {vdur:.0f} ms @ {outer_khz:.1f} kHz / "
                    f"{int_khz:.1f} kHz Sub-Tick, {vslow:.1f}x Slow-Motion"
                )
                sr_lbl = "Mean clip Strehl"
            lines.extend(
                [
                    win_line,
                    f"- **Synchronized Streams**: {wfdm_desc}Stage-1 AO3k J-band PyWFS "
                    f"(`1.0 kHz`, raw + `imWFS2`) + Stage-2 SCExAO Vis PyWFS "
                    f"(`2.0 kHz`, raw + `imWFS2`) + Post-AO3k & Final Vis (`0.75 um`) / "
                    f"H-band (`1.65 um`) PSFs at {psf_cad_str}{stg1_note}",
                    f"- **Playback**: `{vfps} fps` "
                    f"(`{vid_meta.get('playback_duration_s', 0):.1f} s` loop, "
                    f"{play_rate_str}) | {sr_lbl}: "
                    f"Vis Final `{vid_meta.get('vis_final_sr_mean_pct', 0):.1f}%` "
                    f"(`{vid_meta.get('vis_final_sr_min_pct', 0):.1f}%.."
                    f"{vid_meta.get('vis_final_sr_max_pct', 0):.1f}%`), "
                    f"H Final `{vid_meta.get('nir_final_sr_mean_pct', 0):.1f}%` "
                    f"(`{vid_meta.get('nir_final_sr_min_pct', 0):.1f}%.."
                    f"{vid_meta.get('nir_final_sr_max_pct', 0):.1f}%`){wf_rms_note}",
                    "",
                    f"![{vid_alt} ({alt_span})]({vid_fname})",
                ]
            )
        else:
            fallback_alt = (
                "Full-Duration Real-Time PyWFS & Speckle PSF Evolution"
                if is_rt
                else "Short-Timescale PyWFS & Speckle PSF Evolution"
            )
            lines.append(f"![{fallback_alt}]({vid_fname})")

    snap_title = (
        f"Time-Series & Sampled Instant Snapshots (S1-S{len(samples)})"
        if samples
        else "Time-Series Telemetry"
    )
    fig_sections = [
        (
            "Hardware Simulator GUI (cacaosim-CTRL)",
            [
                (
                    "cacaosim-CTRL 3-Pane Hardware Configurator & "
                    "DM Parameter Inspector (F2:BUILDER)",
                    "cacaosim_gui_builder.png",
                ),
                (
                    "cacaosim-CTRL Active Mirrors, Wavefront/Science Sensors & "
                    "Beamsplitters Summary (F4:TABLES)",
                    "cacaosim_gui_tables.png",
                ),
                (
                    "cacaosim-CTRL Live Shared-Memory Streams & "
                    "Active MILK FPS Units (F5:STATUS)",
                    "cacaosim_gui_status.png",
                ),
            ],
        ),
        (
            "Long-Exposure PSF & Wavefront Summary",
            [
                ("Long-Exposure PSF Comparison (2x3)", "psf_comparison_2x3.png"),
                ("PSF Radial Profiles & Encircled Energy", "psf_radial_profiles.png"),
                ("Wavefront Mean & Temporal Std Dev Maps (2x3)", "wf_stats_2x3.png"),
            ],
        ),
        (
            snap_title,
            [
                (
                    "RMS Wavefront Error & Strehl Ratio Time Series "
                    "with Sampled Instants (4x1)",
                    "wf_strehl_timeseries_4x1.png",
                ),
                (
                    "Realistic Perturbations: Wind Meandering, Gust Bursts, "
                    "Vibration PSD & Subaru Thermal Petaling (2x2)",
                    "perturb_summary_2x2.png",
                ),
                (
                    "Instantaneous Visible 0.75 um PSFs at Sampled Instants (5x3)",
                    "psf_inst_vis_5x3.png",
                ),
                (
                    "Instantaneous Near-IR H-Band 1.65 um PSFs at Sampled Instants (5x3)",
                    "psf_inst_nir_5x3.png",
                ),
                (
                    "Instantaneous Pupil Wavefront OPD Samples at Sampled Instants (5x3)",
                    "wf_samples_5x3.png",
                ),
                (
                    "Instantaneous DM Actuator Commands & Pupil OPD Shapes "
                    "at Sampled Instants (5x4)",
                    "dm_samples_5x4.png",
                ),
                (
                    "Instantaneous Pyramid WFS Frames & Ref-Subtracted Signals "
                    "at Sampled Instants (5x4)",
                    "wfs_samples_5x4.png",
                ),
            ],
        ),
        (
            "Loop Calibration, Latency & Modal Control",
            [
                ("Applied Per-Mode Integrator Gains (1x2)", "modal_gains_1x2.png"),
                (
                    "Combined Effective Loop Gain, 0-dB Temporal Bandwidth & "
                    "Leak DC Uncorrected Fraction vs Time & Mode (3x2)",
                    "modal_ctrl_dynamics_3x2.png",
                ),
                ("Hardware Latency Measurement (mlat, 1x2)", "mlat_latency_1x2.png"),
                (
                    f"Modal Self-Response Matrix Summary (selfRM, "
                    f"{max(1, sum(1 for _lp in (l1, l2, l3) if isinstance(_lp, dict) and _lp.get('selfrm')))}x4)",
                    "selfrm_summary_2x4.png",
                ),
            ],
        ),
    ]
    fig_lines = []
    for sec_title, items in fig_sections:
        present = [
            f"- ![{alt}]({fname})"
            for alt, fname in items
            if os.path.isfile(os.path.join(out_dir, fname))
        ]
        if present:
            extra_sec = []
            if sec_title == "Loop Calibration, Latency & Modal Control":
                _diag_rows = []
                for _dlbl, _dlp in (
                    ("Stage 1 (`AO3k`, 1 kHz)", l1),
                    ("Stage 2 (`SCExAO`, 2 kHz)", l2),
                ):
                    if _dlp.get("mopt_geff_median") is not None:
                        _dnm = (
                            _dlp.get("n_cm_modes")
                            or len(_dlp.get("mopt_geff_curve") or [])
                        )
                        _diag_rows.append(
                            f"| {_dlbl} | `{_dnm}` | "
                            f"`{float(_dlp['mopt_geff_lo_median']):.2f}` / "
                            f"**`{float(_dlp['mopt_geff_median']):.2f}`** / "
                            f"`{float(_dlp['mopt_geff_hi_median']):.2f}` | "
                            f"`{float(_dlp['mopt_bw_lo_median_hz']):.1f}` / "
                            f"**`{float(_dlp['mopt_bw_median_hz']):.1f}`** / "
                            f"`{float(_dlp['mopt_bw_hi_median_hz']):.1f}` | "
                            f"`{float(_dlp['mopt_dcuncorr_lo_median'])*100:.1f}%` / "
                            f"**`{float(_dlp['mopt_dcuncorr_median'])*100:.1f}%`** / "
                            f"`{float(_dlp['mopt_dcuncorr_hi_median'])*100:.1f}%` |"
                        )
                if _diag_rows:
                    extra_sec.extend(
                        [
                            "Live per-mode combined control-loop diagnostics "
                            "(`aol{1,2}_mopt_{geff,bw,dcuncorr}`) jointly incorporate the "
                            "integrator `(g_m, alpha_m)` and predictive filter `(mu_m, F_m(z))`:",
                            "",
                            "| Loop Stage | Modes | Eff. Gain `g_eff` (Lo / Med / Hi) | "
                            "0-dB BW `f_0dB` [Hz] (Lo / Med / Hi) | "
                            "Asymp. DC Uncorr. `|S(0)|` (Lo / Med / Hi) |",
                            "| :--- | ---: | :---: | :---: | :---: |",
                            *_diag_rows,
                            "",
                        ]
                    )
                _srm_rows = []
                for _slbl, _slp in (
                    ("Stage 1 (`AO3k`, 1 kHz)", l1),
                    ("Stage 2 (`SCExAO`, 2 kHz)", l2),
                    ("Stage 3 (`LLOWFS`, 500 Hz)", l3),
                ):
                    _sr = _slp.get("selfrm") if isinstance(_slp, dict) else None
                    if isinstance(_sr, dict) and _sr.get("n_modes_probed"):
                        _srm_rows.append(
                            f"| {_slbl} | `{int(_sr['n_modes_probed'])}` | "
                            f"`z={int(_sr.get('z_cal_slice', 0))}` / "
                            f"`z={int(_sr.get('z_sky_slice', 0))}` | "
                            f"`{float(_sr.get('cal_diag_mean', 0.0)):.3f} ± "
                            f"{float(_sr.get('cal_diag_std', 0.0)):.3f}` | "
                            f"`{float(_sr.get('cal_offdiag_rms', 0.0)):.4f}` | "
                            f"`{float(_sr.get('sky_og_mean', 0.0)):.3f}` | "
                            f"**`{float(_sr.get('sky_og_ratio_mean', 0.0)):.3f}`** "
                            f"(`{float(_sr.get('sky_ratio_tt', 0.0)):.2f}` / "
                            f"`{float(_sr.get('sky_ratio_low', 0.0)):.2f}` / "
                            f"`{float(_sr.get('sky_ratio_high', 0.0)):.2f}`) | "
                            f"`{float(_sr.get('sky_offdiag_rms', 0.0)):.4f}` |"
                        )
                if _srm_rows:
                    extra_sec.extend(
                        [
                            "Modal Self-Response Matrix (`selfRM` — Calibration vs. On-Sky):",
                            "",
                            "| Loop Stage | Modes | Peak `z` (Cal / Sky) | "
                            "Calib Diag (±σ) | Calib OffRMS | On-Sky Diag | "
                            "`g_opt` OnSky/Cal (TT / Lo / Hi) | On-Sky OffRMS |",
                            "| :--- | ---: | :---: | ---: | ---: | ---: | :---: | ---: |",
                            *_srm_rows,
                            "",
                        ]
                    )
            fig_lines.extend(["", f"### {sec_title}", "", *extra_sec, *present])
    if fig_lines:
        lines.extend(["", "## Figures", *fig_lines])

    repro = s.get("reproducibility")
    if isinstance(repro, dict) and repro.get("repositories"):
        repos = repro["repositories"]
        by_name = {r["name"]: r for r in repos}
        lines.extend(
            [
                "",
                "## Reproducibility & GitHub Provenance",
                "",
                "All source code, optical bench definitions, real-time control scripts, "
                "and telemetry/report tools used to produce this report are open-source. "
                "The repository commit table and shell commands below contain everything "
                "needed for a developer or autonomous AI agent to reproduce these results "
                "from a clean Linux workspace.",
                "",
                "### Open-Source GitHub Repositories & Exact Commits",
                "",
                "| Repository | Branch | Commit | Role in Simulation Stack |",
                "| :--- | :---: | :---: | :--- |",
            ]
        )
        for r in repos:
            rname = r["name"]
            rurl = r["url"]
            rbr = r["branch"]
            rsha = r.get("commit", "")
            rshort = r.get("short_commit", "")
            sha_cell = (
                f"[`{rshort}`]({rurl}/commit/{rsha})" if rsha and rshort else "`HEAD`"
            )
            if r.get("dirty"):
                sha_cell += " (dirty)"
            lines.append(
                f"| [{rname}]({rurl}) | `{rbr}` | {sha_cell} | {r['role']} |"
            )

        def _checkout_line(rname, clone_dir=None):
            r = by_name.get(rname, {})
            d = clone_dir or rname
            url = r.get("url", f"https://github.com/milk-org/{rname}") + ".git"
            br = r.get("branch", "main")
            sha = r.get("commit", "")
            cmd = f"git clone -b {br} {url} {d}"
            if sha:
                cmd += f" && git -C {d} checkout -q {sha}"
            return cmd

        isio_sha = by_name.get("ImageStreamIO", {}).get("commit", "")
        isio_step = "git -C milk submodule update --init src/engine/ImageStreamIO"
        if isio_sha:
            isio_step += f" && git -C milk/src/engine/ImageStreamIO checkout -q {isio_sha}"

        bfile = repro.get("bench_file", "ao3k_scexao.bench")
        mfile = repro.get("metrics_file", "ao3k_scexao_metrics.json")
        rcmd = repro.get("run_command", "./scripts/run-ao3k-scexao.sh")

        lines.extend(
            [
                "",
                "### End-to-End Reproduction Recipe (CLI & AI Agent Ready)",
                "",
                "- **System Prerequisites**: Linux `x86_64` with `/dev/shm` (`tmpfs`), "
                "GCC/G++ with OpenMP, CMake >= 3.20, `pkg-config`, CFITSIO, FFTW3 (`fftw3` & "
                "`fftw3f`), OpenBLAS + LAPACKE, `ncurses`, NVIDIA CUDA Toolkit (`nvcc`, `cufft`, "
                "`cublas`; CPU fallback also supported), and Python >= 3.10 with `numpy`, "
                "`astropy`, `matplotlib`, `pillow`, `imageio-ffmpeg`, and `pytest`.",
                f"- **Machine-Readable Config & Metrics**: [{bfile}]({bfile}) and "
                f"[{mfile}]({mfile}) (includes this `reproducibility` manifest).",
                "",
                "```bash",
                "# 1. Clone all stack repositories at the exact commits recorded above",
                "mkdir -p ~/src && cd ~/src",
                _checkout_line("milk"),
                isio_step,
                _checkout_line("cacao"),
                _checkout_line("milk-mltools"),
                _checkout_line("OpticsMaterials"),
                _checkout_line("WFpropagate"),
                _checkout_line("AtmosphericTurbulenceSimul"),
                _checkout_line("cacaosim"),
                _checkout_line("cacao-work"),
                "",
                "# 2. Configure, build, install into milk/_install, and run isolated sanity tests",
                "cd ~/src/cacao-work",
                "source env.sh",
                "./scripts/build-all.sh",
                "pytest -v tests/test_00_stack_sanity.py tests/test_05_ao_web_report.py",
                "",
                "# 3. Run the 10 s Subaru AO3k + SCExAO simulation, telemetry, video & reports",
                rcmd,
                "",
                "# 4. Stage static HTML site locally under _work/_web_site/public/",
                "./scripts/publish-ao-report.sh --build-only _work/ao3k_scexao",
                "```",
            ]
        )

    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


