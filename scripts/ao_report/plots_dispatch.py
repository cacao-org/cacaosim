# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Hybrid native-C + parallel in-process Matplotlib figure dispatcher for AO reports."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

C_PLOT_SLOTS = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 18, 19})
ALL_PLOT_SLOTS = tuple(range(31))


def _find_c_report_plots_bin():
    """Locate the native C + OpenMP cacaosim-report-plots binary."""
    if os.environ.get("CACAOSIM_NO_C_PLOTS", "").strip().lower() in ("1", "true", "yes"):
        return None
    here = Path(__file__).resolve().parent
    cands = [
        here.parent.parent / "_build" / "cacaosim-report-plots",
        Path(os.environ.get("MILK_INSTALL_ROOT", "")) / "bin" / "cacaosim-report-plots",
        Path(os.environ.get("MILK_ROOT", "")) / "bin" / "cacaosim-report-plots",
        here.parent.parent.parent / "bin" / "cacaosim-report-plots",
    ]
    hit = shutil.which("cacaosim-report-plots")
    if hit:
        cands.append(Path(hit))
    for cand in cands:
        if cand and cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


def _install_fast_png_savefig():
    import matplotlib.figure

    if getattr(matplotlib.figure.Figure, "_csim_fast_png", False):
        return
    orig = matplotlib.figure.Figure.savefig

    def _fast_savefig(self, fname, *args, **kwargs):
        if isinstance(fname, str) and fname.endswith(".png") and "pil_kwargs" not in kwargs:
            kwargs["pil_kwargs"] = {"compress_level": 1}
        return orig(self, fname, *args, **kwargs)

    matplotlib.figure.Figure.savefig = _fast_savefig
    matplotlib.figure.Figure._csim_fast_png = True


def render_report_plots(out_dir, summary_path, data=None):
    """Render report PNGs using native C (slots 0..7,18,19) + parallel in-process mpl shards."""
    only_env = os.environ.get("CACAOSIM_PLOT_SLOT", "").strip()
    if only_env:
        wanted = sorted({int(x) for x in only_env.split(",") if x.strip()})
    else:
        wanted = list(ALL_PLOT_SLOTS)

    c_bin = _find_c_report_plots_bin()
    c_slots = [s for s in wanted if c_bin and s in C_PLOT_SLOTS]
    mpl_slots = [s for s in wanted if s not in set(c_slots)]

    # Launch native C + OpenMP renderer asynchronously so it overlaps with Matplotlib shards
    c_proc = None
    if c_slots:
        c_cmd = [
            c_bin,
            out_dir,
            summary_path,
            "--slots",
            ",".join(str(s) for s in c_slots),
        ]
        c_env = os.environ.copy()
        c_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        c_proc = subprocess.Popen(c_cmd, env=c_env)

    if mpl_slots:
        if data is None:
            with open(summary_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        _install_fast_png_savefig()
        from ao_report.plots_mpl_core import render_core_slots
        from ao_report.plots_mpl_subsystems import render_subsystem_slots

        n_shards = (
            1
            if len(mpl_slots) <= 2 or not hasattr(os, "fork")
            else min(12, len(mpl_slots), max(1, os.cpu_count() or 1))
        )
        child_pids = []
        my_shard = 0
        if n_shards > 1:
            sys.stdout.flush()
            sys.stderr.flush()
            for sh in range(1, n_shards):
                pid = os.fork()
                if pid == 0:
                    my_shard = sh
                    child_pids = []
                    break
                child_pids.append(pid)

        my_set = {s for idx, s in enumerate(mpl_slots) if (idx % n_shards) == my_shard}

        def _want(slot):
            return slot in my_set

        try:
            if any(s in my_set for s in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20)):
                render_core_slots(out_dir, data, _want)
            if any(
                s in my_set
                for s in (13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30)
            ):
                render_subsystem_slots(out_dir, data, _want)
        finally:
            if my_shard != 0:
                os._exit(0)

        fail = 0
        for cpid in child_pids:
            _, st = os.waitpid(cpid, 0)
            if st != 0:
                fail = 1
        if fail:
            raise RuntimeError("One or more AO report Matplotlib worker shards failed")

    if c_proc is not None:
        rc = c_proc.wait()
        if rc != 0:
            raise RuntimeError(f"cacaosim-report-plots exited with code {rc}")
