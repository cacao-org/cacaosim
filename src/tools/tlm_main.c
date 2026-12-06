// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_main.c
 * @brief   CLI entry point for native C `cacaosim-telemetry-video`
 *
 * Replaces `scripts/cacaosim-telemetry-video` (Python/matplotlib/astropy/scipy + `/dev/shm`
 * fork tempfiles) with pure C + `cfitsio` + `cacaosim_plot` + OpenMP streaming `yuv420p` into
 * `ffmpeg`.
 */

#include "tools/tlm_internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static void print_help(const char *prog)
{
    printf(
        "Usage: %s --telemetry-dir <dir> [options]\n\n"
        "Render short-timescale WFS & PSF evolution video from on-disk AO telemetry.\n\n"
        "Options:\n"
        "  --telemetry-dir <dir>   Telemetry directory produced by --save-telemetry (required)\n"
        "  --report-dir <dir>      AO report directory with DL PSFs & wf_timeseries.csv\n"
        "  --out <file.mp4>        Output MP4 path (default: <report>/wfs_psf_*_evolution.mp4)\n"
        "  --poster <file.png>     Output poster PNG path (default: <out_stem>_poster.png)\n"
        "  --meta-out <file.json>  Optional output JSON file recording video clip statistics\n"
        "  --t-start <sec>         Physical start time [s] (default: 5.0)\n"
        "  --duration-ms <ms>      Physical clip duration [ms] (default: 200.0)\n"
        "  --fps <int>             Video playback frame rate [fps] (default: 30)\n"
        "  --realtime              Render full simulation duration at 1.0x physical time\n"
        "  -h, --help              Show this help message\n"
        "  -h1, --help-oneline     One-line summary\n"
        "  -h2, --help-description Verbose description\n",
        prog);
}

static void resolve_abs_or_copy(const char *in, char *out, size_t cap)
{
    char tmp[PATH_MAX];
    if (realpath(in, tmp) != NULL)
    {
        snprintf(out, cap, "%.*s", (int) (cap - 1u), tmp);
    }
    else
    {
        snprintf(out, cap, "%.*s", (int) (cap - 1u), in);
    }
}

static void parent_dir_of(const char *path, char *out, size_t cap)
{
    snprintf(out, cap, "%s", path);
    size_t len = strlen(out);
    while (len > 1u && out[len - 1u] == '/')
    {
        out[--len] = '\0';
    }
    char *sl = strrchr(out, '/');
    if (sl != NULL && sl > out)
    {
        *sl = '\0';
    }
    else if (sl == out)
    {
        out[1] = '\0';
    }
    else
    {
        snprintf(out, cap, ".");
    }
}

int main(int argc, char **argv)
{
#ifdef _OPENMP
    if (getenv("OMP_NUM_THREADS") == NULL && omp_get_max_threads() > 16)
    {
        omp_set_num_threads(16);
    }
#endif

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-h1") == 0 || strcmp(argv[i], "--help-oneline") == 0)
        {
            puts("render short-timescale WF, DM, WFS & PSF evolution MP4 video from AO telemetry");
            return 0;
        }
        if (strcmp(argv[i], "-h2") == 0 || strcmp(argv[i], "--help-description") == 0)
        {
            puts("Slice streamFITSlog AO telemetry cubes (b_pup/wf_clip, dm01/dm02, csim_wfs_*,\n"
                 "psf_*) and render a synchronized slow-motion H.264 MP4 movie + poster frame.");
            return 0;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0 ||
            strcmp(argv[i], "-hm") == 0 || strcmp(argv[i], "--help-mono") == 0)
        {
            print_help(argv[0]);
            return 0;
        }
    }

    const char *telem_arg  = NULL;
    const char *report_arg = NULL;
    const char *out_arg    = NULL;
    const char *poster_arg = NULL;
    const char *meta_arg   = NULL;

    tlm_job_t job;
    memset(&job, 0, sizeof(job));
    job.t_start_req = 5.0;
    job.duration_ms = 200.0;
    job.fps         = 30;
    job.realtime    = 0;

    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        if (strcmp(a, "--telemetry-dir") == 0 && i + 1 < argc)
        {
            telem_arg = argv[++i];
        }
        else if (strcmp(a, "--report-dir") == 0 && i + 1 < argc)
        {
            report_arg = argv[++i];
        }
        else if (strcmp(a, "--out") == 0 && i + 1 < argc)
        {
            out_arg = argv[++i];
        }
        else if (strcmp(a, "--poster") == 0 && i + 1 < argc)
        {
            poster_arg = argv[++i];
        }
        else if (strcmp(a, "--meta-out") == 0 && i + 1 < argc)
        {
            meta_arg = argv[++i];
        }
        else if (strcmp(a, "--t-start") == 0 && i + 1 < argc)
        {
            job.t_start_req      = strtod(argv[++i], NULL);
            job.t_start_explicit = 1;
        }
        else if (strcmp(a, "--duration-ms") == 0 && i + 1 < argc)
        {
            job.duration_ms = strtod(argv[++i], NULL);
        }
        else if (strcmp(a, "--fps") == 0 && i + 1 < argc)
        {
            job.fps = atoi(argv[++i]);
        }
        else if (strcmp(a, "--realtime") == 0)
        {
            job.realtime = 1;
        }
        else
        {
            fprintf(stderr, "[telemetry-video] Unknown option '%s'\n", a);
            return 2;
        }
    }

    if (telem_arg == NULL)
    {
        fprintf(stderr, "[telemetry-video] Error: --telemetry-dir is required\n");
        print_help(argv[0]);
        return 2;
    }

    resolve_abs_or_copy(telem_arg, job.telem_dir, sizeof(job.telem_dir));
    if (report_arg != NULL)
    {
        resolve_abs_or_copy(report_arg, job.report_dir, sizeof(job.report_dir));
    }
    else
    {
        parent_dir_of(job.telem_dir, job.report_dir, sizeof(job.report_dir));
    }
    if (out_arg != NULL)
    {
        snprintf(job.out_mp4, sizeof(job.out_mp4), "%s", out_arg);
    }
    else
    {
        snprintf(job.out_mp4, sizeof(job.out_mp4), "%.980s/%s", job.report_dir,
                 job.realtime ? "wfs_psf_full_evolution.mp4" : "wfs_psf_short_evolution.mp4");
    }
    if (poster_arg != NULL)
    {
        snprintf(job.poster_png, sizeof(job.poster_png), "%s", poster_arg);
    }
    else
    {
        char stem[TLM_PATH_MAX];
        snprintf(stem, sizeof(stem), "%s", job.out_mp4);
        char *dot = strrchr(stem, '.');
        if (dot != NULL)
        {
            *dot = '\0';
        }
        snprintf(job.poster_png, sizeof(job.poster_png), "%.1000s_poster.png", stem);
    }
    if (meta_arg != NULL)
    {
        snprintf(job.meta_json, sizeof(job.meta_json), "%s", meta_arg);
    }

    tlm_result_t res;
    if (tlm_render_video(&job, &res) != 0)
    {
        return 1;
    }

    double sz_mb = (double) res.size_bytes / (1024.0 * 1024.0);
    if (job.realtime)
    {
        printf("[telemetry-video] Rendered %d frames (t = %.3f..%.3f s, 1.0x real-time @ %d fps)"
               " -> %s (%.2f MiB in %.2f s)\n",
               res.n_frames, res.t_start_s, res.t_end_s, res.fps, job.out_mp4, sz_mb,
               res.render_wall_s);
    }
    else
    {
        printf("[telemetry-video] Rendered %d frames (t = %.3f..%.3f s, %.2fx slow-motion @ %d fps)"
               " -> %s (%.2f MiB in %.2f s)\n",
               res.n_frames, res.t_start_s, res.t_end_s, res.slowdown, res.fps, job.out_mp4, sz_mb,
               res.render_wall_s);
    }
    return 0;
}
