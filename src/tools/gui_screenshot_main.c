// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    gui_screenshot_main.c
 * @brief   Native C TrueColor PNG screenshot CLI (`cacaosim-gui-screenshot`)
 *
 * Replaces the Python+PIL+PTY `scripts/cacaosim-gui-screenshot` with direct in-memory cell
 * rasterization via `cacaosim_tui_render_screenshot_png()` and OpenMP parallelism in `--outdir`
 * mode, achieving ~40x speedup with zero Python dependencies.
 */

#include <dirent.h>
#include <limits.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bench/cacaosim_bench.h"
#include "common/cacaosim_cli_util.h"
#include "common/cacaosim_raster.h"
#include "tui/cacaosim_tui.h"
#include "view/cacaosim_bench_view.h"

static void print_help(const char *prog)
{
    printf(
        "Usage: %s [options] [bench]\n\n"
        "Render TrueColor PNG screenshots of cacaosim-CTRL (.bench GUI).\n\n"
        "Options:\n"
        "  -c, --config <file>          Path to .bench configuration\n"
        "  -o, --output <file.png>      Single output PNG path\n"
        "      --outdir <dir>           Generate report GUI screenshot suite into directory\n"
        "      --view <name>            builder|schematic|tables|status|source\n"
        "                               (default: schematic)\n"
        "      --cols <N>               Override terminal columns\n"
        "      --rows <N>               Override terminal rows\n"
        "      --title <str>            Override window titlebar string\n"
        "      --theme <name>           dark|night|accessible|light|nordic (default: dark)\n"
        "      --include-status <mode>  auto|always|never in --outdir mode (default: auto)\n"
        "      --isolate-shm            Do not probe active MILK_SHM_DIR streams\n"
        "      --keep-existing          Skip rendering files that already exist in --outdir\n"
        "  -h, --help                   Show this help message\n"
        "  -h1, --help-oneline          One-line summary\n"
        "  -h2, --help-description      Verbose description\n"
        "  -hm, --help-mono             Monochrome help\n",
        prog);
}

static int parse_view_name(const char *s)
{
    if (s == NULL)
    {
        return -1;
    }
    if (strcasecmp(s, "builder") == 0)
    {
        return CACAOSIM_TUI_VIEW_BUILDER;
    }
    if (strcasecmp(s, "schematic") == 0)
    {
        return CACAOSIM_TUI_VIEW_SCHEMATIC;
    }
    if (strcasecmp(s, "tables") == 0)
    {
        return CACAOSIM_TUI_VIEW_TABLES;
    }
    if (strcasecmp(s, "status") == 0)
    {
        return CACAOSIM_TUI_VIEW_STATUS;
    }
    if (strcasecmp(s, "source") == 0)
    {
        return CACAOSIM_TUI_VIEW_SOURCE;
    }
    return -1;
}

static const char *view_name_str(int view_id)
{
    static const char *const names[CACAOSIM_TUI_VIEW_COUNT] = {
        "builder", "schematic", "tables", "status", "source",
    };
    return (view_id >= 0 && view_id < CACAOSIM_TUI_VIEW_COUNT) ? names[view_id] : "schematic";
}

static int has_live_shm_streams(const char *shm_dir)
{
    if (shm_dir == NULL || shm_dir[0] == '\0')
    {
        return 0;
    }
    DIR *d = opendir(shm_dir);
    if (d == NULL)
    {
        return 0;
    }
    int            found = 0;
    struct dirent *de    = NULL;
    while ((de = readdir(d)) != NULL)
    {
        size_t len = strlen(de->d_name);
        if (len > 7u && strcmp(de->d_name + len - 7u, ".im.shm") == 0)
        {
            found = 1;
            break;
        }
    }
    closedir(d);
    return found;
}

static const char *path_basename_ptr(const char *path)
{
    const char *sl = strrchr(path, '/');
    return (sl != NULL && sl[1] != '\0') ? (sl + 1) : path;
}

static int resolve_input_bench(const char *explicit_arg, const char *exe_dir, char *out, size_t cap)
{
    out[0] = '\0';
    if (explicit_arg != NULL && explicit_arg[0] != '\0')
    {
        if (access(explicit_arg, R_OK) == 0)
        {
            if (realpath(explicit_arg, out) == NULL)
            {
                snprintf(out, cap, "%s", explicit_arg);
            }
            return 0;
        }
        cacaosim_cli_resolve_bench(explicit_arg, exe_dir, 1, out, cap);
        if (out[0] != '\0' && access(out, R_OK) == 0)
        {
            return 0;
        }
        return -1;
    }
    const char *env_b = getenv("CACAOSIM_BENCH_FILE");
    if (env_b != NULL && env_b[0] != '\0' && access(env_b, R_OK) == 0)
    {
        if (realpath(env_b, out) == NULL)
        {
            snprintf(out, cap, "%s", env_b);
        }
        return 0;
    }
    const char *shm = getenv("MILK_SHM_DIR");
    if (shm != NULL && shm[0] != '\0')
    {
        char cand[PATH_MAX];
        snprintf(cand, sizeof(cand), "%s/csim_active.bench", shm);
        if (access(cand, R_OK) == 0)
        {
            if (realpath(cand, out) == NULL)
            {
                snprintf(out, cap, "%s", cand);
            }
            return 0;
        }
    }
    return -1;
}

int main(int argc, char **argv)
{
    setlocale(LC_CTYPE, "");

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-h1") == 0 || strcmp(argv[i], "--help-oneline") == 0)
        {
            puts("capture TrueColor PNG screenshots of the cacaosim-CTRL hardware GUI");
            return 0;
        }
        if (strcmp(argv[i], "-h2") == 0 || strcmp(argv[i], "--help-description") == 0)
        {
            puts("Directly rasterize 24-bit TrueColor cacaosim-CTRL views (F2:BUILDER,\n"
                 "F3:SCHEMATIC, F4:TABLES, F5:STATUS, F6:SOURCE) into publication-ready\n"
                 "PNG screenshots for AO reports without PTY or Python dependencies.");
            return 0;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0 ||
            strcmp(argv[i], "-hm") == 0 || strcmp(argv[i], "--help-mono") == 0)
        {
            print_help(argv[0]);
            return 0;
        }
    }

    const char *bench_pos      = NULL;
    const char *bench_cfg      = NULL;
    const char *out_png        = NULL;
    const char *out_dir        = NULL;
    const char *title_override = NULL;
    const char *include_status = "auto";
    int         view_id        = CACAOSIM_TUI_VIEW_SCHEMATIC;
    int         cols           = 0;
    int         rows           = 0;
    int         theme          = CACAOSIM_THEME_DARK;
    int         isolate_shm    = 0;
    int         keep_existing  = 0;

    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        if ((strcmp(a, "-c") == 0 || strcmp(a, "--config") == 0) && i + 1 < argc)
        {
            bench_cfg = argv[++i];
        }
        else if ((strcmp(a, "-o") == 0 || strcmp(a, "--output") == 0) && i + 1 < argc)
        {
            out_png = argv[++i];
        }
        else if (strcmp(a, "--outdir") == 0 && i + 1 < argc)
        {
            out_dir = argv[++i];
        }
        else if (strcmp(a, "--view") == 0 && i + 1 < argc)
        {
            view_id = parse_view_name(argv[++i]);
            if (view_id < 0)
            {
                fprintf(stderr, "[cacaosim-gui-screenshot] Invalid --view '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (strcmp(a, "--cols") == 0 && i + 1 < argc)
        {
            cols = atoi(argv[++i]);
        }
        else if (strcmp(a, "--rows") == 0 && i + 1 < argc)
        {
            rows = atoi(argv[++i]);
        }
        else if (strcmp(a, "--title") == 0 && i + 1 < argc)
        {
            title_override = argv[++i];
        }
        else if (strcmp(a, "--theme") == 0 && i + 1 < argc)
        {
            theme = cacaosim_view_theme_from_name(argv[++i]);
            if (theme < 0)
            {
                fprintf(stderr, "[cacaosim-gui-screenshot] Unknown --theme '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (strcmp(a, "--include-status") == 0 && i + 1 < argc)
        {
            include_status = argv[++i];
        }
        else if (strcmp(a, "--isolate-shm") == 0)
        {
            isolate_shm = 1;
        }
        else if (strcmp(a, "--keep-existing") == 0)
        {
            keep_existing = 1;
        }
        else if (a[0] == '-')
        {
            fprintf(stderr, "[cacaosim-gui-screenshot] Unknown option '%s'\n", a);
            return 2;
        }
        else if (bench_pos == NULL)
        {
            bench_pos = a;
        }
    }

    char exe_dir[512];
    cacaosim_cli_get_exe_dir(argv[0], exe_dir, sizeof(exe_dir));

    char bench_path[PATH_MAX];
    if (resolve_input_bench(bench_cfg ? bench_cfg : bench_pos, exe_dir, bench_path,
                            sizeof(bench_path)) != 0)
    {
        fprintf(stderr,
                "[cacaosim-gui-screenshot] Error: No .bench file specified and no active "
                "csim_active.bench found\n");
        return 2;
    }

    cacaosim_bench_cfg_t cfg;
    char                 ebuf[256] = { 0 };
    if (cacaosim_bench_load_file(bench_path, &cfg, ebuf, sizeof(ebuf)) != 0)
    {
        fprintf(stderr, "[cacaosim-gui-screenshot] Failed to load '%s': %s\n", bench_path, ebuf);
        return 1;
    }

    const char *bench_lbl = path_basename_ptr(bench_path);
    const char *shm_dir   = getenv("MILK_SHM_DIR");
    int         live_shm  = 0;
    if (!isolate_shm && shm_dir != NULL && shm_dir[0] != '\0' && strcmp(shm_dir, "/milk/shm") != 0)
    {
        live_shm = has_live_shm_streams(shm_dir);
    }

    if (out_dir != NULL && out_dir[0] != '\0')
    {
        if (cs_mkdir_p(out_dir) != 0)
        {
            fprintf(stderr, "[cacaosim-gui-screenshot] Cannot create directory '%s'\n", out_dir);
            return 1;
        }
        int want_status = (strcmp(include_status, "always") == 0) ||
                          (strcmp(include_status, "auto") == 0 && live_shm);
        typedef struct
        {
            const char *fname;
            int         view;
        } suite_item_t;
        suite_item_t items[4] = {
            { "cacaosim_gui_schematic.png", CACAOSIM_TUI_VIEW_SCHEMATIC },
            { "cacaosim_gui_tables.png", CACAOSIM_TUI_VIEW_TABLES },
            { "cacaosim_gui_builder.png", CACAOSIM_TUI_VIEW_BUILDER },
            { "cacaosim_gui_status.png", CACAOSIM_TUI_VIEW_STATUS },
        };
        int  n_items = want_status ? 4 : 3;
        char paths[4][PATH_MAX];
        int  rcs[4] = { 0, 0, 0, 0 };

        for (int k = 0; k < n_items; k++)
        {
            snprintf(paths[k], sizeof(paths[k]), "%s/%s", out_dir, items[k].fname);
        }

#pragma omp parallel for schedule(dynamic) num_threads(n_items) if (n_items > 1)
        for (int k = 0; k < n_items; k++)
        {
            if (keep_existing && access(paths[k], F_OK) == 0)
            {
                rcs[k] = 0;
                continue;
            }
            cacaosim_tui_shot_opts_t sopts;
            cacaosim_tui_shot_opts_defaults(&sopts);
            sopts.view_id     = items[k].view;
            sopts.theme       = theme;
            sopts.scan_shm    = live_shm;
            sopts.bench_label = bench_lbl;
            rcs[k]            = cacaosim_tui_render_screenshot_png(&cfg, &sopts, paths[k]);
        }

        int failed = 0;
        for (int k = 0; k < n_items; k++)
        {
            if (rcs[k] != 0)
            {
                fprintf(stderr, "[cacaosim-gui-screenshot] Failed to write '%s'\n", paths[k]);
                failed = 1;
            }
            else
            {
                char abs_p[PATH_MAX];
                puts(realpath(paths[k], abs_p) ? abs_p : paths[k]);
            }
        }
        return failed ? 1 : 0;
    }

    char out_path[PATH_MAX];
    if (out_png != NULL && out_png[0] != '\0')
    {
        snprintf(out_path, sizeof(out_path), "%s", out_png);
    }
    else
    {
        snprintf(out_path, sizeof(out_path), "cacaosim_gui_%s.png", view_name_str(view_id));
    }

    cacaosim_tui_shot_opts_t sopts;
    cacaosim_tui_shot_opts_defaults(&sopts);
    sopts.view_id     = view_id;
    sopts.cols        = cols;
    sopts.rows        = rows;
    sopts.theme       = theme;
    sopts.scan_shm    = live_shm;
    sopts.title       = title_override;
    sopts.bench_label = bench_lbl;

    if (cacaosim_tui_render_screenshot_png(&cfg, &sopts, out_path) != 0)
    {
        fprintf(stderr, "[cacaosim-gui-screenshot] Failed to render '%s'\n", out_path);
        return 1;
    }
    char abs_p[PATH_MAX];
    puts(realpath(out_path, abs_p) ? abs_p : out_path);
    return 0;
}
