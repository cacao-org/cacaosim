// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_ctrl_main.c
 * @brief   Standalone CLI front-end (`cacaosim-CTRL`) for the interactive AO bench TUI
 *
 * Architectural Role in `cacaosim-CTRL`:
 *   Provides the standalone executable entry point (`cacaosim-CTRL`, also invoked via
 *   `cacaosim-bench gui`) for configuring, wiring, inspecting, deploying, and monitoring
 *   multi-stage Adaptive Optics `.bench` simulations. Specifically, this front-end:
 *     1. Initializes the C locale (`LC_CTYPE`) for UTF-8 box-drawing and spectral block glyphs.
 *     2. Integrates with `milk_help.h` so `milk` tooling can query `-h`, `-h1`, `-h2`, and `-hm`
 *        standardized help banners consistently across all `milk` executables.
 *     3. Parses workspace, deployment, atmospheric turbulence, palette theme, color depth, and
 *        7-bit ASCII terminal override flags into `cacaosim_tui_opts_t`.
 *     4. Discovers the executable directory (`opts.exe_dir`) and resolves shorthand `.bench`
 *        arguments against active `MILK_SHM_DIR` state and example search paths before handing
 *        control to `cacaosim_tui_run()`.
 *
 * Design Rationale & Motivation:
 *   - Decoupling CLI argument parsing from the core TUI state machine (`cacaosim_tui.c`) keeps
 *     the configurator embeddable inside `libmilkcacaosim.so`, enabling headless plain-text
 *     frame snapshots (`cacaosim_tui_render_headless()`) in `ctest` suites without spawning a
 *     pseudo-terminal or linking `CLIcore`.
 *   - Resolving `opts.exe_dir` via `/proc/self/exe` at startup guarantees that interactive
 *     deployment commands (`[f:Deploy Fused]`, `[M:Deploy Modular]`, `[g:InitSHM]`) find their
 *     matching `milk-fpsexec-cacaosim-...` binaries in both local `_build/` trees and installed
 *     prefixes even when the build directory is not on `$PATH`.
 *   - Multi-tier `.bench` path resolution allows zero-argument `cacaosim-CTRL` invocations on an
 *     active RTC host to automatically attach to `$MILK_SHM_DIR/csim_active.bench`, while also
 *     allowing bare template filenames (e.g., `two_stage_coro.bench`) to resolve seamlessly from
 *     any current working directory.
 */

#include <libgen.h>
#include <limits.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "milk_help.h"
#include "bench/cacaosim_tui.h"
#include "common/cacaosim_cli_util.h"

/* Standardized one-line and multi-line descriptions queried by milk_help (-h1 / -h2) */
static const char g_desc_short[] =
    "Interactive milk-CTRL-style AO hardware bench configurator and status GUI";

static const char g_desc_long[] =
    "Interactive flicker-free terminal GUI (modeled after milk-CTRL) for selecting,\n"
    "arranging, wiring, inspecting, saving, deploying, and monitoring cacaosim\n"
    "multi-stage Adaptive Optics hardware benches (.bench). Supports DMs, TTMs,\n"
    "dichroic/gray beamsplitters, coronagraphs with LOWFS pickoffs, Pyramid/SH/Zernike\n"
    "wavefront sensors, focal-plane science cameras, SGR mouse, and live MILK_SHM_DIR\n"
    "telemetry.";

static void print_help_full(const char *prog, int color)
{
    milk_help_banner(prog, g_desc_short, color);

    milk_help_section("Usage", color);
    if (color)
    {
        printf("  " MH_CMD "%s" MH_RST " [" MH_OPT "options" MH_RST "] ["
               MH_ARG "config.bench" MH_RST "]\n\n",
               prog);
    }
    else
    {
        printf("  %s [options] [config.bench]\n\n", prog);
    }

    milk_help_section("Workspace & File Options", color);
    cacaosim_cli_print_opt(color, "-c, --config", "<file.bench>",
                           "Load or create .bench file (defaults to active SHM bench or template)");
    cacaosim_cli_print_opt(color, "-s, --status", NULL,
                           "Start directly on F5:STATUS live MILK_SHM_DIR monitor tab");
    cacaosim_cli_print_opt(color, "--schematic", NULL,
                           "Start directly on F3:SCHEMATIC full-screen optical diagram tab");
    cacaosim_cli_print_opt(color, "--mode", "<fused|modular>",
                           "Default deployment engine mode (default: fused)");
    cacaosim_cli_print_opt(color, "--atmturb", NULL,
                           "Enable milk-fpsexec-atmturb-mkwfs launch on deploy");
    cacaosim_cli_print_opt(color, "--seeing", "<arcsec>",
                           "Atmospheric seeing [arcsec] when --atmturb is active (default: 0.8)");
    printf("\n");

    milk_help_section("Display & Theme Options", color);
    cacaosim_cli_print_opt(color, "--theme", "<name>",
                           "milk palette: dark (default), night, accessible, light, nordic");
    cacaosim_cli_print_opt(color, "--ascii", NULL,
                           "Pure 7-bit ASCII borders, arrows, and spectrum bars");
    cacaosim_cli_print_opt(color, "-p, --pretty", NULL, "Force 24-bit TrueColor ANSI output");
    cacaosim_cli_print_opt(color, "-t, --text", NULL,
                           "Monochrome terminal output (no color escapes)");
    printf("\n");

    milk_help_section("Help Options", color);
    cacaosim_cli_print_opt(color, "-h, --help", NULL, "Show full help message");
    cacaosim_cli_print_opt(color, "-h1", NULL, "One-line summary");
    cacaosim_cli_print_opt(color, "-h2", NULL, "Verbose description");
    cacaosim_cli_print_opt(color, "-hm", NULL, "Monochrome help (no ANSI color)");
    printf("\n");

    const char *see_also[] = {
        "cacaosim-bench-view:One-shot CLI & watch-mode optical bench visualizer",
        "cacaosim-bench:Turnkey AO bench launcher (gui, view, start, status, stop)",
        "milk-CTRL:Live milk shared-memory & FPS overview monitor",
    };
    milk_help_see_also(see_also, 3, color);
}

/**
 * main() - CLI entry point for the `cacaosim-CTRL` interactive AO hardware configurator
 * @argc: Argument count
 * @argv: Argument vector
 *
 * Role:
 *   Configures UTF-8 locale handling, intercepts standardized `milk_help` flags, parses CLI
 *   options into `cacaosim_tui_opts_t`, resolves any `.bench` target path, and runs the
 *   interactive terminal session via `cacaosim_tui_run()`.
 *
 * Rationale:
 *   Calling `setlocale(LC_CTYPE, "")` first ensures standard C character classification and
 *   terminal locale detection reflect the user's UTF-8 environment before `milk_help` or ANSI
 *   capability detection runs. Accepting the `.bench` path either via `-c/--config` or as a
 *   positional argument matches both `cacaosim-bench` and `milk-CTRL` CLI ergonomics.
 *
 * Return: 0 on clean exit or help display, 1 on invalid CLI flag/theme, or non-zero if
 *         `cacaosim_tui_run()` encounters a fatal terminal initialization error.
 */
int main(int argc, char **argv)
{
    /* Activate environment UTF-8 locale before help and terminal capability checks */
    setlocale(LC_CTYPE, "");
    int hact = milk_help_init(argc, argv, g_desc_short, g_desc_long);
    if (hact == MH_ACTION_H1 || hact == MH_ACTION_H2)
    {
        return 0;
    }
    if (hact == MH_ACTION_HELP || hact == MH_ACTION_MONO)
    {
        print_help_full(argv[0], hact == MH_ACTION_HELP);
        return 0;
    }

    cacaosim_tui_opts_t opts;
    cacaosim_tui_opts_defaults(&opts);
    cacaosim_cli_get_exe_dir(argv[0], opts.exe_dir, sizeof(opts.exe_dir));

    const char *bench_arg = NULL;

    /* Parse workspace, deployment, theme, and color-mode CLI overrides */
    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        if (strcmp(a, "-s") == 0 || strcmp(a, "--status") == 0)
        {
            opts.initial_view = CACAOSIM_TUI_VIEW_STATUS;
        }
        else if (strcmp(a, "--schematic") == 0)
        {
            opts.initial_view = CACAOSIM_TUI_VIEW_SCHEMATIC;
        }
        else if (strcmp(a, "--ascii") == 0)
        {
            opts.ascii_only = 1;
        }
        else if (strcmp(a, "-p") == 0 || strcmp(a, "--pretty") == 0)
        {
            opts.color_level = 3;
        }
        else if (strcmp(a, "-t") == 0 || strcmp(a, "--text") == 0 || strcmp(a, "--no-color") == 0)
        {
            opts.color_level = 0;
        }
        else if (strcmp(a, "--atmturb") == 0)
        {
            opts.with_atmturb = 1;
        }
        else if (strcmp(a, "--theme") == 0 && i + 1 < argc)
        {
            int th = cacaosim_view_theme_from_name(argv[++i]);
            if (th < 0)
            {
                fprintf(stderr, MH_ERR "Unknown theme '%s'" MH_RST
                        " (choose: dark, night, accessible, light, nordic)\n",
                        argv[i]);
                return 1;
            }
            opts.theme = th;
        }
        else if ((strcmp(a, "-c") == 0 || strcmp(a, "--config") == 0) && i + 1 < argc)
        {
            bench_arg = argv[++i];
        }
        else if (strcmp(a, "--mode") == 0 && i + 1 < argc)
        {
            opts.deploy_mode = (strcasecmp(argv[++i], "modular") == 0) ? 1 : 0;
        }
        else if (strcmp(a, "--seeing") == 0 && i + 1 < argc)
        {
            opts.seeing_arcsec = strtof(argv[++i], NULL);
        }
        else if (a[0] == '-')
        {
            fprintf(stderr, MH_ERR "Unknown option '%s'" MH_RST " (try %s -h)\n", a, argv[0]);
            return 1;
        }
        else if (bench_arg == NULL)
        {
            bench_arg = a;
        }
    }

    char resolved[PATH_MAX];
    cacaosim_cli_resolve_bench(bench_arg, opts.exe_dir, 1, resolved, sizeof(resolved));
    return cacaosim_tui_run(resolved[0] ? resolved : NULL, &opts);
}
