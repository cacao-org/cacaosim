// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    view_main.c
 * @brief   CLI entry point for `cacaosim-bench-view`
 */

#include <errno.h>
#include <limits.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "milk_help.h"
#include "bench/cacaosim_bench_schema.h"
#include "common/cacaosim_cli_util.h"
#include "tui/cacaosim_tui.h"
#include "view/view_internal.h"

/** One-line CLI summary passed to milk_help_init() (-h1) and help banners. */
static const char g_desc_short[] =
    "Graphical ANSI/UTF-8 optical bench (.bench) visualizer and launcher";

/** Multi-line architectural summary passed to milk_help_init() (-h2). */
static const char g_desc_long[] =
    "Parses a declarative cacaosim .bench file, validates the multi-stage optical DAG,\n"
    "propagates 32-bin (0.40..2.40 um) stellar photometry across all dichroic/coronagraph\n"
    "arms, and renders a milk-styled TrueColor/256/mono optical schematic with 2D pupil\n"
    "preview, spectral sparklines, live MILK_SHM_DIR stream status, and interactive\n"
    "edit/deploy/stop TUI controls.";

static void print_opt_line(int c, const char *opt, const char *arg, const char *desc)
{
    cacaosim_cli_print_opt(c, opt, arg, desc);
}

/**
 * print_help_full() - Render the complete categorized milk-styled CLI reference to stdout
 * @prog:  Invoked program name (argv[0]) displayed in the banner and usage synopsis
 * @color: Non-zero for ANSI-colored output (-h on TTY), 0 for monochrome (-hm or piped help)
 *
 * Role: Displays Usage, Workflow Modes, Display & Theme Options, Deploy Options, Help Options,
 * and cross-references ("See Also") conforming to milk's CLI help standard.
 *
 * Rationale: Grouping flags by operator intent (Workflow vs Display vs Deploy) makes it obvious
 * that cacaosim-bench-view supports one-shot rendering, --watch live reload, --init template
 * creation, --deploy launch, and -i / --gui interactive TUI escalation from one unified tool.
 */
static void print_help_full(const char *prog, int color)
{
    milk_help_banner(prog, g_desc_short, color);

    milk_help_section("Usage", color);
    if (color)
    {
        printf("  " MH_CMD "%s" MH_RST " [" MH_OPT "options" MH_RST "] "
               MH_ARG "<config.bench>" MH_RST "\n\n",
               prog);
    }
    else
    {
        printf("  %s [options] <config.bench>\n\n", prog);
    }

    milk_help_section("Workflow Modes", color);
    print_opt_line(color, "(default)", NULL,
                   "Render optical schematic, spectra, and hardware tables once");
    print_opt_line(color, "-c, --config", "<file.bench>",
                   "Explicit .bench configuration path (or pass as positional arg)");
    print_opt_line(color, "-i, --interactive", NULL,
                   "Launch milk-CTRL-style builder & status TUI (cacaosim-CTRL)");
    print_opt_line(color, "-g, --gui", NULL,
                   "Alias for -i / --interactive hardware configuration GUI");
    print_opt_line(color, "-w, --watch", NULL,
                   "Auto-reload diagram live whenever <config.bench> is saved on disk");
    print_opt_line(color, "--init", "<file.bench>",
                   "Write a commented starter 2-stage .bench template to edit");
    print_opt_line(color, "-d, --deploy, --run", NULL,
                   "Validate, deploy & start via cacaosim-bench, then visualize");
    printf("\n");

    milk_help_section("Options Reference & Schema Export", color);
    print_opt_line(color, "--list-options", NULL,
                   "List all .bench, FPS compute unit, and CLI options and exit");
    print_opt_line(color, "--section", "<name>",
                   "Filter --list-options by .bench section (bench, dm, pyrwfs, ...)");
    print_opt_line(color, "--search", "<query>",
                   "Filter --list-options by substring across keys & descriptions");
    print_opt_line(color, "--fps", "<unit|all>",
                   "Filter --list-options to one or all MILK_RUNNABLE FPS units");
    print_opt_line(color, "--live", NULL,
                   "Filter --list-options to FPFLAG_WRITERUN live-tunable FPS params");
    print_opt_line(color, "--format", "<table|markdown|json>",
                   "Output format for --list-options (default: table)");
    print_opt_line(color, "--output", "<file>",
                   "Write --list-options output to <file> instead of stdout");
    printf("\n");

    milk_help_section("Display & Theme Options", color);
    print_opt_line(color, "-p, --pretty, --color", NULL,
                   "Force TrueColor ANSI output even when piped (e.g. | less -R)");
    print_opt_line(color, "-t, --text, --no-color", NULL,
                   "Plain monochrome text output (no ANSI color escapes)");
    print_opt_line(color, "--ascii", NULL, "Pure 7-bit ASCII box-drawing and spectrum bars");
    print_opt_line(color, "--theme", "<name>",
                   "milk palette: dark (default), night, accessible, light, nordic");
    print_opt_line(color, "--compact", NULL,
                   "Show overview + optical schematic only (omit hardware tables)");
    print_opt_line(color, "--no-shm", NULL, "Do not probe MILK_SHM_DIR for live .im.shm status");
    print_opt_line(color, "--no-footer", NULL, "Omit CLI workflow footer line");
    print_opt_line(color, "-W, --width", "<cols>", "Override panel width in columns [76..124]");
    printf("\n");

    milk_help_section("Deploy & Plan-Compiler Options", color);
    print_opt_line(color, "--mode", "<fused|modular>",
                   "Execution mode for deploy/plan, or filter for --list-options");
    print_opt_line(color, "--atmturb", NULL,
                   "Also launch milk-fpsexec-atmturb-mkwfs turbulence stream");
    print_opt_line(color, "--seeing", "<arcsec>",
                   "Seeing [arcsec] when --atmturb is enabled (default: 0.7)");
    print_opt_line(color, "--emit-plan", "<dir>",
                   "Compile .bench (or --flat) into fpspipe plan files in <dir>");
    print_opt_line(color, "--flat", NULL,
                   "Emit flat single-stage plan without a .bench file (--emit-plan)");
    print_opt_line(color, "--staged-bench", "<path>",
                   "Write staged .bench copy for htsim (--emit-plan)");
    print_opt_line(color, "--active-bench-arg", "<str>",
                   "Override .bench_file string written to params.batch");
    print_opt_line(color, "--rate", "<hz>",
                   "Override master frame rate [Hz] in emitted plan");
    print_opt_line(color, "--oversample", "<int>",
                   "Override temporal oversampling factor K in emitted plan");
    print_opt_line(color, "--backend", "<0|1|2>",
                   "Override compute backend (0=auto, 1=CPU, 2=CUDA) in plan");
    print_opt_line(color, "--nwf / --nact", "<int>",
                   "Flat-mode pupil grid [px] / DM actuator count (--flat)");
    print_opt_line(color, "--wfs-ncam / --fp-ncam", "<int>",
                   "Flat-mode WFS / science camera size [px] (--flat)");
    print_opt_line(color, "--mod-rad", "<l/D>",
                   "Flat-mode Pyramid modulation radius [lambda/D] (--flat)");
    printf("\n");

    milk_help_section("Help Options", color);
    print_opt_line(color, "-h, --help", NULL, "Show full help message");
    print_opt_line(color, "-h1", NULL, "One-line summary");
    print_opt_line(color, "-h2", NULL, "Verbose description");
    print_opt_line(color, "-hm", NULL, "Monochrome help (no ANSI color)");
    printf("\n");

    const char *see_also[] = {
        "cacaosim-bench:Turnkey AO bench launcher (view, edit, tui, start, status, stop)",
        "milk-fpsexec-cacaosim-htsim:Fused multi-stage DAG hardware simulator",
        "milk-stream-graph:Inspect live SHM stream lineage in MILK_SHM_DIR",
    };
    milk_help_see_also(see_also, 3, color);
}

static void get_exe_dir(const char *argv0, char *out_dir, size_t cap)
{
    cacaosim_cli_get_exe_dir(argv0, out_dir, cap);
}

static int resolve_bench_file(const char *spec, const char *exe_dir, char *out, size_t cap)
{
    return cacaosim_cli_resolve_bench(spec, exe_dir, 0, out, cap);
}


/**
 * main() - CLI entry point for the cacaosim-bench-view optical bench schematic visualizer
 * @argc: Command-line argument count.
 * @argv: Command-line argument vector.
 *
 * Role: Initializes UTF-8 locale handling and standard milk CLI help hooks (-h1, -h2, -h, --help,
 * --help-mono), parses rendering and workflow flags, optionally writes a starter .bench template
 * (--init), resolves preset shorthand names via resolve_bench_file(), and dispatches to one of
 * four execution paths:
 *   1. Full-screen interactive configurator (-i / --interactive / -g / --gui) via
 *      cacaosim_tui_run(), supporting live MILK_SHM_DIR auto-discovery when no .bench argument is
 *      supplied.
 *   2. Continuous file & SHM watch loop (-w / --watch) via view_run_watch_or_tui().
 *   3. Pre-validated simulation launch (-d / --deploy / --run) followed by a 150 ms SHM settle
 *      pause and a live-annotated schematic snapshot.
 *   4. Default one-shot stream-oriented schematic rendering to stdout via
 *      cacaosim_bench_render_file().
 *
 * Rationale: Consolidating quick scrollback inspection, starter template scaffolding, continuous
 * watch reloads, one-command deploy-and-verify, and seamless escalation into cacaosim-CTRL behind
 * a single fast startup binary gives AO engineers a frictionless workflow across interactive
 * workstations, remote SSH sessions, cacaosim-bench shell wrappers, and automated CI logs. Calling
 * setlocale(LC_CTYPE, "") upfront ensures standard C/POSIX character-classification routines align
 * with the terminal's UTF-8 environment, while milk_help_init() guarantees uniform flag discovery
 * across the entire milk ecosystem.
 *
 * Return: 0 on successful help display, render, watch session, TUI exit, or deployment; 1 on
 * invalid CLI flags, missing target file, parse/topology validation failure, or deploy error.
 */
int main(int argc, char **argv)
{
    /* Enable environment UTF-8 locale and handle standard milk help queries (-h1/-h2/-h) */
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

    cacaosim_view_opts_t opts;
    cacaosim_view_opts_defaults(&opts);
    cacaosim_plan_opts_t popts;
    cacaosim_plan_opts_defaults(&popts);

    const char *bench_arg     = NULL;
    const char *init_path     = NULL;
    const char *emit_plan_dir = NULL;
    const char *deploy_mode   = "fused";
    const char *opt_section   = NULL;
    const char *opt_search    = NULL;
    const char *opt_fps       = NULL;
    const char *opt_format    = "table";
    const char *opt_output    = NULL;
    int         list_options  = 0;
    int         opt_live_only = 0;
    int         mode_explicit = 0;
    int         watch_mode    = 0;
    int         inter_mode    = 0;
    int         do_deploy     = 0;
    int         with_atmturb  = 0;
    float       seeing        = 0.8f;

    /* Parse CLI options; first non-option positional token is treated as the .bench target */
    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        if (strcmp(a, "-p") == 0 || strcmp(a, "--pretty") == 0 || strcmp(a, "--color") == 0)
        {
            opts.color_level = 3;
        }
        else if (strcmp(a, "-t") == 0 || strcmp(a, "--text") == 0 || strcmp(a, "--no-color") == 0)
        {
            opts.color_level = 0;
        }
        else if (strcmp(a, "--ascii") == 0)
        {
            opts.ascii_only = 1;
        }
        else if (strcmp(a, "--compact") == 0)
        {
            opts.show_tables = 0;
        }
        else if (strcmp(a, "--no-shm") == 0)
        {
            opts.check_shm = 0;
        }
        else if (strcmp(a, "--no-footer") == 0)
        {
            opts.show_footer = 0;
        }
        else if (strcmp(a, "-w") == 0 || strcmp(a, "--watch") == 0)
        {
            watch_mode = 1;
        }
        else if (strcmp(a, "-i") == 0 || strcmp(a, "--interactive") == 0 ||
                 strcmp(a, "-g") == 0 || strcmp(a, "--gui") == 0)
        {
            inter_mode = 1;
        }
        else if (strcmp(a, "-d") == 0 || strcmp(a, "--deploy") == 0 || strcmp(a, "--run") == 0)
        {
            do_deploy = 1;
        }
        else if (strcmp(a, "--atmturb") == 0)
        {
            with_atmturb = 1;
        }
        else if (strcmp(a, "--flat") == 0)
        {
            popts.flat_mode = 1;
        }
        else if (strcmp(a, "--list-options") == 0)
        {
            list_options = 1;
        }
        else if (strcmp(a, "--live") == 0)
        {
            opt_live_only = 1;
        }
        else if (strcmp(a, "--section") == 0 && i + 1 < argc)
        {
            opt_section = argv[++i];
        }
        else if (strcmp(a, "--search") == 0 && i + 1 < argc)
        {
            opt_search = argv[++i];
        }
        else if (strcmp(a, "--fps") == 0 && i + 1 < argc)
        {
            opt_fps = argv[++i];
        }
        else if (strcmp(a, "--format") == 0 && i + 1 < argc)
        {
            opt_format = argv[++i];
        }
        else if ((strcmp(a, "--output") == 0 || strcmp(a, "-o") == 0) && i + 1 < argc)
        {
            opt_output = argv[++i];
        }
        else if ((strcmp(a, "--theme") == 0) && i + 1 < argc)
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
        else if ((strcmp(a, "-W") == 0 || strcmp(a, "--width") == 0) && i + 1 < argc)
        {
            opts.width = atoi(argv[++i]);
        }
        else if ((strcmp(a, "--config") == 0 || strcmp(a, "-c") == 0) && i + 1 < argc)
        {
            bench_arg = argv[++i];
        }
        else if (strcmp(a, "--init") == 0 && i + 1 < argc)
        {
            init_path = argv[++i];
        }
        else if (strcmp(a, "--emit-plan") == 0 && i + 1 < argc)
        {
            emit_plan_dir = argv[++i];
        }
        else if (strcmp(a, "--staged-bench") == 0 && i + 1 < argc)
        {
            snprintf(popts.staged_bench, sizeof(popts.staged_bench), "%s", argv[++i]);
        }
        else if (strcmp(a, "--active-bench-arg") == 0 && i + 1 < argc)
        {
            snprintf(popts.active_bench_arg, sizeof(popts.active_bench_arg), "%s", argv[++i]);
        }
        else if (strcmp(a, "--mode") == 0 && i + 1 < argc)
        {
            deploy_mode   = argv[++i];
            mode_explicit = 1;
        }
        else if (strcmp(a, "--seeing") == 0 && i + 1 < argc)
        {
            seeing = strtof(argv[++i], NULL);
        }
        else if (strcmp(a, "--rate") == 0 && i + 1 < argc)
        {
            popts.rate_override = strtof(argv[++i], NULL);
        }
        else if (strcmp(a, "--oversample") == 0 && i + 1 < argc)
        {
            popts.oversample_override = (uint32_t) strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--backend") == 0 && i + 1 < argc)
        {
            popts.backend = atoi(argv[++i]);
        }
        else if (strcmp(a, "--nwf") == 0 && i + 1 < argc)
        {
            popts.flat_nwf = (uint32_t) strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--nact") == 0 && i + 1 < argc)
        {
            popts.flat_nact = (uint32_t) strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--wfs-ncam") == 0 && i + 1 < argc)
        {
            popts.flat_wfs_ncam = (uint32_t) strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--fp-ncam") == 0 && i + 1 < argc)
        {
            popts.flat_fp_ncam = (uint32_t) strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--mod-rad") == 0 && i + 1 < argc)
        {
            popts.flat_mod_rad = strtof(argv[++i], NULL);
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

    /* Handle --list-options query / schema export without requiring a .bench argument */
    if (list_options)
    {
        cacaosim_schema_filter_t flt;
        cacaosim_schema_filter_defaults(&flt);
        flt.section   = opt_section;
        flt.search    = opt_search;
        flt.mode      = mode_explicit ? deploy_mode : NULL;
        flt.fps_unit  = opt_fps;
        flt.live_only = opt_live_only;

        if (opt_section != NULL && opt_fps == NULL && !opt_live_only)
        {
            flt.include_fps = 0;
            flt.include_cli = 0;
        }
        else if ((opt_fps != NULL || opt_live_only) && opt_section == NULL)
        {
            flt.include_bench = 0;
            flt.include_cli   = 0;
        }
        else if (mode_explicit && opt_fps == NULL && !opt_live_only)
        {
            flt.include_fps = 0;
            flt.include_cli = 0;
        }

        FILE *out_fp = stdout;
        if (opt_output != NULL && opt_output[0] != '\0')
        {
            out_fp = fopen(opt_output, "wb");
            if (out_fp == NULL)
            {
                fprintf(stderr, "[cacaosim] Cannot open '%s' for writing: %s\n", opt_output,
                        strerror(errno));
                return 1;
            }
        }

        int rc = 0;
        if (strcmp(opt_format, "json") == 0)
        {
            rc = cacaosim_schema_render_json(&flt, out_fp);
        }
        else if (strcmp(opt_format, "markdown") == 0 || strcmp(opt_format, "md") == 0)
        {
            rc = cacaosim_schema_render_markdown(&flt, out_fp);
        }
        else if (strcmp(opt_format, "table") == 0)
        {
            int use_color = (opts.color_level > 0) ||
                            (opts.color_level < 0 && opt_output == NULL && isatty(STDOUT_FILENO));
            rc = cacaosim_schema_render_table(&flt, use_color, out_fp);
        }
        else
        {
            fprintf(stderr,
                    "[cacaosim] Unknown --format '%s' (expected: table, markdown, json)\n",
                    opt_format);
            rc = -1;
        }

        if (out_fp != stdout && fclose(out_fp) != 0)
        {
            rc = -1;
        }
        return (rc == 0) ? 0 : 1;
    }

    /* Write starter .bench file if requested, and immediately render/open it unless overridden */
    if (init_path != NULL)
    {
        if (view_write_starter_template(init_path) != 0)
        {
            return 1;
        }
        printf("[cacaosim-bench-view] Created starter configuration '%s'\n", init_path);
        if (bench_arg == NULL)
        {
            bench_arg = init_path;
        }
    }

    char exe_dir[PATH_MAX];
    char resolved[PATH_MAX];
    get_exe_dir(argv[0], exe_dir, sizeof(exe_dir));

    /* Emit declarative fpspipe deployment plan files and exit when --emit-plan is requested */
    if (emit_plan_dir != NULL)
    {
        if (strcmp(deploy_mode, "modular") == 0)
        {
            popts.modular_mode = 1;
        }
        else if (strcmp(deploy_mode, "fused") == 0)
        {
            popts.modular_mode = 0;
        }
        else
        {
            fprintf(stderr, "[cacaosim] Invalid --mode '%s' (expected fused or modular)\n",
                    deploy_mode);
            return 1;
        }
        popts.with_atmturb  = with_atmturb;
        popts.seeing_arcsec = seeing;

        const char *plan_bench = NULL;
        if (!popts.flat_mode)
        {
            if (bench_arg == NULL)
            {
                fprintf(stderr, "[cacaosim] --emit-plan requires <config.bench> or --flat\n");
                return 1;
            }
            resolve_bench_file(bench_arg, exe_dir, resolved, sizeof(resolved));
            plan_bench = resolved;
        }

        char err_buf[512] = { 0 };
        if (cacaosim_bench_emit_plan(plan_bench, emit_plan_dir, &popts, err_buf,
                                     sizeof(err_buf)) != 0)
        {
            fprintf(stderr, "[cacaosim] ERROR: %s\n", err_buf);
            return 1;
        }
        return 0;
    }

    /* Hand off -i / --gui to cacaosim-CTRL; NULL bench_arg triggers live MILK_SHM_DIR discovery */
    if (inter_mode)
    {
        cacaosim_tui_opts_t topts;
        cacaosim_tui_opts_defaults(&topts);
        topts.color_level   = opts.color_level;
        topts.theme         = opts.theme;
        topts.ascii_only    = opts.ascii_only;
        topts.with_atmturb  = with_atmturb;
        topts.seeing_arcsec = seeing;
        topts.deploy_mode   = (strcmp(deploy_mode, "modular") == 0) ? 1 : 0;
        snprintf(topts.exe_dir, sizeof(topts.exe_dir), "%.511s", exe_dir);
        if (bench_arg != NULL)
        {
            resolve_bench_file(bench_arg, exe_dir, resolved, sizeof(resolved));
            return cacaosim_tui_run(resolved, &topts);
        }
        return cacaosim_tui_run(NULL, &topts);
    }

    /* Non-interactive modes require a target .bench path or preset name */
    if (bench_arg == NULL)
    {
        print_help_full(argv[0], isatty(STDOUT_FILENO));
        return 1;
    }

    resolve_bench_file(bench_arg, exe_dir, resolved, sizeof(resolved));

    if (watch_mode)
    {
        view_run_watch_or_tui(resolved, exe_dir, &opts, 0, with_atmturb, seeing);
        return 0;
    }

    /* Pre-validate syntax & topology, deploy via cacaosim-bench start, then render live view */
    if (do_deploy)
    {
        cacaosim_bench_cfg_t cfg;
        cacaosim_bench_ctx_t ctx;
        char                 err_buf[256] = { 0 };
        if (cacaosim_bench_load_file(resolved, &cfg, err_buf, sizeof(err_buf)) != 0)
        {
            cacaosim_bench_render_error(resolved, NULL, err_buf, &opts, stdout);
            return 1;
        }
        if (cacaosim_bench_analyze(&ctx, &cfg, err_buf, sizeof(err_buf)) != 0)
        {
            cacaosim_bench_render_error(resolved, &cfg, err_buf, &opts, stdout);
            return 1;
        }
        char status_msg[320] = { 0 };
        int  rc = cacaosim_cli_run_bench_action(exe_dir, "start", resolved, deploy_mode,
                                                with_atmturb, seeing, status_msg,
                                                sizeof(status_msg));
        cacaosim_bench_render_file(resolved, &opts, stdout);
        printf("  %s\n", status_msg);
        return (rc == 0) ? 0 : 1;
    }

    /* Default path: one-shot stream-oriented schematic render to stdout */
    return (cacaosim_bench_render_file(resolved, &opts, stdout) == 0) ? 0 : 1;
}
