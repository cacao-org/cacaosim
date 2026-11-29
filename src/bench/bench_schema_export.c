// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_schema_export.c
 * @brief   Schema filter matching and Terminal/Markdown/JSON exporters
 */

#include <ctype.h>

#include <inttypes.h>

#include <stdio.h>

#include <stdlib.h>

#include <string.h>

#include <strings.h>

#include "bench/bench_schema_internal.h"



/* ── Internal Helpers ─────────────────────────────────────────────────────── */

static int str_contains_ci(const char *hay, const char *needle)
{
    if (needle == NULL || needle[0] == '\0')
    {
        return 1;
    }
    if (hay == NULL || hay[0] == '\0')
    {
        return 0;
    }
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p != '\0'; p++)
    {
        size_t i = 0u;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char) p[i]) == tolower((unsigned char) needle[i]))
        {
            i++;
        }
        if (i == nlen)
        {
            return 1;
        }
    }
    return 0;
}

int bench_schema_csv_has_token_ci(const char *csv, const char *tok)
{
    if (csv == NULL || tok == NULL || tok[0] == '\0')
    {
        return 0;
    }
    size_t      tlen = strlen(tok);
    const char *p    = csv;
    while (*p != '\0')
    {
        const char *comma = strchr(p, ',');
        size_t      len   = (comma != NULL) ? (size_t) (comma - p) : strlen(p);
        if (len == tlen && strncasecmp(p, tok, len) == 0)
        {
            return 1;
        }
        p = (comma != NULL) ? (comma + 1) : (p + len);
    }
    return 0;
}

static const char *mode_label(cacaosim_opt_mode_t m)
{
    if (m == CACAOSIM_OPT_MODE_FUSED)
    {
        return "fused-only";
    }
    if (m == CACAOSIM_OPT_MODE_MODULAR)
    {
        return "modular-only";
    }
    return "fused+modular";
}

static const char *fptype_label(uint64_t type)
{
    switch (type)
    {
    case FPTYPE_INT32:
        return "int32";
    case FPTYPE_UINT32:
        return "uint32";
    case FPTYPE_INT64:
        return "int64";
    case FPTYPE_UINT64:
        return "uint64";
    case FPTYPE_FLOAT32:
        return "float32";
    case FPTYPE_FLOAT64:
        return "float64";
    case FPTYPE_ONOFF:
        return "onoff";
    case FPTYPE_STREAMNAME:
        return "stream";
    case FPTYPE_FILENAME:
        return "filename";
    case FPTYPE_FITSFILENAME:
        return "fits";
    case FPTYPE_DIRNAME:
        return "dirname";
    case FPTYPE_FPSNAME:
        return "fps";
    case FPTYPE_STRING:
    case FPTYPE_STRING_NOT_STREAM:
        return "string";
    default:
        return "other";
    }
}

static const char *fps_mutability(uint64_t fpflag)
{
    if ((fpflag & FPFLAG_WRITE) == 0u)
    {
        return "output";
    }
    if ((fpflag & FPFLAG_WRITERUN) != 0u)
    {
        return "live";
    }
    return "init";
}

static void format_binding_default(const FPS_CLI_BINDING *b, char *buf, size_t cap)
{
    if (buf == NULL || cap == 0u)
    {
        return;
    }
    buf[0] = '\0';
    if (b == NULL || b->ptr == NULL)
    {
        return;
    }
    switch (b->type)
    {
    case FPTYPE_INT32:
        snprintf(buf, cap, "%" PRId32, *(const int32_t *) b->ptr);
        break;
    case FPTYPE_UINT32:
        snprintf(buf, cap, "%" PRIu32, *(const uint32_t *) b->ptr);
        break;
    case FPTYPE_INT64:
        snprintf(buf, cap, "%" PRId64, *(const int64_t *) b->ptr);
        break;
    case FPTYPE_UINT64:
        snprintf(buf, cap, "%" PRIu64, *(const uint64_t *) b->ptr);
        break;
    case FPTYPE_FLOAT32:
        snprintf(buf, cap, "%.6g", (double) (*(const float *) b->ptr));
        break;
    case FPTYPE_FLOAT64:
        snprintf(buf, cap, "%.6g", *(const double *) b->ptr);
        break;
    case FPTYPE_ONOFF:
        snprintf(buf, cap, "%s", (*(const int64_t *) b->ptr != 0) ? "ON" : "OFF");
        break;
    default:
        if (FPTYPE_IS_STRING(b->type))
        {
            snprintf(buf, cap, "%s", (const char *) b->ptr);
        }
        break;
    }
}

static const char *unit_short_name(const MILK_RUNNABLE *r)
{
    if (r == NULL || r->app.cmdkey == NULL)
    {
        return "unknown";
    }
    const char *dot = strchr(r->app.cmdkey, '.');
    return (dot != NULL && dot[1] != '\0') ? (dot + 1) : r->app.cmdkey;
}

static int bench_opt_matches(
    const cacaosim_bench_opt_t     *o,
    const cacaosim_schema_filter_t *flt)
{
    if (flt == NULL)
    {
        return 1;
    }
    if (flt->section != NULL && flt->section[0] != '\0')
    {
        if (strcasecmp(o->section, flt->section) != 0 &&
            !bench_schema_csv_has_token_ci(o->applies_to, flt->section))
        {
            return 0;
        }
    }
    if (flt->mode != NULL && flt->mode[0] != '\0')
    {
        if (strcasecmp(flt->mode, "fused-only") == 0)
        {
            if (o->mode != CACAOSIM_OPT_MODE_FUSED)
            {
                return 0;
            }
        }
        else if (strcasecmp(flt->mode, "modular") == 0)
        {
            if (o->mode == CACAOSIM_OPT_MODE_FUSED)
            {
                return 0;
            }
        }
        else if (strcasecmp(flt->mode, "fused") == 0)
        {
            if (o->mode == CACAOSIM_OPT_MODE_MODULAR)
            {
                return 0;
            }
        }
    }
    if (flt->search != NULL && flt->search[0] != '\0')
    {
        if (!str_contains_ci(o->key, flt->search) && !str_contains_ci(o->aliases, flt->search) &&
            !str_contains_ci(o->section, flt->search) &&
            !str_contains_ci(o->applies_to, flt->search) &&
            !str_contains_ci(o->category, flt->search) &&
            !str_contains_ci(o->fps_param, flt->search) &&
            !str_contains_ci(o->description, flt->search))
        {
            return 0;
        }
    }
    return 1;
}

static int fps_unit_matches(const MILK_RUNNABLE *r, const cacaosim_schema_filter_t *flt)
{
    if (flt == NULL || flt->fps_unit == NULL || flt->fps_unit[0] == '\0' ||
        strcasecmp(flt->fps_unit, "all") == 0)
    {
        return 1;
    }
    const char *sname = unit_short_name(r);
    return (strcasecmp(sname, flt->fps_unit) == 0 ||
            (r->app.cmdkey != NULL && strcasecmp(r->app.cmdkey, flt->fps_unit) == 0) ||
            (r->app.fps_name != NULL && strcasecmp(r->app.fps_name, flt->fps_unit) == 0));
}

static int fps_binding_matches(
    const MILK_RUNNABLE            *r,
    const FPS_CLI_BINDING          *b,
    const cacaosim_schema_filter_t *flt)
{
    if (flt == NULL)
    {
        return 1;
    }
    if (flt->live_only && (b->fpflag & FPFLAG_WRITERUN) == 0u)
    {
        return 0;
    }
    if (flt->search != NULL && flt->search[0] != '\0')
    {
        const char *sname = unit_short_name(r);
        if (!str_contains_ci(b->fpskeyword, flt->search) &&
            !str_contains_ci(b->descr, flt->search) && !str_contains_ci(sname, flt->search) &&
            !str_contains_ci(r->app.cmdkey, flt->search))
        {
            return 0;
        }
    }
    return 1;
}

static int cli_opt_matches(const cacaosim_cli_opt_t *c, const cacaosim_schema_filter_t *flt)
{
    if (flt == NULL || flt->search == NULL || flt->search[0] == '\0')
    {
        return 1;
    }
    return str_contains_ci(c->tool, flt->search) || str_contains_ci(c->flag, flt->search) ||
           str_contains_ci(c->group, flt->search) || str_contains_ci(c->description, flt->search);
}

static void fprint_json_str(FILE *fp, const char *s)
{
    fputc('"', fp);
    if (s != NULL)
    {
        for (const unsigned char *p = (const unsigned char *) s; *p != '\0'; p++)
        {
            if (*p == '"')
            {
                fputs("\\\"", fp);
            }
            else if (*p == '\\')
            {
                fputs("\\\\", fp);
            }
            else if (*p == '\n')
            {
                fputs("\\n", fp);
            }
            else if (*p == '\r')
            {
                fputs("\\r", fp);
            }
            else if (*p == '\t')
            {
                fputs("\\t", fp);
            }
            else if (*p < 0x20u)
            {
                fprintf(fp, "\\u%04x", (unsigned int) *p);
            }
            else
            {
                fputc((int) *p, fp);
            }
        }
    }
    fputc('"', fp);
}

static void fprint_md_cell(FILE *fp, const char *s)
{
    if (s == NULL)
    {
        return;
    }
    for (const char *p = s; *p != '\0'; p++)
    {
        if (*p == '|')
        {
            fputs("\\|", fp);
        }
        else if (*p == '\n' || *p == '\r')
        {
            fputc(' ', fp);
        }
        else
        {
            fputc(*p, fp);
        }
    }
}


/* ── Aligned Terminal Table Exporter ──────────────────────────────────────── */

int cacaosim_schema_render_table(
    const cacaosim_schema_filter_t *flt,
    int                             color,
    FILE                           *fp)
{
    cacaosim_schema_filter_t def;
    if (flt == NULL)
    {
        cacaosim_schema_filter_defaults(&def);
        flt = &def;
    }
    if (fp == NULL)
    {
        fp = stdout;
    }

    const char *c_hdr = color ? "\033[1;36m" : "";
    const char *c_key = color ? "\033[1;33m" : "";
    const char *c_dim = color ? "\033[2m" : "";
    const char *c_ok  = color ? "\033[32m" : "";
    const char *c_wrn = color ? "\033[35m" : "";
    const char *c_rst = color ? "\033[0m" : "";

    size_t total_shown = 0u;

    if (flt->include_bench)
    {
        size_t n_bench = cacaosim_schema_bench_count();
        size_t matched = 0u;
        for (size_t i = 0u; i < n_bench; i++)
        {
            if (bench_opt_matches(&cacaosim_schema_bench_table[i], flt))
            {
                matched++;
            }
        }
        if (matched > 0u)
        {
            fprintf(fp, "%s=== Declarative .bench Options (%zu) ===%s\n", c_hdr, matched, c_rst);
            fprintf(fp, "%s%-9s %-18s %-7s %-16s %-8s %-13s %s%s\n", c_dim, "SECTION", "KEY",
                    "TYPE", "DEFAULT", "UNIT", "MODE", "DESCRIPTION", c_rst);
            for (size_t i = 0u; i < n_bench; i++)
            {
                const cacaosim_bench_opt_t *o = &cacaosim_schema_bench_table[i];
                if (!bench_opt_matches(o, flt))
                {
                    continue;
                }
                const char *mc = (o->mode == M_FUSD) ? c_wrn : c_ok;
                fprintf(fp, "%-9.9s %s%-18.18s%s %-7.7s %-16.16s %-8.8s %s%-13.13s%s %s",
                        o->section, c_key, o->key, c_rst, o->type,
                        o->default_str[0] ? o->default_str : "\"\"", o->unit, mc,
                        mode_label(o->mode), c_rst, o->description);
                if (o->aliases[0] != '\0')
                {
                    fprintf(fp, " %s[aliases: %s]%s", c_dim, o->aliases, c_rst);
                }
                fputc('\n', fp);
            }
            fputc('\n', fp);
            total_shown += matched;
        }
    }

    if (flt->include_fps)
    {
        size_t                      n_units = 0u;
        const MILK_RUNNABLE *const *units   = cacaosim_list_runnables(&n_units);
        for (size_t u = 0u; u < n_units; u++)
        {
            const MILK_RUNNABLE *r = units[u];
            if (!fps_unit_matches(r, flt))
            {
                continue;
            }
            size_t umatch = 0u;
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                if (fps_binding_matches(r, &r->bindings[bi], flt))
                {
                    umatch++;
                }
            }
            if (umatch == 0u)
            {
                continue;
            }
            fprintf(fp, "%s=== FPS Unit: %s (%s, %zu params) ===%s\n", c_hdr,
                    r->app.cmdkey ? r->app.cmdkey : unit_short_name(r),
                    r->app.fps_name ? r->app.fps_name : "", umatch, c_rst);
            fprintf(fp, "%s%-20s %-8s %-16s %-7s %s%s\n", c_dim, "KEYWORD", "TYPE", "DEFAULT",
                    "ACCESS", "DESCRIPTION", c_rst);
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                const FPS_CLI_BINDING *b = &r->bindings[bi];
                if (!fps_binding_matches(r, b, flt))
                {
                    continue;
                }
                char dval[64];
                format_binding_default(b, dval, sizeof(dval));
                const char *mut = fps_mutability(b->fpflag);
                const char *mc  = (strcmp(mut, "live") == 0) ? c_ok : c_dim;
                fprintf(fp, "%s%-20.20s%s %-8.8s %-16.16s %s%-7.7s%s %s\n", c_key,
                        b->fpskeyword ? b->fpskeyword : "", c_rst, fptype_label(b->type),
                        dval[0] ? dval : "\"\"", mc, mut, c_rst, b->descr ? b->descr : "");
            }
            fputc('\n', fp);
            total_shown += umatch;
        }
    }

    if (flt->include_cli)
    {
        size_t n_cli   = cacaosim_schema_cli_count();
        size_t matched = 0u;
        for (size_t i = 0u; i < n_cli; i++)
        {
            if (cli_opt_matches(&cacaosim_schema_cli_table[i], flt))
            {
                matched++;
            }
        }
        if (matched > 0u)
        {
            fprintf(fp, "%s=== cacaosim CLI Options (%zu) ===%s\n", c_hdr, matched, c_rst);
            fprintf(fp, "%s%-20s %-22s %-18s %-10s %s%s\n", c_dim, "TOOL", "FLAG", "ARG",
                    "DEFAULT", "DESCRIPTION", c_rst);
            for (size_t i = 0u; i < n_cli; i++)
            {
                const cacaosim_cli_opt_t *c = &cacaosim_schema_cli_table[i];
                if (!cli_opt_matches(c, flt))
                {
                    continue;
                }
                fprintf(fp, "%-20.20s %s%-22.22s%s %-18.18s %-10.10s %s\n", c->tool, c_key,
                        c->flag, c_rst, c->arg, c->default_str, c->description);
            }
            fputc('\n', fp);
            total_shown += matched;
        }
    }

    if (total_shown == 0u)
    {
        fprintf(fp, "No cacaosim options matched the specified filter.\n");
    }
    return ferror(fp) ? -1 : 0;
}

/* ── GitHub-Flavored Markdown Exporter (docs/OPTIONS.md) ──────────────────── */

static const char *const g_bench_sec_order[] = {
    "bench", "common", "dm", "adc", "optic", "splitter", "coro", "wfe", "sensor", "pyrwfs", "shwfs",
    "zwfs",  "fpcam"
};

static const char *const g_bench_sec_titles[] = {
    "`[bench]` — Global Telescope, Pupil, Star & Master Clock",
    "Common Node Keys — Shared Optical Wiring & 2D Registration",
    "`[dm.<id>]` / `[ttm.<id>]` — Deformable Mirror & Tip-Tilt Mirror",
    "`[adc.<id>]` — Atmospheric Dispersion Compensator (Subaru AO188)",
    "`[optic.<id>]` — Inline Transmissive Refractive Optical Element (HWP, BS, Window)",
    "`[splitter.<id>]` — Gray & Dichroic Beamsplitter",
    "`[coro.<id>]` — Coronagraphic Masks, Lyot Stop & LOWFS Pickoff",
    "`[wfe.<id>]` / `[static_wfe.<id>]` — Inline Static Wavefront Error (`OPD [m]`)",
    "Shared Sensor Keys — Cadence, Timing & Detector Readout (`pyrwfs`, `shwfs`, `zwfs`, `fpcam`)",
    "`[pyrwfs.<id>]` — 4-Sided Pyramid Wavefront Sensor",
    "`[shwfs.<id>]` — Diffractive Shack-Hartmann Lenslet WFS",
    "`[zwfs.<id>]` — Babinet Matrix-DFT Zernike Phase-Contrast WFS",
    "`[fpcam.<id>]` / `[fpwfs.<id>]` — Focal-Plane Science & WFS Camera"
};

int cacaosim_schema_render_markdown(const cacaosim_schema_filter_t *flt, FILE *fp)
{
    cacaosim_schema_filter_t def;
    if (flt == NULL)
    {
        cacaosim_schema_filter_defaults(&def);
        flt = &def;
    }
    if (fp == NULL)
    {
        fp = stdout;
    }

    size_t                      n_units    = 0u;
    const MILK_RUNNABLE *const *units      = cacaosim_list_runnables(&n_units);
    size_t                      n_fps_tot  = 0u;
    for (size_t u = 0u; u < n_units; u++)
    {
        n_fps_tot += (size_t) units[u]->nb_bindings;
    }

    fprintf(fp,
            "# cacaosim Complete Options & Parameters Reference\n\n"
            "> **Auto-generated from `cacaosim_bench_schema.c` and runtime `MILK_RUNNABLE` "
            "introspection.**\n"
            "> Regenerate at any time with: "
            "`cacaosim-bench options --format markdown --output docs/OPTIONS.md`\n\n"
            "Summary: **%zu** `.bench` option definitions · **%zu** FPS compute units "
            "(**%zu** FPS parameters) · **%zu** CLI flags.\n\n",
            cacaosim_schema_bench_count(), n_units, n_fps_tot, cacaosim_schema_cli_count());

    if (flt->include_bench)
    {
        fprintf(fp, "## 1. Declarative `.bench` Configuration Options\n\n");
        size_t n_sec = sizeof(g_bench_sec_order) / sizeof(g_bench_sec_order[0]);
        for (size_t s = 0u; s < n_sec; s++)
        {
            const char *sec = g_bench_sec_order[s];
            size_t      cnt = 0u;
            for (size_t i = 0u; i < cacaosim_schema_bench_count(); i++)
            {
                if (strcmp(cacaosim_schema_bench_table[i].section, sec) == 0 &&
                    bench_opt_matches(&cacaosim_schema_bench_table[i], flt))
                {
                    cnt++;
                }
            }
            if (cnt == 0u)
            {
                continue;
            }
            fprintf(fp, "### %s\n\n", g_bench_sec_titles[s]);
            fprintf(fp,
                    "| Key | Aliases | Type | Default | Unit | Mode | Tier | Description |\n"
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n");
            for (size_t i = 0u; i < cacaosim_schema_bench_count(); i++)
            {
                const cacaosim_bench_opt_t *o = &cacaosim_schema_bench_table[i];
                if (strcmp(o->section, sec) != 0 || !bench_opt_matches(o, flt))
                {
                    continue;
                }
                fprintf(fp, "| `%s` | ", o->key);
                if (o->aliases[0] != '\0')
                {
                    fprintf(fp, "`%s`", o->aliases);
                }
                else
                {
                    fputs("—", fp);
                }
                fprintf(fp, " | `%s` | ", o->type);
                if (o->default_str[0] != '\0')
                {
                    fputc('`', fp);
                    fprint_md_cell(fp, o->default_str);
                    fputc('`', fp);
                }
                else
                {
                    fputs("`\"\"`", fp);
                }
                fprintf(fp, " | %s | `%s` | %s | ", o->unit[0] ? o->unit : "—",
                        mode_label(o->mode), (o->tier == T_ADV) ? "Advanced" : "Basic");
                fprint_md_cell(fp, o->description);
                if (o->enum_values[0] != '\0')
                {
                    fputs(" Values: `", fp);
                    fprint_md_cell(fp, o->enum_values);
                    fputc('`', fp);
                }
                fputs(" |\n", fp);
            }
            fputc('\n', fp);
        }
    }

    if (flt->include_fps)
    {
        fprintf(fp, "## 2. Standalone FPS Compute Unit Parameters (`libmilkcacaosim.so`)\n\n");
        for (size_t u = 0u; u < n_units; u++)
        {
            const MILK_RUNNABLE *r = units[u];
            if (!fps_unit_matches(r, flt))
            {
                continue;
            }
            size_t umatch = 0u;
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                if (fps_binding_matches(r, &r->bindings[bi], flt))
                {
                    umatch++;
                }
            }
            if (umatch == 0u)
            {
                continue;
            }
            const char *sname = unit_short_name(r);
            fprintf(fp, "### `%s` (`milk-fpsexec-cacaosim-%s` · FPS `%s`)\n\n",
                    r->app.cmdkey ? r->app.cmdkey : sname, sname,
                    r->app.fps_name ? r->app.fps_name : "");
            if (r->app.description != NULL && r->app.description[0] != '\0')
            {
                fprintf(fp, "%s\n\n", r->app.description);
            }
            fprintf(fp,
                    "| Keyword | Type | Default | Access | Description |\n"
                    "| :--- | :--- | :--- | :--- | :--- |\n");
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                const FPS_CLI_BINDING *b = &r->bindings[bi];
                if (!fps_binding_matches(r, b, flt))
                {
                    continue;
                }
                char dval[64];
                format_binding_default(b, dval, sizeof(dval));
                const char *mut = fps_mutability(b->fpflag);
                fprintf(fp, "| `%s` | `%s` | `%s` | `%s` | ",
                        b->fpskeyword ? b->fpskeyword : "", fptype_label(b->type),
                        dval[0] ? dval : "\"\"", mut);
                fprint_md_cell(fp, b->descr ? b->descr : "");
                fputs(" |\n", fp);
            }
            fputc('\n', fp);
        }
    }

    if (flt->include_cli)
    {
        size_t matched = 0u;
        for (size_t i = 0u; i < cacaosim_schema_cli_count(); i++)
        {
            if (cli_opt_matches(&cacaosim_schema_cli_table[i], flt))
            {
                matched++;
            }
        }
        if (matched > 0u)
        {
            fprintf(fp, "## 3. Command-Line Tools (`cacaosim-bench`, `cacaosim-bench-view`, "
                        "`cacaosim-CTRL`)\n\n");
            fprintf(fp,
                    "| Tool | Flag | Argument | Default | Group | Description |\n"
                    "| :--- | :--- | :--- | :--- | :--- | :--- |\n");
            for (size_t i = 0u; i < cacaosim_schema_cli_count(); i++)
            {
                const cacaosim_cli_opt_t *c = &cacaosim_schema_cli_table[i];
                if (!cli_opt_matches(c, flt))
                {
                    continue;
                }
                fprintf(fp, "| `%s` | `%s` | ", c->tool, c->flag);
                if (c->arg[0] != '\0')
                {
                    fprintf(fp, "`%s`", c->arg);
                }
                else
                {
                    fputs("—", fp);
                }
                fprintf(fp, " | %s | `%s` | ", c->default_str[0] ? c->default_str : "—", c->group);
                fprint_md_cell(fp, c->description);
                fputs(" |\n", fp);
            }
            fputc('\n', fp);
        }
    }

    return ferror(fp) ? -1 : 0;
}

/* ── Structured JSON Exporter (share/cacaosim/options_schema.json) ────────── */

int cacaosim_schema_render_json(const cacaosim_schema_filter_t *flt, FILE *fp)
{
    cacaosim_schema_filter_t def;
    if (flt == NULL)
    {
        cacaosim_schema_filter_defaults(&def);
        flt = &def;
    }
    if (fp == NULL)
    {
        fp = stdout;
    }

    fputs("{\n  \"schema_version\": 1,\n  \"source\": \"cacaosim\",\n", fp);

    /* 1. .bench options */
    fputs("  \"bench_options\": [", fp);
    int first = 1;
    if (flt->include_bench)
    {
        for (size_t i = 0u; i < cacaosim_schema_bench_count(); i++)
        {
            const cacaosim_bench_opt_t *o = &cacaosim_schema_bench_table[i];
            if (!bench_opt_matches(o, flt))
            {
                continue;
            }
            fputs(first ? "\n" : ",\n", fp);
            first = 0;
            fputs("    {", fp);
            fputs("\"section\":", fp);
            fprint_json_str(fp, o->section);
            fputs(",\"applies_to\":", fp);
            fprint_json_str(fp, o->applies_to);
            fputs(",\"key\":", fp);
            fprint_json_str(fp, o->key);
            fputs(",\"aliases\":", fp);
            fprint_json_str(fp, o->aliases);
            fputs(",\"type\":", fp);
            fprint_json_str(fp, o->type);
            fputs(",\"enum_values\":", fp);
            fprint_json_str(fp, o->enum_values);
            fputs(",\"default\":", fp);
            fprint_json_str(fp, o->default_str);
            fputs(",\"unit\":", fp);
            fprint_json_str(fp, o->unit);
            fputs(",\"range\":", fp);
            fprint_json_str(fp, o->range_str);
            fputs(",\"category\":", fp);
            fprint_json_str(fp, o->category);
            fputs(",\"mode\":", fp);
            fprint_json_str(fp, mode_label(o->mode));
            fputs(",\"fps_param\":", fp);
            fprint_json_str(fp, o->fps_param);
            fprintf(fp, ",\"tui_subtab\":%d,\"tier\":", o->tui_subtab);
            fprint_json_str(fp, (o->tier == T_ADV) ? "advanced" : "basic");
            fprintf(fp, ",\"serialized\":%s,\"description\":", o->is_serialized ? "true" : "false");
            fprint_json_str(fp, o->description);
            fputc('}', fp);
        }
    }
    fputs(first ? "],\n" : "\n  ],\n", fp);

    /* 2. Runtime-introspected MILK_RUNNABLE FPS units */
    fputs("  \"fps_units\": [", fp);
    first = 1;
    if (flt->include_fps)
    {
        size_t                      n_units = 0u;
        const MILK_RUNNABLE *const *units   = cacaosim_list_runnables(&n_units);
        for (size_t u = 0u; u < n_units; u++)
        {
            const MILK_RUNNABLE *r = units[u];
            if (!fps_unit_matches(r, flt))
            {
                continue;
            }
            size_t umatch = 0u;
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                if (fps_binding_matches(r, &r->bindings[bi], flt))
                {
                    umatch++;
                }
            }
            if (umatch == 0u)
            {
                continue;
            }
            const char *sname = unit_short_name(r);
            char        bname[96];
            snprintf(bname, sizeof(bname), "milk-fpsexec-cacaosim-%s", sname);
            fputs(first ? "\n" : ",\n", fp);
            first = 0;
            fputs("    {\n      \"package\":\"cacaosim\",\"unit\":", fp);
            fprint_json_str(fp, sname);
            fputs(",\"cmdkey\":", fp);
            fprint_json_str(fp, r->app.cmdkey ? r->app.cmdkey : sname);
            fputs(",\"fps_name\":", fp);
            fprint_json_str(fp, r->app.fps_name ? r->app.fps_name : "");
            fputs(",\"binary\":", fp);
            fprint_json_str(fp, bname);
            fputs(",\"description\":", fp);
            fprint_json_str(fp, r->app.description ? r->app.description : "");
            fputs(",\n      \"params\": [", fp);
            int pfirst = 1;
            for (int bi = 0; bi < r->nb_bindings; bi++)
            {
                const FPS_CLI_BINDING *b = &r->bindings[bi];
                if (!fps_binding_matches(r, b, flt))
                {
                    continue;
                }
                char dval[64];
                format_binding_default(b, dval, sizeof(dval));
                const char *mut = fps_mutability(b->fpflag);
                fputs(pfirst ? "\n" : ",\n", fp);
                pfirst = 0;
                fputs("        {\"keyword\":", fp);
                fprint_json_str(fp, b->fpskeyword ? b->fpskeyword : "");
                fputs(",\"type\":", fp);
                fprint_json_str(fp, fptype_label(b->type));
                fputs(",\"default\":", fp);
                fprint_json_str(fp, dval);
                fputs(",\"access\":", fp);
                fprint_json_str(fp, mut);
                fprintf(fp, ",\"writerun\":%s,\"primary\":%s,\"trigger\":%s,\"description\":",
                        ((b->fpflag & FPFLAG_WRITERUN) != 0u) ? "true" : "false",
                        b->is_primary ? "true" : "false",
                        ((b->fpflag & FPFLAG_TRIGGER_STREAM) != 0u) ? "true" : "false");
                fprint_json_str(fp, b->descr ? b->descr : "");
                fputc('}', fp);
            }
            fputs("\n      ]\n    }", fp);
        }
    }
    fputs(first ? "],\n" : "\n  ],\n", fp);

    /* 3. CLI options */
    fputs("  \"cli_options\": [", fp);
    first = 1;
    if (flt->include_cli)
    {
        for (size_t i = 0u; i < cacaosim_schema_cli_count(); i++)
        {
            const cacaosim_cli_opt_t *c = &cacaosim_schema_cli_table[i];
            if (!cli_opt_matches(c, flt))
            {
                continue;
            }
            fputs(first ? "\n" : ",\n", fp);
            first = 0;
            fputs("    {\"tool\":", fp);
            fprint_json_str(fp, c->tool);
            fputs(",\"flag\":", fp);
            fprint_json_str(fp, c->flag);
            fputs(",\"arg\":", fp);
            fprint_json_str(fp, c->arg);
            fputs(",\"default\":", fp);
            fprint_json_str(fp, c->default_str);
            fputs(",\"group\":", fp);
            fprint_json_str(fp, c->group);
            fputs(",\"description\":", fp);
            fprint_json_str(fp, c->description);
            fputc('}', fp);
        }
    }
    fputs(first ? "]\n}\n" : "\n  ]\n}\n", fp);

    return ferror(fp) ? -1 : 0;
}
