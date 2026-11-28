// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_cli_util.c
 * @brief   Shared CLI utility helpers for `cacaosim-CTRL`, `cacaosim-bench-view`, and C tools
 */

#include <libgen.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "milk_help.h"
#include "common/cacaosim_cli_util.h"

void cacaosim_cli_get_exe_dir(const char *argv0, char *out_dir, size_t cap)
{
    char    link_buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", link_buf, sizeof(link_buf) - 1);
    if (n > 0)
    {
        link_buf[n] = '\0';
        snprintf(out_dir, cap, "%s", dirname(link_buf));
        return;
    }
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", (argv0 != NULL) ? argv0 : ".");
    snprintf(out_dir, cap, "%s", dirname(tmp));
}

int cacaosim_cli_resolve_bench(
    const char *spec,
    const char *exe_dir,
    int         allow_active_shm,
    char       *out,
    size_t      cap)
{
    if (spec == NULL || spec[0] == '\0')
    {
        if (allow_active_shm)
        {
            const char *sd = getenv("MILK_SHM_DIR");
            char        cand[PATH_MAX];
            snprintf(cand, sizeof(cand), "%s/csim_active.bench",
                     (sd != NULL && sd[0] != '\0') ? sd : "/milk/shm");
            if (access(cand, R_OK) == 0)
            {
                snprintf(out, cap, "%s", cand);
                return 0;
            }
        }
        out[0] = '\0';
        return -1;
    }

    if (access(spec, R_OK) == 0)
    {
        snprintf(out, cap, "%s", spec);
        return 0;
    }
    if (spec[0] == '/')
    {
        snprintf(out, cap, "%s", spec);
        return -1;
    }

    char        cand[PATH_MAX];
    const char *src_env = getenv("CACAOSIM_SRC_DIR");
    if (src_env != NULL && src_env[0] != '\0')
    {
        snprintf(cand, sizeof(cand), "%.1500s/examples/%.512s", src_env, spec);
        if (access(cand, R_OK) == 0)
        {
            snprintf(out, cap, "%s", cand);
            return 0;
        }
    }

    if (exe_dir != NULL && exe_dir[0] != '\0')
    {
        snprintf(cand, sizeof(cand), "%.1500s/../share/cacaosim/examples/%.512s", exe_dir, spec);
        if (access(cand, R_OK) == 0)
        {
            snprintf(out, cap, "%s", cand);
            return 0;
        }
        snprintf(cand, sizeof(cand), "%.1500s/../examples/%.512s", exe_dir, spec);
        if (access(cand, R_OK) == 0)
        {
            snprintf(out, cap, "%s", cand);
            return 0;
        }
    }

    const char *mroot = getenv("MILK_ROOT");
    if (mroot != NULL && mroot[0] != '\0')
    {
        snprintf(cand, sizeof(cand), "%.1500s/share/cacaosim/examples/%.512s", mroot, spec);
        if (access(cand, R_OK) == 0)
        {
            snprintf(out, cap, "%s", cand);
            return 0;
        }
    }

    const char *sd = getenv("MILK_SHM_DIR");
    snprintf(cand, sizeof(cand), "%.1500s/%.512s",
             (sd != NULL && sd[0] != '\0') ? sd : "/milk/shm", spec);
    if (access(cand, R_OK) == 0)
    {
        snprintf(out, cap, "%s", cand);
        return 0;
    }

    snprintf(out, cap, "%s", spec);
    return -1;
}

void cacaosim_cli_find_bench_script(const char *exe_dir, char *out, size_t cap)
{
    if (exe_dir != NULL && exe_dir[0] != '\0')
    {
        snprintf(out, cap, "%.1500s/cacaosim-bench", exe_dir);
        if (access(out, X_OK) == 0)
        {
            return;
        }
    }
    const char *src_env = getenv("CACAOSIM_SRC_DIR");
    if (src_env != NULL && src_env[0] != '\0')
    {
        snprintf(out, cap, "%.1500s/scripts/cacaosim-bench", src_env);
        if (access(out, X_OK) == 0)
        {
            return;
        }
    }
    if (exe_dir != NULL && exe_dir[0] != '\0')
    {
        snprintf(out, cap, "%.1500s/../scripts/cacaosim-bench", exe_dir);
        if (access(out, X_OK) == 0)
        {
            return;
        }
    }
    snprintf(out, cap, "cacaosim-bench");
}

int cacaosim_cli_run_bench_action(
    const char *exe_dir,
    const char *subcmd,
    const char *bench_path,
    const char *mode,
    int         with_atmturb,
    float       seeing,
    char       *status_out,
    size_t      status_cap)
{
    char script[PATH_MAX];
    cacaosim_cli_find_bench_script(exe_dir, script, sizeof(script));

    char cmd[4608];
    if (strcmp(subcmd, "stop") == 0)
    {
        snprintf(cmd, sizeof(cmd), "\"%.1800s\" stop --no-view 2>&1", script);
    }
    else
    {
        snprintf(cmd, sizeof(cmd),
                 "\"%.1800s\" start --restart --config \"%.1800s\" --mode %.32s %s --seeing %.2f"
                 " --no-view 2>&1",
                 script, bench_path, mode, with_atmturb ? "--atmturb" : "", seeing);
    }

    FILE *pp = popen(cmd, "r");
    if (pp == NULL)
    {
        snprintf(status_out, status_cap, "Failed to invoke cacaosim-bench");
        return -1;
    }

    char last_line[256] = { 0 };
    char line[256];
    while (fgets(line, sizeof(line), pp) != NULL)
    {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r'))
        {
            line[--l] = '\0';
        }
        if (l > 0)
        {
            snprintf(last_line, sizeof(last_line), "%s", line);
        }
    }
    int rc = pclose(pp);
    if (rc == 0)
    {
        if (strcmp(subcmd, "stop") == 0)
        {
            snprintf(status_out, status_cap, "Stopped running bench units in MILK_SHM_DIR.");
        }
        else
        {
            snprintf(status_out, status_cap, "Deployed & running (%.16s%s): %.200s", mode,
                     with_atmturb ? " + atmturb" : "",
                     last_line[0] ? last_line : bench_path);
        }
        return 0;
    }
    snprintf(status_out, status_cap, "Action failed (rc=%d): %.220s", WEXITSTATUS(rc),
             last_line[0] ? last_line : cmd);
    return -1;
}

void cacaosim_cli_launch_editor(const char *bench_path)
{
    const char *ed = getenv("VISUAL");
    if (ed == NULL || ed[0] == '\0')
    {
        ed = getenv("EDITOR");
    }
    if (ed == NULL || ed[0] == '\0')
    {
        ed = "vi";
    }
    char cmd[4608];
    snprintf(cmd, sizeof(cmd), "%.256s \"%.2048s\"", ed, bench_path);
    int rc = system(cmd);
    (void) rc;
}

void cacaosim_cli_print_opt(int color, const char *opt, const char *arg, const char *desc)
{
    if (color)
    {
        if (arg != NULL && arg[0] != '\0')
        {
            printf("  " MH_OPT "%s" MH_RST " " MH_ARG "%s" MH_RST "\n      %s\n", opt, arg, desc);
        }
        else
        {
            printf("  " MH_OPT "%-22s" MH_RST " %s\n", opt, desc);
        }
    }
    else
    {
        if (arg != NULL && arg[0] != '\0')
        {
            printf("  %s %s\n      %s\n", opt, arg, desc);
        }
        else
        {
            printf("  %-22s %s\n", opt, desc);
        }
    }
}
