// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_cli_util.h
 * @brief   Shared CLI utility helpers for `cacaosim-CTRL`, `cacaosim-bench-view`, and C tools
 *
 * Eliminates duplicated executable directory resolution, `.bench` file discovery, `cacaosim-bench`
 * subprocess dispatch, `$VISUAL`/`$EDITOR` launching, and aligned `milk_help` option formatting.
 */

#ifndef CACAOSIM_CLI_UTIL_H
#define CACAOSIM_CLI_UTIL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Resolve parent directory of the running executable via `/proc/self/exe` or `argv0`. */
void cacaosim_cli_get_exe_dir(const char *argv0, char *out_dir, size_t cap);

/**
 * @brief Resolve a `.bench` path across CWD, `$CACAOSIM_SRC_DIR/examples`, installed `share/`,
 *        build-tree `../examples`, `$MILK_ROOT/share/`, and `$MILK_SHM_DIR`.
 *
 * When @allow_active_shm is non-zero and @spec is NULL/empty, probes
 * `$MILK_SHM_DIR/csim_active.bench` and writes `""` if absent.
 *
 * @return 0 if an existing readable file was resolved, -1 if @spec is missing/unmatched
 *         (in which case @out receives @spec verbatim or `""` when empty).
 */
int cacaosim_cli_resolve_bench(
    const char *spec,
    const char *exe_dir,
    int         allow_active_shm,
    char       *out,
    size_t      cap);

/** Locate sibling or PATH `cacaosim-bench` orchestration script into @out. */
void cacaosim_cli_find_bench_script(const char *exe_dir, char *out, size_t cap);

/**
 * @brief Invoke `cacaosim-bench` (`start` or `stop`) with `--no-view` and capture its status line.
 * @return 0 if the subprocess exited cleanly, -1 on launch error or non-zero exit code.
 */
int cacaosim_cli_run_bench_action(
    const char *exe_dir,
    const char *subcmd,
    const char *bench_path,
    const char *mode,
    int         with_atmturb,
    float       seeing,
    char       *status_out,
    size_t      status_cap);

/** Open @bench_path synchronously in `$VISUAL`, `$EDITOR`, or `"vi"`. */
void cacaosim_cli_launch_editor(const char *bench_path);

/** Print one aligned `milk_help`-styled CLI option line to stdout. */
void cacaosim_cli_print_opt(int color, const char *opt, const char *arg, const char *desc);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_CLI_UTIL_H */
