// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_plan_helpers.c
 * @brief   Shared fpspipe plan formatting, FITS staging, and list-file helpers
 */

#include <ctype.h>

#include <errno.h>

#include <libgen.h>

#include <limits.h>

#include <math.h>

#include <stdarg.h>

#include <stdio.h>

#include <stdlib.h>

#include <string.h>

#include <sys/stat.h>

#include <unistd.h>

#include "bench/cacaosim_bench.h"

#include "common/cacaosim_mask.h"

#include "bench/bench_plan_internal.h"

/**
 * bench_plan_err() - Format a diagnostic error string into caller-supplied `@err_buf`
 * @err_buf: Optional destination character buffer (ignored if `NULL` or `@err_cap == 0`)
 * @err_cap: Capacity of `@err_buf` in bytes
 * @fmt:     `printf`-style format string
 */
void bench_plan_err(char *err_buf, size_t err_cap, const char *fmt, ...)
{
    if (err_buf == NULL || err_cap == 0)
    {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_buf, err_cap, fmt, ap);
    va_end(ap);
}

/**
 * bench_plan_fnv1a_update() - Mix `@len` raw bytes into a 64-bit FNV-1a rolling hash
 * @h:    Current 64-bit hash accumulator (`14695981039346656037ULL` seed)
 * @data: Byte buffer to mix
 * @len:  Byte length of `@data`
 *
 * Return: Updated 64-bit FNV-1a digest.
 */
uint64_t bench_plan_fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *) data;
    for (size_t i = 0; i < len; i++)
    {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/**
 * bench_plan_fnv1a_str() - Mix a NUL-terminated string (including trailing NUL separator) into
 *                          FNV-1a
 * @h: Current 64-bit hash accumulator
 * @s: String to mix (`NULL` treated as `""`)
 *
 * Return: Updated 64-bit FNV-1a digest.
 */
uint64_t bench_plan_fnv1a_str(uint64_t h, const char *s)
{
    const char *v = (s != NULL) ? s : "";
    return bench_plan_fnv1a_update(h, v, strlen(v) + 1u);
}

/**
 * bench_plan_has_exe_in_path() - Check whether an executable exists on `PATH` with `X_OK`
 *                                permission
 * @exe_name: Executable basename (e.g. `"milk-fpsexec-atmturb-mkwfs"`)
 *
 * Return: `1` if found and executable, `0` otherwise.
 */
int bench_plan_has_exe_in_path(const char *exe_name)
{
    if (exe_name == NULL || exe_name[0] == '\0')
    {
        return 0;
    }
    if (strchr(exe_name, '/') != NULL)
    {
        return (access(exe_name, X_OK) == 0) ? 1 : 0;
    }
    const char *path_env = getenv("PATH");
    if (path_env == NULL || path_env[0] == '\0')
    {
        return 0;
    }
    const char *cur = path_env;
    while (*cur != '\0')
    {
        const char *sep = strchr(cur, ':');
        size_t      dlen = (sep != NULL) ? (size_t) (sep - cur) : strlen(cur);
        char        cand[PATH_MAX];
        if (dlen == 0)
        {
            snprintf(cand, sizeof(cand), "./%s", exe_name);
        }
        else if (dlen < sizeof(cand) - 64u)
        {
            snprintf(cand, sizeof(cand), "%.*s/%s", (int) dlen, cur, exe_name);
        }
        else
        {
            cand[0] = '\0';
        }
        if (cand[0] != '\0' && access(cand, X_OK) == 0)
        {
            return 1;
        }
        if (sep == NULL)
        {
            break;
        }
        cur = sep + 1;
    }
    return 0;
}

/**
 * bench_plan_sanitize_stem() - Sanitize an identifier into `[A-Za-z0-9_]` capped at `@max_chars`
 * @raw:       Input string
 * @out:       Destination buffer
 * @out_cap:   Capacity of `@out` in bytes
 * @max_chars: Maximum output length before NUL
 */
void bench_plan_sanitize_stem(const char *raw, char *out, size_t out_cap, size_t max_chars)
{
    if (out_cap == 0)
    {
        return;
    }
    size_t lim = (max_chars < out_cap - 1u) ? max_chars : (out_cap - 1u);
    size_t j   = 0;
    if (raw != NULL)
    {
        for (size_t i = 0; raw[i] != '\0' && j < lim; i++)
        {
            unsigned char c = (unsigned char) raw[i];
            out[j++]        = (isalnum(c) || c == '_') ? (char) c : '_';
        }
    }
    if (j == 0 && lim > 0)
    {
        out[j++] = 'x';
    }
    out[j] = '\0';
}

/**
 * bench_plan_add_item() - Append `@name` to a fixed-capacity string set if non-empty and new
 * @arr:     Target 2D character array
 * @cnt:     In/out item count
 * @max_cnt: Maximum capacity of `@arr`
 * @name:    Candidate string (`NULL` or `""` ignored)
 */
void bench_plan_add_item(
    char        arr[][CACAOSIM_BENCH_NAME_LEN],
    int        *cnt,
    int         max_cnt,
    const char *name)
{
    if (name == NULL || name[0] == '\0' || *cnt >= max_cnt)
    {
        return;
    }
    for (int i = 0; i < *cnt; i++)
    {
        if (strcmp(arr[i], name) == 0)
        {
            return;
        }
    }
    snprintf(arr[*cnt], CACAOSIM_BENCH_NAME_LEN, "%s", name);
    (*cnt)++;
}

/**
 * bench_plan_stage_fits() - Resolve a FITS mask field, register it in `loadfits`, and rewrite to
 *                           SHM
 * @field:     In/out specifier buffer (`cfg.*` or `nd->*`)
 * @field_cap: Capacity of `@field` in bytes
 * @bench_dir: Directory of the source `.bench` file for relative path lookup
 * @node_tag:  Short sanitized owner tag (e.g. `"bench"` or node `id`)
 * @role_tag:  Short mask role suffix (e.g. `"pamp"`, `"fpha"`, `"lamp"`)
 * @stages:    Staging table populated with unique `<shm_stem, abs_path>` pairs
 * @n_stages:  In/out count of entries in `@stages`
 * @streams:   Tracked stream table updated with `@shm_stem`
 * @n_streams: In/out count of entries in `@streams`
 * @sig_hash:  Rolling FNV-1a signature updated with file path, byte size, and nanosecond mtime
 * @err_buf:   Diagnostic error buffer populated if a referenced FITS file does not exist
 * @err_cap:   Capacity of `@err_buf`
 *
 * Return: `1` if `@field` was a FITS path and rewritten to an SHM stem, `0` if unchanged SHM/empty,
 *         or `-1` if the FITS file could not be found on disk.
 */
int bench_plan_stage_fits(
    char         *field,
    size_t        field_cap,
    const char   *bench_dir,
    const char   *node_tag,
    const char   *role_tag,
    fits_stage_t *stages,
    int          *n_stages,
    char          streams[][CACAOSIM_BENCH_NAME_LEN],
    int          *n_streams,
    uint64_t     *sig_hash,
    char         *err_buf,
    size_t        err_cap)
{
    if (field == NULL || field[0] == '\0' || !cacaosim_mask_is_fits_path(field))
    {
        return 0;
    }

    const char *raw = (field[0] == '!') ? (field + 1) : field;
    char        cand[PATH_MAX];
    struct stat st;
    int         found = 0;

    if (stat(raw, &st) == 0 && S_ISREG(st.st_mode))
    {
        snprintf(cand, sizeof(cand), "%s", raw);
        found = 1;
    }
    else if (raw[0] != '/' && bench_dir != NULL && bench_dir[0] != '\0')
    {
        snprintf(cand, sizeof(cand), "%.2048s/%.1024s", bench_dir, raw);
        if (stat(cand, &st) == 0 && S_ISREG(st.st_mode))
        {
            found = 1;
        }
    }

    if (!found)
    {
        bench_plan_err(err_buf, err_cap, "FITS mask file not found: '%s'", raw);
        return -1;
    }

    char abs_path[PATH_MAX];
    if (realpath(cand, abs_path) == NULL)
    {
        snprintf(abs_path, sizeof(abs_path), "%s", cand);
    }

    int64_t fsize  = (int64_t) st.st_size;
    int64_t mt_sec = (int64_t) st.st_mtim.tv_sec;
    int64_t mt_ns  = (int64_t) st.st_mtim.tv_nsec;
    *sig_hash      = bench_plan_fnv1a_str(*sig_hash, abs_path);
    *sig_hash      = bench_plan_fnv1a_update(*sig_hash, &fsize, sizeof(fsize));
    *sig_hash      = bench_plan_fnv1a_update(*sig_hash, &mt_sec, sizeof(mt_sec));
    *sig_hash      = bench_plan_fnv1a_update(*sig_hash, &mt_ns, sizeof(mt_ns));

    for (int i = 0; i < *n_stages; i++)
    {
        if (strcmp(stages[i].abs_path, abs_path) == 0)
        {
            snprintf(field, field_cap, "%s", stages[i].shm_stem);
            return 1;
        }
    }

    if (*n_stages >= PLAN_MAX_FITS)
    {
        bench_plan_err(err_buf, err_cap, "Exceeded max staged FITS files (%d)", PLAN_MAX_FITS);
        return -1;
    }

    char clean_tag[32];
    bench_plan_sanitize_stem(node_tag, clean_tag, sizeof(clean_tag), 22u);

    char stem[CACAOSIM_BENCH_NAME_LEN];
    snprintf(stem, sizeof(stem), "csim_m_%s_%s", clean_tag, role_tag);

    /* Disambiguate in the unlikely event two truncated node IDs collide on the same role */
    int suffix = 2;
    for (int i = 0; i < *n_stages; i++)
    {
        if (strcmp(stages[i].shm_stem, stem) == 0)
        {
            snprintf(stem, sizeof(stem), "csim_m_%s_%s%d", clean_tag, role_tag, suffix++);
            i = -1;
        }
    }

    snprintf(stages[*n_stages].shm_stem, sizeof(stages[*n_stages].shm_stem), "%s", stem);
    snprintf(stages[*n_stages].abs_path, sizeof(stages[*n_stages].abs_path), "%s", abs_path);
    (*n_stages)++;

    bench_plan_add_item(streams, n_streams, PLAN_MAX_STREAMS, stem);
    snprintf(field, field_cap, "%s", stem);
    return 1;
}

/**
 * bench_plan_open_plan_file() - Open `<plan_dir>/<rel_name>` for writing with diagnostic error
 *                               reporting
 * @plan_dir: Target plan directory
 * @rel_name: Relative filename inside `@plan_dir`
 * @err_buf:  Optional error buffer
 * @err_cap:  Capacity of `@err_buf`
 *
 * Return: Open `FILE *` handle, or `NULL` on error.
 */
FILE *bench_plan_open_plan_file(
    const char *plan_dir,
    const char *rel_name,
    char       *err_buf,
    size_t      err_cap)
{
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%.3000s/%.256s", plan_dir, rel_name);
    FILE *fp = fopen(path, "w");
    if (fp == NULL)
    {
        bench_plan_err(err_buf, err_cap, "Cannot write '%s': %s", path, strerror(errno));
    }
    return fp;
}

/**
 * bench_plan_emit_str_if_set() - Write `<fps>.<key> = <val>` to `params.batch` only when `@val`
 *                                is non-empty
 * @fp:  Open `params.batch` stream
 * @fps: Target FPS unit name
 * @key: Parameter suffix starting with `.` (e.g. `".in_beam"`)
 * @val: String value (`NULL` or `""` skipped because `milk-fps-set -b` forbids empty RHS)
 */
void bench_plan_emit_str_if_set(FILE *fp, const char *fps, const char *key, const char *val)
{
    if (val != NULL && val[0] != '\0')
    {
        fprintf(fp, "%s%s = %s\n", fps, key, val);
    }
}

/**
 * bench_plan_emit_det_params() - Emit common `cacaosim_det_cfg_t` electronics parameters to
 *                                `params.batch`
 * @fp:  Open `params.batch` stream
 * @fps: Target sensor FPS unit name
 * @det: Detector configuration struct
 */
void bench_plan_emit_det_params(FILE *fp, const char *fps, const cacaosim_det_cfg_t *det)
{
    fprintf(fp, "%s.flux_ph = %.8g\n", fps, det->flux_ph);
    fprintf(fp, "%s.dark_e = %.8g\n", fps, det->dark_e);
    fprintf(fp, "%s.ron_e = %.8g\n", fps, det->ron_e);
    fprintf(fp, "%s.gain_eadu = %.8g\n", fps, det->gain_eadu);
    fprintf(fp, "%s.bias_adu = %.8g\n", fps, det->bias_adu);
    fprintf(fp, "%s.sat_adu = %.8g\n", fps, det->sat_adu);
    fprintf(fp, "%s.shutter = %s\n", fps, det->shutter ? "ON" : "OFF");
    fprintf(fp, "%s.photon_noise = %s\n", fps, det->photon_noise ? "ON" : "OFF");
    fprintf(fp, "%s.out_dtype = %d\n", fps, det->out_dtype);
}

/**
 * bench_plan_emit_reg_params() - Emit 2D pupil affine registration parameters to `params.batch`
 * @fp:  Open `params.batch` stream
 * @fps: Target FPS unit name
 * @reg: Registration struct (`shift_x`, `shift_y`, `rot_deg`, `scale`)
 */
void bench_plan_emit_reg_params(FILE *fp, const char *fps, const cacaosim_reg_t *reg)
{
    float sc = (reg->scale > 0.0f) ? reg->scale : 1.0f;
    fprintf(fp, "%s.shift_x = %.8g\n", fps, reg->shift_x);
    fprintf(fp, "%s.shift_y = %.8g\n", fps, reg->shift_y);
    fprintf(fp, "%s.rot_deg = %.8g\n", fps, reg->rot_deg);
    fprintf(fp, "%s.mag_scale = %.8g\n", fps, sc);
}

/**
 * bench_plan_emit_atmturb_plan() - Append `csim_atmturb` manifest, batch params, and wave-0
 *                                  readiness step
 * @f_man:     Open `units.manifest` stream
 * @f_bat:     Open `params.batch` stream
 * @f_wav:     Open `waves.tsv` stream
 * @nwf:       Wavefront grid size `[pixels]`
 * @eff_rate:  Master clock frequency `[Hz]`
 * @pup_diam:  Pupil diameter fraction of `@nwf`
 * @tel_diam:  Primary mirror diameter `[m]`
 * @ref_lam:   Turbulence reference wavelength `[um]`
 * @seeing:    Seeing FWHM `[arcsec]`
 * @master_sz: Master turbulence screen size `[pixels]`
 * @out_pha:   Output phase stream name (e.g. `"outarraypha"`)
 * @units:     Tracked unit set
 * @n_units:   In/out unit count
 * @streams:   Tracked stream set
 * @n_streams: In/out stream count
 */
void bench_plan_emit_atmturb_plan(
    FILE       *f_man,
    FILE       *f_bat,
    FILE       *f_wav,
    uint32_t    nwf,
    float       eff_rate,
    float       pup_diam,
    float       tel_diam,
    float       ref_lam,
    float       seeing,
    uint32_t    master_sz,
    const char *out_pha,
    const char *out_amp,
    int         fresnel_mode,
    float       zenith_deg,
    float       disp_pa_deg,
    float       site_alt_m,
    int         chrom_turb,
    const char *chrom_lambdas,
    char        units[][CACAOSIM_BENCH_NAME_LEN],
    int        *n_units,
    char        streams[][CACAOSIM_BENCH_NAME_LEN],
    int        *n_streams)
{
    float dt_s      = (eff_rate > 0.1f) ? (1.0f / eff_rate) : 0.0005f;
    float denom     = (float) nwf * pup_diam;
    float pup_scale = (denom > 0.0f) ? (tel_diam / denom) : 0.04f;
    const char *pha = (out_pha != NULL && out_pha[0] != '\0') ? out_pha : "outarraypha";
    int   has_amp   = (out_amp != NULL && out_amp[0] != '\0') ? 1 : 0;
    int   is_chrom  = (chrom_turb && chrom_lambdas != NULL && chrom_lambdas[0] != '\0') ? 1 : 0;
    float z_rad     = zenith_deg * (3.14159265358979323846f / 180.0f);
    float pa_rad    = disp_pa_deg * (3.14159265358979323846f / 180.0f);

    fprintf(f_man, "csim_atmturb milk-fpsexec-atmturb-mkwfs\n");

    fprintf(f_bat, "csim_atmturb.slambda = %.6f\n", ref_lam);
    fprintf(f_bat, "csim_atmturb.ref_lambda = %.6f\n", ref_lam);
    fprintf(f_bat, "csim_atmturb.wfsize = %u\n", nwf);
    fprintf(f_bat, "csim_atmturb.pupil_scale = %.6f\n", pup_scale);
    fprintf(f_bat, "csim_atmturb.seeing = %.6g\n", seeing);
    fprintf(f_bat, "csim_atmturb.zenith_angle = %.6f\n", z_rad);
    fprintf(f_bat, "csim_atmturb.parallactic_angle = %.6f\n", pa_rad);
    fprintf(f_bat, "csim_atmturb.site_alt = %.6g\n", site_alt_m);
    if (is_chrom)
    {
        fprintf(f_bat, "csim_atmturb.chrom_lambdas = %s\n", chrom_lambdas);
        fprintf(f_bat, "csim_atmturb.chrom_opd_um = 1\n");
    }
    if (fresnel_mode > 0)
    {
        fprintf(f_bat, "csim_atmturb.fresnel = %d\n", fresnel_mode);
    }
    if (has_amp)
    {
        fprintf(f_bat, "csim_atmturb.amplitude = 1\n");
        fprintf(f_bat, "csim_atmturb.out_ampl = %s\n", out_amp);
    }
    fprintf(f_bat, "csim_atmturb.time_step = %.7f\n", dt_s);
    fprintf(f_bat, "csim_atmturb.master_size = %u\n", master_sz);
    fprintf(f_bat, "csim_atmturb.stream_mode = 1\n");
    fprintf(f_bat, "csim_atmturb.save_fits = 0\n");
    fprintf(f_bat, "csim_atmturb.out_phase = %s\n", pha);
    fprintf(f_bat, "csim_atmturb.procinfo.triggermode = 4\n");
    fprintf(f_bat, "csim_atmturb.procinfo.triggerdelay = %.7f\n", dt_s);
    fprintf(f_bat, "csim_atmturb.procinfo.loopcntMax = -1\n");

    fprintf(f_wav, "RUNSTART\tcsim_atmturb\n");
    if (is_chrom)
    {
        fprintf(f_wav, "WAIT\t%s+1\n", pha);
        if (has_amp)
        {
            fprintf(f_wav, "WAIT\t%s+1\n", out_amp);
        }
    }
    else
    {
        fprintf(f_wav, "WAIT\t%s:%ux%u+1\n", pha, nwf, nwf);
        if (has_amp)
        {
            fprintf(f_wav, "WAIT\t%s:%ux%u+1\n", out_amp, nwf, nwf);
        }
    }

    bench_plan_add_item(units, n_units, PLAN_MAX_UNITS, "csim_atmturb");
    bench_plan_add_item(streams, n_streams, PLAN_MAX_STREAMS, pha);
    if (has_amp)
    {
        bench_plan_add_item(streams, n_streams, PLAN_MAX_STREAMS, out_amp);
    }
}

void cacaosim_plan_opts_defaults(cacaosim_plan_opts_t *opts)
{
    if (opts == NULL)
    {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->modular_mode    = 0;
    opts->flat_mode       = 0;
    opts->with_atmturb    = 0;
    opts->seeing_arcsec   = 0.8f;
    opts->atm_master_size = 0u;
    opts->rate_override   = 0.0f;
    opts->backend         = -1;
    opts->flat_nwf        = 128u;
    opts->flat_nact       = 20u;
    opts->flat_wfs_ncam   = 64u;
    opts->flat_fp_ncam    = 128u;
    opts->flat_mod_rad    = 3.0f;
    snprintf(opts->active_bench_arg, sizeof(opts->active_bench_arg), "csim_active.bench");
}

/**
 * bench_plan_write_list_file() - Emit a newline-delimited list file inside `@plan_dir`
 * @plan_dir: Destination plan directory
 * @rel_name: Relative filename (`units.list` or `streams.list`)
 * @items:    Array of strings
 * @n_items:  Count of active strings
 * @err_buf:  Optional error buffer
 * @err_cap:  Capacity of `@err_buf`
 *
 * Return: `0` on success, `-1` on write failure.
 */
int bench_plan_write_list_file(
    const char *plan_dir,
    const char *rel_name,
    char        items[][CACAOSIM_BENCH_NAME_LEN],
    int         n_items,
    char       *err_buf,
    size_t      err_cap)
{
    FILE *fp = bench_plan_open_plan_file(plan_dir, rel_name, err_buf, err_cap);
    if (fp == NULL)
    {
        return -1;
    }
    for (int i = 0; i < n_items; i++)
    {
        fprintf(fp, "%s\n", items[i]);
    }
    if (fclose(fp) != 0)
    {
        bench_plan_err(err_buf, err_cap, "Failed flushing '%s/%s'", plan_dir, rel_name);
        return -1;
    }
    return 0;
}

