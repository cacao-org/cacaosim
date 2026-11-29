// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tlm_io.c
 * @brief   FITS cube slicing (`cfitsio`), stream discovery, timing `.txt` & CSV/JSON loaders
 */

#include "tools/tlm_internal.h"

#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef HAVE_CFITSIO
#include <fitsio.h>
#endif

/* ── Lightweight File & JSON Helpers ──────────────────────────────────────── */

char *tlm_read_text_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz < 0)
    {
        fclose(fp);
        return NULL;
    }
    rewind(fp);
    char *buf = (char *) malloc((size_t) sz + 1u);
    if (buf == NULL)
    {
        fclose(fp);
        return NULL;
    }
    size_t nr = fread(buf, 1u, (size_t) sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    return buf;
}

static const char *tlm_json_find_val(const char *json, const char *key)
{
    if (json == NULL || key == NULL)
    {
        return NULL;
    }
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL)
    {
        return NULL;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL)
    {
        return NULL;
    }
    p++;
    while (*p != '\0' && isspace((unsigned char) *p))
    {
        p++;
    }
    return p;
}

int tlm_json_get_double(const char *json, const char *key, double *out)
{
    const char *p = tlm_json_find_val(json, key);
    if (p == NULL)
    {
        return -1;
    }
    char  *end = NULL;
    double v   = strtod(p, &end);
    if (end == p)
    {
        return -1;
    }
    *out = v;
    return 0;
}

int tlm_json_get_str(const char *json, const char *key, char *out, size_t cap)
{
    const char *p = tlm_json_find_val(json, key);
    if (p == NULL || *p != '"' || cap == 0u)
    {
        return -1;
    }
    p++;
    size_t i = 0u;
    while (*p != '\0' && *p != '"' && i + 1u < cap)
    {
        if (*p == '\\' && p[1] != '\0')
        {
            p++;
        }
        out[i++] = *p++;
    }
    out[i] = '\0';
    return 0;
}

int tlm_json_get_i64_array(const char *json, const char *key, int64_t **out_arr, int *out_n)
{
    *out_arr = NULL;
    *out_n   = 0;
    const char *p = tlm_json_find_val(json, key);
    if (p == NULL || *p != '[')
    {
        return -1;
    }
    p++;
    int      cap = 256;
    int      n   = 0;
    int64_t *arr = (int64_t *) malloc((size_t) cap * sizeof(int64_t));
    if (arr == NULL)
    {
        return -1;
    }
    while (*p != '\0' && *p != ']')
    {
        while (*p != '\0' && (isspace((unsigned char) *p) || *p == ','))
        {
            p++;
        }
        if (*p == ']' || *p == '\0')
        {
            break;
        }
        char     *end = NULL;
        long long v   = strtoll(p, &end, 10);
        if (end == p)
        {
            break;
        }
        if (n >= cap)
        {
            cap *= 2;
            int64_t *nb = (int64_t *) realloc(arr, (size_t) cap * sizeof(int64_t));
            if (nb == NULL)
            {
                free(arr);
                return -1;
            }
            arr = nb;
        }
        arr[n++] = (int64_t) v;
        p        = end;
    }
    *out_arr = arr;
    *out_n   = n;
    return 0;
}

/* ── FITS 2D / 3D / Sparse Slice Readers (`cfitsio`) ──────────────────────── */

void tlm_cube_free(tlm_cube_t *c)
{
    if (c == NULL)
    {
        return;
    }
    free(c->data);
    memset(c, 0, sizeof(*c));
}

#ifdef HAVE_CFITSIO
static int tlm_fits_open_img_hdu(const char *path, fitsfile **out_fp, int *naxis, long naxes[3])
{
    int       status = 0;
    fitsfile *fp     = NULL;
    if (fits_open_file(&fp, path, READONLY, &status) != 0)
    {
        return -1;
    }
    int  na     = 0;
    long ax[3]  = { 0, 0, 0 };
    fits_get_img_dim(fp, &na, &status);
    if (status != 0 || na < 2)
    {
        status = 0;
        int hdutype = 0;
        if (fits_movabs_hdu(fp, 2, &hdutype, &status) == 0 && hdutype == IMAGE_HDU)
        {
            fits_get_img_dim(fp, &na, &status);
        }
    }
    if (status != 0 || na < 2 || na > 3)
    {
        status = 0;
        fits_close_file(fp, &status);
        return -1;
    }
    fits_get_img_size(fp, 3, ax, &status);
    if (status != 0 || ax[0] <= 0 || ax[1] <= 0)
    {
        status = 0;
        fits_close_file(fp, &status);
        return -1;
    }
    if (na == 2)
    {
        ax[2] = 1;
    }
    *out_fp  = fp;
    *naxis   = na;
    naxes[0] = ax[0];
    naxes[1] = ax[1];
    naxes[2] = ax[2];
    return 0;
}

int tlm_fits_read_2d(const char *path, float **out, int *nx, int *ny)
{
    *out = NULL;
    fitsfile *fp = NULL;
    int       na = 0;
    long      ax[3];
    if (tlm_fits_open_img_hdu(path, &fp, &na, ax) != 0)
    {
        return -1;
    }
    size_t npix = (size_t) ax[0] * (size_t) ax[1];
    float *buf  = (float *) malloc(npix * sizeof(float));
    if (buf == NULL)
    {
        int st = 0;
        fits_close_file(fp, &st);
        return -1;
    }
    int status = 0;
    int anynul = 0;
    fits_read_img(fp, TFLOAT, 1, (LONGLONG) npix, NULL, buf, &anynul, &status);
    int st2 = 0;
    fits_close_file(fp, &st2);
    if (status != 0)
    {
        free(buf);
        return -1;
    }
    *out = buf;
    *nx  = (int) ax[0];
    *ny  = (int) ax[1];
    return 0;
}

int tlm_fits_read_3d(const char *path, tlm_cube_t *out)
{
    memset(out, 0, sizeof(*out));
    fitsfile *fp = NULL;
    int       na = 0;
    long      ax[3];
    if (tlm_fits_open_img_hdu(path, &fp, &na, ax) != 0)
    {
        return -1;
    }
    size_t nelem = (size_t) ax[0] * (size_t) ax[1] * (size_t) ax[2];
    float *buf   = (float *) malloc(nelem * sizeof(float));
    if (buf == NULL)
    {
        int st = 0;
        fits_close_file(fp, &st);
        return -1;
    }
    int status = 0;
    int anynul = 0;
    fits_read_img(fp, TFLOAT, 1, (LONGLONG) nelem, NULL, buf, &anynul, &status);
    int st2 = 0;
    fits_close_file(fp, &st2);
    if (status != 0)
    {
        free(buf);
        return -1;
    }
    out->data = buf;
    out->nx   = (int) ax[0];
    out->ny   = (int) ax[1];
    out->n    = (int) ax[2];
    return 0;
}

int tlm_fits_read_slices(const char *path, const int *frame_indices, int n_idx, tlm_cube_t *out)
{
    memset(out, 0, sizeof(*out));
    if (n_idx <= 0 || frame_indices == NULL)
    {
        return -1;
    }
    fitsfile *fp = NULL;
    int       na = 0;
    long      ax[3];
    if (tlm_fits_open_img_hdu(path, &fp, &na, ax) != 0)
    {
        return -1;
    }
    size_t fpix = (size_t) ax[0] * (size_t) ax[1];
    float *buf  = (float *) calloc((size_t) n_idx * fpix, sizeof(float));
    if (buf == NULL)
    {
        int st = 0;
        fits_close_file(fp, &st);
        return -1;
    }
    int status = 0;
    int anynul = 0;
    /* Coalesce contiguous runs into a single fits_read_img call for speed */
    int i = 0;
    while (i < n_idx && status == 0)
    {
        int f0 = frame_indices[i];
        if (f0 < 0)
        {
            f0 = 0;
        }
        if (f0 >= (int) ax[2])
        {
            f0 = (int) ax[2] - 1;
        }
        int run = 1;
        while (i + run < n_idx && frame_indices[i + run] == f0 + run && f0 + run < (int) ax[2])
        {
            run++;
        }
        LONGLONG firstel = (LONGLONG) f0 * (LONGLONG) fpix + 1;
        LONGLONG nelem   = (LONGLONG) run * (LONGLONG) fpix;
        fits_read_img(fp, TFLOAT, firstel, nelem, NULL, buf + (size_t) i * fpix, &anynul, &status);
        i += run;
    }
    int st2 = 0;
    fits_close_file(fp, &st2);
    if (status != 0)
    {
        free(buf);
        return -1;
    }
    out->data = buf;
    out->nx   = (int) ax[0];
    out->ny   = (int) ax[1];
    out->n    = n_idx;
    return 0;
}
#else
int tlm_fits_read_2d(const char *path, float **out, int *nx, int *ny)
{
    (void) path;
    (void) out;
    (void) nx;
    (void) ny;
    return -1;
}
int tlm_fits_read_3d(const char *path, tlm_cube_t *out)
{
    (void) path;
    memset(out, 0, sizeof(*out));
    return -1;
}
int tlm_fits_read_slices(const char *path, const int *frame_indices, int n_idx, tlm_cube_t *out)
{
    (void) path;
    (void) frame_indices;
    (void) n_idx;
    memset(out, 0, sizeof(*out));
    return -1;
}
#endif

/* ── Timing `.txt` Parser & Stream Cube Discovery ─────────────────────────── */

static int tlm_read_txt_cnt0(const char *txt_path, int64_t **out_c0, int *out_n)
{
    *out_c0 = NULL;
    *out_n  = 0;
    FILE *fp = fopen(txt_path, "r");
    if (fp == NULL)
    {
        return -1;
    }
    int      cap = 1024;
    int      n   = 0;
    int64_t *arr = (int64_t *) malloc((size_t) cap * sizeof(int64_t));
    if (arr == NULL)
    {
        fclose(fp);
        return -1;
    }
    char line[512];
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char *p = line;
        while (*p != '\0' && isspace((unsigned char) *p))
        {
            p++;
        }
        if (*p == '\0' || *p == '#')
        {
            continue;
        }
        char *toks[10];
        int   nt = 0;
        char *sp = NULL;
        for (char *t = strtok_r(p, " \t\r\n", &sp); t != NULL && nt < 10;
             t       = strtok_r(NULL, " \t\r\n", &sp))
        {
            toks[nt++] = t;
        }
        int64_t c0 = 0;
        if (nt >= 7)
        {
            c0 = strtoll(toks[5], NULL, 10);
        }
        else if (nt == 4)
        {
            c0 = strtoll(toks[1], NULL, 10);
        }
        else
        {
            continue;
        }
        if (n >= cap)
        {
            cap *= 2;
            int64_t *nb = (int64_t *) realloc(arr, (size_t) cap * sizeof(int64_t));
            if (nb == NULL)
            {
                free(arr);
                fclose(fp);
                return -1;
            }
            arr = nb;
        }
        arr[n++] = c0;
    }
    fclose(fp);
    *out_c0 = arr;
    *out_n  = n;
    return 0;
}

static int tlm_match_stream_fname(
    const char *fname,
    const char *stream_name,
    char       *stem_out,
    size_t      cap)
{
    size_t flen = strlen(fname);
    size_t slen = strlen(stream_name);
    size_t ext  = 0u;
    if (flen > 8u && strcmp(fname + flen - 8u, ".fits.fz") == 0)
    {
        ext = 8u;
    }
    else if (flen > 5u && strcmp(fname + flen - 5u, ".fits") == 0)
    {
        ext = 5u;
    }
    else
    {
        return 0;
    }
    size_t base_len = flen - ext;
    if (base_len < slen + 9u || strncmp(fname, stream_name, slen) != 0 || fname[slen] != '_')
    {
        return 0;
    }
    /* Match _HH:MM:SS(.frac)? strictly */
    const char *ts = fname + slen + 1u;
    if (!isdigit((unsigned char) ts[0]) || !isdigit((unsigned char) ts[1]) || ts[2] != ':' ||
        !isdigit((unsigned char) ts[3]) || !isdigit((unsigned char) ts[4]) || ts[5] != ':' ||
        !isdigit((unsigned char) ts[6]) || !isdigit((unsigned char) ts[7]))
    {
        return 0;
    }
    const char *rem = ts + 8u;
    const char *end = fname + base_len;
    if (rem < end)
    {
        if (*rem != '.')
        {
            return 0;
        }
        rem++;
        if (rem >= end)
        {
            return 0;
        }
        while (rem < end)
        {
            if (!isdigit((unsigned char) *rem))
            {
                return 0;
            }
            rem++;
        }
    }
    size_t copy_n = (base_len < cap - 1u) ? base_len : (cap - 1u);
    memcpy(stem_out, fname, copy_n);
    stem_out[copy_n] = '\0';
    return 1;
}

static int tlm_seg_cmp(const void *a, const void *b)
{
    const tlm_seg_t *sa = (const tlm_seg_t *) a;
    const tlm_seg_t *sb = (const tlm_seg_t *) b;
    if (sa->has_cnt0 != sb->has_cnt0)
    {
        return sb->has_cnt0 - sa->has_cnt0;
    }
    if (sa->sort_key < sb->sort_key)
    {
        return -1;
    }
    if (sa->sort_key > sb->sort_key)
    {
        return 1;
    }
    return strcmp(sa->fits_path, sb->fits_path);
}

int tlm_stream_open(
    const char   *telem_dir,
    const char   *stream_name,
    double        phys_time_s,
    double        nominal_rate_hz,
    tlm_stream_t *st)
{
    memset(st, 0, sizeof(*st));
    snprintf(st->name, sizeof(st->name), "%s", stream_name);

    DIR *dir = opendir(telem_dir);
    if (dir == NULL)
    {
        return -1;
    }
    struct dirent *de = NULL;
    while ((de = readdir(dir)) != NULL && st->n_segs < TLM_MAX_SEGS)
    {
        char stem[256];
        if (!tlm_match_stream_fname(de->d_name, stream_name, stem, sizeof(stem)))
        {
            continue;
        }
        tlm_seg_t *sg = &st->segs[st->n_segs];
        memset(sg, 0, sizeof(*sg));
        snprintf(sg->fits_path, sizeof(sg->fits_path), "%s/%s", telem_dir, de->d_name);
        snprintf(sg->txt_path, sizeof(sg->txt_path), "%s/%s.txt", telem_dir, stem);

        struct stat sb;
        if (stat(sg->txt_path, &sb) == 0 && S_ISREG(sb.st_mode))
        {
            sg->has_txt = 1;
            int64_t *c0 = NULL;
            int      nc = 0;
            if (tlm_read_txt_cnt0(sg->txt_path, &c0, &nc) == 0 && nc > 0)
            {
                sg->has_cnt0 = 1;
                sg->sort_key = (double) c0[0];
            }
            free(c0);
        }
        if (!sg->has_cnt0)
        {
            struct stat fsb;
            sg->sort_key = (stat(sg->fits_path, &fsb) == 0) ? (double) fsb.st_mtime : 0.0;
        }
        st->n_segs++;
    }
    closedir(dir);

    if (st->n_segs == 0)
    {
        return -1;
    }
    qsort(st->segs, (size_t) st->n_segs, sizeof(tlm_seg_t), tlm_seg_cmp);

#ifdef HAVE_CFITSIO
    int      cap_c0 = 4096;
    int64_t *all_c0 = (int64_t *) malloc((size_t) cap_c0 * sizeof(int64_t));
    if (all_c0 == NULL)
    {
        return -1;
    }
    int total = 0;
    int valid_segs = 0;
    for (int i = 0; i < st->n_segs; i++)
    {
        tlm_seg_t *sg = &st->segs[i];
        fitsfile  *fp = NULL;
        int        na = 0;
        long       ax[3];
        if (tlm_fits_open_img_hdu(sg->fits_path, &fp, &na, ax) != 0)
        {
            continue;
        }
        int stc = 0;
        fits_close_file(fp, &stc);

        int      nz    = (int) ax[2];
        int64_t *seg_c = NULL;
        int      n_c   = 0;
        int      n_use = nz;
        if (sg->has_txt && tlm_read_txt_cnt0(sg->txt_path, &seg_c, &n_c) == 0 && n_c > 0)
        {
            n_use = (nz < n_c) ? nz : n_c;
        }
        if (n_use <= 0)
        {
            free(seg_c);
            continue;
        }
        while (total + n_use > cap_c0)
        {
            cap_c0 *= 2;
            int64_t *nb = (int64_t *) realloc(all_c0, (size_t) cap_c0 * sizeof(int64_t));
            if (nb == NULL)
            {
                free(seg_c);
                free(all_c0);
                return -1;
            }
            all_c0 = nb;
        }
        for (int k = 0; k < n_use; k++)
        {
            all_c0[total + k] = (seg_c != NULL && k < n_c) ? seg_c[k] : (int64_t) (total + k);
        }
        free(seg_c);

        sg->start_frame = total;
        sg->n_frames    = n_use;
        sg->nx          = (int) ax[0];
        sg->ny          = (int) ax[1];
        st->nx          = sg->nx;
        st->ny          = sg->ny;
        if (valid_segs != i)
        {
            st->segs[valid_segs] = *sg;
        }
        valid_segs++;
        total += n_use;
    }
    st->n_segs   = valid_segs;
    st->n_frames = total;
    if (total == 0)
    {
        free(all_c0);
        return -1;
    }

    st->cnt0     = all_c0;
    st->t_phys_s = (double *) malloc((size_t) total * sizeof(double));
    if (st->t_phys_s == NULL)
    {
        free(all_c0);
        st->cnt0 = NULL;
        return -1;
    }

    int64_t span_cnt = all_c0[total - 1] - all_c0[0] + 1;
    int     use_rel  = (span_cnt > 0 && span_cnt <= (int64_t) total * 50);
    if (!use_rel)
    {
        span_cnt = total;
    }
    double est_rate = (double) span_cnt / (phys_time_s > 1e-6 ? phys_time_s : 1e-6);
    if (nominal_rate_hz > 0.0 && fabs(est_rate - nominal_rate_hz) / nominal_rate_hz < 0.08)
    {
        st->rate_hz = nominal_rate_hz;
    }
    else
    {
        static const double std_r[] = { 8000, 4000, 2000, 1000, 500, 400, 250, 200, 100, 50 };
        double              snapped = round(est_rate * 1000.0) / 1000.0;
        for (size_t j = 0; j < sizeof(std_r) / sizeof(std_r[0]); j++)
        {
            if (fabs(est_rate - std_r[j]) / std_r[j] < 0.06)
            {
                snapped = std_r[j];
                break;
            }
        }
        st->rate_hz = (snapped > 1.0) ? snapped : 1.0;
    }

    for (int k = 0; k < total; k++)
    {
        double rel      = use_rel ? (double) (all_c0[k] - all_c0[0]) : (double) k;
        st->t_phys_s[k] = (rel + 1.0) / st->rate_hz;
    }
    return 0;
#else
    return -1;
#endif
}

void tlm_stream_free(tlm_stream_t *st)
{
    if (st == NULL)
    {
        return;
    }
    free(st->cnt0);
    free(st->t_phys_s);
    memset(st, 0, sizeof(*st));
}

static int tlm_search_right(const double *arr, int n, double val)
{
    int lo = 0, hi = n;
    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (arr[mid] <= val)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

static int tlm_int_cmp(const void *a, const void *b)
{
    int ia = *(const int *) a;
    int ib = *(const int *) b;
    return (ia > ib) - (ia < ib);
}

int tlm_stream_slice_at_times(
    const tlm_stream_t *st,
    const double       *t_query,
    int                 n_query,
    tlm_cube_t         *out_cube,
    int               **out_map_idx,
    int               **out_abs_idx)
{
    memset(out_cube, 0, sizeof(*out_cube));
    if (st == NULL || st->n_frames <= 0 || t_query == NULL || n_query <= 0)
    {
        return -1;
    }
    int *pos = (int *) malloc((size_t) n_query * sizeof(int));
    int *tmp = (int *) malloc((size_t) n_query * sizeof(int));
    if (pos == NULL || tmp == NULL)
    {
        free(pos);
        free(tmp);
        return -1;
    }
    for (int i = 0; i < n_query; i++)
    {
        int p = tlm_search_right(st->t_phys_s, st->n_frames, t_query[i] + 1e-7) - 1;
        if (p < 0)
        {
            p = 0;
        }
        if (p >= st->n_frames)
        {
            p = st->n_frames - 1;
        }
        pos[i] = p;
        tmp[i] = p;
    }
    qsort(tmp, (size_t) n_query, sizeof(int), tlm_int_cmp);
    int n_uniq = 0;
    for (int i = 0; i < n_query; i++)
    {
        if (i == 0 || tmp[i] != tmp[i - 1])
        {
            tmp[n_uniq++] = tmp[i];
        }
    }

    size_t fpix = (size_t) st->nx * (size_t) st->ny;
    float *buf  = (float *) calloc((size_t) n_uniq * fpix, sizeof(float));
    if (buf == NULL)
    {
        free(pos);
        free(tmp);
        return -1;
    }

    /* Read needed unique frames from each overlapping segment */
    int *loc_idx = (int *) malloc((size_t) n_uniq * sizeof(int));
    int *dst_pos = (int *) malloc((size_t) n_uniq * sizeof(int));
    for (int s = 0; s < st->n_segs; s++)
    {
        const tlm_seg_t *sg  = &st->segs[s];
        int              s0  = sg->start_frame;
        int              s1  = s0 + sg->n_frames;
        int              cnt = 0;
        for (int u = 0; u < n_uniq; u++)
        {
            if (tmp[u] >= s0 && tmp[u] < s1)
            {
                loc_idx[cnt] = tmp[u] - s0;
                dst_pos[cnt] = u;
                cnt++;
            }
        }
        if (cnt == 0)
        {
            continue;
        }
        tlm_cube_t seg_c;
        if (tlm_fits_read_slices(sg->fits_path, loc_idx, cnt, &seg_c) == 0)
        {
            for (int j = 0; j < cnt; j++)
            {
                memcpy(buf + (size_t) dst_pos[j] * fpix, seg_c.data + (size_t) j * fpix,
                       fpix * sizeof(float));
            }
            tlm_cube_free(&seg_c);
        }
    }
    free(loc_idx);
    free(dst_pos);

    int *map_i = (int *) malloc((size_t) n_query * sizeof(int));
    int *abs_i = (out_abs_idx != NULL) ? (int *) malloc((size_t) n_query * sizeof(int)) : NULL;
    for (int i = 0; i < n_query; i++)
    {
        /* Binary search pos[i] in sorted unique tmp[0..n_uniq-1] */
        int lo = 0, hi = n_uniq - 1;
        while (lo < hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (tmp[mid] < pos[i])
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        map_i[i] = lo;
        if (abs_i != NULL)
        {
            abs_i[i] = pos[i] + 1;
        }
    }
    free(pos);
    free(tmp);

    out_cube->data = buf;
    out_cube->nx   = st->nx;
    out_cube->ny   = st->ny;
    out_cube->n    = n_uniq;
    *out_map_idx   = map_i;
    if (out_abs_idx != NULL)
    {
        *out_abs_idx = abs_i;
    }
    return 0;
}

int tlm_discover_and_slice(
    const char   *telem_dir,
    const char   *stream_name,
    double        phys_time_s,
    double        nominal_rate_hz,
    const double *t_query,
    int           n_query,
    tlm_cube_t   *out_cube,
    int         **out_map_idx,
    double       *out_rate_hz)
{
    tlm_stream_t st;
    if (tlm_stream_open(telem_dir, stream_name, phys_time_s, nominal_rate_hz, &st) != 0)
    {
        return -1;
    }
    if (out_rate_hz != NULL)
    {
        *out_rate_hz = st.rate_hz;
    }
    int rc = tlm_stream_slice_at_times(&st, t_query, n_query, out_cube, out_map_idx, NULL);
    tlm_stream_free(&st);
    return rc;
}

/* ── CSV WFE Timeseries Loader, Percentiles & Formatting ──────────────────── */

int tlm_load_wf_timeseries_csv(
    const char   *csv_path,
    const double *t_grid,
    int           n_clip,
    double       *wfe_stg1_nm,
    double       *wfe_final_nm)
{
    FILE *fp = fopen(csv_path, "r");
    if (fp == NULL)
    {
        return -1;
    }
    int     cap = 4096;
    int     nr  = 0;
    double *tw  = (double *) malloc((size_t) cap * sizeof(double));
    double *w1  = (double *) malloc((size_t) cap * sizeof(double));
    double *wf  = (double *) malloc((size_t) cap * sizeof(double));
    char    line[512];
    if (fgets(line, sizeof(line), fp) == NULL)
    {
        fclose(fp);
        free(tw);
        free(w1);
        free(wf);
        return -1;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        double c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        if (sscanf(line, "%lf,%lf,%lf,%lf,%lf", &c0, &c1, &c2, &c3, &c4) == 5)
        {
            if (nr >= cap)
            {
                cap *= 2;
                tw = (double *) realloc(tw, (size_t) cap * sizeof(double));
                w1 = (double *) realloc(w1, (size_t) cap * sizeof(double));
                wf = (double *) realloc(wf, (size_t) cap * sizeof(double));
            }
            tw[nr] = c1;
            w1[nr] = c3;
            wf[nr] = c4;
            nr++;
        }
    }
    fclose(fp);
    if (nr <= 2)
    {
        free(tw);
        free(w1);
        free(wf);
        return -1;
    }
    for (int i = 0; i < n_clip; i++)
    {
        double t = t_grid[i];
        if (t <= tw[0])
        {
            wfe_stg1_nm[i]  = w1[0];
            wfe_final_nm[i] = wf[0];
        }
        else if (t >= tw[nr - 1])
        {
            wfe_stg1_nm[i]  = w1[nr - 1];
            wfe_final_nm[i] = wf[nr - 1];
        }
        else
        {
            int idx = tlm_search_right(tw, nr, t);
            if (idx <= 0)
            {
                idx = 1;
            }
            if (idx >= nr)
            {
                idx = nr - 1;
            }
            double denom = tw[idx] - tw[idx - 1];
            double f     = (denom > 1e-12) ? ((t - tw[idx - 1]) / denom) : 0.0;
            wfe_stg1_nm[i]  = w1[idx - 1] + f * (w1[idx] - w1[idx - 1]);
            wfe_final_nm[i] = wf[idx - 1] + f * (wf[idx] - wf[idx - 1]);
        }
    }
    free(tw);
    free(w1);
    free(wf);
    return 0;
}

static int tlm_flt_cmp(const void *a, const void *b)
{
    float fa = *(const float *) a;
    float fb = *(const float *) b;
    return (fa > fb) - (fa < fb);
}

double tlm_percentile_f32(const float *arr, size_t n, double pct, int nonzero_only, int use_abs)
{
    if (arr == NULL || n == 0u)
    {
        return 0.0;
    }
    /* Subsample large cubes (>500k elements) deterministically for sub-ms percentile */
    size_t step = (n > 500000u) ? (n / 500000u) : 1u;
    size_t cap  = (n + step - 1u) / step;
    float *vals = (float *) malloc(cap * sizeof(float));
    if (vals == NULL)
    {
        return 0.0;
    }
    size_t cnt = 0u;
    for (size_t i = 0u; i < n; i += step)
    {
        float v = use_abs ? fabsf(arr[i]) : arr[i];
        if (!isfinite(v))
        {
            continue;
        }
        if (nonzero_only && v <= 0.0f)
        {
            continue;
        }
        vals[cnt++] = v;
    }
    if (cnt == 0u)
    {
        free(vals);
        return 0.0;
    }
    qsort(vals, cnt, sizeof(float), tlm_flt_cmp);
    double idx = (pct / 100.0) * (double) (cnt - 1u);
    size_t i0  = (size_t) floor(idx);
    size_t i1  = (i0 + 1u < cnt) ? (i0 + 1u) : (cnt - 1u);
    double f   = idx - (double) i0;
    double res = (double) vals[i0] * (1.0 - f) + (double) vals[i1] * f;
    free(vals);
    return res;
}

void tlm_fmt_rate_hz(double rate_hz, char *out, size_t cap)
{
    if (rate_hz >= 500.0)
    {
        snprintf(out, cap, "%.1f kHz", rate_hz / 1e3);
    }
    else
    {
        snprintf(out, cap, "%.0f Hz", rate_hz);
    }
}
