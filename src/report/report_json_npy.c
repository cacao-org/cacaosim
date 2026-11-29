// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    report_json_npy.c
 * @brief   Fast recursive-descent JSON DOM parser and NumPy `.npy` / FITS float32 loader
 */

#include "report/report_plots_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef HAVE_CFITSIO
#include <fitsio.h>
#endif

/* ── JSON Parser ──────────────────────────────────────────────────────────── */

static rp_json_t *rp_jnew(rp_json_type_t t)
{
    rp_json_t *v = (rp_json_t *) calloc(1u, sizeof(rp_json_t));
    if (v != NULL)
    {
        v->type = t;
    }
    return v;
}

void rp_json_free(rp_json_t *v)
{
    if (v == NULL)
    {
        return;
    }
    free(v->str);
    if (v->keys != NULL)
    {
        for (int i = 0; i < v->len; i++)
        {
            free(v->keys[i]);
        }
        free(v->keys);
    }
    if (v->items != NULL)
    {
        for (int i = 0; i < v->len; i++)
        {
            rp_json_free(v->items[i]);
        }
        free(v->items);
    }
    free(v);
}

static void rp_skip_ws(const char **p)
{
    while (**p != '\0' && isspace((unsigned char) **p))
    {
        (*p)++;
    }
}

static char *rp_parse_string_raw(const char **p)
{
    if (**p != '"')
    {
        return NULL;
    }
    (*p)++;
    size_t cap = 64u, len = 0u;
    char  *buf = (char *) malloc(cap);
    if (buf == NULL)
    {
        return NULL;
    }
    while (**p != '\0' && **p != '"')
    {
        char ch = *(*p)++;
        if (ch == '\\' && **p != '\0')
        {
            char esc = *(*p)++;
            switch (esc)
            {
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case '"': ch = '"'; break;
                case '\\': ch = '\\'; break;
                case '/': ch = '/'; break;
                case 'u':
                {
                    unsigned cp = 0u;
                    for (int k = 0; k < 4 && isxdigit((unsigned char) **p); k++)
                    {
                        char h = *(*p)++;
                        cp <<= 4;
                        if (h >= '0' && h <= '9')
                        {
                            cp |= (unsigned) (h - '0');
                        }
                        else if (h >= 'a' && h <= 'f')
                        {
                            cp |= (unsigned) (h - 'a' + 10);
                        }
                        else
                        {
                            cp |= (unsigned) (h - 'A' + 10);
                        }
                    }
                    if (len + 6u >= cap)
                    {
                        cap *= 2u;
                        buf = (char *) realloc(buf, cap);
                    }
                    if (cp < 0x80u)
                    {
                        buf[len++] = (char) cp;
                    }
                    else if (cp < 0x800u)
                    {
                        buf[len++] = (char) (0xC0u | (cp >> 6));
                        buf[len++] = (char) (0x80u | (cp & 0x3Fu));
                    }
                    else
                    {
                        buf[len++] = (char) (0xE0u | (cp >> 12));
                        buf[len++] = (char) (0x80u | ((cp >> 6) & 0x3Fu));
                        buf[len++] = (char) (0x80u | (cp & 0x3Fu));
                    }
                    continue;
                }
                default: ch = esc; break;
            }
        }
        if (len + 2u >= cap)
        {
            cap *= 2u;
            buf = (char *) realloc(buf, cap);
        }
        buf[len++] = ch;
    }
    if (**p == '"')
    {
        (*p)++;
    }
    buf[len] = '\0';
    return buf;
}

static rp_json_t *rp_parse_val(const char **p);

static rp_json_t *rp_parse_array(const char **p)
{
    (*p)++;
    rp_json_t *arr = rp_jnew(RP_JSON_ARRAY);
    rp_skip_ws(p);
    if (**p == ']')
    {
        (*p)++;
        return arr;
    }
    while (**p != '\0')
    {
        rp_skip_ws(p);
        rp_json_t *item = rp_parse_val(p);
        if (item == NULL)
        {
            break;
        }
        if (arr->len >= arr->cap)
        {
            arr->cap   = (arr->cap == 0) ? 8 : (arr->cap * 2);
            size_t nsz = (size_t) arr->cap * sizeof(rp_json_t *);
            arr->items = (rp_json_t **) realloc(arr->items, nsz);
        }
        arr->items[arr->len++] = item;
        rp_skip_ws(p);
        if (**p == ',')
        {
            (*p)++;
            continue;
        }
        if (**p == ']')
        {
            (*p)++;
        }
        break;
    }
    return arr;
}

static rp_json_t *rp_parse_object(const char **p)
{
    (*p)++;
    rp_json_t *obj = rp_jnew(RP_JSON_OBJECT);
    rp_skip_ws(p);
    if (**p == '}')
    {
        (*p)++;
        return obj;
    }
    while (**p != '\0')
    {
        rp_skip_ws(p);
        char *key = rp_parse_string_raw(p);
        if (key == NULL)
        {
            break;
        }
        rp_skip_ws(p);
        if (**p == ':')
        {
            (*p)++;
        }
        rp_skip_ws(p);
        rp_json_t *val = rp_parse_val(p);
        if (val == NULL)
        {
            free(key);
            break;
        }
        if (obj->len >= obj->cap)
        {
            obj->cap   = (obj->cap == 0) ? 8 : (obj->cap * 2);
            size_t ksz = (size_t) obj->cap * sizeof(char *);
            size_t vsz = (size_t) obj->cap * sizeof(rp_json_t *);
            obj->keys  = (char **) realloc(obj->keys, ksz);
            obj->items = (rp_json_t **) realloc(obj->items, vsz);
        }
        obj->keys[obj->len]  = key;
        obj->items[obj->len] = val;
        obj->len++;
        rp_skip_ws(p);
        if (**p == ',')
        {
            (*p)++;
            continue;
        }
        if (**p == '}')
        {
            (*p)++;
        }
        break;
    }
    return obj;
}

static rp_json_t *rp_parse_val(const char **p)
{
    rp_skip_ws(p);
    char c = **p;
    if (c == '"')
    {
        rp_json_t *v = rp_jnew(RP_JSON_STR);
        v->str       = rp_parse_string_raw(p);
        return v;
    }
    if (c == '[')
    {
        return rp_parse_array(p);
    }
    if (c == '{')
    {
        return rp_parse_object(p);
    }
    if (strncmp(*p, "true", 4) == 0)
    {
        *p += 4;
        rp_json_t *v = rp_jnew(RP_JSON_BOOL);
        v->boolean   = 1;
        return v;
    }
    if (strncmp(*p, "false", 5) == 0)
    {
        *p += 5;
        rp_json_t *v = rp_jnew(RP_JSON_BOOL);
        v->boolean   = 0;
        return v;
    }
    if (strncmp(*p, "null", 4) == 0)
    {
        *p += 4;
        return rp_jnew(RP_JSON_NULL);
    }
    if (strncmp(*p, "NaN", 3) == 0)
    {
        *p += 3;
        rp_json_t *v = rp_jnew(RP_JSON_NUM);
        v->num       = NAN;
        return v;
    }
    if (c == '-' || isdigit((unsigned char) c))
    {
        char  *end = NULL;
        double num = strtod(*p, &end);
        if (end > *p)
        {
            *p           = end;
            rp_json_t *v = rp_jnew(RP_JSON_NUM);
            v->num       = num;
            return v;
        }
    }
    return NULL;
}

rp_json_t *rp_json_parse_file(const char *path)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    if (sz <= 0)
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
    buf[nr]         = '\0';
    const char *cur = buf;
    rp_json_t  *res = rp_parse_val(&cur);
    free(buf);
    return res;
}

const rp_json_t *rp_jget(const rp_json_t *obj, const char *key)
{
    if (obj == NULL || obj->type != RP_JSON_OBJECT || key == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < obj->len; i++)
    {
        if (strcmp(obj->keys[i], key) == 0)
        {
            return obj->items[i];
        }
    }
    return NULL;
}

const rp_json_t *rp_jidx(const rp_json_t *arr, int idx)
{
    if (arr == NULL || arr->type != RP_JSON_ARRAY || idx < 0 || idx >= arr->len)
    {
        return NULL;
    }
    return arr->items[idx];
}

double rp_jnum(const rp_json_t *v, double def)
{
    return (v != NULL && v->type == RP_JSON_NUM && isfinite(v->num)) ? v->num : def;
}

const char *rp_jstr(const rp_json_t *v, const char *def)
{
    return (v != NULL && v->type == RP_JSON_STR && v->str != NULL) ? v->str : def;
}

int rp_jbool(const rp_json_t *v, int def)
{
    if (v == NULL)
    {
        return def;
    }
    if (v->type == RP_JSON_BOOL)
    {
        return v->boolean;
    }
    if (v->type == RP_JSON_NUM)
    {
        return (v->num != 0.0);
    }
    return def;
}

int rp_jlen(const rp_json_t *v)
{
    return (v != NULL && (v->type == RP_JSON_ARRAY || v->type == RP_JSON_OBJECT)) ? v->len : 0;
}

/* ── NumPy `.npy` & FITS Float32 Array Loader ─────────────────────────────── */

void rp_arr_free(rp_arr_t *a)
{
    if (a == NULL)
    {
        return;
    }
    free(a->data);
    memset(a, 0, sizeof(*a));
}

static int rp_load_npy(const char *path, rp_arr_t *out)
{
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen(path, "rb");
    if (fp == NULL)
    {
        return -1;
    }
    uint8_t magic[8];
    if (fread(magic, 1u, 8u, fp) != 8u || memcmp(magic, "\x93NUMPY", 6) != 0)
    {
        fclose(fp);
        return -1;
    }
    uint32_t hlen = 0u;
    if (magic[6] == 1u)
    {
        uint8_t b[2];
        if (fread(b, 1u, 2u, fp) != 2u)
        {
            fclose(fp);
            return -1;
        }
        hlen = (uint32_t) b[0] | ((uint32_t) b[1] << 8);
    }
    else
    {
        uint8_t b[4];
        if (fread(b, 1u, 4u, fp) != 4u)
        {
            fclose(fp);
            return -1;
        }
        hlen = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) |
               ((uint32_t) b[3] << 24);
    }
    char *hdr = (char *) malloc((size_t) hlen + 1u);
    if (hdr == NULL || fread(hdr, 1u, hlen, fp) != hlen)
    {
        free(hdr);
        fclose(fp);
        return -1;
    }
    hdr[hlen] = '\0';

    int is_f64 = (strstr(hdr, "'<f8'") != NULL || strstr(hdr, "\"<f8\"") != NULL);
    int is_f32 = (strstr(hdr, "'<f4'") != NULL || strstr(hdr, "\"<f4\"") != NULL);
    if (!is_f32 && !is_f64)
    {
        free(hdr);
        fclose(fp);
        return -1;
    }

    const char *sp = strstr(hdr, "shape");
    if (sp == NULL)
    {
        free(hdr);
        fclose(fp);
        return -1;
    }
    sp = strchr(sp, '(');
    if (sp == NULL)
    {
        free(hdr);
        fclose(fp);
        return -1;
    }
    sp++;
    int    ndim  = 0;
    size_t nelem = 1u;
    while (*sp != '\0' && *sp != ')' && ndim < 4)
    {
        while (*sp != '\0' && (isspace((unsigned char) *sp) || *sp == ','))
        {
            sp++;
        }
        if (*sp == ')' || *sp == '\0')
        {
            break;
        }
        char *end = NULL;
        long  d   = strtol(sp, &end, 10);
        if (end == sp || d <= 0)
        {
            break;
        }
        out->shape[ndim++] = (int) d;
        nelem *= (size_t) d;
        sp = end;
    }
    free(hdr);
    if (ndim == 0 || nelem == 0u)
    {
        fclose(fp);
        return -1;
    }

    float *buf = (float *) malloc(nelem * sizeof(float));
    if (buf == NULL)
    {
        fclose(fp);
        return -1;
    }
    if (is_f32)
    {
        if (fread(buf, sizeof(float), nelem, fp) != nelem)
        {
            free(buf);
            fclose(fp);
            return -1;
        }
    }
    else
    {
        double *tmp = (double *) malloc(nelem * sizeof(double));
        if (tmp == NULL || fread(tmp, sizeof(double), nelem, fp) != nelem)
        {
            free(tmp);
            free(buf);
            fclose(fp);
            return -1;
        }
        for (size_t i = 0; i < nelem; i++)
        {
            buf[i] = (float) tmp[i];
        }
        free(tmp);
    }
    fclose(fp);
    out->data  = buf;
    out->ndim  = ndim;
    out->nelem = nelem;
    return 0;
}

#ifdef HAVE_CFITSIO
static int rp_load_fits(const char *path, rp_arr_t *out)
{
    memset(out, 0, sizeof(*out));
    fitsfile *fp     = NULL;
    int       status = 0;
    if (fits_open_file(&fp, path, READONLY, &status) != 0)
    {
        return -1;
    }
    int  na    = 0;
    long ax[4] = { 0, 0, 0, 0 };
    fits_get_img_dim(fp, &na, &status);
    if (status != 0 || na < 1 || na > 4)
    {
        status = 0;
        fits_close_file(fp, &status);
        return -1;
    }
    fits_get_img_size(fp, 4, ax, &status);
    size_t nelem = 1u;
    for (int i = 0; i < na; i++)
    {
        /* Reverse FITS (nx, ny, nz) into C row-major (nz, ny, nx) */
        out->shape[na - 1 - i] = (int) ax[i];
        nelem *= (size_t) ax[i];
    }
    float *buf = (float *) malloc(nelem * sizeof(float));
    if (buf == NULL)
    {
        status = 0;
        fits_close_file(fp, &status);
        return -1;
    }
    int anynul = 0;
    fits_read_img(fp, TFLOAT, 1, (LONGLONG) nelem, NULL, buf, &anynul, &status);
    int st2 = 0;
    fits_close_file(fp, &st2);
    if (status != 0)
    {
        free(buf);
        return -1;
    }
    out->data  = buf;
    out->ndim  = na;
    out->nelem = nelem;
    return 0;
}
#endif

int rp_load_npy_or_fits(const char *out_dir, const char *stem, rp_arr_t *out)
{
    char path[RP_PATH_MAX + 64];
    snprintf(path, sizeof(path), "%.960s/%s.npy", out_dir, stem);
    if (access(path, R_OK) == 0 && rp_load_npy(path, out) == 0)
    {
        return 0;
    }
#ifdef HAVE_CFITSIO
    snprintf(path, sizeof(path), "%.960s/%s.fits", out_dir, stem);
    if (access(path, R_OK) == 0 && rp_load_fits(path, out) == 0)
    {
        return 0;
    }
#endif
    memset(out, 0, sizeof(*out));
    return -1;
}

/* ── Statistics & Formatting Helpers ──────────────────────────────────────── */

static int rp_flt_cmp(const void *a, const void *b)
{
    float fa = *(const float *) a;
    float fb = *(const float *) b;
    return (fa > fb) - (fa < fb);
}

double rp_percentile_f32(const float *arr, size_t n, double pct, int nz_only, int use_abs)
{
    if (arr == NULL || n == 0u)
    {
        return 0.0;
    }
    size_t step = (n > 400000u) ? (n / 400000u) : 1u;
    float *vals = (float *) malloc(((n + step - 1u) / step) * sizeof(float));
    if (vals == NULL)
    {
        return 0.0;
    }
    size_t cnt = 0u;
    for (size_t i = 0; i < n; i += step)
    {
        float v = use_abs ? fabsf(arr[i]) : arr[i];
        if (!isfinite(v) || (nz_only && v <= 0.0f))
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
    qsort(vals, cnt, sizeof(float), rp_flt_cmp);
    double idx = (pct / 100.0) * (double) (cnt - 1u);
    size_t i0  = (size_t) floor(idx);
    size_t i1  = (i0 + 1u < cnt) ? (i0 + 1u) : (cnt - 1u);
    double res = (double) vals[i0] * (1.0 - (idx - (double) i0)) +
                 (double) vals[i1] * (idx - (double) i0);
    free(vals);
    return res;
}

double rp_percentile_masked(
    const float   *cube,
    int            n_frames,
    size_t         npix,
    const uint8_t *mask,
    double         pct,
    int            use_abs)
{
    size_t total = (size_t) n_frames * npix;
    float *vals  = (float *) malloc(total * sizeof(float));
    if (vals == NULL)
    {
        return 0.0;
    }
    size_t cnt = 0u;
    for (int f = 0; f < n_frames; f++)
    {
        const float *fr = cube + (size_t) f * npix;
        for (size_t p = 0; p < npix; p++)
        {
            if (mask[p])
            {
                float v = use_abs ? fabsf(fr[p]) : fr[p];
                if (isfinite(v))
                {
                    vals[cnt++] = v;
                }
            }
        }
    }
    if (cnt == 0u)
    {
        free(vals);
        return 0.0;
    }
    qsort(vals, cnt, sizeof(float), rp_flt_cmp);
    double idx = (pct / 100.0) * (double) (cnt - 1u);
    size_t i0  = (size_t) floor(idx);
    size_t i1  = (i0 + 1u < cnt) ? (i0 + 1u) : (cnt - 1u);
    double res = (double) vals[i0] * (1.0 - (idx - (double) i0)) +
                 (double) vals[i1] * (idx - (double) i0);
    free(vals);
    return res;
}

void rp_fmt_sci(double val, char *out, size_t cap)
{
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%.2e", val);
    char *e = strstr(tmp, "e-0");
    if (e != NULL)
    {
        memmove(e + 2, e + 3, strlen(e + 3) + 1u);
    }
    e = strstr(tmp, "e+0");
    if (e != NULL)
    {
        memmove(e + 2, e + 3, strlen(e + 3) + 1u);
    }
    snprintf(out, cap, "%s", tmp);
}

void rp_append_sup_int(int val, char *out, size_t cap)
{
    static const char *const k_sup[10] = {
        "\xE2\x81\xB0", "\xC2\xB9", "\xC2\xB2", "\xC2\xB3", "\xE2\x81\xB4",
        "\xE2\x81\xB5", "\xE2\x81\xB6", "\xE2\x81\xB7", "\xE2\x81\xB8", "\xE2\x81\xB9",
    };
    char tmp[32];
    snprintf(tmp, sizeof(tmp), "%d", val);
    size_t pos = strlen(out);
    for (const char *p = tmp; *p != '\0' && pos + 5u < cap; p++)
    {
        const char *g = (*p == '-') ? "\xE2\x81\xBB" : k_sup[*p - '0'];
        size_t      l = strlen(g);
        memcpy(out + pos, g, l);
        pos += l;
    }
    out[pos] = '\0';
}
