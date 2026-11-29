// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_font.c
 * @brief   Thread-safe FreeType glyph cache & 8x16 bitmap fallback text renderer
 */

#include "common/cacaosim_raster.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef HAVE_FREETYPE
#include <ft2build.h>
#include FT_FREETYPE_H
#endif

/* ── UTF-8 Codepoint Decoder ──────────────────────────────────────────────── */

uint32_t cs_utf8_decode(const char **p)
{
    const unsigned char *s = (const unsigned char *) *p;
    if (s == NULL || *s == 0u)
    {
        return 0u;
    }
    unsigned char c0 = s[0];
    if (c0 < 0x80u)
    {
        *p = (const char *) (s + 1);
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && (s[1] & 0xC0u) == 0x80u)
    {
        *p = (const char *) (s + 2);
        return ((uint32_t) (c0 & 0x1Fu) << 6) | (uint32_t) (s[1] & 0x3Fu);
    }
    if ((c0 & 0xF0u) == 0xE0u && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u)
    {
        *p = (const char *) (s + 3);
        return ((uint32_t) (c0 & 0x0Fu) << 12) | ((uint32_t) (s[1] & 0x3Fu) << 6) |
               (uint32_t) (s[2] & 0x3Fu);
    }
    if ((c0 & 0xF8u) == 0xF0u && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u &&
        (s[3] & 0xC0u) == 0x80u)
    {
        *p = (const char *) (s + 4);
        return ((uint32_t) (c0 & 0x07u) << 18) | ((uint32_t) (s[1] & 0x3Fu) << 12) |
               ((uint32_t) (s[2] & 0x3Fu) << 6) | (uint32_t) (s[3] & 0x3Fu);
    }
    *p = (const char *) (s + 1);
    return '?';
}

/* ── Compact Built-in 5x7 Fallback Font (ASCII 32..126) ───────────────────── */

static const uint8_t s_font5x7[95][5] = {
    { 0x00, 0x00, 0x00, 0x00, 0x00 }, { 0x00, 0x00, 0x5F, 0x00, 0x00 },
    { 0x00, 0x07, 0x00, 0x07, 0x00 }, { 0x14, 0x7F, 0x14, 0x7F, 0x14 },
    { 0x24, 0x2A, 0x7F, 0x2A, 0x12 }, { 0x23, 0x13, 0x08, 0x64, 0x62 },
    { 0x36, 0x49, 0x55, 0x22, 0x50 }, { 0x00, 0x05, 0x03, 0x00, 0x00 },
    { 0x00, 0x1C, 0x22, 0x41, 0x00 }, { 0x00, 0x41, 0x22, 0x1C, 0x00 },
    { 0x14, 0x08, 0x3E, 0x08, 0x14 }, { 0x08, 0x08, 0x3E, 0x08, 0x08 },
    { 0x00, 0x50, 0x30, 0x00, 0x00 }, { 0x08, 0x08, 0x08, 0x08, 0x08 },
    { 0x00, 0x60, 0x60, 0x00, 0x00 }, { 0x20, 0x10, 0x08, 0x04, 0x02 },
    { 0x3E, 0x51, 0x49, 0x45, 0x3E }, { 0x00, 0x42, 0x7F, 0x40, 0x00 },
    { 0x42, 0x61, 0x51, 0x49, 0x46 }, { 0x21, 0x41, 0x45, 0x4B, 0x31 },
    { 0x18, 0x14, 0x12, 0x7F, 0x10 }, { 0x27, 0x45, 0x45, 0x45, 0x39 },
    { 0x3C, 0x4A, 0x49, 0x49, 0x30 }, { 0x01, 0x71, 0x09, 0x05, 0x03 },
    { 0x36, 0x49, 0x49, 0x49, 0x36 }, { 0x06, 0x49, 0x49, 0x29, 0x1E },
    { 0x00, 0x36, 0x36, 0x00, 0x00 }, { 0x00, 0x56, 0x36, 0x00, 0x00 },
    { 0x08, 0x14, 0x22, 0x41, 0x00 }, { 0x14, 0x14, 0x14, 0x14, 0x14 },
    { 0x00, 0x41, 0x22, 0x14, 0x08 }, { 0x02, 0x01, 0x51, 0x09, 0x06 },
    { 0x32, 0x49, 0x79, 0x41, 0x3E }, { 0x7E, 0x11, 0x11, 0x11, 0x7E },
    { 0x7F, 0x49, 0x49, 0x49, 0x36 }, { 0x3E, 0x41, 0x41, 0x41, 0x22 },
    { 0x7F, 0x41, 0x41, 0x22, 0x1C }, { 0x7F, 0x49, 0x49, 0x49, 0x41 },
    { 0x7F, 0x09, 0x09, 0x09, 0x01 }, { 0x3E, 0x41, 0x49, 0x49, 0x7A },
    { 0x7F, 0x08, 0x08, 0x08, 0x7F }, { 0x00, 0x41, 0x7F, 0x41, 0x00 },
    { 0x20, 0x40, 0x41, 0x3F, 0x01 }, { 0x7F, 0x08, 0x14, 0x22, 0x41 },
    { 0x7F, 0x40, 0x40, 0x40, 0x40 }, { 0x7F, 0x02, 0x0C, 0x02, 0x7F },
    { 0x7F, 0x04, 0x08, 0x10, 0x7F }, { 0x3E, 0x41, 0x41, 0x41, 0x3E },
    { 0x7F, 0x09, 0x09, 0x09, 0x06 }, { 0x3E, 0x41, 0x51, 0x21, 0x5E },
    { 0x7F, 0x09, 0x19, 0x29, 0x46 }, { 0x46, 0x49, 0x49, 0x49, 0x31 },
    { 0x01, 0x01, 0x7F, 0x01, 0x01 }, { 0x3F, 0x40, 0x40, 0x40, 0x3F },
    { 0x1F, 0x20, 0x40, 0x20, 0x1F }, { 0x3F, 0x40, 0x38, 0x40, 0x3F },
    { 0x63, 0x14, 0x08, 0x14, 0x63 }, { 0x07, 0x08, 0x70, 0x08, 0x07 },
    { 0x61, 0x51, 0x49, 0x45, 0x43 }, { 0x00, 0x7F, 0x41, 0x41, 0x00 },
    { 0x02, 0x04, 0x08, 0x10, 0x20 }, { 0x00, 0x41, 0x41, 0x7F, 0x00 },
    { 0x04, 0x02, 0x01, 0x02, 0x04 }, { 0x40, 0x40, 0x40, 0x40, 0x40 },
    { 0x00, 0x01, 0x02, 0x04, 0x00 }, { 0x20, 0x54, 0x54, 0x54, 0x78 },
    { 0x7F, 0x48, 0x44, 0x44, 0x38 }, { 0x38, 0x44, 0x44, 0x44, 0x20 },
    { 0x38, 0x44, 0x44, 0x48, 0x7F }, { 0x38, 0x54, 0x54, 0x54, 0x18 },
    { 0x08, 0x7E, 0x09, 0x01, 0x02 }, { 0x0C, 0x52, 0x52, 0x52, 0x3E },
    { 0x7F, 0x08, 0x04, 0x04, 0x78 }, { 0x00, 0x44, 0x7D, 0x40, 0x00 },
    { 0x20, 0x40, 0x44, 0x3D, 0x00 }, { 0x7F, 0x10, 0x28, 0x44, 0x00 },
    { 0x00, 0x41, 0x7F, 0x40, 0x00 }, { 0x7C, 0x04, 0x18, 0x04, 0x78 },
    { 0x7C, 0x08, 0x04, 0x04, 0x78 }, { 0x38, 0x44, 0x44, 0x44, 0x38 },
    { 0x7C, 0x14, 0x14, 0x14, 0x08 }, { 0x08, 0x14, 0x14, 0x18, 0x7C },
    { 0x7C, 0x08, 0x04, 0x04, 0x08 }, { 0x48, 0x54, 0x54, 0x54, 0x20 },
    { 0x04, 0x3F, 0x44, 0x40, 0x20 }, { 0x3C, 0x40, 0x40, 0x20, 0x7C },
    { 0x1C, 0x20, 0x40, 0x20, 0x1C }, { 0x3C, 0x40, 0x30, 0x40, 0x3C },
    { 0x44, 0x28, 0x10, 0x28, 0x44 }, { 0x0C, 0x50, 0x50, 0x50, 0x3C },
    { 0x44, 0x64, 0x54, 0x4C, 0x44 }, { 0x00, 0x08, 0x36, 0x41, 0x00 },
    { 0x00, 0x00, 0x7F, 0x00, 0x00 }, { 0x00, 0x41, 0x36, 0x08, 0x00 },
    { 0x10, 0x08, 0x08, 0x10, 0x08 },
};

/* ── Thread-Safe Glyph Cache ──────────────────────────────────────────────── */

#define CS_GLYPH_TABLE_SIZE 4096

typedef struct
{
    uint64_t key;
    int      bw;
    int      bh;
    int      left;
    int      top;
    int      adv_x;
    int      ascent;
    int      descent;
    uint8_t *alpha;
} cs_glyph_entry_t;

static pthread_rwlock_t s_font_lock = PTHREAD_RWLOCK_INITIALIZER;
static int              s_ft_init   = 0;
static int              s_ft_ok     = 0;
static cs_glyph_entry_t s_gcache[CS_GLYPH_TABLE_SIZE];

#ifdef HAVE_FREETYPE
static FT_Library s_ft_lib     = NULL;
static FT_Face    s_ft_face[4] = { NULL, NULL, NULL, NULL };

static const char *cs_find_ttf(cs_font_style_t style)
{
    static char        home_paths[4][512];
    static int         home_ready = 0;
    static const char *sys_cands[4][6] = {
        {
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            NULL,
        },
        {
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            NULL,
        },
        {
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            NULL,
        },
        {
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            NULL,
        },
    };
    int s = (style >= 0 && style <= 3) ? (int) style : 0;
    for (int i = 0; sys_cands[s][i] != NULL; i++)
    {
        if (access(sys_cands[s][i], R_OK) == 0)
        {
            return sys_cands[s][i];
        }
    }
    if (!home_ready)
    {
        const char *home = getenv("HOME");
        if (home != NULL)
        {
            snprintf(home_paths[0], sizeof(home_paths[0]),
                     "%s/.local/envs/cacao/fonts/DejaVuSans.ttf", home);
            snprintf(home_paths[1], sizeof(home_paths[1]),
                     "%s/.local/envs/cacao/fonts/DejaVuSans-Bold.ttf", home);
            snprintf(home_paths[2], sizeof(home_paths[2]),
                     "%s/.local/envs/cacao/fonts/DejaVuSansMono.ttf", home);
            snprintf(home_paths[3], sizeof(home_paths[3]),
                     "%s/.local/envs/cacao/fonts/DejaVuSansMono-Bold.ttf", home);
        }
        home_ready = 1;
    }
    if (home_paths[s][0] != '\0' && access(home_paths[s], R_OK) == 0)
    {
        return home_paths[s];
    }
    if (home_paths[0][0] != '\0' && access(home_paths[0], R_OK) == 0)
    {
        return home_paths[0];
    }
    return NULL;
}
#endif

static void cs_ft_ensure_locked(void)
{
    if (s_ft_init)
    {
        return;
    }
    s_ft_init = 1;
#ifdef HAVE_FREETYPE
    if (FT_Init_FreeType(&s_ft_lib) != 0)
    {
        s_ft_ok = 0;
        return;
    }
    int loaded = 0;
    for (int s = 0; s < 4; s++)
    {
        const char *path = cs_find_ttf((cs_font_style_t) s);
        if (path != NULL && FT_New_Face(s_ft_lib, path, 0, &s_ft_face[s]) == 0)
        {
            loaded++;
        }
    }
    for (int s = 0; s < 4; s++)
    {
        if (s_ft_face[s] == NULL)
        {
            s_ft_face[s] = s_ft_face[0] ? s_ft_face[0] : s_ft_face[2];
        }
    }
    s_ft_ok = (loaded > 0) ? 1 : 0;
#else
    s_ft_ok = 0;
#endif
}

static uint64_t cs_glyph_key(cs_font_style_t style, int px, uint32_t cp)
{
    uint64_t k = ((uint64_t) ((unsigned) style & 0xFu) << 44) |
                 ((uint64_t) ((unsigned) px & 0xFFFu) << 32) | (uint64_t) cp;
    return (k == 0u) ? 1u : k;
}

static uint32_t cs_hash_u64(uint64_t x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t) (x & (CS_GLYPH_TABLE_SIZE - 1));
}

static int cs_lookup_glyph_unlocked(uint64_t key, cs_glyph_entry_t *out)
{
    uint32_t idx = cs_hash_u64(key);
    for (int probe = 0; probe < 32; probe++)
    {
        const cs_glyph_entry_t *e = &s_gcache[(idx + (uint32_t) probe) & (CS_GLYPH_TABLE_SIZE - 1)];
        if (e->key == key)
        {
            *out = *e;
            return 1;
        }
        if (e->key == 0u)
        {
            return 0;
        }
    }
    return 0;
}

static int cs_rasterize_fallback_glyph(int px, uint32_t cp, cs_glyph_entry_t *e)
{
    int scale = px / 9;
    if (scale < 1)
    {
        scale = 1;
    }
    int cidx = (cp >= 32u && cp <= 126u) ? (int) (cp - 32u) : (int) ('?' - 32);
    if (cp == 0x00B5u || cp == 0x03BCu)
    {
        cidx = (int) ('u' - 32);
    }
    else if (cp == 0x2212u || cp == 0x2013u)
    {
        cidx = (int) ('-' - 32);
    }
    int bw = 5 * scale;
    int bh = 7 * scale;
    e->bw      = bw;
    e->bh      = bh;
    e->left    = 0;
    e->top     = bh;
    e->adv_x   = 6 * scale;
    e->ascent  = bh;
    e->descent = scale;
    e->alpha   = (uint8_t *) calloc((size_t) bw * (size_t) bh, 1u);
    if (e->alpha == NULL)
    {
        return -1;
    }
    for (int col = 0; col < 5; col++)
    {
        uint8_t bits = s_font5x7[cidx][col];
        for (int row = 0; row < 7; row++)
        {
            if (bits & (1u << row))
            {
                for (int dy = 0; dy < scale; dy++)
                {
                    for (int dx = 0; dx < scale; dx++)
                    {
                        e->alpha[(size_t) (row * scale + dy) * (size_t) bw +
                                 (size_t) (col * scale + dx)] = 255u;
                    }
                }
            }
        }
    }
    return 0;
}

static int cs_get_glyph(cs_font_style_t style, int px, uint32_t cp, cs_glyph_entry_t *out)
{
    if (px < 6)
    {
        px = 6;
    }
    if (px > 200)
    {
        px = 200;
    }
    uint64_t key = cs_glyph_key(style, px, cp);

    pthread_rwlock_rdlock(&s_font_lock);
    if (s_ft_init && cs_lookup_glyph_unlocked(key, out))
    {
        pthread_rwlock_unlock(&s_font_lock);
        return 0;
    }
    pthread_rwlock_unlock(&s_font_lock);

    pthread_rwlock_wrlock(&s_font_lock);
    cs_ft_ensure_locked();
    if (cs_lookup_glyph_unlocked(key, out))
    {
        pthread_rwlock_unlock(&s_font_lock);
        return 0;
    }

    cs_glyph_entry_t ent;
    memset(&ent, 0, sizeof(ent));
    ent.key = key;

#ifdef HAVE_FREETYPE
    int s = (style >= 0 && style <= 3) ? (int) style : 0;
    if (s_ft_ok && s_ft_face[s] != NULL)
    {
        FT_Face face = s_ft_face[s];
        FT_Set_Pixel_Sizes(face, 0, (FT_UInt) px);
        FT_UInt gidx = FT_Get_Char_Index(face, cp);
        if (gidx == 0u && cp != 0x20u && s_ft_face[0] != NULL)
        {
            face = s_ft_face[0];
            FT_Set_Pixel_Sizes(face, 0, (FT_UInt) px);
            gidx = FT_Get_Char_Index(face, cp);
        }
        if (FT_Load_Glyph(face, gidx, FT_LOAD_RENDER | FT_LOAD_TARGET_NORMAL) == 0)
        {
            FT_GlyphSlot slot = face->glyph;
            FT_Bitmap   *bm   = &slot->bitmap;
            ent.bw            = (int) bm->width;
            ent.bh            = (int) bm->rows;
            ent.left          = slot->bitmap_left;
            ent.top           = slot->bitmap_top;
            ent.adv_x         = (int) ((slot->advance.x + 32) >> 6);
            ent.ascent        = (int) ((face->size->metrics.ascender + 32) >> 6);
            ent.descent       = (int) ((-face->size->metrics.descender + 32) >> 6);
            if (ent.bw > 0 && ent.bh > 0)
            {
                ent.alpha = (uint8_t *) malloc((size_t) ent.bw * (size_t) ent.bh);
                if (ent.alpha != NULL)
                {
                    for (int y = 0; y < ent.bh; y++)
                    {
                        memcpy(ent.alpha + (size_t) y * (size_t) ent.bw,
                               bm->buffer + (size_t) y * (size_t) abs(bm->pitch),
                               (size_t) ent.bw);
                    }
                }
            }
        }
        else
        {
            (void) cs_rasterize_fallback_glyph(px, cp, &ent);
        }
    }
    else
    {
        (void) cs_rasterize_fallback_glyph(px, cp, &ent);
    }
#else
    (void) cs_rasterize_fallback_glyph(px, cp, &ent);
#endif

    /* Insert into open-addressed table (entries stay immutable once inserted) */
    uint32_t idx = cs_hash_u64(key);
    for (int probe = 0; probe < 32; probe++)
    {
        cs_glyph_entry_t *slot = &s_gcache[(idx + (uint32_t) probe) & (CS_GLYPH_TABLE_SIZE - 1)];
        if (slot->key == 0u)
        {
            *slot = ent;
            break;
        }
    }
    *out = ent;
    pthread_rwlock_unlock(&s_font_lock);
    return 0;
}

int cs_font_measure_text(
    cs_font_style_t style,
    int             px,
    const char     *utf8,
    int            *out_w,
    int            *out_ascent,
    int            *out_descent)
{
    int w = 0, asc = (px * 4) / 5, desc = px / 5;
    if (utf8 != NULL)
    {
        const char      *p = utf8;
        cs_glyph_entry_t g;
        if (cs_get_glyph(style, px, 'H', &g) == 0 && g.ascent > 0)
        {
            asc  = g.ascent;
            desc = g.descent;
        }
        while (*p != '\0')
        {
            uint32_t cp = cs_utf8_decode(&p);
            if (cs_get_glyph(style, px, cp, &g) == 0)
            {
                w += g.adv_x;
            }
        }
    }
    if (out_w != NULL)
    {
        *out_w = w;
    }
    if (out_ascent != NULL)
    {
        *out_ascent = asc;
    }
    if (out_descent != NULL)
    {
        *out_descent = desc;
    }
    return w;
}

void cs_ras_draw_text(
    cs_raster_t    *r,
    int             x,
    int             y_top,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    cs_align_t      align,
    const char     *utf8)
{
    if (r == NULL || r->rgb == NULL || utf8 == NULL || utf8[0] == '\0')
    {
        return;
    }
    int tw = 0, asc = 0, desc = 0;
    cs_font_measure_text(style, px, utf8, &tw, &asc, &desc);
    int pen_x = x;
    if (align == CS_ALIGN_CENTER)
    {
        pen_x = x - tw / 2;
    }
    else if (align == CS_ALIGN_RIGHT)
    {
        pen_x = x - tw;
    }
    int base_y = y_top + asc;

    const char *p = utf8;
    while (*p != '\0')
    {
        uint32_t         cp = cs_utf8_decode(&p);
        cs_glyph_entry_t g;
        if (cs_get_glyph(style, px, cp, &g) != 0)
        {
            continue;
        }
        if (g.alpha != NULL && g.bw > 0 && g.bh > 0)
        {
            int gx0 = pen_x + g.left;
            int gy0 = base_y - g.top;
            for (int row = 0; row < g.bh; row++)
            {
                const uint8_t *arow = g.alpha + (size_t) row * (size_t) g.bw;
                int            py   = gy0 + row;
                if (py < 0 || py >= r->h)
                {
                    continue;
                }
                for (int col_i = 0; col_i < g.bw; col_i++)
                {
                    uint8_t cov = arow[col_i];
                    if (cov > 0u)
                    {
                        cs_ras_blend_px(r, gx0 + col_i, py, col, cov);
                    }
                }
            }
        }
        pen_x += g.adv_x;
    }
}

void cs_ras_draw_text_rot90(
    cs_raster_t    *r,
    int             cx,
    int             cy,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    const char     *utf8)
{
    if (r == NULL || r->rgb == NULL || utf8 == NULL || utf8[0] == '\0')
    {
        return;
    }
    int tw = 0, asc = 0, desc = 0;
    cs_font_measure_text(style, px, utf8, &tw, &asc, &desc);
    int th = asc + desc;
    /* Rotate 90 deg CCW: local (u, v) -> canvas (cx - th/2 + v, cy + tw/2 - u) */
    int pen_u = 0;
    const char *p = utf8;
    while (*p != '\0')
    {
        uint32_t         cp = cs_utf8_decode(&p);
        cs_glyph_entry_t g;
        if (cs_get_glyph(style, px, cp, &g) != 0)
        {
            continue;
        }
        if (g.alpha != NULL && g.bw > 0 && g.bh > 0)
        {
            int gu0 = pen_u + g.left;
            int gv0 = asc - g.top;
            for (int row = 0; row < g.bh; row++)
            {
                const uint8_t *arow = g.alpha + (size_t) row * (size_t) g.bw;
                int            px_x = cx - th / 2 + gv0 + row;
                if (px_x < 0 || px_x >= r->w)
                {
                    continue;
                }
                for (int col_i = 0; col_i < g.bw; col_i++)
                {
                    uint8_t cov = arow[col_i];
                    if (cov > 0u)
                    {
                        int px_y = cy + tw / 2 - (gu0 + col_i);
                        cs_ras_blend_px(r, px_x, px_y, col, cov);
                    }
                }
            }
        }
        pen_u += g.adv_x;
    }
}

void cs_ras_draw_glyph_cell(
    cs_raster_t    *r,
    int             cell_x,
    int             cell_y,
    int             cell_w,
    int             cell_h,
    cs_font_style_t style,
    int             px,
    cs_rgba_t       col,
    uint32_t        cp)
{
    if (r == NULL || r->rgb == NULL || cp == 0x20u || cp == 0u)
    {
        return;
    }
    cs_glyph_entry_t g;
    if (cs_get_glyph(style, px, cp, &g) != 0 || g.alpha == NULL || g.bw <= 0 || g.bh <= 0)
    {
        return;
    }
    int base_y = cell_y + (cell_h - (g.ascent + g.descent)) / 2 + g.ascent;
    int x_off  = (cell_w - g.adv_x) / 2;
    int gx0    = cell_x + x_off + g.left;
    int gy0    = base_y - g.top;
    for (int row = 0; row < g.bh; row++)
    {
        const uint8_t *arow = g.alpha + (size_t) row * (size_t) g.bw;
        int            py   = gy0 + row;
        if (py < 0 || py >= r->h)
        {
            continue;
        }
        for (int col_i = 0; col_i < g.bw; col_i++)
        {
            uint8_t cov = arow[col_i];
            if (cov > 0u)
            {
                cs_ras_blend_px(r, gx0 + col_i, py, col, cov);
            }
        }
    }
}
