// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_term_theme.c
 * @brief   Shared terminal theme palettes, color quantization, wavelength RGB, and UTF-8 helpers
 */

#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "common/cacaosim_term_theme.h"

/* ── Semantic Theme Palettes (synchronized with milk-CTRL) ────────────────── */

static const cs_term_palette_t g_palettes[CS_TERM_THEME_COUNT] = {
    /* CS_TERM_THEME_DARK: default milk-CTRL dark slate */
    {
        .name            = "dark",
        .label           = "Dark Slate (milk default)",
        .bg_bar          = { 22, 24, 32 },
        .bg_header       = { 40, 44, 58 },
        .bg_panel        = { 30, 32, 40 },
        .bg_panel_alt    = { 35, 38, 48 },
        .bg_selected     = { 48, 64, 96 },
        .bg_hover        = { 40, 46, 62 },
        .bg_popup        = { 34, 38, 50 },
        .bg_input        = { 18, 22, 30 },
        .fg_border       = { 72, 80, 102 },
        .fg_border_focus = { 130, 170, 255 },
        .fg_title        = { 130, 170, 255 },
        .fg_text         = { 200, 205, 215 },
        .fg_bright       = { 240, 245, 255 },
        .fg_dim          = { 100, 105, 120 },
        .fg_muted        = { 135, 142, 160 },
        .fg_stream       = { 80, 200, 220 },
        .fg_fps          = { 130, 170, 255 },
        .fg_proc         = { 180, 140, 255 },
        .fg_active       = { 80, 220, 80 },
        .fg_warn         = { 255, 180, 0 },
        .fg_error        = { 240, 60, 60 },
        .fg_accent       = { 255, 215, 80 },
        .fg_conn         = { 100, 130, 180 },
    },
    /* CS_TERM_THEME_NIGHT: Observatory Red (night-vision safe) */
    {
        .name            = "night",
        .label           = "Observatory Red (night-vision)",
        .bg_bar          = { 18, 5, 5 },
        .bg_header       = { 42, 12, 12 },
        .bg_panel        = { 24, 8, 8 },
        .bg_panel_alt    = { 32, 10, 10 },
        .bg_selected     = { 68, 18, 16 },
        .bg_hover        = { 46, 14, 14 },
        .bg_popup        = { 34, 10, 10 },
        .bg_input        = { 16, 4, 4 },
        .fg_border       = { 95, 30, 24 },
        .fg_border_focus = { 255, 95, 60 },
        .fg_title        = { 255, 90, 60 },
        .fg_text         = { 210, 65, 45 },
        .fg_bright       = { 255, 125, 90 },
        .fg_dim          = { 115, 35, 28 },
        .fg_muted        = { 155, 48, 36 },
        .fg_stream       = { 245, 95, 65 },
        .fg_fps          = { 255, 80, 50 },
        .fg_proc         = { 225, 65, 70 },
        .fg_active       = { 255, 115, 60 },
        .fg_warn         = { 255, 95, 40 },
        .fg_error        = { 255, 45, 45 },
        .fg_accent       = { 255, 130, 70 },
        .fg_conn         = { 145, 42, 32 },
    },
    /* CS_TERM_THEME_ACCESSIBLE: Okabe-Ito colorblind-safe */
    {
        .name            = "accessible",
        .label           = "Okabe-Ito (colorblind-safe)",
        .bg_bar          = { 18, 20, 26 },
        .bg_header       = { 38, 42, 52 },
        .bg_panel        = { 26, 28, 34 },
        .bg_panel_alt    = { 32, 35, 44 },
        .bg_selected     = { 16, 68, 104 },
        .bg_hover        = { 38, 44, 56 },
        .bg_popup        = { 32, 36, 46 },
        .bg_input        = { 16, 18, 24 },
        .fg_border       = { 82, 90, 106 },
        .fg_border_focus = { 86, 180, 233 },
        .fg_title        = { 86, 180, 233 },
        .fg_text         = { 215, 220, 228 },
        .fg_bright       = { 250, 252, 255 },
        .fg_dim          = { 110, 116, 128 },
        .fg_muted        = { 150, 158, 172 },
        .fg_stream       = { 86, 180, 233 },
        .fg_fps          = { 0, 114, 178 },
        .fg_proc         = { 204, 121, 167 },
        .fg_active       = { 0, 158, 115 },
        .fg_warn         = { 230, 159, 0 },
        .fg_error        = { 213, 94, 0 },
        .fg_accent       = { 240, 228, 66 },
        .fg_conn         = { 115, 145, 175 },
    },
    /* CS_TERM_THEME_LIGHT: Paper Light (daylight) */
    {
        .name            = "light",
        .label           = "Paper Light (daylight)",
        .bg_bar          = { 210, 218, 230 },
        .bg_header       = { 220, 226, 236 },
        .bg_panel        = { 236, 239, 244 },
        .bg_panel_alt    = { 226, 231, 240 },
        .bg_selected     = { 188, 210, 244 },
        .bg_hover        = { 216, 224, 238 },
        .bg_popup        = { 244, 246, 250 },
        .bg_input        = { 252, 253, 255 },
        .fg_border       = { 150, 160, 178 },
        .fg_border_focus = { 25, 75, 175 },
        .fg_title        = { 25, 75, 175 },
        .fg_text         = { 35, 40, 50 },
        .fg_bright       = { 10, 15, 25 },
        .fg_dim          = { 130, 136, 150 },
        .fg_muted        = { 95, 102, 118 },
        .fg_stream       = { 0, 118, 142 },
        .fg_fps          = { 30, 85, 185 },
        .fg_proc         = { 125, 55, 175 },
        .fg_active       = { 20, 135, 55 },
        .fg_warn         = { 185, 105, 0 },
        .fg_error        = { 195, 30, 35 },
        .fg_accent       = { 165, 95, 0 },
        .fg_conn         = { 105, 125, 160 },
    },
    /* CS_TERM_THEME_NORDIC: Nord frost & aurora */
    {
        .name            = "nordic",
        .label           = "Nordic Frost & Aurora",
        .bg_bar          = { 36, 41, 51 },
        .bg_header       = { 59, 66, 82 },
        .bg_panel        = { 46, 52, 64 },
        .bg_panel_alt    = { 53, 60, 74 },
        .bg_selected     = { 67, 76, 94 },
        .bg_hover        = { 59, 66, 82 },
        .bg_popup        = { 52, 59, 73 },
        .bg_input        = { 34, 39, 49 },
        .fg_border       = { 76, 86, 106 },
        .fg_border_focus = { 136, 192, 208 },
        .fg_title        = { 136, 192, 208 },
        .fg_text         = { 216, 222, 233 },
        .fg_bright       = { 236, 239, 244 },
        .fg_dim          = { 108, 118, 138 },
        .fg_muted        = { 144, 156, 178 },
        .fg_stream       = { 143, 188, 187 },
        .fg_fps          = { 129, 161, 193 },
        .fg_proc         = { 180, 142, 173 },
        .fg_active       = { 163, 190, 140 },
        .fg_warn         = { 235, 203, 139 },
        .fg_error        = { 191, 97, 106 },
        .fg_accent       = { 235, 203, 139 },
        .fg_conn         = { 94, 129, 172 },
    },
};

const cs_term_palette_t *cacaosim_term_palette(int theme)
{
    if (theme < 0 || theme >= CS_TERM_THEME_COUNT)
    {
        theme = CS_TERM_THEME_DARK;
    }
    return &g_palettes[theme];
}

const char *cacaosim_term_theme_name(int theme)
{
    return cacaosim_term_palette(theme)->name;
}

int cacaosim_term_theme_from_name(const char *name)
{
    if (name == NULL)
    {
        return -1;
    }
    for (int i = 0; i < CS_TERM_THEME_COUNT; i++)
    {
        if (strcasecmp(name, g_palettes[i].name) == 0)
        {
            return i;
        }
    }
    if (strcasecmp(name, "red") == 0)
    {
        return CS_TERM_THEME_NIGHT;
    }
    if (strcasecmp(name, "nord") == 0)
    {
        return CS_TERM_THEME_NORDIC;
    }
    return -1;
}

/* ── Terminal Capability Detection ────────────────────────────────────────── */

int cacaosim_term_detect_color(int requested, int is_tty)
{
    if (requested >= 0)
    {
        return (requested > 3) ? 3 : requested;
    }
    const char *nc = getenv("NO_COLOR");
    if (nc != NULL && nc[0] != '\0')
    {
        return 0;
    }
    if (!is_tty)
    {
        return 0;
    }
    const char *term = getenv("TERM");
    if (term == NULL || term[0] == '\0' || strcmp(term, "dumb") == 0)
    {
        return 0;
    }
    const char *ct = getenv("COLORTERM");
    if (ct != NULL && (strstr(ct, "truecolor") != NULL || strstr(ct, "24bit") != NULL))
    {
        return 3;
    }
    if (strstr(term, "256color") != NULL)
    {
        return 2;
    }
    return 1;
}

int cacaosim_term_detect_ascii(int requested)
{
    if (requested)
    {
        return 1;
    }
    const char *lc = getenv("LC_ALL");
    if (lc == NULL || lc[0] == '\0')
    {
        lc = getenv("LC_CTYPE");
    }
    if (lc == NULL || lc[0] == '\0')
    {
        lc = getenv("LANG");
    }
    if (lc != NULL && (strcmp(lc, "C") == 0 || strcmp(lc, "POSIX") == 0))
    {
        return 1;
    }
    return 0;
}

/* ── Color Quantization, Blending & Optical Wavelength Ramp ───────────────── */

int cacaosim_term_rgb_to_256(cs_term_rgb_t c)
{
    int dr = abs((int) c.r - (int) c.g);
    int dg = abs((int) c.g - (int) c.b);
    if (dr < 10 && dg < 10)
    {
        if (c.r < 8)
        {
            return 16;
        }
        if (c.r > 248)
        {
            return 231;
        }
        return 232 + (((int) c.r - 8) * 24) / 247;
    }
    int r6 = ((int) c.r * 5 + 127) / 255;
    int g6 = ((int) c.g * 5 + 127) / 255;
    int b6 = ((int) c.b * 5 + 127) / 255;
    return 16 + 36 * r6 + 6 * g6 + b6;
}

int cacaosim_term_rgb_to_16(cs_term_rgb_t c)
{
    int lum    = (299 * (int) c.r + 587 * (int) c.g + 114 * (int) c.b) / 1000;
    int bright = (lum > 150) ? 8 : 0;
    int base   = ((c.r >= 110) ? 1 : 0) | ((c.g >= 110) ? 2 : 0) | ((c.b >= 110) ? 4 : 0);
    if (base == 0 && lum > 55)
    {
        return 8;
    }
    return base | bright;
}

cs_term_rgb_t cacaosim_term_rgb_on(cs_term_rgb_t bg)
{
    int lum = 299 * (int) bg.r + 587 * (int) bg.g + 114 * (int) bg.b;
    if (lum > 140000)
    {
        cs_term_rgb_t dark = { 18, 20, 26 };
        return dark;
    }
    cs_term_rgb_t light = { 245, 248, 255 };
    return light;
}

cs_term_rgb_t cacaosim_term_rgb_lerp(cs_term_rgb_t a, cs_term_rgb_t b, float t)
{
    if (t < 0.0f)
    {
        t = 0.0f;
    }
    if (t > 1.0f)
    {
        t = 1.0f;
    }
    cs_term_rgb_t out = {
        .r = (uint8_t) ((float) a.r + t * ((float) b.r - (float) a.r) + 0.5f),
        .g = (uint8_t) ((float) a.g + t * ((float) b.g - (float) a.g) + 0.5f),
        .b = (uint8_t) ((float) a.b + t * ((float) b.b - (float) a.b) + 0.5f),
    };
    return out;
}

cs_term_rgb_t cacaosim_term_lambda_rgb(float lam_um, int theme)
{
    if (theme == CS_TERM_THEME_NIGHT)
    {
        float         t  = (lam_um - 0.40f) / 2.00f;
        cs_term_rgb_t c0 = { 255, 115, 70 };
        cs_term_rgb_t c1 = { 165, 35, 30 };
        return cacaosim_term_rgb_lerp(c0, c1, t);
    }
    if (theme == CS_TERM_THEME_ACCESSIBLE)
    {
        if (lam_um < 0.70f)
        {
            return (cs_term_rgb_t) { 86, 180, 233 };
        }
        if (lam_um < 1.05f)
        {
            return (cs_term_rgb_t) { 0, 158, 115 };
        }
        if (lam_um < 1.45f)
        {
            return (cs_term_rgb_t) { 240, 228, 66 };
        }
        if (lam_um < 1.90f)
        {
            return (cs_term_rgb_t) { 230, 159, 0 };
        }
        return (cs_term_rgb_t) { 213, 94, 0 };
    }

    static const cs_term_rgb_t stops[7] = {
        { 115, 115, 255 }, /* 0.40 um Violet-Blue */
        { 65, 205, 235 },  /* 0.50 um Cyan-Green  */
        { 130, 230, 95 },  /* 0.58 um Yellow-Green */
        { 255, 180, 65 },  /* 0.70 um Orange-Red  */
        { 245, 95, 85 },   /* 0.95 um Far-Red / Y */
        { 235, 130, 155 }, /* 1.45 um J/H-band    */
        { 185, 95, 215 },  /* 2.40 um K-band      */
    };
    static const float knots[7] = { 0.40f, 0.50f, 0.58f, 0.70f, 0.95f, 1.45f, 2.40f };

    if (lam_um <= knots[0])
    {
        return stops[0];
    }
    for (int i = 0; i < 6; i++)
    {
        if (lam_um <= knots[i + 1])
        {
            float t = (lam_um - knots[i]) / (knots[i + 1] - knots[i]);
            return cacaosim_term_rgb_lerp(stops[i], stops[i + 1], t);
        }
    }
    return stops[6];
}

int cacaosim_term_utf8_cols(const char *s)
{
    if (s == NULL)
    {
        return 0;
    }
    int                  cols = 0;
    const unsigned char *p    = (const unsigned char *) s;
    while (*p != '\0')
    {
        if (*p == 0x1Bu && p[1] == '[')
        {
            p += 2;
            while (*p != '\0' && (*p < 0x40u || *p > 0x7Eu))
            {
                p++;
            }
            if (*p != '\0')
            {
                p++;
            }
            continue;
        }
        if ((*p & 0xC0u) != 0x80u)
        {
            cols++;
        }
        p++;
    }
    return cols;
}
