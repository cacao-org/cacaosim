// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_optic.c
 * @brief   Exact 3D Snell transmissive optical element ray tracer & chromatic Zernike fitter
 *
 * Physics & Mathematical Formulation:
 *   1. Exact 3D Vector Snell Refraction:
 *      Each active slab has front plane through `(0, 0, z_front)` with unit normal `n1` tilted
 *      by `aoi_deg` along azimuth `azim_deg`, and back plane through `c2 = c1 + thick_mm * n1`
 *      with unit normal `n2` rotated relative to `n1` by `wedge_deg` toward `azim + wedge_azim`.
 *   2. Converging (`f_num > 0`) and Diverging (`f_num < 0`) Beams:
 *      A deterministic 37-ray pupil grid `(u_k, v_k)` on the unit disk (`r <= 1`) with numerical
 *      aperture `NA = 1 / sqrt(1 + 4 * f_num^2)` is traced through all active slabs:
 *        - Converging (`f_num > 0`): rays converge toward nominal focus `F0 = (0, 0, +z_foc)`
 *          with direction `d0 = (-u*NA, -v*NA, sqrt(1 - r^2*NA^2))` starting on a reference
 *          sphere of radius `R_in` centered at `F0`.
 *        - Diverging (`f_num < 0`): rays continue past the intermediate focus `F0 = (0, 0, -z_foc)`
 *          with the same entrance-pupil-indexed direction `d0 = (-u*NA, -v*NA, sqrt(1 - r^2*NA^2))`
 *          starting at `F0`.
 *      By Hamilton's point characteristic (exact asymptotic limit `R_out -> infinity` of the
 *      exit reference sphere centered at `F0`), the exact wavefront optical path difference is:
 *        `OPL_eff(u, v; lam) = opl - dot(p_out - F0, d_out) - R_in`  (with `R_in = 0` for f < 0).
 *      Least-squares projection onto `[1, u, v, 2r^2-1, u^2-v^2, 2uv, (3r^2-2)u, (3r^2-2)v,
 *      6r^4-6r^2+1]` extracts exact sky-projected tilt `(tx, ty)` and 6 wavefront Zernikes
 *      (`Z4, Z6, Z5, Z8, Z7, Z11`) to all orders (focus, astigmatism, coma, spherical).
 *   3. Collimated Beams (`f_num == 0`):
 *      Traces the axial ray `(0, 0, 0), d0 = (0, 0, 1)` through `n_pass` passes (1 = single-pass;
 *      2 = double-pass reflecting off a normal flat mirror behind the slab, so wedge angle
 *      doubles while plane-parallel lateral shift follows exact double-pass reflection). Sky
 *      angular deflection scales via Lagrange invariant `theta_sky = theta_beam * (D_beam / D_tel)`
 *      and lateral pupil shift is normalized by `beam_diam_mm`.
 */

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_OPTICSMATERIALS
#include "OpticsMaterials/OpticsMaterials.h"
#endif

#include "optic/cacaosim_optic.h"

#define OPTIC_PI      3.14159265358979323846
#define OPTIC_DEG2RAD (OPTIC_PI / 180.0)
#define OPTIC_NRAYS   37
#define OPTIC_NMODES  9

/* =====================================================================
 * 1. VERIFIED SELLMEIER / GHOSH OPTICAL MATERIAL CATALOG
 * ===================================================================== */

typedef struct
{
    const char *name;
    int         model; /* 0 = 3-term Sellmeier (n^2-1 = sum B*l^2/(l^2-C)); 1 = Ghosh */
    double      c[6];  /* Sellmeier: [B1,B2,B3,C1,C2,C3]; Ghosh: [A,B,C,D,F,0] */
} optic_mat_entry_t;

static const optic_mat_entry_t k_optic_mats[] = {
    /* Malitson (1965) IR/UV Fused Silica (nd = 1.458464, vd = 67.82) */
    { "SiO2",        0,
      { 0.6961663,   0.4079426,   0.8974794,    0.004679148,  0.013512063,  97.9340025 } },
    { "FS",          0,
      { 0.6961663,   0.4079426,   0.8974794,    0.004679148,  0.013512063,  97.9340025 } },
    { "F_SILICA",    0,
      { 0.6961663,   0.4079426,   0.8974794,    0.004679148,  0.013512063,  97.9340025 } },
    { "FusedSilica", 0,
      { 0.6961663,   0.4079426,   0.8974794,    0.004679148,  0.013512063,  97.9340025 } },
    { "IRFS",        0,
      { 0.6961663,   0.4079426,   0.8974794,    0.004679148,  0.013512063,  97.9340025 } },
    /* Ghosh (1999) Crystalline alpha-Quartz ordinary & extraordinary (0.198..2.05 um) */
    { "Quartz_o",    1,
      { 1.28604141,  1.07044083,  0.0100585997, 1.10202242,   100.0,        0.0        } },
    { "Quartz_e",    1,
      { 1.28851804,  1.09509924,  0.0102101864, 1.15662475,   100.0,        0.0        } },
    /* Dodge (1984) Magnesium Fluoride ordinary & extraordinary (0.20..7.0 um) */
    { "MgF2_o",      0,
      { 0.48755108,  0.39875031,  2.3120353,    0.0018821784, 0.0089518885, 566.13559  } },
    { "MgF2_e",      0,
      { 0.41344023,  0.50497499,  2.4904862,    0.0013573786, 0.0082376717, 565.10775  } },
    /* Malitson (1963) Calcium Fluoride (nd = 1.433849, vd = 95.00) */
    { "CaF2",        0,
      { 0.5675888,   0.4710914,   3.8484723,    0.002526430,  0.010078333,  1200.5560  } },
    /* Malitson (1964) Barium Fluoride (nd = 1.474478, vd = 81.61) */
    { "BaF2",        0,
      { 0.64335600,  0.50676200,  3.82610000,   0.003339569,  0.012029702,  2151.6981  } },
    /*
     * Official Ohara catalog S-LAH60 (nd = 1.834000, vd = 37.16) &
     * S-BAH27 (nd = 1.701536, vd = 41.24)
     */
    { "S-LAH60",     0,
      { 1.95243469,  0.307100210, 1.56578094,   0.0106442437, 0.0456735302, 110.281410 } },
    { "S-BAH27",     0,
      { 1.68939052,  0.133081013, 1.41165515,   0.0103598193, 0.0533982239, 126.515503 } },
    /* Common optical crown/flint/IR glasses */
    { "N-BK7",       0,
      { 1.03961212,  0.231792344, 1.01046945,   0.006000699,  0.020017914,  103.560653 } },
    { "BK7",         0,
      { 1.03961212,  0.231792344, 1.01046945,   0.006000699,  0.020017914,  103.560653 } },
    { "S-FPL51",     0,
      { 1.17010505,  0.047571078, 0.763832445,  0.006162039,  0.026337288,  141.882642 } },
    { "S-FPL53",     0,
      { 0.983532327, 0.069568814, 1.11409238,   0.004922350,  0.019358109,  264.275294 } },
    { "S-NBH5",      0,
      { 1.47544521,  0.193060095, 1.50939010,   0.009558367,  0.046043048,  126.422746 } },
    { "ZnSe",        0,
      { 4.45813734,  0.467216334, 2.89566290,   0.040344681,  0.153171390,  2221.82237 } },
    { "Sapphire",    0,
      { 1.4313493,   0.65054713,  5.3414021,    0.0052799261, 0.0142382647, 325.017834 } },
    { "Al2O3",       0,
      { 1.4313493,   0.65054713,  5.3414021,    0.0052799261, 0.0142382647, 325.017834 } },
};

static int str_eq_ci(const char *a, const char *b)
{
    if (a == NULL || b == NULL)
    {
        return 0;
    }
    while (*a && *b)
    {
        if (tolower((unsigned char) *a) != tolower((unsigned char) *b))
        {
            return 0;
        }
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static double eval_mat_entry(const optic_mat_entry_t *m, double lam_um)
{
    double l2 = lam_um * lam_um;
    double n2 = 1.0;
    if (m->model == 1)
    {
        n2 = m->c[0] + (m->c[1] * l2) / (l2 - m->c[2]) + (m->c[3] * l2) / (l2 - m->c[4]);
    }
    else
    {
        n2 = 1.0 + (m->c[0] * l2) / (l2 - m->c[3]) + (m->c[1] * l2) / (l2 - m->c[4]) +
             (m->c[2] * l2) / (l2 - m->c[5]);
    }
    return (n2 > 1.0) ? sqrt(n2) : 1.5;
}

/*
 * Nanoscribe IP-S two-photon polymerization resin (n_hybrid: IP-S AGF 1.00..1.65 um +
 * offset-matched PMMA NIR dispersion 1.70..2.40 um; k_PMMA absorption across 1.00..2.40 um).
 */
#define OPTIC_IPS_NPTS 14
static const double k_ips_lam_um[OPTIC_IPS_NPTS] = {
    1.00, 1.25, 1.40, 1.60, 1.65, 1.70, 1.75, 1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40
};
static const double k_ips_n[OPTIC_IPS_NPTS] = {
    1.50172, 1.49940, 1.49797, 1.49447, 1.49256, 1.49214, 1.49186,
    1.49161, 1.49168, 1.49096, 1.48720, 1.48743, 1.48613, 1.48806
};
static const double k_ips_k[OPTIC_IPS_NPTS] = {
    1.21e-07, 1.18e-06, 1.11e-05, 5.14e-06, 1.82e-05, 6.74e-05, 4.16e-05,
    2.56e-05, 6.07e-05, 2.34e-05, 3.75e-05, 8.09e-05, 5.01e-03, 5.18e-03
};

static int is_ips_material(const char *name)
{
    return (str_eq_ci(name, "IP-S") || str_eq_ci(name, "IPS") ||
            str_eq_ci(name, "Nanoscribe_IP-S") || str_eq_ci(name, "Nanoscribe_IPS"));
}

static double interp_ips_tbl(const double *vals, double lam_um)
{
    if (lam_um <= k_ips_lam_um[0])
    {
        return vals[0];
    }
    if (lam_um >= k_ips_lam_um[OPTIC_IPS_NPTS - 1])
    {
        return vals[OPTIC_IPS_NPTS - 1];
    }
    for (size_t i = 0; i + 1 < OPTIC_IPS_NPTS; i++)
    {
        if (lam_um <= k_ips_lam_um[i + 1])
        {
            double t = (lam_um - k_ips_lam_um[i]) / (k_ips_lam_um[i + 1] - k_ips_lam_um[i]);
            return vals[i] + t * (vals[i + 1] - vals[i]);
        }
    }
    return vals[OPTIC_IPS_NPTS - 1];
}

double cacaosim_optic_glass_n(
    const char *name,
    double      lam_um)
{
    if (lam_um < 0.25)
    {
        lam_um = 0.25;
    }
    if (name == NULL || name[0] == '\0' || str_eq_ci(name, "air") || str_eq_ci(name, "vacuum"))
    {
        return 1.0;
    }
    if (is_ips_material(name))
    {
        if (lam_um < k_ips_lam_um[0])
        {
            double l = (lam_um < 0.35) ? 0.35 : lam_um;
            return k_ips_n[0] + 0.00426 * (1.0 / (l * l) - 1.0);
        }
        return interp_ips_tbl(k_ips_n, lam_um);
    }
    /* Polarization-averaged birefringent crystals */
    if (str_eq_ci(name, "Quartz") || str_eq_ci(name, "SiO2_crystal") ||
        str_eq_ci(name, "CrystalQuartz"))
    {
        return 0.5 * (cacaosim_optic_glass_n("Quartz_o", lam_um) +
                      cacaosim_optic_glass_n("Quartz_e", lam_um));
    }
    if (str_eq_ci(name, "MgF2"))
    {
        return 0.5 * (cacaosim_optic_glass_n("MgF2_o", lam_um) +
                      cacaosim_optic_glass_n("MgF2_e", lam_um));
    }

    /*
     * Check our verified catalog FIRST (avoids OpticsMaterials SiO2 = crystalline quartz
     * mismatch)
     */
    const size_t n_tbl = sizeof(k_optic_mats) / sizeof(k_optic_mats[0]);
    for (size_t i = 0; i < n_tbl; i++)
    {
        if (str_eq_ci(name, k_optic_mats[i].name))
        {
            return eval_mat_entry(&k_optic_mats[i], lam_um);
        }
    }

#ifdef HAVE_OPTICSMATERIALS
    {
        int code = OPTICSMATERIALS_code(name);
        if (code >= 0)
        {
            double n = OPTICSMATERIALS_n(code, lam_um * 1.0e-6);
            if (n > 1.0)
            {
                return n;
            }
        }
    }
#endif
    return 1.5;
}

double cacaosim_optic_glass_k(
    const char *name,
    double      lam_um)
{
    if (name == NULL || name[0] == '\0')
    {
        return 0.0;
    }
    if (is_ips_material(name))
    {
        return interp_ips_tbl(k_ips_k, lam_um);
    }
    return 0.0;
}

/* =====================================================================
 * 2. CONFIGURATION DEFAULTS & HARDWARE PRESETS
 * ===================================================================== */

void cacaosim_optic_cfg_defaults(cacaosim_optic_cfg_t *cfg)
{
    if (cfg == NULL)
    {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled       = 0;
    cfg->preset        = CACAOSIM_OPTIC_PRESET_CUSTOM;
    snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
    cfg->thick1_mm     = 0.0f;
    cfg->aoi1_deg      = 0.0f;
    cfg->azim1_deg     = 0.0f;
    cfg->wedge1_deg    = 0.0f;
    cfg->wedge1_azim_deg = 0.0f;
    cfg->mat2[0]       = '\0';
    cfg->thick2_mm     = 0.0f;
    cfg->aoi2_deg      = 0.0f;
    cfg->azim2_deg     = 0.0f;
    cfg->wedge2_deg    = 0.0f;
    cfg->wedge2_azim_deg = 0.0f;
    cfg->n_pass        = 1;
    cfg->f_num         = 0.0f;
    cfg->z_foc_mm      = 0.0f;
    cfg->beam_diam_mm  = 18.0f;
    cfg->ref_lam_um    = 1.65f;
    cfg->subtract_ref  = 1;
    cfg->tput          = 0.98f;
    cfg->lambda_cut    = 0.0f;
    cfg->roll_um       = 0.03f;
}

int32_t cacaosim_optic_parse_preset(const char *s)
{
    if (s == NULL)
    {
        return -1;
    }
    if (str_eq_ci(s, "custom") || str_eq_ci(s, "none") || str_eq_ci(s, "0"))
    {
        return CACAOSIM_OPTIC_PRESET_CUSTOM;
    }
    if (str_eq_ci(s, "ao188_hwp") || str_eq_ci(s, "hwp") || str_eq_ci(s, "1"))
    {
        return CACAOSIM_OPTIC_PRESET_AO188_HWP;
    }
    if (str_eq_ci(s, "ao188_bs_scexao") || str_eq_ci(s, "bs_scexao") || str_eq_ci(s, "scexao") ||
        str_eq_ci(s, "2"))
    {
        return CACAOSIM_OPTIC_PRESET_AO188_BS_SCEXAO;
    }
    if (str_eq_ci(s, "ao188_bs_ircs") || str_eq_ci(s, "bs_ircs") || str_eq_ci(s, "ircs") ||
        str_eq_ci(s, "3"))
    {
        return CACAOSIM_OPTIC_PRESET_AO188_BS_IRCS;
    }
    if (str_eq_ci(s, "ao188_bs_ltao") || str_eq_ci(s, "bs_ltao") || str_eq_ci(s, "ltao") ||
        str_eq_ci(s, "4"))
    {
        return CACAOSIM_OPTIC_PRESET_AO188_BS_LTAO;
    }
    if (str_eq_ci(s, "ltao_pickoff_comp") || str_eq_ci(s, "ltao_pickoff") ||
        str_eq_ci(s, "ltao_comp") || str_eq_ci(s, "5"))
    {
        return CACAOSIM_OPTIC_PRESET_LTAO_PICKOFF_COMP;
    }
    if (str_eq_ci(s, "nirwfs_v2") || str_eq_ci(s, "nirwfs_pickoff") || str_eq_ci(s, "6"))
    {
        return CACAOSIM_OPTIC_PRESET_NIRWFS_V2;
    }
    if (str_eq_ci(s, "scexao_dm_window") || str_eq_ci(s, "dm_window") ||
        str_eq_ci(s, "2kdm_window") || str_eq_ci(s, "7"))
    {
        return CACAOSIM_OPTIC_PRESET_SCEXAO_DM_WINDOW;
    }
    if (str_eq_ci(s, "scexao_vis_ir_dichro") || str_eq_ci(s, "scexao_vis_ir") ||
        str_eq_ci(s, "vis_ir_dichro") || str_eq_ci(s, "8"))
    {
        return CACAOSIM_OPTIC_PRESET_SCEXAO_VIS_IR;
    }
    return -1;
}

const char *cacaosim_optic_preset_name(int32_t preset)
{
    switch (preset)
    {
    case CACAOSIM_OPTIC_PRESET_AO188_HWP:
        return "ao188_hwp";
    case CACAOSIM_OPTIC_PRESET_AO188_BS_SCEXAO:
        return "ao188_bs_scexao";
    case CACAOSIM_OPTIC_PRESET_AO188_BS_IRCS:
        return "ao188_bs_ircs";
    case CACAOSIM_OPTIC_PRESET_AO188_BS_LTAO:
        return "ao188_bs_ltao";
    case CACAOSIM_OPTIC_PRESET_LTAO_PICKOFF_COMP:
        return "ltao_pickoff_comp";
    case CACAOSIM_OPTIC_PRESET_NIRWFS_V2:
        return "nirwfs_v2";
    case CACAOSIM_OPTIC_PRESET_SCEXAO_DM_WINDOW:
        return "scexao_dm_window";
    case CACAOSIM_OPTIC_PRESET_SCEXAO_VIS_IR:
        return "scexao_vis_ir_dichro";
    default:
        return "custom";
    }
}

void cacaosim_optic_apply_preset(
    cacaosim_optic_cfg_t *cfg,
    int32_t               preset,
    int32_t               set_enabled)
{
    if (cfg == NULL)
    {
        return;
    }
    int32_t keep_en  = (set_enabled >= 0) ? (set_enabled ? 1 : 0) : cfg->enabled;
    int32_t keep_sub = cfg->subtract_ref;
    float   keep_ref = (cfg->ref_lam_um > 0.1f) ? cfg->ref_lam_um : 1.65f;

    cacaosim_optic_cfg_defaults(cfg);
    cfg->enabled      = keep_en;
    cfg->preset       = preset;
    cfg->ref_lam_um   = keep_ref;
    cfg->subtract_ref = keep_sub;

    switch (preset)
    {
    case CACAOSIM_OPTIC_PRESET_AO188_HWP:
        /*
         * AO188 superachromatic HWP (McIntosh et al. 2026):
         * 1.653 mm Quartz + 1.291 mm MgF2, f/13.6
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "Quartz");
        cfg->thick1_mm = 1.653f;
        cfg->aoi1_deg  = 0.0f;
        snprintf(cfg->mat2, sizeof(cfg->mat2), "MgF2");
        cfg->thick2_mm = 1.291f;
        cfg->aoi2_deg  = 0.0f;
        cfg->f_num     = 13.6f;
        cfg->tput      = 0.96f;
        break;

    case CACAOSIM_OPTIC_PRESET_AO188_BS_SCEXAO:
        /* AO188 BS1 SCExAO (NBS_bs_config): 3.0 mm Fused Silica @ 45 deg, f/13.92 converging */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm  = 3.0f;
        cfg->aoi1_deg   = 45.0f;
        cfg->azim1_deg  = 0.0f;
        cfg->wedge1_deg = 0.0f;
        cfg->f_num      = 13.92f;
        cfg->z_foc_mm   = 676.12f;
        cfg->tput       = 0.96f;
        break;

    case CACAOSIM_OPTIC_PRESET_AO188_BS_IRCS:
        /*
         * AO188 BS1 IRCS (AO188_112312.zmx S58-S64):
         * 20.43 mm CaF2 @ 45.007 deg + 0.197 deg wedge
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "CaF2");
        cfg->thick1_mm  = 20.43f;
        cfg->aoi1_deg   = 45.007f;
        cfg->azim1_deg  = 0.0f;
        cfg->wedge1_deg = 0.197f;
        cfg->f_num      = 13.92f;
        cfg->z_foc_mm   = 676.12f;
        cfg->tput       = 0.96f;
        break;

    case CACAOSIM_OPTIC_PRESET_AO188_BS_LTAO:
        /* AO188 BS1 LTAO (NBS_bs_config_911): 20.0 mm Fused Silica @ 45 deg, f/13.92 converging */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm  = 20.0f;
        cfg->aoi1_deg   = 45.0f;
        cfg->azim1_deg  = 0.0f;
        cfg->wedge1_deg = 0.0f;
        cfg->f_num      = 13.92f;
        cfg->z_foc_mm   = 676.12f;
        cfg->tput       = 0.96f;
        break;

    case CACAOSIM_OPTIC_PRESET_LTAO_PICKOFF_COMP:
        /*
         * LTAO 589 nm pickoff (10.16 mm FS @ 45 deg, az=0) +
         * crossed compensator (11 mm BaF2 @ 45, az=90)
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm = 10.16f;
        cfg->aoi1_deg  = 45.0f;
        cfg->azim1_deg = 0.0f;
        snprintf(cfg->mat2, sizeof(cfg->mat2), "BaF2");
        cfg->thick2_mm = 11.0f;
        cfg->aoi2_deg  = 45.0f;
        cfg->azim2_deg = 90.0f;
        cfg->f_num     = 13.92f;
        cfg->z_foc_mm  = 500.0f;
        cfg->tput      = 0.96f;
        break;

    case CACAOSIM_OPTIC_PRESET_NIRWFS_V2:
        /*
         * NIRWFS v2 pickoff transmitted substrate:
         * 5.0 mm IR Fused Silica @ 12 deg, f/-13.92 diverging
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm = 5.0f;
        cfg->aoi1_deg  = 12.0f;
        cfg->azim1_deg = 0.0f;
        cfg->f_num     = -13.92f;
        cfg->z_foc_mm  = 150.0f;
        cfg->tput      = 1.0f; /* Dichroic eff_trans already accounted for by parent splitter */
        break;

    case CACAOSIM_OPTIC_PRESET_SCEXAO_DM_WINDOW:
        /*
         * SCExAO Boston 2k MEMS DM window (Jovanovic 2015):
         * 12 mm IRFS, double-pass, 18 mm coll beam
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm    = 12.0f;
        cfg->aoi1_deg     = 5.0f;
        cfg->azim1_deg    = 0.0f;
        cfg->wedge1_deg   = 0.0f;
        cfg->n_pass       = 2;
        cfg->f_num        = 0.0f;
        cfg->beam_diam_mm = 18.0f;
        cfg->tput         = 0.98f;
        break;

    case CACAOSIM_OPTIC_PRESET_SCEXAO_VIS_IR:
        /*
         * SCExAO main 940 nm VIS/IR dichroic substrate (Jovanovic 2015):
         * 7 mm IRFS @ 45 deg, 18 mm coll
         */
        snprintf(cfg->mat1, sizeof(cfg->mat1), "SiO2");
        cfg->thick1_mm    = 7.0f;
        cfg->aoi1_deg     = 45.0f;
        cfg->azim1_deg    = 0.0f;
        cfg->wedge1_deg   = 0.0f;
        cfg->n_pass       = 1;
        cfg->f_num        = 0.0f;
        cfg->beam_diam_mm = 18.0f;
        cfg->tput         = 1.0f; /* Dichroic eff_trans already accounted for by parent splitter */
        break;

    default:
        break;
    }
}

/* =====================================================================
 * 3. EXACT 3D VECTOR SNELL RAY-TRACING & ZERNIKE PROJECTION ENGINE
 * ===================================================================== */

typedef struct
{
    double x, y, z;
} vec3_t;

static inline double v3_dot(vec3_t a, vec3_t b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline vec3_t v3_add(vec3_t a, vec3_t b)
{
    vec3_t r = { a.x + b.x, a.y + b.y, a.z + b.z };
    return r;
}

static inline vec3_t v3_sub(vec3_t a, vec3_t b)
{
    vec3_t r = { a.x - b.x, a.y - b.y, a.z - b.z };
    return r;
}

static inline vec3_t v3_mul(double s, vec3_t a)
{
    vec3_t r = { s * a.x, s * a.y, s * a.z };
    return r;
}

static inline vec3_t v3_norm(vec3_t a)
{
    double l = sqrt(v3_dot(a, a));
    if (l > 1.0e-15)
    {
        return v3_mul(1.0 / l, a);
    }
    vec3_t z = { 0.0, 0.0, 1.0 };
    return z;
}

static inline vec3_t v3_refract(vec3_t d, vec3_t n_hat, double n1, double n2)
{
    double c = -v3_dot(d, n_hat);
    if (c < 0.0)
    {
        n_hat = v3_mul(-1.0, n_hat);
        c     = -c;
    }
    double eta = n1 / n2;
    double k   = 1.0 - eta * eta * (1.0 - c * c);
    if (k < 0.0)
    {
        k = 0.0;
    }
    return v3_norm(v3_add(v3_mul(eta, d), v3_mul(eta * c - sqrt(k), n_hat)));
}

typedef struct
{
    const char *mat;
    double      thick_mm;
    vec3_t      n1;
    vec3_t      n2;
} slab_geom_t;

static void build_slab_geom(
    const char  *mat,
    double       thick_mm,
    double       aoi_deg,
    double       azim_deg,
    double       wedge_deg,
    double       wedge_azim_deg,
    slab_geom_t *out)
{
    double a      = aoi_deg * OPTIC_DEG2RAD;
    double p      = azim_deg * OPTIC_DEG2RAD;
    vec3_t n1     = { sin(a) * cos(p), sin(a) * sin(p), cos(a) };
    vec3_t n2     = n1;
    out->mat      = mat;
    out->thick_mm = thick_mm;
    if (fabs(wedge_deg) > 1.0e-12)
    {
        double wa = (azim_deg + wedge_azim_deg) * OPTIC_DEG2RAD;
        vec3_t u  = { cos(wa), sin(wa), 0.0 };
        double ud = v3_dot(u, n1);
        vec3_t tv = v3_norm(v3_sub(u, v3_mul(ud, n1)));
        double w  = wedge_deg * OPTIC_DEG2RAD;
        n2        = v3_norm(v3_add(v3_mul(cos(w), n1), v3_mul(sin(w), tv)));
    }
    out->n1 = n1;
    out->n2 = n2;
}

static int collect_slabs(
    const cacaosim_optic_cfg_t *cfg,
    slab_geom_t                 slabs[2])
{
    int n = 0;
    if (cfg->thick1_mm > 1.0e-6f && cfg->mat1[0] != '\0')
    {
        build_slab_geom(cfg->mat1, (double) cfg->thick1_mm, (double) cfg->aoi1_deg,
                        (double) cfg->azim1_deg, (double) cfg->wedge1_deg,
                        (double) cfg->wedge1_azim_deg, &slabs[n++]);
    }
    if (cfg->thick2_mm > 1.0e-6f && cfg->mat2[0] != '\0')
    {
        build_slab_geom(cfg->mat2, (double) cfg->thick2_mm, (double) cfg->aoi2_deg,
                        (double) cfg->azim2_deg, (double) cfg->wedge2_deg,
                        (double) cfg->wedge2_azim_deg, &slabs[n++]);
    }
    return n;
}

/* Trace one ray through `n_slabs` sequentially placed slabs starting at z = 0 */
static void trace_slabs_once(
    vec3_t             p0,
    vec3_t             d0,
    const slab_geom_t *slabs,
    int                n_slabs,
    double             lam_um,
    vec3_t            *p_out,
    vec3_t            *d_out,
    double            *opl_mm)
{
    vec3_t p        = p0;
    vec3_t d        = v3_norm(d0);
    double opl      = 0.0;
    double z_cursor = 0.0;

    for (int i = 0; i < n_slabs; i++)
    {
        const slab_geom_t *s = &slabs[i];
        vec3_t             c1 = { 0.0, 0.0, z_cursor };
        double             dn1 = v3_dot(d, s->n1);
        double             s1  = (fabs(dn1) > 1.0e-12) ? (v3_dot(v3_sub(c1, p), s->n1) / dn1) : 0.0;
        vec3_t             p1  = v3_add(p, v3_mul(s1, d));
        opl += s1;

        double ng   = cacaosim_optic_glass_n(s->mat, lam_um);
        vec3_t d_in = v3_refract(d, s->n1, 1.0, ng);
        vec3_t c2   = v3_add(c1, v3_mul(s->thick_mm, s->n1));
        double dn2  = v3_dot(d_in, s->n2);
        double s2   = (fabs(dn2) > 1.0e-12) ? (v3_dot(v3_sub(c2, p1), s->n2) / dn2) : s->thick_mm;
        vec3_t p2   = v3_add(p1, v3_mul(s2, d_in));
        opl += s2 * ng;

        d = v3_refract(d_in, s->n2, ng, 1.0);
        p = p2;

        double nz_min = (fabs(s->n1.z) > 0.2) ? fabs(s->n1.z) : 0.2;
        z_cursor += s->thick_mm / nz_min + 5.0;
    }

    *p_out  = p;
    *d_out  = d;
    *opl_mm = opl;
}

/* Precomputed deterministic 37-ray pupil disk grid and pseudoinverse for 9-mode Zernike fit */
static int    g_pinv_ready = 0;
static double g_ray_u[OPTIC_NRAYS];
static double g_ray_v[OPTIC_NRAYS];
static double g_pinv[OPTIC_NMODES][OPTIC_NRAYS];

static void init_pupil_pinv(void)
{
    if (g_pinv_ready)
    {
        return;
    }
    int idx        = 0;
    g_ray_u[idx]   = 0.0;
    g_ray_v[idx++] = 0.0;
    const double rings_r[3] = { 0.35, 0.68, 0.95 };
    const int    rings_n[3] = { 6, 12, 18 };
    for (int r = 0; r < 3; r++)
    {
        for (int k = 0; k < rings_n[r]; k++)
        {
            double ph      = 2.0 * OPTIC_PI * (double) k / (double) rings_n[r];
            g_ray_u[idx]   = rings_r[r] * cos(ph);
            g_ray_v[idx++] = rings_r[r] * sin(ph);
        }
    }

    double B[OPTIC_NRAYS][OPTIC_NMODES];
    for (int k = 0; k < OPTIC_NRAYS; k++)
    {
        double u  = g_ray_u[k];
        double v  = g_ray_v[k];
        double u2 = u * u;
        double v2 = v * v;
        double r2 = u2 + v2;
        B[k][0]   = 1.0;
        B[k][1]   = u;
        B[k][2]   = v;
        B[k][3]   = 2.0 * r2 - 1.0;
        B[k][4]   = u2 - v2;
        B[k][5]   = 2.0 * u * v;
        B[k][6]   = (3.0 * r2 - 2.0) * u;
        B[k][7]   = (3.0 * r2 - 2.0) * v;
        B[k][8]   = 6.0 * r2 * r2 - 6.0 * r2 + 1.0;
    }

    double A[OPTIC_NMODES][2 * OPTIC_NMODES];
    memset(A, 0, sizeof(A));
    for (int i = 0; i < OPTIC_NMODES; i++)
    {
        for (int j = 0; j < OPTIC_NMODES; j++)
        {
            double s = 0.0;
            for (int k = 0; k < OPTIC_NRAYS; k++)
            {
                s += B[k][i] * B[k][j];
            }
            A[i][j] = s;
        }
        A[i][OPTIC_NMODES + i] = 1.0;
    }

    /* Gauss-Jordan inversion of 9x9 symmetric positive-definite normal matrix B^T B */
    for (int col = 0; col < OPTIC_NMODES; col++)
    {
        int    piv  = col;
        double best = fabs(A[col][col]);
        for (int r = col + 1; r < OPTIC_NMODES; r++)
        {
            if (fabs(A[r][col]) > best)
            {
                best = fabs(A[r][col]);
                piv  = r;
            }
        }
        if (piv != col)
        {
            for (int c = 0; c < 2 * OPTIC_NMODES; c++)
            {
                double t  = A[col][c];
                A[col][c] = A[piv][c];
                A[piv][c] = t;
            }
        }
        double inv_p = 1.0 / A[col][col];
        for (int c = 0; c < 2 * OPTIC_NMODES; c++)
        {
            A[col][c] *= inv_p;
        }
        for (int r = 0; r < OPTIC_NMODES; r++)
        {
            if (r == col)
            {
                continue;
            }
            double f = A[r][col];
            for (int c = 0; c < 2 * OPTIC_NMODES; c++)
            {
                A[r][c] -= f * A[col][c];
            }
        }
    }

    for (int i = 0; i < OPTIC_NMODES; i++)
    {
        for (int k = 0; k < OPTIC_NRAYS; k++)
        {
            double s = 0.0;
            for (int j = 0; j < OPTIC_NMODES; j++)
            {
                s += A[i][OPTIC_NMODES + j] * B[k][j];
            }
            g_pinv[i][k] = s;
        }
    }
    g_pinv_ready = 1;
}

/* Raw (un-referenced) optical evaluation at a single wavelength */
static void optic_eval_raw(
    const cacaosim_optic_cfg_t *cfg,
    const slab_geom_t          *slabs,
    int                         n_slabs,
    double                      tel_diam_m,
    double                      lam_um,
    double                     *tx_rad,
    double                     *ty_rad,
    double                      z6_um[CACAOSIM_DISP_NZERN],
    double                     *px_frac,
    double                     *py_frac)
{
    *tx_rad  = 0.0;
    *ty_rad  = 0.0;
    *px_frac = 0.0;
    *py_frac = 0.0;
    memset(z6_um, 0, CACAOSIM_DISP_NZERN * sizeof(double));
    if (n_slabs <= 0)
    {
        return;
    }

    int    n_pass = (cfg->n_pass >= 2) ? 2 : 1;
    double diam_m = (tel_diam_m > 0.01) ? tel_diam_m : 7.95;

    if (fabs((double) cfg->f_num) < 1.0e-3)
    {
        /* Collimated beam: parallel ray bundle, zero converging Zernike aberrations */
        double bdiam_mm = (cfg->beam_diam_mm > 0.1f) ? (double) cfg->beam_diam_mm : 18.0;
        vec3_t p0       = { 0.0, 0.0, -5.0 };
        vec3_t d0       = { 0.0, 0.0, 1.0 };
        vec3_t p1, d1;
        double opl1 = 0.0;
        trace_slabs_once(p0, d0, slabs, n_slabs, lam_um, &p1, &d1, &opl1);

        if (n_pass == 2)
        {
            /*
             * Double-pass (e.g. DM chamber window): beam reflects off flat normal mirror behind
             * slab (`z_mirror`), returning through the same physical slabs in reverse order.
             * Wedge angular deflection doubles strictly; plane-parallel shift cancels on retro.
             */
            double z_mir = p1.z + 10.0;
            double s_m   = (z_mir - p1.z) / d1.z;
            vec3_t pm    = v3_add(p1, v3_mul(s_m, d1));
            vec3_t d_ret = { d1.x, d1.y, -d1.z };
            vec3_t p     = pm;
            vec3_t d     = d_ret;
            for (int i = n_slabs - 1; i >= 0; i--)
            {
                const slab_geom_t *s = &slabs[i];
                /* Reconstruct exact z_front of slab i */
                double zf = 0.0;
                for (int j = 0; j < i; j++)
                {
                    double nzm = (fabs(slabs[j].n1.z) > 0.2) ? fabs(slabs[j].n1.z) : 0.2;
                    zf += slabs[j].thick_mm / nzm + 5.0;
                }
                vec3_t c1  = { 0.0, 0.0, zf };
                vec3_t c2  = v3_add(c1, v3_mul(s->thick_mm, s->n1));
                double dn2 = v3_dot(d, s->n2);
                double s2  = (fabs(dn2) > 1.0e-12) ? (v3_dot(v3_sub(c2, p), s->n2) / dn2) : 0.0;
                vec3_t p2  = v3_add(p, v3_mul(s2, d));
                double ng  = cacaosim_optic_glass_n(s->mat, lam_um);
                vec3_t di  = v3_refract(d, s->n2, 1.0, ng);
                double dn1 = v3_dot(di, s->n1);
                double s1  = (fabs(dn1) > 1.0e-12) ? (v3_dot(v3_sub(c1, p2), s->n1) / dn1)
                                                   : s->thick_mm;
                vec3_t p1r = v3_add(p2, v3_mul(s1, di));
                d          = v3_refract(di, s->n1, ng, 1.0);
                p          = p1r;
            }
            /* Propagate back to entrance plane z = -5.0 */
            double sr = (-5.0 - p.z) / d.z;
            p1        = v3_add(p, v3_mul(sr, d));
            /* Exit ray travels along -z; mirror -z back to forward +z direction convention */
            d1.x = d.x;
            d1.y = d.y;
            d1.z = -d.z;
        }

        /* Lagrange invariant: D_tel * theta_sky = D_beam * theta_beam */
        double inv_mag = (bdiam_mm * 1.0e-3) / diam_m;
        *tx_rad        = atan2(d1.x, d1.z) * inv_mag;
        *ty_rad        = atan2(d1.y, d1.z) * inv_mag;
        *px_frac       = p1.x / bdiam_mm;
        *py_frac       = p1.y / bdiam_mm;
        return;
    }

    /* Converging (f_num > 0) or diverging (f_num < 0) beam */
    init_pupil_pinv();
    double f_abs = fabs((double) cfg->f_num);
    double NA    = 1.0 / sqrt(1.0 + 4.0 * f_abs * f_abs);
    double z_abs = (cfg->z_foc_mm > 1.0f) ? (double) cfg->z_foc_mm : 150.0;
    double z_foc = (cfg->f_num > 0.0f) ? z_abs : -z_abs;
    vec3_t F0    = { 0.0, 0.0, z_foc };
    double R_in  = (cfg->f_num > 0.0f) ? 10000.0 : 0.0;

    double opds_um[OPTIC_NRAYS];
    for (int k = 0; k < OPTIC_NRAYS; k++)
    {
        double u  = g_ray_u[k];
        double v  = g_ray_v[k];
        double r2 = u * u + v * v;
        double cz = sqrt(1.0 - r2 * NA * NA);
        /* Consistent entrance-pupil ray coordinates before and after intermediate focus */
        vec3_t d0 = { -u * NA, -v * NA, cz };
        vec3_t p0 = (cfg->f_num > 0.0f) ? v3_sub(F0, v3_mul(R_in, d0)) : F0;
        vec3_t po, d_out;
        double opl = 0.0;
        trace_slabs_once(p0, d0, slabs, n_slabs, lam_um, &po, &d_out, &opl);
        double opl_eff_mm = opl - v3_dot(v3_sub(po, F0), d_out) - R_in;
        opds_um[k]        = opl_eff_mm * 1000.0 * (double) n_pass;
    }

    double coeffs[OPTIC_NMODES];
    for (int m = 0; m < OPTIC_NMODES; m++)
    {
        double s = 0.0;
        for (int k = 0; k < OPTIC_NRAYS; k++)
        {
            s += g_pinv[m][k] * opds_um[k];
        }
        coeffs[m] = s;
    }

    /*
     * Linear pupil OPD terms coeffs[1]*u + coeffs[2]*v [um] over pupil radius D_tel/2 map
     * directly to sky angle: theta = (2 * coeff * 1e-6 m) / D_tel [rad].
     */
    double um_to_rad = 2.0e-6 / diam_m;
    *tx_rad          = coeffs[1] * um_to_rad;
    *ty_rad          = coeffs[2] * um_to_rad;
    for (int m = 0; m < CACAOSIM_DISP_NZERN; m++)
    {
        z6_um[m] = coeffs[3 + m];
    }
}

void cacaosim_optic_eval_at(
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m,
    double                      lam_um,
    double                     *tx_rad,
    double                     *ty_rad,
    double                      z6_um[CACAOSIM_DISP_NZERN],
    double                     *px_frac,
    double                     *py_frac)
{
    if (tx_rad != NULL)
    {
        *tx_rad = 0.0;
    }
    if (ty_rad != NULL)
    {
        *ty_rad = 0.0;
    }
    if (z6_um != NULL)
    {
        memset(z6_um, 0, CACAOSIM_DISP_NZERN * sizeof(double));
    }
    if (px_frac != NULL)
    {
        *px_frac = 0.0;
    }
    if (py_frac != NULL)
    {
        *py_frac = 0.0;
    }
    if (cfg == NULL || !cfg->enabled)
    {
        return;
    }

    slab_geom_t slabs[2];
    int         n_slabs = collect_slabs(cfg, slabs);
    if (n_slabs <= 0)
    {
        return;
    }

    double ref_lam = (cfg->ref_lam_um > 0.1f) ? (double) cfg->ref_lam_um : 1.65;
    double tx = 0.0, ty = 0.0, px = 0.0, py = 0.0;
    double tx0 = 0.0, ty0 = 0.0, px0 = 0.0, py0 = 0.0;
    double z6[CACAOSIM_DISP_NZERN];
    double z6_0[CACAOSIM_DISP_NZERN];

    optic_eval_raw(cfg, slabs, n_slabs, tel_diam_m, lam_um, &tx, &ty, z6, &px, &py);
    optic_eval_raw(cfg, slabs, n_slabs, tel_diam_m, ref_lam, &tx0, &ty0, z6_0, &px0, &py0);

    if (tx_rad != NULL)
    {
        *tx_rad = tx - tx0;
    }
    if (ty_rad != NULL)
    {
        *ty_rad = ty - ty0;
    }
    if (px_frac != NULL)
    {
        *px_frac = px - px0;
    }
    if (py_frac != NULL)
    {
        *py_frac = py - py0;
    }
    if (z6_um != NULL)
    {
        for (int m = 0; m < CACAOSIM_DISP_NZERN; m++)
        {
            z6_um[m] = cfg->subtract_ref ? (z6[m] - z6_0[m]) : z6[m];
        }
    }
}

typedef struct
{
    const cacaosim_optic_cfg_t *cfg;
    slab_geom_t                 slabs[2];
    int                         n_slabs;
    double                      tel_diam_m;
    double                      tx0;
    double                      ty0;
    double                      z6_0[CACAOSIM_DISP_NZERN];
    double                      px0;
    double                      py0;
} optic_fit_ctx_t;

static void optic_fit_cb(
    double  lam_um,
    void   *vctx,
    double *tx_rad,
    double *ty_rad,
    double *z6_um,
    double *px_frac,
    double *py_frac)
{
    const optic_fit_ctx_t *fc = (const optic_fit_ctx_t *) vctx;
    double                 tx = 0.0, ty = 0.0, px = 0.0, py = 0.0;
    double                 z6[CACAOSIM_DISP_NZERN];
    optic_eval_raw(fc->cfg, fc->slabs, fc->n_slabs, fc->tel_diam_m, lam_um, &tx, &ty, z6, &px,
                   &py);
    *tx_rad  = tx - fc->tx0;
    *ty_rad  = ty - fc->ty0;
    *px_frac = px - fc->px0;
    *py_frac = py - fc->py0;
    for (int m = 0; m < CACAOSIM_DISP_NZERN; m++)
    {
        z6_um[m] = fc->cfg->subtract_ref ? (z6[m] - fc->z6_0[m]) : z6[m];
    }
}

void cacaosim_optic_build_disp(
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m,
    cacaosim_disp_t            *out_disp)
{
    if (out_disp == NULL)
    {
        return;
    }
    if (cfg == NULL || !cfg->enabled)
    {
        cacaosim_disp_zero(out_disp);
        return;
    }

    optic_fit_ctx_t fc;
    memset(&fc, 0, sizeof(fc));
    fc.cfg        = cfg;
    fc.n_slabs    = collect_slabs(cfg, fc.slabs);
    fc.tel_diam_m = (tel_diam_m > 0.01) ? tel_diam_m : 7.95;
    if (fc.n_slabs <= 0)
    {
        cacaosim_disp_zero(out_disp);
        return;
    }

    double ref_lam = (cfg->ref_lam_um > 0.1f) ? (double) cfg->ref_lam_um : 1.65;
    optic_eval_raw(cfg, fc.slabs, fc.n_slabs, fc.tel_diam_m, ref_lam, &fc.tx0, &fc.ty0, fc.z6_0,
                   &fc.px0, &fc.py0);
    cacaosim_disp_fit_full_fn(out_disp, optic_fit_cb, &fc);
}

void cacaosim_optic_init(
    cacaosim_optic_ctx_t       *ctx,
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m)
{
    if (ctx == NULL)
    {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    if (cfg != NULL)
    {
        ctx->cfg = *cfg;
    }
    else
    {
        cacaosim_optic_cfg_defaults(&ctx->cfg);
    }
    cacaosim_optic_build_disp(&ctx->cfg, tel_diam_m, &ctx->cached_optic_disp);
    ctx->cache_cfg        = ctx->cfg;
    ctx->cache_tel_diam_m = (float) ((tel_diam_m > 0.01) ? tel_diam_m : 7.95);
    ctx->cache_valid      = 1;
}

void cacaosim_optic_apply_spec(
    const cacaosim_optic_cfg_t *cfg,
    const cacaosim_spec_t      *in_spec,
    cacaosim_spec_t            *out_spec)
{
    if (in_spec == NULL || out_spec == NULL)
    {
        return;
    }
    if (cfg == NULL || !cfg->enabled)
    {
        if (out_spec != in_spec)
        {
            *out_spec = *in_spec;
        }
        return;
    }

    float tput = cfg->tput;
    if (tput < 0.0f)
    {
        tput = 0.0f;
    }
    if (tput > 1.0f)
    {
        tput = 1.0f;
    }

    if (cfg->lambda_cut <= 0.05f)
    {
        cacaosim_spec_scale(in_spec, tput, out_spec);
        return;
    }

    /* Optional smooth long-pass transmission roll-off at lambda_cut */
    float roll = (cfg->roll_um > 1.0e-4f) ? cfg->roll_um : 0.03f;
    float k    = 4.394449f / roll; /* 10%-90% logistic width */
    if (out_spec != in_spec)
    {
        *out_spec = *in_spec;
    }
    for (int i = 0; i < CACAOSIM_NSPEC; i++)
    {
        float lam         = cacaosim_spec_bin_lambda(i);
        float x           = k * (lam - cfg->lambda_cut);
        float s           = (x > 40.0f) ? 1.0f : ((x < -40.0f) ? 0.0f : (1.0f / (1.0f + expf(-x))));
        out_spec->ph_s[i] = in_spec->ph_s[i] * tput * s;
    }
}

void cacaosim_optic_step(
    cacaosim_optic_ctx_t  *ctx,
    double                 tel_diam_m,
    const cacaosim_disp_t *in_disp,
    const cacaosim_spec_t *in_spec,
    cacaosim_disp_t       *out_disp,
    cacaosim_spec_t       *out_spec)
{
    if (ctx == NULL)
    {
        return;
    }
    float diam_f = (float) ((tel_diam_m > 0.01) ? tel_diam_m : 7.95);

    if (!ctx->cache_valid || fabsf(diam_f - ctx->cache_tel_diam_m) > 1.0e-4f ||
        memcmp(&ctx->cfg, &ctx->cache_cfg, sizeof(ctx->cfg)) != 0)
    {
        cacaosim_optic_build_disp(&ctx->cfg, (double) diam_f, &ctx->cached_optic_disp);
        ctx->cache_cfg        = ctx->cfg;
        ctx->cache_tel_diam_m = diam_f;
        ctx->cache_valid      = 1;
        ctx->cache_in_gen     = UINT64_MAX;
    }

    if (out_disp != NULL)
    {
        uint64_t in_gen = (in_disp != NULL) ? in_disp->gen : 0ULL;
        if (in_gen != ctx->cache_in_gen || ctx->cached_out_disp.gen == 0ULL)
        {
            if (ctx->cfg.enabled && cacaosim_disp_any_active(&ctx->cached_optic_disp))
            {
                cacaosim_disp_add(&ctx->cached_out_disp, in_disp, &ctx->cached_optic_disp);
            }
            else if (in_disp != NULL && cacaosim_disp_any_active(in_disp))
            {
                uint64_t next_gen    = ctx->cached_out_disp.gen + 1ULL;
                ctx->cached_out_disp = *in_disp;
                ctx->cached_out_disp.gen = next_gen;
            }
            else
            {
                cacaosim_disp_zero(&ctx->cached_out_disp);
            }
            ctx->cache_in_gen = in_gen;
        }
        *out_disp = ctx->cached_out_disp;
    }

    if (in_spec != NULL && out_spec != NULL)
    {
        cacaosim_optic_apply_spec(&ctx->cfg, in_spec, out_spec);
    }
}
