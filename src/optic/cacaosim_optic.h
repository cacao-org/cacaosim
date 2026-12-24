// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_optic.h
 * @brief   Exact 3D Snell transmissive optical element engine (plates, HWPs, BS, windows)
 *
 * Architectural Role:
 *   Models refractive transmissive optics (single or compound 2-slab tilted/wedged plates,
 *   retarder stacks, beam-splitter substrates, and double-passed DM windows) placed in
 *   converging (`f_num > 0`), diverging (`f_num < 0`), or collimated (`f_num == 0`) beams.
 *   Traces a 37-ray pupil bundle via exact 3D vector Snell refraction across 12 Gauss-Chebyshev
 *   wavenumber nodes (`0.40..2.40 um`) and fits the resulting sky-projected lateral chromatic
 *   dispersion `(tx, ty)`, 6 low-order chromatic wavefront Zernikes (`Z4, Z6, Z5, Z8, Z7, Z11`
 *   in `[um OPD]`), and lateral chromatic pupil shift `(px, py)` into `cacaosim_disp_t`.
 */

#ifndef CACAOSIM_OPTIC_H
#define CACAOSIM_OPTIC_H

#include <stdint.h>

#include "common/cacaosim_beam.h"
#include "common/cacaosim_disp.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Built-in Subaru AO188 / LTAO / NIRWFS v2 / SCExAO transmissive optical prescriptions */
typedef enum
{
    /** User-defined slab parameters */
    CACAOSIM_OPTIC_PRESET_CUSTOM            = 0,
    /** AO188 HWP: 1.653mm Quartz + 1.291mm MgF2 f/13.6 */
    CACAOSIM_OPTIC_PRESET_AO188_HWP         = 1,
    /** AO188 BS1 SCExAO: 3.0mm SiO2 @45 deg f/13.92 */
    CACAOSIM_OPTIC_PRESET_AO188_BS_SCEXAO   = 2,
    /** AO188 BS1 IRCS: 20.43mm CaF2 @45.007 w=0.197 */
    CACAOSIM_OPTIC_PRESET_AO188_BS_IRCS     = 3,
    /** AO188 BS1 LTAO: 20.0mm SiO2 @45 deg f/13.92 */
    CACAOSIM_OPTIC_PRESET_AO188_BS_LTAO     = 4,
    /** LTAO 589nm pickoff 10.16 FS + 11 BaF2 @90deg */
    CACAOSIM_OPTIC_PRESET_LTAO_PICKOFF_COMP = 5,
    /** NIRWFS v2 pickoff: 5.0mm SiO2 @12 deg f/-13.92 */
    CACAOSIM_OPTIC_PRESET_NIRWFS_V2         = 6,
    /** SCExAO 2kDM window: 12mm SiO2 2-pass coll 18mm */
    CACAOSIM_OPTIC_PRESET_SCEXAO_DM_WINDOW  = 7,
    /** SCExAO VIS/IR dichro: 7mm SiO2 @45 coll 18mm */
    CACAOSIM_OPTIC_PRESET_SCEXAO_VIS_IR     = 8
} cacaosim_optic_preset_t;

/**
 * struct cacaosim_optic_cfg_t - Configuration for a 1- or 2-slab transmissive optical element
 */
typedef struct
{
    int32_t enabled;         /**< 0 = retracted/bypass (zero disp/WFE, T=1); 1 = in beam */
    int32_t preset;          /**< cacaosim_optic_preset_t (default: CUSTOM) */

    /* Primary slab (#1) */
    char    mat1[32];        /**< Glass/crystal name ("SiO2", "Quartz", "MgF2", "CaF2",
                                  "BaF2"...) */
    float   thick1_mm;       /**< Center thickness along front normal [mm] (0 = disabled) */
    float   aoi1_deg;        /**< Incidence angle of chief ray on front surface [deg] */
    float   azim1_deg;       /**< Tilt azimuth in pupil plane [deg] (0 = +X, 90 = +Y) */
    float   wedge1_deg;      /**< Back-surface wedge angle relative to front surface [deg] */
    float   wedge1_azim_deg; /**< Wedge orientation relative to azim1_deg [deg] */

    /* Optional second slab (#2, e.g. compound HWP or crossed astigmatism compensator) */
    char    mat2[32];        /**< Second slab material name (empty or thick2_mm <= 0 = none) */
    float   thick2_mm;       /**< Second slab center thickness [mm] */
    float   aoi2_deg;        /**< Second slab chief-ray incidence angle [deg] */
    float   azim2_deg;       /**< Second slab tilt azimuth [deg] (90 = crossed compensator) */
    float   wedge2_deg;      /**< Second slab wedge angle [deg] */
    float   wedge2_azim_deg; /**< Second slab wedge azimuth offset [deg] */

    /* Beam geometry & propagation controls */
    int32_t n_pass;          /**< Number of passes: 1 = single-pass, 2 = double-pass (DM window) */
    float   f_num;           /**< Beam f-number: >0 converging, <0 diverging, 0 collimated */
    float   z_foc_mm;        /**< Distance from slab 1 to focal plane [mm] (0 = auto 150 mm) */
    float   beam_diam_mm;    /**< Collimated beam diameter [mm] (e.g. 18 mm SCExAO, 90 mm AO188) */
    float   ref_lam_um;      /**< Alignment / boresight reference wavelength [um] (default: 1.65) */
    int32_t subtract_ref;    /**< 1 = subtract Z(ref_lam) (pure chromatic WFE); 0 = static+chrom */

    /* Broadband optical throughput when enabled == 1 */
    float   tput;            /**< In-band broadband transmission [0..1] (default: 0.98) */
    float   lambda_cut;      /**< Optional long-pass cut wavelength [um] (<= 0.05 = flat tput) */
    float   roll_um;         /**< Transition edge width [um] when lambda_cut > 0.05 (def: 0.03) */
} cacaosim_optic_cfg_t;

/**
 * struct cacaosim_optic_ctx_t - Persistent cached state for a transmissive optical element
 */
typedef struct
{
    cacaosim_optic_cfg_t cfg;
    int                  cache_valid;
    float                cache_tel_diam_m;
    cacaosim_optic_cfg_t cache_cfg;
    cacaosim_disp_t      cached_optic_disp;
    uint64_t             cache_in_gen;
    cacaosim_disp_t      cached_out_disp;
} cacaosim_optic_ctx_t;

/** Populate default custom transmissive optic configuration (disabled zero-thickness plate) */
void cacaosim_optic_cfg_defaults(cacaosim_optic_cfg_t *cfg);

/** Apply a named hardware preset into `@cfg`, preserving `enabled` unless `@set_enabled >= 0` */
void cacaosim_optic_apply_preset(
    cacaosim_optic_cfg_t *cfg,
    int32_t               preset,
    int32_t               set_enabled);

/** Parse preset string name (e.g. "ao188_hwp", "ao188_bs_scexao", "bs_ircs", ...) -> enum or -1 */
int32_t cacaosim_optic_parse_preset(const char *s);

/** Return canonical preset string name for enum */
const char *cacaosim_optic_preset_name(int32_t preset);

/** Evaluate refractive index of optical material `@name` at `@lam_um` [um] */
double cacaosim_optic_glass_n(
    const char *name,
    double      lam_um);

/** Evaluate extinction coefficient k of optical material `@name` at `@lam_um` [um] (0=lossless) */
double cacaosim_optic_glass_k(
    const char *name,
    double      lam_um);

/**
 * cacaosim_optic_eval_at() - Exact 3D vector Snell ray-trace of `@cfg` at a single wavelength
 * @cfg:        Optical element configuration
 * @tel_diam_m: Telescope entrance pupil diameter `[m]` (e.g. 7.95 m for Subaru)
 * @lam_um:     Optical wavelength `[um]`
 * @tx_rad:     Output sky-projected X angular dispersion `[rad]` (relative to ref_lam_um)
 * @ty_rad:     Output sky-projected Y angular dispersion `[rad]` (relative to ref_lam_um)
 * @z6_um:      Output 6 chromatic Zernikes `[Z4, Z6, Z5, Z8, Z7, Z11]` in `[um OPD]`
 * @px_frac:    Output lateral chromatic pupil shift X `[pupil diam fraction]` (rel. to ref_lam)
 * @py_frac:    Output lateral chromatic pupil shift Y `[pupil diam fraction]` (rel. to ref_lam)
 */
void cacaosim_optic_eval_at(
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m,
    double                      lam_um,
    double                     *tx_rad,
    double                     *ty_rad,
    double                      z6_um[CACAOSIM_DISP_NZERN],
    double                     *px_frac,
    double                     *py_frac);

/** Fit the full 12-term Chebyshev chromatic descriptor for `@cfg` at `@tel_diam_m` */
void cacaosim_optic_build_disp(
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m,
    cacaosim_disp_t            *out_disp);

/** Initialize runtime optic context and precompute cached Chebyshev dispersion descriptor */
void cacaosim_optic_init(
    cacaosim_optic_ctx_t       *ctx,
    const cacaosim_optic_cfg_t *cfg,
    double                      tel_diam_m);

/** Apply optic spectral transmission (flat `tput` and optional long-pass `lambda_cut`) */
void cacaosim_optic_apply_spec(
    const cacaosim_optic_cfg_t *cfg,
    const cacaosim_spec_t      *in_spec,
    cacaosim_spec_t            *out_spec);

/**
 * cacaosim_optic_step() - Compose cached optic dispersion onto `@in_disp` and attenuate `@in_spec`
 */
void cacaosim_optic_step(
    cacaosim_optic_ctx_t  *ctx,
    double                 tel_diam_m,
    const cacaosim_disp_t *in_disp,
    const cacaosim_spec_t *in_spec,
    cacaosim_disp_t       *out_disp,
    cacaosim_spec_t       *out_spec);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_OPTIC_H */
