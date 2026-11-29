// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_optic_FPS.c
 * @brief   MILK_RUNNABLE FPS compute unit for inline transmissive optical elements
 *          (`cacaosim.optic`)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "cacaosim_types.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_disp.h"
#include "optic/cacaosim_optic.h"
#include "optic/cacaosim_optic_FPS.h"

static char     param_in_beam[FUNCTION_PARAMETER_STRMAXLEN]  = "b_pup";
static char     param_out_beam[FUNCTION_PARAMETER_STRMAXLEN] = "b_opt";
static uint32_t param_nwf                                    = 256;
static int32_t  param_enabled                                = 1;
static char     param_preset[FUNCTION_PARAMETER_STRMAXLEN]   = "custom";
static char     param_mat1[FUNCTION_PARAMETER_STRMAXLEN]     = "SiO2";
static float    param_thick1_mm                              = 0.0f;
static float    param_aoi1_deg                               = 0.0f;
static float    param_azim1_deg                              = 0.0f;
static float    param_wedge1_deg                             = 0.0f;
static float    param_wedge1_azim_deg                        = 0.0f;
static char     param_mat2[FUNCTION_PARAMETER_STRMAXLEN]     = "";
static float    param_thick2_mm                              = 0.0f;
static float    param_aoi2_deg                               = 0.0f;
static float    param_azim2_deg                              = 0.0f;
static float    param_wedge2_deg                             = 0.0f;
static float    param_wedge2_azim_deg                        = 0.0f;
static int32_t  param_n_pass                                 = 1;
static float    param_f_num                                  = 0.0f;
static float    param_z_foc_mm                               = 0.0f;
static float    param_beam_diam_mm                           = 18.0f;
static float    param_ref_lam_um                             = 1.65f;
static int32_t  param_subtract_ref                           = 1;
static float    param_tput                                   = 0.98f;
static float    param_lambda_cut                             = 0.0f;
static float    param_roll_um                                = 0.03f;

#define CACAOSIM_OPTIC_PARAMS(X)                                                                  \
    X(".in_beam", param_in_beam, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT,                      \
      "Input 3D [OPD_um, Amp] optical beam SHM stream")                                           \
    X(".out_beam", param_out_beam, FPTYPE_STREAMNAME, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Output 3D [OPD_um, Amp] optical beam SHM stream")                                          \
    X(".nwf", &param_nwf, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                                 \
      "Fallback wavefront grid size [pixels]")                                                    \
    X(".enabled", &param_enabled, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,        \
      "1 = optic in beam; 0 = retracted/bypass (zero chromaticity, T=1)")                         \
    X(".preset", param_preset, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,          \
      "Optic preset name (custom, ao188_hwp, ao188_bs_*, nirwfs_v2, ...)")                        \
    X(".mat1", param_mat1, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Slab #1 optical material (SiO2, Quartz, MgF2, CaF2, BaF2, ...)")                           \
    X(".thick1_mm", &param_thick1_mm, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Slab #1 center thickness [mm]")                                                            \
    X(".aoi1_deg", &param_aoi1_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                      \
      "Slab #1 chief-ray angle of incidence [deg]")                                               \
    X(".azim1_deg", &param_azim1_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Slab #1 tilt azimuth [deg] (0 = +X, 90 = +Y)")                                             \
    X(".wedge1_deg", &param_wedge1_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Slab #1 back-face wedge angle [deg]")                                                      \
    X(".wedge1_azim_deg", &param_wedge1_azim_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Slab #1 wedge azimuth offset [deg]")                                                       \
    X(".mat2", param_mat2, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                                \
      "Optional slab #2 optical material (empty = single slab)")                                  \
    X(".thick2_mm", &param_thick2_mm, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Optional slab #2 center thickness [mm]")                                                   \
    X(".aoi2_deg", &param_aoi2_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                      \
      "Optional slab #2 angle of incidence [deg]")                                                \
    X(".azim2_deg", &param_azim2_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Optional slab #2 tilt azimuth [deg]")                                                      \
    X(".wedge2_deg", &param_wedge2_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Optional slab #2 wedge angle [deg]")                                                       \
    X(".wedge2_azim_deg", &param_wedge2_azim_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Optional slab #2 wedge azimuth offset [deg]")                                              \
    X(".n_pass", &param_n_pass, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                            \
      "Number of passes (1 = single-pass, 2 = double-pass DM window)")                            \
    X(".f_num", &param_f_num, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                            \
      "Beam f-number (>0 converging, <0 diverging, 0 collimated)")                                \
    X(".z_foc_mm", &param_z_foc_mm, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                      \
      "Distance from slab 1 to focal plane [mm] (0 = auto)")                                      \
    X(".beam_diam_mm", &param_beam_diam_mm, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Collimated beam diameter [mm]")                                                            \
    X(".ref_lam_um", &param_ref_lam_um, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Reference alignment wavelength [um]")                                                      \
    X(".subtract_ref", &param_subtract_ref, FPTYPE_INT32, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                                     \
      "1 = pure chromatic WFE relative to ref_lam_um; 0 = static + chromatic WFE")                \
    X(".tput", &param_tput, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,            \
      "Broadband optical transmission when enabled [0..1]")                                       \
    X(".lambda_cut", &param_lambda_cut, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Optional long-pass cut wavelength [um] (0 = flat tput)")                                   \
    X(".roll_um", &param_roll_um, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,                        \
      "Long-pass transition edge width [um]")

MILK_PARAMS_DEFINE(cacaosim_optic, CACAOSIM_OPTIC_PARAMS);

static void sync_optic_cfg(cacaosim_optic_cfg_t *cfg)
{
    int32_t pr = cacaosim_optic_parse_preset(param_preset);
    if (pr > CACAOSIM_OPTIC_PRESET_CUSTOM)
    {
        cacaosim_optic_apply_preset(cfg, pr, param_enabled ? 1 : 0);
        cfg->ref_lam_um   = param_ref_lam_um;
        cfg->subtract_ref = param_subtract_ref;
        if (param_thick1_mm > 0.0f)
        {
            cfg->thick1_mm = param_thick1_mm;
        }
        return;
    }

    cacaosim_optic_cfg_defaults(cfg);
    cfg->enabled         = param_enabled ? 1 : 0;
    cfg->preset          = CACAOSIM_OPTIC_PRESET_CUSTOM;
    snprintf(cfg->mat1, sizeof(cfg->mat1), "%.31s", param_mat1);
    cfg->thick1_mm       = param_thick1_mm;
    cfg->aoi1_deg        = param_aoi1_deg;
    cfg->azim1_deg       = param_azim1_deg;
    cfg->wedge1_deg      = param_wedge1_deg;
    cfg->wedge1_azim_deg = param_wedge1_azim_deg;
    snprintf(cfg->mat2, sizeof(cfg->mat2), "%.31s", param_mat2);
    cfg->thick2_mm       = param_thick2_mm;
    cfg->aoi2_deg        = param_aoi2_deg;
    cfg->azim2_deg       = param_azim2_deg;
    cfg->wedge2_deg      = param_wedge2_deg;
    cfg->wedge2_azim_deg = param_wedge2_azim_deg;
    cfg->n_pass          = (param_n_pass >= 2) ? 2 : 1;
    cfg->f_num           = param_f_num;
    cfg->z_foc_mm        = param_z_foc_mm;
    cfg->beam_diam_mm    = param_beam_diam_mm;
    cfg->ref_lam_um      = param_ref_lam_um;
    cfg->subtract_ref    = param_subtract_ref;
    cfg->tput            = param_tput;
    cfg->lambda_cut      = param_lambda_cut;
    cfg->roll_um         = param_roll_um;
}

static MILK_COLD errno_t optic_conf_check(void)
{
    if (dcfpsptr != NULL)
    {
        static const char *const wr[] = { ".enabled", ".preset", ".subtract_ref", ".tput" };
        for (size_t i = 0; i < sizeof(wr) / sizeof(wr[0]); i++)
        {
            long idx = functionparameter_GetParamIndex(dcfpsptr, wr[i]);
            if (idx >= 0)
            {
                dcfpsptr->parray[idx].fpflag |= FPFLAG_WRITERUN;
            }
        }
    }
    if (param_nwf < 8)
    {
        param_nwf = 8;
    }
    return RETURN_SUCCESS;
}

static MILK_HOT errno_t optic_compute(const MILK_RUNNABLE *self)
{
    IMGID img_in = stream_connect(param_in_beam);
    if (img_in.ID == -1)
    {
        uint32_t fb_nwf = (param_nwf >= 8) ? param_nwf : 128;
        img_in          = cacaosim_beam_shm_create(param_in_beam, fb_nwf, 2u);
        if (img_in.ID == -1)
        {
            return RETURN_FAILURE;
        }
        cacaosim_beam_shm_init_kw(img_in.im);
    }

    uint32_t nwf   = img_in.md->size[0];
    uint32_t in_nz = (img_in.md->naxis >= 3 && img_in.md->size[2] >= 2u) ? img_in.md->size[2] : 2u;
    uint64_t npix  = (uint64_t) nwf * nwf;

    IMGID img_out = cacaosim_beam_shm_create(param_out_beam, nwf, in_nz);
    if (img_out.ID == -1)
    {
        imgid_free(&img_in);
        return RETURN_FAILURE;
    }
    cacaosim_beam_shm_init_kw(img_out.im);

    cacaosim_optic_cfg_t ocfg;
    sync_optic_cfg(&ocfg);
    float                init_diam = cacaosim_beam_shm_read_diam(img_in.im, 7.95f);
    cacaosim_optic_ctx_t octx;
    cacaosim_optic_init(&octx, &ocfg, (double) init_diam);

    cacaosim_spec_t fallback_spec;
    cacaosim_spec_star(&fallback_spec, 7.95f, 0.307f, 6.0f, 5778.0f, 0.75f);

    cacaosim_disp_t in_disp;
    cacaosim_disp_t out_disp;
    memset(&in_disp, 0, sizeof(in_disp));
    memset(&out_disp, 0, sizeof(out_disp));

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        sync_optic_cfg(&octx.cfg);
        float in_diam = cacaosim_beam_shm_read_diam(img_in.im, 7.95f);

        cacaosim_spec_t in_spec;
        if (!cacaosim_beam_shm_read_spec(img_in.im, &in_spec))
        {
            in_spec = fallback_spec;
        }
        cacaosim_beam_shm_read_disp(img_in.im, &in_disp);

        cacaosim_spec_t out_spec;
        cacaosim_optic_step(&octx, (double) in_diam, &in_disp, &in_spec, &out_disp, &out_spec);

        img_out.md->write = 1;
        memcpy(img_out.im->array.F, img_in.im->array.F, (size_t) in_nz * npix * sizeof(float));
        cacaosim_beam_shm_write_spec(img_out.im, &out_spec);
        cacaosim_beam_shm_write_disp(img_out.im, &out_disp);
        if (in_diam > 0.0f)
        {
            cacaosim_beam_shm_write_diam(img_out.im, in_diam);
        }

        uint32_t nwl_kw = 1u;
        float    wl0_kw = 0.0f;
        float    wl1_kw = 0.0f;
        if (cacaosim_beam_shm_read_poly_kw(img_in.im, &nwl_kw, &wl0_kw, &wl1_kw))
        {
            cacaosim_beam_shm_write_poly_kw(img_out.im, nwl_kw, wl0_kw, wl1_kw);
            cacaosim_beam_shm_write_poly_mode(
                img_out.im, cacaosim_beam_shm_read_poly_mode(img_in.im, nwl_kw));
            float wls_kw[8];
            if (nwl_kw <= 8u && cacaosim_beam_shm_read_poly_wls(img_in.im, nwl_kw, wls_kw))
            {
                cacaosim_beam_shm_write_poly_wls(img_out.im, wls_kw, nwl_kw);
            }
        }
        processinfo_update_output_stream(processinfo, img_out.im, img_in.im);
    }
    MILK_PROCINFO_END(self)

    imgid_free(&img_out);
    imgid_free(&img_in);
    return RETURN_SUCCESS;
}

const MILK_RUNNABLE runnable_cacaosim_optic = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = {
        .fps_name         = "cacaosim_optic",
        .cmdkey           = "optic",
        .description      = "Transmissive refractive optical element (HWP, BS, window) simulator",
        .description_long = "Exact 3D vector Snell ray-traced transmissive plate/doublet/window "
                            "modeling lateral chromatic dispersion, chromatic focus/astigmatism/"
                            "coma/spherical Zernikes, pupil shift, and throughput."
    },
    .srcfile   = __FILE__,
    MILK_PARAMS_REF(cacaosim_optic),
    .confcheck = optic_conf_check,
    .compute   = optic_compute,
};

EXPORT_FPSEXEC(milk, "cacaosim-optic", runnable_cacaosim_optic);
