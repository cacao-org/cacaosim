// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_shwfs_FPS.c
 * @brief   MILK_RUNNABLE compute unit for Diffractive Shack-Hartmann WFS and detector readout
 *
 * Architectural Role in cacaosim:
 *   Implements the standalone MILK Function Parameter Structure (FPS) process (`csim_shwfs` /
 *   `milk-fpsexec-cacaosim-shwfs`) wrapping `cacaosim_shwfs_ctx_t`. Binds upstream shared-memory
 *   optical inputs (unified 3D `[OPD_um, Amplitude]` `.in_beam` or split `.in_wf` + `.in_dm` +
 *   `.in_pup` streams), applies optional 2D pupil affine registration and spectral bandpass flux
 *   integration, accumulates `.navg` subframes, and publishes stitched `[n_sub*pix_per_sub]^2`
 *   detector frames to `.out_cam`.
 *
 * Design Rationale & Physics / Algorithmic Motivation:
 *   1. Physical Diffractive Subaperture Spots in CACAO Loops:
 *      Provides CACAO wavefront control pipelines with realistic lenslet focal-plane images
 *      exhibiting diffraction-limited spot widths, high-WFE speckle breakup, spot elongation, and
 *      edge/obscuration/spider vignetting via L1-cached OpenMP FFTW3f or GPU batched
 *      `cufftPlanMany` propagation.
 *   2. Seamless Modular Bench & Calibration Support:
 *      Reads upstream 32-bin stellar photon spectra (`CSIM_BM` / `S00..S31`) when `.in_beam` and
 *      `.use_beam_flux` are active, while exposing live `FPFLAG_WRITERUN` controls on `.turb_gain`,
 *      `.flux_ph`, `.ron_e`, `.gain_eadu`, `.shutter`, and `.navg` so reference slopes, darks, and
 *      interaction matrices can be acquired without restarting the WFS process.
 */

#include <stdint.h>
#include <stdlib.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_fps_io.h"
#include "common/cacaosim_time.h"
#include "shwfs/cacaosim_shwfs.h"
#include "shwfs/cacaosim_shwfs_FPS.h"

/*
 * File-scope FPS parameter backing variables bound by `CACAOSIM_SHWFS_PARAMS(X)`.
 * Parameters carrying `FPFLAG_WRITERUN` are sampled dynamically inside the real-time loop.
 */
static char     param_out_cam[FUNCTION_PARAMETER_STRMAXLEN] = "csim_shwfs";
static char     param_in_beam[FUNCTION_PARAMETER_STRMAXLEN] = "";
static char     param_in_wf[FUNCTION_PARAMETER_STRMAXLEN]   = "outarraypha";
static char     param_in_amp[FUNCTION_PARAMETER_STRMAXLEN]  = "";
static char     param_in_dm[FUNCTION_PARAMETER_STRMAXLEN]   = "csim_dmopd";
static char     param_in_pup[FUNCTION_PARAMETER_STRMAXLEN]  = "csim_pup";
static char     param_in_ncpa[FUNCTION_PARAMETER_STRMAXLEN] = "";
static uint32_t param_nwf                                   = 128;
static uint32_t param_n_sub                                 = 16;
static uint32_t param_pix_per_sub                           = 8;
static uint32_t param_pad_factor                            = 2;
static float    param_pup_diam                              = 0.9375f;
static float    param_lambda_um                             = 0.75f;
static float    param_bw_frac                               = 0.20f;
static int32_t  param_nlambda                               = 0;
static float    param_qe                                    = 0.80f;
static float    param_dt_exp                                = 0.001f;
static int64_t  param_use_beam_flux                         = 1;
static uint32_t param_navg                                  = 1;
static float    param_shift_x                               = 0.0f;
static float    param_shift_y                               = 0.0f;
static float    param_rot_deg                               = 0.0f;
static float    param_mag_scale                             = 1.0f;
static int32_t  param_wf_unit                               = 1;
static float    param_ref_lambda                            = 0.50f;
static float    param_turb_gain                             = 1.0f;
static float    param_flux_ph                               = 100000.0f;
static float    param_dark_e                                = 0.0f;
static float    param_ron_e                                 = 0.5f;
static float    param_gain_eadu                             = 1.0f;
static float    param_bias_adu                              = 100.0f;
static float    param_sat_adu                               = 65535.0f;
static int64_t  param_shutter                               = 1;
static int64_t  param_photon_noise                          = 1;
static int32_t  param_out_dtype                             = 0;
static float    param_frame_rate                            = 0.0f;
static uint64_t param_rng_seed                              = 23456;
static int32_t  param_backend                               = 0;

/**
 * @brief X-macro FPS parameter table for `cacaosim.shwfs` (`csim_shwfs`).
 *
 * Defines SHM stream endpoints, lenslet array geometry (`.nwf`, `.n_sub`, `.pix_per_sub`,
 * `.pad_factor`), spectral filter photometry, `.navg` multi-subframe integration, 2D pupil
 * registration (`.shift_x`, `.shift_y`, `.rot_deg`, `.mag_scale`), detector noise/ADU settings,
 * monotonic frame pacing, and CPU/CUDA backend selection.
 */
#define CACAOSIM_SHWFS_PARAMS(X)                                                        \
    X(".out_cam", param_out_cam, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT,            \
      "Output 2D Shack-Hartmann WFS camera stream [n_sub*pix_per_sub]")                 \
    X(".in_dm", param_in_dm, FPTYPE_STREAMNAME, 1,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_TRIGGER_STREAM,                                     \
      "Input 2D DM OPD stream [um] (optional trigger)")                                 \
    X(".in_beam", param_in_beam, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                \
      "Optional 3D [nwf x nwf x 2] input optical beam stream")                          \
    X(".in_wf", param_in_wf, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Optional atmospheric WF stream (e.g. outarraypha)")                              \
    X(".in_amp", param_in_amp, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Optional atmospheric amplitude stream")                                          \
    X(".in_pup", param_in_pup, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Input 2D pupil amplitude stream (auto-generated if absent)")                     \
    X(".in_ncpa", param_in_ncpa, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                \
      "Optional static WFS-path NCPA OPD stream [um]")                                  \
    X(".nwf", &param_nwf, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                       \
      "Pupil grid size [pixels] (default: 128)")                                        \
    X(".n_sub", &param_n_sub, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                   \
      "Number of lenslets across pupil (default: 16)")                                  \
    X(".pix_per_sub", &param_pix_per_sub, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,       \
      "Detector pixels per lenslet side (default: 8 -> 128x128 cam)")                   \
    X(".pad_factor", &param_pad_factor, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,         \
      "Subaperture FFT oversampling factor (>=2, default: 2)")                          \
    X(".pup_diam", &param_pup_diam, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,            \
      "Clear pupil diameter fraction of nwf (default: 0.9375)")                         \
    X(".lambda_um", &param_lambda_um, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "WFS sensing wavelength [um] (default: 0.75)")                                    \
    X(".bw_frac", &param_bw_frac, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Filter fractional bandwidth dlambda/lambda0 (default: 0.20)")                    \
    X(".nlambda", &param_nlambda, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Polychromatic spectral slices (0 = auto -> 2, 1..32, default: 0)")               \
    X(".qe", &param_qe, FPTYPE_FLOAT32, 0,                                              \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Detector quantum efficiency [0..1] for beam photometry (default: 0.80)")         \
    X(".dt_exp", &param_dt_exp, FPTYPE_FLOAT32, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Subframe step [s] for beam photometry when frame_rate == 0 (default: 0.001)")    \
    X(".use_beam_flux", &param_use_beam_flux, FPTYPE_ONOFF, 0,                          \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Compute flux_ph from in_beam photon spectrum when available")                    \
    X(".navg", &param_navg, FPTYPE_UINT32, 0,                                           \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Optical subframes integrated per WFS readout (>=1, default: 1)")                 \
    X(".shift_x", &param_shift_x, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "WFS pupil X registration shift [pixels] (default: 0)")                           \
    X(".shift_y", &param_shift_y, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "WFS pupil Y registration shift [pixels] (default: 0)")                           \
    X(".rot_deg", &param_rot_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "WFS pupil CCW rotation [deg] (default: 0)")                                      \
    X(".mag_scale", &param_mag_scale, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "WFS pupil magnification (default: 1.0)")                                         \
    X(".wf_unit", &param_wf_unit, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Input in_wf unit: 0 = OPD [um], 1 = phase [rad] (default: 1)")                   \
    X(".ref_lambda", &param_ref_lambda, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Reference wavelength [um] for phase input (default: 0.50)")                      \
    X(".turb_gain", &param_turb_gain, FPTYPE_FLOAT32, 0,                                \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Live atmospheric turbulence multiplier (0 = off)")                               \
    X(".flux_ph", &param_flux_ph, FPTYPE_FLOAT32, 0,                                    \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Total guide-star photons per WFS frame (<0 raw intensity)")                      \
    X(".dark_e", &param_dark_e, FPTYPE_FLOAT32, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Dark + sky background [e-/pix/frame]")                                           \
    X(".ron_e", &param_ron_e, FPTYPE_FLOAT32, 0,                                        \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Detector readout noise [e- RMS] (default: 0.5)")                                 \
    X(".gain_eadu", &param_gain_eadu, FPTYPE_FLOAT32, 0,                                \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Camera gain [e-/ADU] (default: 1.0)")                                            \
    X(".bias_adu", &param_bias_adu, FPTYPE_FLOAT32, 0,                                  \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Camera bias offset [ADU] (default: 100.0)")                                      \
    X(".sat_adu", &param_sat_adu, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Detector saturation ceiling [ADU] (default: 65535)")                             \
    X(".shutter", &param_shutter, FPTYPE_ONOFF, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Optical shutter (ON = open, OFF = dark frame)")                                  \
    X(".photon_noise", &param_photon_noise, FPTYPE_ONOFF, 0,                            \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Enable Poisson photon shot noise")                                               \
    X(".out_dtype", &param_out_dtype, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,            \
      "Output stream datatype: 0 = uint16, 1 = float32")                                \
    X(".frame_rate", &param_frame_rate, FPTYPE_FLOAT32, 0,                              \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Internal TIMER_ABSTIME pacing rate [Hz] (0 = use procinfo trigger)")             \
    X(".rng_seed", &param_rng_seed, FPTYPE_UINT64, 0, FPFLAG_DEFAULT_INPUT,             \
      "Detector noise PRNG seed")                                                       \
    X(".backend", &param_backend, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Compute backend: 0=auto, 1=CPU, 2=CUDA")

MILK_PARAMS_DEFINE(cacaosim_shwfs, CACAOSIM_SHWFS_PARAMS);

/**
 * shwfs_confcheck() - Validate FPS configuration and enforce `FPFLAG_WRITERUN` on live parameters
 *
 * Role:
 *   Cold-path FPS `confcheck` hook invoked during configuration updates.
 *
 * Rationale:
 *   Guarantees runtime mutability on turbulence gain, photometry, shutter, detector noise, pacing,
 *   and `navg` parameters even when reattaching to an existing persisted FPS SHM table.
 *
 * Return: `RETURN_SUCCESS`.
 */
static MILK_COLD errno_t shwfs_confcheck(void)
{
    if (dcfpsptr != NULL)
    {
        const char *live_keys[] = {
            ".turb_gain", ".flux_ph",       ".dark_e",    ".ron_e",  ".gain_eadu",
            ".bias_adu",  ".shutter",       ".photon_noise", ".frame_rate", ".navg",
            ".qe",        ".dt_exp",        ".use_beam_flux"
        };
        for (size_t i = 0; i < sizeof(live_keys) / sizeof(live_keys[0]); i++)
        {
            long idx = functionparameter_GetParamIndex(dcfpsptr, live_keys[i]);
            if (idx >= 0)
            {
                dcfpsptr->parray[idx].fpflag |= FPFLAG_WRITERUN;
            }
        }
    }
    return RETURN_SUCCESS;
}

/**
 * shwfs_compute() - Main MILK `processinfo` real-time Shack-Hartmann WFS simulation loop
 * @self: Pointer to `runnable_cacaosim_shwfs` descriptor (non-NULL)
 *
 * Role:
 *   Binds/creates SHM streams, initializes `cacaosim_shwfs_ctx_t`, runs stream-triggered or
 *   `TIMER_ABSTIME`-paced diffractive subaperture integrations and camera readouts, and frees all
 *   resources cleanly on termination.
 *
 * Rationale:
 *   - Synthesizes a fallback 4-spider obstructed pupil when `.in_pup` is absent so standalone
 *     launches work out of the box.
 *   - Supports lazy reconnection to `.in_dm`, `.in_wf`, and `.in_amp` inside the hot loop and
 *     optional 2D pupil affine registration (`cacaosim_beam_relay_cpu`) on `.in_beam`.
 *   - Publishes `.out_cam` atomically (`md->write = 1` -> `processinfo_update_output_stream`) once
 *     every `navg` optical subframes.
 *
 * Return: `RETURN_SUCCESS` on clean stop, `RETURN_FAILURE` on invalid geometry or init failure.
 */
static MILK_HOT errno_t shwfs_compute(const MILK_RUNNABLE *self)
{
    if (param_out_cam[0] == '\0' || param_nwf < 8 || param_n_sub < 1 || param_pix_per_sub < 2)
    {
        return RETURN_FAILURE;
    }

    cacaosim_fps_in_names_t in_names = {
        .in_pup  = param_in_pup,
        .in_beam = param_in_beam,
        .in_dm   = param_in_dm,
        .in_wf   = param_in_wf,
        .in_amp  = param_in_amp,
        .in_ncpa = param_in_ncpa,
    };
    cacaosim_reg_t reg = {
        .shift_x = param_shift_x,
        .shift_y = param_shift_y,
        .rot_deg = param_rot_deg,
        .scale   = param_mag_scale,
    };
    cacaosim_fps_sensor_io_t io;
    if (cacaosim_fps_sensor_open(&io, &in_names, param_nwf, param_pup_diam, &reg) != 0)
    {
        return RETURN_FAILURE;
    }

    uint32_t ncam    = param_n_sub * param_pix_per_sub;
    uint8_t  out_dt  = (param_out_dtype == 0) ? _DATATYPE_UINT16 : _DATATYPE_FLOAT;
    IMGID    img_cam = stream_connect_create_2D(param_out_cam, ncam, ncam, out_dt);
    if (img_cam.ID == -1)
    {
        cacaosim_fps_sensor_close(&io);
        imgid_free(&img_cam);
        return RETURN_FAILURE;
    }

    cacaosim_shwfs_cfg_t cfg = {
        .nwf         = io.nwf,
        .n_sub       = param_n_sub,
        .pix_per_sub = param_pix_per_sub,
        .pad_factor  = param_pad_factor,
        .pup_diam    = param_pup_diam,
        .lambda_um   = param_lambda_um,
        .bw_frac     = param_bw_frac,
        .nlambda     = param_nlambda,
        .wf_unit     = param_wf_unit,
        .ref_lambda  = param_ref_lambda,
        .rng_seed    = param_rng_seed,
        .backend     = param_backend,
        .det         = {
            .flux_ph      = param_flux_ph,
            .dark_e       = param_dark_e,
            .ron_e        = param_ron_e,
            .gain_eadu    = param_gain_eadu,
            .bias_adu     = param_bias_adu,
            .sat_adu      = param_sat_adu,
            .shutter      = (int32_t) param_shutter,
            .photon_noise = (int32_t) param_photon_noise,
            .out_dtype    = param_out_dtype,
        },
    };

    cacaosim_fps_sensor_probe_beam(&io, &cfg.lambda_um, cfg.bw_frac, param_qe,
                                   (int) param_use_beam_flux, &cfg.nlambda, NULL, NULL,
                                   &cfg.has_ext_chan, cfg.ext_lam_um, NULL, cfg.ext_weight);

    cacaosim_shwfs_ctx_t wfs_ctx;
    if (cacaosim_shwfs_init(&wfs_ctx, &cfg, io.pup_ptr, io.ncpa_ptr, NULL) != 0)
    {
        cacaosim_fps_sensor_close(&io);
        imgid_free(&img_cam);
        return RETURN_FAILURE;
    }

    struct timespec deadline;
    clock_gettime(CLOCK_MONOTONIC, &deadline);

    MILK_PROCINFO_INIT(self)
    MILK_PROCINFO_LOOPSTART(self)
    {
        if (param_frame_rate > 0.1f)
        {
            uint64_t period_ns = (uint64_t) (1.0e9f / param_frame_rate);
            cacaosim_timespec_add_ns(&deadline, period_ns);
            cacaosim_sleep_until(&deadline);
        }

        cacaosim_fps_frame_t fr;
        cacaosim_fps_sensor_poll(&io, &fr, param_lambda_um, param_bw_frac, param_qe,
                                 wfs_ctx.eff_nlam, (int) param_use_beam_flux, param_flux_ph,
                                 param_navg, param_frame_rate, param_dt_exp);

        if (fr.is_beam)
        {
            if (fr.has_dyn_weights)
            {
                cacaosim_shwfs_set_weights(&wfs_ctx, fr.dyn_weights);
            }
            cacaosim_shwfs_set_disp(&wfs_ctx, fr.eff_disp, fr.b_diam, fr.b_pmode);
            cacaosim_shwfs_accum_beam_poly(&wfs_ctx, fr.b_opd, fr.b_amp, fr.beam_lam, fr.b_nwl,
                                           fr.b_stride, io.ncpa_ptr, NULL, NULL);
        }
        else
        {
            cacaosim_shwfs_accum_subframe(&wfs_ctx, io.pup_ptr, fr.amp_ptr, fr.wf_ptr, fr.dm_ptr,
                                          io.ncpa_ptr, NULL, param_turb_gain);
        }

        uint32_t target_navg = (param_navg >= 1u) ? param_navg : 1u;
        if (wfs_ctx.subframe_cnt >= target_navg)
        {
            cacaosim_det_cfg_t det_live = {
                .flux_ph      = fr.eff_flux,
                .dark_e       = param_dark_e,
                .ron_e        = param_ron_e,
                .gain_eadu    = param_gain_eadu,
                .bias_adu     = param_bias_adu,
                .sat_adu      = param_sat_adu,
                .shutter      = (int32_t) param_shutter,
                .photon_noise = (int32_t) param_photon_noise,
                .out_dtype    = param_out_dtype,
            };

            img_cam.md->write = 1;
            cacaosim_shwfs_readout(&wfs_ctx, &det_live,
                                   (param_out_dtype == 0) ? img_cam.im->array.UI16 : NULL,
                                   (param_out_dtype != 0) ? img_cam.im->array.F : NULL);
            processinfo_update_output_stream(processinfo, img_cam.im,
                                             cacaosim_fps_sensor_trig_src(&io));
        }
    }
    MILK_PROCINFO_END(self)

    cacaosim_shwfs_free(&wfs_ctx);
    cacaosim_fps_sensor_close(&io);
    imgid_free(&img_cam);
    return RETURN_SUCCESS;
}

/**
 * @brief Registered MILK FPS runnable definition and standalone CLI export for `cacaosim.shwfs`.
 */
const MILK_RUNNABLE runnable_cacaosim_shwfs = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "csim_shwfs",
              .cmdkey      = "shwfs",
              .description = "Simulate diffractive Shack-Hartmann lenslet WFS and detector" },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(cacaosim_shwfs),
    .compute   = shwfs_compute,
    .confcheck = shwfs_confcheck,
};
EXPORT_FPSEXEC(milk, "cacaosim-shwfs", runnable_cacaosim_shwfs);
