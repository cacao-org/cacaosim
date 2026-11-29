// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_fpcam_FPS.c
 * @brief   MILK_RUNNABLE FPS compute unit for focal-plane PSF & science camera simulation
 *
 * Architectural Role in `cacaosim`:
 *   Wraps the `cacaosim_fpcam` polychromatic Fraunhofer diffraction and detector readout engine
 *   (`cacaosim_fpcam_engine.c` / `cacaosim_fpcam_cuda.cu`) as a `milk` Function Parameter
 *   Structure (FPS) runnable (`cacaosim.fpcam`, standalone CLI `milk-fpsexec-cacaosim-fpcam`,
 *   default instance `csim_fpcam`). Connects `ImageStreamIO` shared-memory (SHM) streams in two
 *   interchangeable optical configurations:
 *     1. Beam-relayed / post-coronagraphic mode (`.in_beam` non-empty): Consumes dynamic 3D
 *        `[nwf x nwf x 2*N]` `[OPD_um, Amplitude]` SHM cubes (such as `out_beam` from
 *        `cacaosim.coro` or `cacaosim.beamsplit`), auto-discovers upstream spectral channel grids
 *        via `CSIM_NWL`/`CSIM_WL0`/`CSIM_WL1` keywords, optionally applies 2D affine pupil
 *        misregistration (`.shift_x`, `.shift_y`, `.rot_deg`, `.mag_scale`), and computes physical
 *        incident photon flux from the upstream 32-bin `CSIM_BM` photon-rate spectrum.
 *     2. Classical-AO stream mode (`.in_beam` empty): Combines static entrance pupil (`.in_pup`,
 *        or an auto-synthesized 4-spider aperture if absent), atmospheric wavefront (`.in_wf`),
 *        scintillation amplitude (`.in_amp`), deformable mirror OPD (`.in_dm`), and static
 *        science-path NCPA (`.in_ncpa`).
 *   Integrates `.navg` optical subframes per camera readout, publishes `uint16` or `float32`
 *   detector frames to `.out_cam` (with `md->write = 1` fencing and `processinfo` stream triggers)
 *   plus an optional cumulative Strehl-normalized long-exposure PSF to `.out_long`, and exports
 *   live `.strehl_inst` and `.strehl_ave` FPS telemetry.
 *
 * Design Rationale & Motivation:
 *   1. Clear-Pupil Reference Anchoring Downstream of Coronagraphs:
 *      - Even when `.in_beam` carries a heavily apodized post-Lyot coronagraphic field,
 *        `cacaosim_fpcam_init()` is initialized with the unocculted telescope pupil `.in_pup`.
 *        Consequently, raw contrast values in `.out_long`, `.strehl_inst`, and Parseval photon
 *        scaling (`inf_flux_norm`) remain rigorously normalized to the unocculted stellar peak and
 *        incident clear-pupil photon flux.
 *   2. Zero-Duplication Polychromatic & Radiometric Handshake:
 *      - Auto-reading `CSIM_NWL`/`CSIM_WL0`/`CSIM_WL1` at startup synchronizes camera MFT/FFT
 *        channels with upstream `cacaosim.coro` `poly_out` cubes automatically, while
 *        `cacaosim_spec_band_flux()` integrates upstream `CSIM_BM` spectral throughput over
 *        `(lambda_um, bw_frac, dts * navg, qe)` on every frame so dichroic losses, stellar
 *        magnitudes, and exposure changes propagate end-to-end without manual `flux_ph` math.
 *   3. Live `FPFLAG_WRITERUN` Camera Control & Monotonic Pacing:
 *      - Marking `.navg`, `.reset_long`, `.shutter`, `.flux_ph`, `.qe`, `.ron_e`, `.dark_e`,
 *        `.gain_eadu`, `.bias_adu`, `.photon_noise`, `.turb_gain`, and `.frame_rate` writable at
 *        runtime lets observers take darks, change integration times, or reset long exposures on
 *        the fly without tearing down precomputed MFT matrices or CUDA plans, while optional
 *        `CLOCK_MONOTONIC` `TIMER_ABSTIME` pacing prevents cumulative timing drift.
 */

#include <stdint.h>
#include <stdlib.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_fps_io.h"
#include "common/cacaosim_time.h"
#include "fpcam/cacaosim_fpcam.h"
#include "fpcam/cacaosim_fpcam_FPS.h"

/*
 * Static FPS parameter backing store bound by `CACAOSIM_FPCAM_PARAMS(X)`:
 *   - SHM I/O stream names (`param_out_cam`, `param_out_long`, `param_in_beam`, `param_in_dm`,
 *     `param_in_wf`, `param_in_amp`, `param_in_pup`, `param_in_ncpa`)
 *   - Optical grid, propagator, and spectral bandpass (`param_nwf`, `param_ncam`,
 *     `param_prop_mode`, `param_pad_factor`, `param_pup_diam`, `param_lambda_um`, `param_bw_frac`,
 *     `param_nlambda`, `param_pixscale_ld`)
 *   - Beam radiometry & 2D pupil affine registration (`param_qe`, `param_dt_exp`,
 *     `param_use_beam_flux`, `param_shift_x`, `param_shift_y`, `param_rot_deg`, `param_mag_scale`)
 *   - Classical-AO wavefront scaling, multi-subframe integration, detector electronics, monotonic
 *     pacing, backend selection, and live Strehl telemetry (`param_strehl_inst`,
 *     `param_strehl_ave`)
 */
static char     param_out_cam[FUNCTION_PARAMETER_STRMAXLEN]  = "csim_fpcam";
static char     param_out_long[FUNCTION_PARAMETER_STRMAXLEN] = "csim_fplong";
static char     param_in_beam[FUNCTION_PARAMETER_STRMAXLEN]  = "";
static char     param_in_dm[FUNCTION_PARAMETER_STRMAXLEN]    = "csim_dmopd";
static char     param_in_wf[FUNCTION_PARAMETER_STRMAXLEN]    = "outarraypha";
static char     param_in_amp[FUNCTION_PARAMETER_STRMAXLEN]   = "";
static char     param_in_pup[FUNCTION_PARAMETER_STRMAXLEN]   = "csim_pup";
static char     param_in_ncpa[FUNCTION_PARAMETER_STRMAXLEN]  = "";
static uint32_t param_nwf                                    = 128;
static uint32_t param_ncam                                   = 128;
static int32_t  param_prop_mode                              = 0;
static uint32_t param_pad_factor                             = 2;
static float    param_pup_diam                               = 0.9375f;
static float    param_lambda_um                              = 1.65f;
static float    param_bw_frac                                = 0.18f;
static int32_t  param_nlambda                                = 0;
static float    param_pixscale_ld                            = 3.0f;
static float    param_qe                                     = 0.85f;
static float    param_dt_exp                                 = 0.001f;
static int64_t  param_use_beam_flux                          = 1;
static float    param_shift_x                                = 0.0f;
static float    param_shift_y                                = 0.0f;
static float    param_rot_deg                                = 0.0f;
static float    param_mag_scale                              = 1.0f;
static int32_t  param_wf_unit                                = 1;
static float    param_ref_lambda                             = 0.50f;
static float    param_turb_gain                              = 1.0f;
static uint32_t param_navg                                   = 1;
static int64_t  param_reset_long                             = 0;
static float    param_flux_ph                                = 1000000.0f;
static float    param_dark_e                                 = 0.0f;
static float    param_ron_e                                  = 1.0f;
static float    param_gain_eadu                              = 1.0f;
static float    param_bias_adu                               = 100.0f;
static float    param_sat_adu                                = 65535.0f;
static int64_t  param_shutter                                = 1;
static int64_t  param_photon_noise                           = 1;
static int32_t  param_out_dtype                              = 0;
static float    param_frame_rate                             = 0.0f;
static uint64_t param_rng_seed                               = 54321;
static int32_t  param_backend                                = 0;
static float    param_strehl_inst                            = 0.0f;
static float    param_strehl_ave                             = 0.0f;

/**
 * CACAOSIM_FPCAM_PARAMS() - X-macro FPS parameter table for `cacaosim.fpcam`
 * @X: Visitor macro `(key, ptr, type, req, flags, desc)` expanded by `MILK_PARAMS_DEFINE`
 *
 * Declares all shared-memory stream endpoints, MFT/FFT optical propagation geometry, polychromatic
 * bandpass and beam-spectrum radiometry settings, 2D pupil misregistration controls, detector
 * noise/ADU electronics, pacing, and live Strehl output telemetry for `csim_fpcam`.
 */
#define CACAOSIM_FPCAM_PARAMS(X)                                                        \
    X(".out_cam", param_out_cam, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT,            \
      "Output 2D focal plane camera stream")                                            \
    X(".out_long", param_out_long, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,              \
      "Optional output float32 cumulative Strehl-normalized long-exposure PSF")         \
    X(".in_dm", param_in_dm, FPTYPE_STREAMNAME, 1,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_TRIGGER_STREAM,                                     \
      "Input 2D DM OPD stream [um] (optional trigger)")                                 \
    X(".in_beam", param_in_beam, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                \
      "Optional 3D [nwf x nwf x 2*N] input optical beam stream (e.g. post-coronagraph)")\
    X(".in_wf", param_in_wf, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                    \
      "Optional atmospheric WF stream (e.g. outarraypha from milkatmturb)")             \
    X(".in_amp", param_in_amp, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Optional atmospheric amplitude stream (e.g. outarrayamp)")                       \
    X(".in_pup", param_in_pup, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                  \
      "Input 2D pupil amplitude stream (auto-generated if absent)")                     \
    X(".in_ncpa", param_in_ncpa, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                \
      "Optional static science-path NCPA OPD stream [um]")                              \
    X(".nwf", &param_nwf, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                       \
      "Pupil grid size [pixels] (default: 128)")                                        \
    X(".ncam", &param_ncam, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                     \
      "Science camera grid size [pixels] (default: 128)")                               \
    X(".prop_mode", &param_prop_mode, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,            \
      "Propagation mode: 0 = Soummer MFT, 1 = padded 2D FFT (default: 0)")              \
    X(".pad_factor", &param_pad_factor, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,         \
      "FFT oversampling factor when prop_mode == 1 (>=2, default: 2)")                  \
    X(".pup_diam", &param_pup_diam, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,            \
      "Clear pupil diameter fraction of nwf (default: 0.9375)")                         \
    X(".lambda_um", &param_lambda_um, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "Central science wavelength [um] (default: 1.65)")                                \
    X(".bw_frac", &param_bw_frac, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Fractional bandpass dlambda/lambda0 (default: 0.18)")                            \
    X(".nlambda", &param_nlambda, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Polychromatic spectral slices (0 = auto -> 2 if bw>0, 1..32, default: 0)")       \
    X(".pixscale_ld", &param_pixscale_ld, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,      \
      "Focal sampling [pixels per lambda0/D] in MFT mode (default: 3.0)")               \
    X(".qe", &param_qe, FPTYPE_FLOAT32, 0,                                              \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Detector quantum efficiency [0..1] for beam photometry (default: 0.85)")         \
    X(".dt_exp", &param_dt_exp, FPTYPE_FLOAT32, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Subframe step [s] for beam photometry when frame_rate == 0 (default: 0.001)")    \
    X(".use_beam_flux", &param_use_beam_flux, FPTYPE_ONOFF, 0,                          \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Compute flux_ph from in_beam photon spectrum when available")                    \
    X(".shift_x", &param_shift_x, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Camera pupil X registration shift [pixels] (default: 0)")                        \
    X(".shift_y", &param_shift_y, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Camera pupil Y registration shift [pixels] (default: 0)")                        \
    X(".rot_deg", &param_rot_deg, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,              \
      "Camera pupil CCW rotation [deg] (default: 0)")                                   \
    X(".mag_scale", &param_mag_scale, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "Camera pupil magnification (default: 1.0)")                                      \
    X(".wf_unit", &param_wf_unit, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Input in_wf unit: 0 = OPD [um], 1 = phase [rad] (default: 1)")                   \
    X(".ref_lambda", &param_ref_lambda, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Reference wavelength [um] for phase input (default: 0.50)")                      \
    X(".turb_gain", &param_turb_gain, FPTYPE_FLOAT32, 0,                                \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Live atmospheric turbulence multiplier (0 = off)")                               \
    X(".navg", &param_navg, FPTYPE_UINT32, 0,                                           \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Optical subframes integrated per camera readout (>=1, default: 1)")              \
    X(".reset_long", &param_reset_long, FPTYPE_ONOFF, 0,                                \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Toggle ON to clear cumulative long-exposure PSF")                                \
    X(".flux_ph", &param_flux_ph, FPTYPE_FLOAT32, 0,                                    \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Total incident starlight photons per camera exposure (<0 raw Strehl PSF)")       \
    X(".dark_e", &param_dark_e, FPTYPE_FLOAT32, 0,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Dark + sky background [e-/pix/exposure]")                                        \
    X(".ron_e", &param_ron_e, FPTYPE_FLOAT32, 0,                                        \
      FPFLAG_DEFAULT_INPUT | FPFLAG_WRITERUN,                                           \
      "Detector readout noise [e- RMS] (default: 1.0)")                                 \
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
      "Internal TIMER_ABSTIME subframe pacing rate [Hz] (0 = use trigger)")             \
    X(".rng_seed", &param_rng_seed, FPTYPE_UINT64, 0, FPFLAG_DEFAULT_INPUT,             \
      "Detector noise PRNG seed")                                                       \
    X(".backend", &param_backend, FPTYPE_INT32, 0, FPFLAG_DEFAULT_INPUT,                \
      "Compute backend: 0=auto, 1=CPU, 2=CUDA")                                         \
    X(".strehl_inst", &param_strehl_inst, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,     \
      "Instantaneous exposure peak optical Strehl ratio [0..1]")                        \
    X(".strehl_ave", &param_strehl_ave, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_OUTPUT,       \
      "Cumulative long-exposure peak optical Strehl ratio [0..1]")

MILK_PARAMS_DEFINE(cacaosim_fpcam, CACAOSIM_FPCAM_PARAMS);

/**
 * fpcam_confcheck() - FPS configuration validation callback enforcing `FPFLAG_WRITERUN` flags
 *
 * Role: Invoked by the `milk` FPS state machine during `confstart` / `confcheck` transitions to
 * ensure all live-tunable camera, exposure, shutter, radiometry, and turbulence keys remain
 * writable while `fpcam_compute()` is running.
 *
 * Rationale: Re-asserting `FPFLAG_WRITERUN` on `dcfpsptr` guarantees live parameter mutability
 * (`milk-fps-set` / `cacaosim-CTRL`) even when an FPS shared-memory table was restored from an
 * older on-disk snapshot lacking runtime write flags.
 *
 * Return: `RETURN_SUCCESS`.
 */
static MILK_COLD errno_t fpcam_confcheck(void)
{
    if (dcfpsptr != NULL)
    {
        const char *live_keys[] = {
            ".turb_gain",  ".navg",       ".reset_long", ".flux_ph",       ".dark_e",
            ".ron_e",      ".gain_eadu",  ".bias_adu",   ".shutter",       ".photon_noise",
            ".frame_rate", ".qe",         ".dt_exp",     ".use_beam_flux"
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
 * fpcam_compute() - Main real-time FPS optical propagation and detector readout loop
 * @self: Pointer to the active `MILK_RUNNABLE` descriptor (`runnable_cacaosim_fpcam`)
 *
 * Role: Connects or synthesizes the clear reference pupil (`.in_pup`), connects optional upstream
 * optical beam (`.in_beam`) or classical-AO streams (`.in_dm`, `.in_wf`, `.in_amp`, `.in_ncpa`),
 * creates `.out_cam` and optional `.out_long` SHM streams, auto-discovers upstream polychromatic
 * wavelengths (`CSIM_NWL`), initializes `cacaosim_fpcam_ctx_t`, and executes the zero-allocation
 * real-time subframe integration and camera readout loop until processinfo stop.
 *
 * Rationale: Lazily reconnecting optional `.in_dm`/`.in_wf`/`.in_amp` streams inside the loop
 * eliminates process startup races across independent tmux/FPS daemons. Pre-allocating `reg_buf`
 * outside the loop only when `.shift_x`/`.shift_y`/`.rot_deg`/`.mag_scale` is non-identity avoids
 * dead memory and unnecessary copies in aligned benches while supporting sub-pixel bilinear pupil
 * misregistration per spectral slice when needed. Setting `md->write = 1` before readout and
 * finalizing via `processinfo_update_output_stream()` ensures race-free SHM semaphore delivery to
 * downstream dark-hole estimators and telemetry viewers.
 *
 * Return: `RETURN_SUCCESS` on clean loop exit, `RETURN_FAILURE` on invalid geometry or SHM error.
 */
static MILK_HOT errno_t fpcam_compute(const MILK_RUNNABLE *self)
{
    if (param_out_cam[0] == '\0' || param_nwf < 8 || param_ncam < 4)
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

    uint8_t out_dt   = (param_out_dtype == 0) ? _DATATYPE_UINT16 : _DATATYPE_FLOAT;
    IMGID   img_cam  = stream_connect_create_2D(param_out_cam, param_ncam, param_ncam, out_dt);
    IMGID   img_long = { 0 };
    img_long.ID      = -1;
    if (img_cam.ID == -1)
    {
        cacaosim_fps_sensor_close(&io);
        imgid_free(&img_cam);
        return RETURN_FAILURE;
    }

    if (param_out_long[0] != '\0')
    {
        img_long = stream_connect_create_2Df32(param_out_long, param_ncam, param_ncam);
        if (img_long.ID != -1)
        {
            cacaosim_fpcam_shm_write_kw(img_long.im, 0.0f, 0.0f, 0.0f, 0ULL);
        }
    }

    cacaosim_fpcam_cfg_t cfg = {
        .nwf         = io.nwf,
        .ncam        = param_ncam,
        .prop_mode   = param_prop_mode,
        .pad_factor  = param_pad_factor,
        .pup_diam    = param_pup_diam,
        .lambda_um   = param_lambda_um,
        .bw_frac     = param_bw_frac,
        .nlambda     = param_nlambda,
        .pixscale_ld = param_pixscale_ld,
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
                                   (int) param_use_beam_flux, &cfg.nlambda, &cfg.has_in_lam,
                                   cfg.in_lam_um, &cfg.has_ext_lam, cfg.ext_lam_um,
                                   &cfg.has_ext_weight, cfg.ext_weight);

    cacaosim_fpcam_ctx_t fp_ctx;
    if (cacaosim_fpcam_init(&fp_ctx, &cfg, io.pup_ptr, io.ncpa_ptr, NULL) != 0)
    {
        cacaosim_fps_sensor_close(&io);
        if (img_long.ID != -1)
        {
            imgid_free(&img_long);
        }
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

        if (param_reset_long)
        {
            cacaosim_fpcam_reset_long(&fp_ctx);
            if (img_long.ID != -1)
            {
                cacaosim_fpcam_shm_write_kw(img_long.im, 0.0f, 0.0f, 0.0f, 0ULL);
            }
            param_reset_long = 0;
        }

        cacaosim_fps_frame_t fr;
        cacaosim_fps_sensor_poll(&io, &fr, param_lambda_um, param_bw_frac, param_qe,
                                 fp_ctx.eff_nlam, (int) param_use_beam_flux, param_flux_ph,
                                 param_navg, param_frame_rate, param_dt_exp);

        if (fr.is_beam)
        {
            if (fr.beam_lam_updated && fr.beam_lam != NULL)
            {
                cacaosim_fpcam_set_in_lambdas(&fp_ctx, fr.beam_lam, fr.b_nwl);
            }
            cacaosim_fpcam_set_disp(&fp_ctx, fr.eff_disp, fr.b_diam, fr.b_pmode);
            if (fr.has_dyn_weights)
            {
                cacaosim_fpcam_set_weights(&fp_ctx, fr.dyn_weights);
            }
            cacaosim_fpcam_accum_beam_poly(&fp_ctx, fr.b_opd, fr.b_amp, fr.b_nwl, fr.b_stride,
                                           io.ncpa_ptr, NULL, NULL);
        }
        else
        {
            cacaosim_fpcam_accum_subframe(&fp_ctx, io.pup_ptr, fr.amp_ptr, fr.wf_ptr, fr.dm_ptr,
                                          io.ncpa_ptr, NULL, param_turb_gain);
        }

        uint32_t target_navg = (param_navg >= 1u) ? param_navg : 1u;
        if (fp_ctx.subframe_cnt >= target_navg)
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

            if (img_long.ID != -1)
            {
                img_long.md->write = 1;
            }
            img_cam.md->write = 1;
            cacaosim_fpcam_readout(&fp_ctx, &det_live,
                                   (param_out_dtype == 0) ? img_cam.im->array.UI16 : NULL,
                                   (param_out_dtype != 0) ? img_cam.im->array.F : NULL,
                                   (img_long.ID != -1) ? img_long.im->array.F : NULL);

            param_strehl_inst = fp_ctx.last_strehl_peak;
            param_strehl_ave  = fp_ctx.long_strehl_peak;

            IMAGE *trig_src = cacaosim_fps_sensor_trig_src(&io);
            processinfo_update_output_stream(processinfo, img_cam.im, trig_src);
            if (img_long.ID != -1)
            {
                cacaosim_fpcam_shm_write_kw(img_long.im, fp_ctx.long_strehl_peak,
                                            fp_ctx.last_strehl_peak, fp_ctx.last_strehl_axis,
                                            fp_ctx.long_cnt);
                processinfo_update_output_stream(processinfo, img_long.im, trig_src);
            }
        }
    }
    MILK_PROCINFO_END(self)

    cacaosim_fpcam_free(&fp_ctx);
    cacaosim_fps_sensor_close(&io);
    if (img_long.ID != -1)
    {
        imgid_free(&img_long);
    }
    imgid_free(&img_cam);
    return RETURN_SUCCESS;
}

/**
 * runnable_cacaosim_fpcam - Exported `MILK_RUNNABLE` descriptor for `cacaosim.fpcam`
 *
 * Role: Registers the `fpcam` command key (`csim_fpcam` default FPS name) inside
 * `libmilkcacaosim.so` and generates the standalone `milk-fpsexec-cacaosim-fpcam` binary via
 * `EXPORT_FPSEXEC`.
 */
const MILK_RUNNABLE runnable_cacaosim_fpcam = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "csim_fpcam",
              .cmdkey      = "fpcam",
              .description = "Simulate polychromatic MFT/FFT focal plane PSF and detector" },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(cacaosim_fpcam),
    .compute   = fpcam_compute,
    .confcheck = fpcam_confcheck,
};
EXPORT_FPSEXEC(milk, "cacaosim-fpcam", runnable_cacaosim_fpcam);
