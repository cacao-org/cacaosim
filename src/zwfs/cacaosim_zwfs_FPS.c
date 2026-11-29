// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_zwfs_FPS.c
 * @brief   MILK_RUNNABLE compute unit for Babinet MFT Zernike phase-contrast WFS and detector
 *
 * Architectural Role in cacaosim:
 *   Implements the standalone FPS process (`cacaosim.zwfs`, `milk-fpsexec-cacaosim-zwfs`) that
 *   connects `ImageStreamIO` shared-memory optical streams to the Babinet Matrix-DFT Zernike WFS
 *   engine (`cacaosim_zwfs_ctx_t`). Supports both:
 *   - Unified 3D `[nwf x nwf x 2]` optical beam streams (`in_beam`, e.g., coronagraphic `out_lowfs`
 *     reflective focal-plane or Lyot-stop pickoffs and dichroic beamsplitter arms) with 32-bin
 *     spectral band photometry and 2D pupil affine registration (`shift_x/y`, `rot_deg`,
 *     `mag_scale`).
 *   - Split 2D streams (`in_pup`, `in_wf`, `in_amp`, `in_dm`, `in_ncpa`) for classical single-arm
 *     AO loop testing.
 *
 * Design Rationale & Physics / Algorithmic Motivation:
 *   1. Exact Fine-Sampled Dimple Physics at Multi-kHz Loop Rates:
 *      Zernike's `~1.06 lambda/D` (`pi/2` phase-shifting) focal dimple converts wavefront phase
 *      directly into linear pupil-plane intensity interference with near-quantum-optimal photon
 *      sensitivity, making it ideal for high-sensitivity AO and coronagraphic LOWFS tip-tilt /
 *      low-order sensing. Using Babinet's principle (`Psi_out = Psi_pup + MFT^-1[(t_d*e^{i*phi}-1)
 *      * D * MFT[Psi_pup]]`) replaces huge zero-padded 2D FFTs with four tiny `cblas_cgemm` /
 *      `cublasCgemm` calls, easily sustaining multi-kHz CACAO real-time telemetry rates.
 *   2. Multi-Subframe Exposure Integration & Deterministic Pacing:
 *      Accumulating `navg` optical subframes per camera readout models physical exposure smearing
 *      of fast turbulence/jitter before applying single-readout Poisson + RON + ADU quantization,
 *      paced either by drift-free monotonic `TIMER_ABSTIME` deadlines (`frame_rate > 0`) or
 *      upstream `FPFLAG_TRIGGER_STREAM` semaphore wakeup (`frame_rate == 0`).
 */

#include <stdint.h>
#include <stdlib.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_fps_io.h"
#include "common/cacaosim_time.h"
#include "zwfs/cacaosim_zwfs.h"
#include "zwfs/cacaosim_zwfs_FPS.h"

/*
 * Static FPS parameter backing storage bound by CACAOSIM_ZWFS_PARAMS(X).
 * Parameters marked with FPFLAG_WRITERUN can be tuned live during closed-loop execution (e.g.,
 * guide-star flux, shutter state, turbulence gain, QE, exposure subframe averaging `navg`).
 */
static char     param_out_cam[FUNCTION_PARAMETER_STRMAXLEN] = "csim_zwfs";
static char     param_in_beam[FUNCTION_PARAMETER_STRMAXLEN] = "";
static char     param_in_wf[FUNCTION_PARAMETER_STRMAXLEN]   = "outarraypha";
static char     param_in_amp[FUNCTION_PARAMETER_STRMAXLEN]  = "";
static char     param_in_dm[FUNCTION_PARAMETER_STRMAXLEN]   = "csim_dmopd";
static char     param_in_pup[FUNCTION_PARAMETER_STRMAXLEN]  = "csim_pup";
static char     param_in_ncpa[FUNCTION_PARAMETER_STRMAXLEN] = "";
static uint32_t param_nwf                                   = 128;
static uint32_t param_ncam                                  = 64;
static uint32_t param_n_mft                                 = 32;
static float    param_pup_diam                              = 0.9375f;
static float    param_lambda_um                             = 0.75f;
static float    param_dimple_ld                             = 1.06f;
static float    param_dimple_rad                            = 1.57079633f;
static float    param_dimple_amp                            = 1.0f;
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
static uint64_t param_rng_seed                              = 34567;
static int32_t  param_backend                               = 0;

/**
 * CACAOSIM_ZWFS_PARAMS() - X-macro table defining the FPS parameter schema for `cacaosim.zwfs`
 * @X: Visitor `(key, ptr, type, required, flags, description)` expanded by `MILK_PARAMS_DEFINE`
 *
 * Groups parameters into:
 *   1. Shared-memory stream bindings (`.out_cam`, `.in_dm`, `.in_beam`, `.in_wf`, `.in_amp`,
 *      `.in_pup`, `.in_ncpa`).
 *   2. Pupil, camera, and Zernike focal-dimple optical geometry (`.nwf`, `.ncam`, `.n_mft`,
 *      `.pup_diam`, `.lambda_um`, `.dimple_ld`, `.dimple_rad`, `.dimple_amp`).
 *   3. Spectral photometry, subframe integration, and 2D pupil registration (`.bw_frac`, `.qe`,
 *      `.dt_exp`, `.use_beam_flux`, `.navg`, `.shift_x`, `.shift_y`, `.rot_deg`, `.mag_scale`).
 *   4. Wavefront unit scaling, detector noise / quantization physics, pacing, and compute backend.
 */
#define CACAOSIM_ZWFS_PARAMS(X)                                                         \
    X(".out_cam", param_out_cam, FPTYPE_STREAMNAME, 1, FPFLAG_DEFAULT_INPUT,            \
      "Output 2D Zernike WFS camera stream")                                            \
    X(".in_dm", param_in_dm, FPTYPE_STREAMNAME, 1,                                      \
      FPFLAG_DEFAULT_INPUT | FPFLAG_TRIGGER_STREAM,                                     \
      "Input 2D DM OPD stream [um] (optional trigger)")                                 \
    X(".in_beam", param_in_beam, FPTYPE_STRING, 0, FPFLAG_DEFAULT_INPUT,                \
      "Optional 3D [nwf x nwf x 2] input optical beam stream (e.g. LOWFS core beam)")   \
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
    X(".ncam", &param_ncam, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                     \
      "WFS detector grid size [pixels] (default: 64)")                                  \
    X(".n_mft", &param_n_mft, FPTYPE_UINT32, 0, FPFLAG_DEFAULT_INPUT,                   \
      "Focal-core Matrix-DFT resolution (>=16, default: 32)")                           \
    X(".pup_diam", &param_pup_diam, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,            \
      "Clear pupil diameter fraction of nwf (default: 0.9375)")                         \
    X(".lambda_um", &param_lambda_um, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "WFS sensing wavelength [um] (default: 0.75)")                                    \
    X(".dimple_ld", &param_dimple_ld, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,          \
      "Phase dimple diameter [lambda/D] (default: 1.06)")                               \
    X(".dimple_rad", &param_dimple_rad, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Dimple phase shift [rad] (default: pi/2 = 1.570796)")                            \
    X(".dimple_amp", &param_dimple_amp, FPTYPE_FLOAT32, 0, FPFLAG_DEFAULT_INPUT,        \
      "Dimple amplitude transmission [0..1] (default: 1.0)")                            \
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

MILK_PARAMS_DEFINE(cacaosim_zwfs, CACAOSIM_ZWFS_PARAMS);

/**
 * zwfs_confcheck() - Validate FPS configuration and enforce `FPFLAG_WRITERUN` on live parameters
 *
 * Role:
 *   Cold-path FPS `confcheck` callback executed during `confstart` / parameter updates before the
 *   real-time compute loop starts.
 *
 * Rationale:
 *   Re-asserts `FPFLAG_WRITERUN` on runtime-tunable photometry, detector, shutter, turbulence, and
 *   pacing parameters even when reconnecting to a pre-existing shared-memory FPS table created by
 *   an older session, enabling live dark-frame acquisition (`shutter = OFF`) and magnitude sweeps
 *   without restarting the WFS process.
 *
 * Return: `RETURN_SUCCESS`.
 */
static MILK_COLD errno_t zwfs_confcheck(void)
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
 * zwfs_compute() - Main real-time FPS compute loop for the Zernike phase-contrast WFS unit
 * @self: Pointer to the owning `MILK_RUNNABLE` instance
 *
 * Role:
 *   Connects or creates input/output `ImageStreamIO` shared-memory streams, initializes the
 *   Babinet Matrix-DFT ZWFS engine (`cacaosim_zwfs_init`), executes the paced or stream-triggered
 *   optical integration and camera readout loop, publishes frames via
 *   `processinfo_update_output_stream()`, and releases all resources on loop exit.
 *
 * Rationale:
 *   - Synthesizes an anti-aliased default telescope pupil automatically when `in_pup` is absent so
 *     standalone ZWFS / CACAO tests run out of the box with zero external setup scripts.
 *   - Pre-creates `in_beam` (`[nwf x nwf x 2]`) with initialized beam keywords if requested before
 *     upstream optical stages start, allowing arbitrary process startup ordering in `.bench` runs.
 *   - Re-attempts lazy `stream_connect()` on optional split streams (`in_dm`, `in_wf`, `in_amp`)
 *     each iteration until connected, supporting dynamic hot-plugging of DM and turbulence loops.
 *   - Follows strict `ImageStreamIO` write ordering (`md->write = 1` before pixel mutation,
 *     `processinfo_update_output_stream()` with trigger source provenance upon completion).
 *
 * Return: `RETURN_SUCCESS` on clean loop exit, or `RETURN_FAILURE` on invalid geometry or init
 *         error.
 */
static MILK_HOT errno_t zwfs_compute(const MILK_RUNNABLE *self)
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

    uint8_t out_dt  = (param_out_dtype == 0) ? _DATATYPE_UINT16 : _DATATYPE_FLOAT;
    IMGID   img_cam = stream_connect_create_2D(param_out_cam, param_ncam, param_ncam, out_dt);
    if (img_cam.ID == -1)
    {
        cacaosim_fps_sensor_close(&io);
        imgid_free(&img_cam);
        return RETURN_FAILURE;
    }

    cacaosim_zwfs_cfg_t cfg = {
        .nwf        = io.nwf,
        .ncam       = param_ncam,
        .n_mft      = param_n_mft,
        .pup_diam   = param_pup_diam,
        .lambda_um  = param_lambda_um,
        .bw_frac    = param_bw_frac,
        .nlambda    = param_nlambda,
        .dimple_ld  = param_dimple_ld,
        .dimple_rad = param_dimple_rad,
        .dimple_amp = param_dimple_amp,
        .wf_unit    = param_wf_unit,
        .ref_lambda = param_ref_lambda,
        .rng_seed   = param_rng_seed,
        .backend    = param_backend,
        .det        = {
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

    cacaosim_zwfs_ctx_t wfs_ctx;
    if (cacaosim_zwfs_init(&wfs_ctx, &cfg, io.pup_ptr, io.ncpa_ptr, NULL) != 0)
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
                cacaosim_zwfs_set_weights(&wfs_ctx, fr.dyn_weights);
            }
            cacaosim_zwfs_set_disp(&wfs_ctx, fr.eff_disp, fr.b_diam, fr.b_pmode);
            cacaosim_zwfs_accum_beam_poly(&wfs_ctx, fr.b_opd, fr.b_amp, fr.beam_lam, fr.b_nwl,
                                          fr.b_stride, io.ncpa_ptr, NULL, NULL);
        }
        else
        {
            cacaosim_zwfs_accum_subframe(&wfs_ctx, io.pup_ptr, fr.amp_ptr, fr.wf_ptr, fr.dm_ptr,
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
            cacaosim_zwfs_readout(&wfs_ctx, &det_live,
                                  (param_out_dtype == 0) ? img_cam.im->array.UI16 : NULL,
                                  (param_out_dtype != 0) ? img_cam.im->array.F : NULL);
            processinfo_update_output_stream(processinfo, img_cam.im,
                                             cacaosim_fps_sensor_trig_src(&io));
        }
    }
    MILK_PROCINFO_END(self)

    cacaosim_zwfs_free(&wfs_ctx);
    cacaosim_fps_sensor_close(&io);
    imgid_free(&img_cam);
    return RETURN_SUCCESS;
}

/**
 * runnable_cacaosim_zwfs - Exported `MILK_RUNNABLE` definition for `cacaosim.zwfs`
 *
 * Role:
 *   Binds the `csim_zwfs` FPS parameter table, `zwfs_confcheck` live-parameter validator, and
 *   `zwfs_compute` real-time loop into both `libmilkcacaosim.so` and `milk-fpsexec-cacaosim-zwfs`.
 */
const MILK_RUNNABLE runnable_cacaosim_zwfs = {
    .kind = MILK_RUNNABLE_FPS,
    .app  = { .fps_name    = "csim_zwfs",
              .cmdkey      = "zwfs",
              .description = "Simulate Babinet MFT Zernike phase-contrast WFS and detector" },
    .srcfile = __FILE__,
    MILK_PARAMS_REF(cacaosim_zwfs),
    .compute   = zwfs_compute,
    .confcheck = zwfs_confcheck,
};
EXPORT_FPSEXEC(milk, "cacaosim-zwfs", runnable_cacaosim_zwfs);
