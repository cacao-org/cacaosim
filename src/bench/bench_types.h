// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_bench.h
 * @brief   Declarative multi-stage optical bench (.bench) model, editor, analyzer, and DAG runtime
 *
 * Architectural Role:
 *   Serves as the central public contract uniting the four subsystems of cacaosim's declarative
 *   multi-stage Adaptive Optics bench architecture:
 *     1. Configuration Model, Parser & Serializer (cacaosim_bench_cfg.c): Defines the value-type
 *        AST structs (cacaosim_bench_cfg_t, cacaosim_node_cfg_t), zero-dependency INI/TOML-subset
 *        parser, canonical default-eliding serializer, and built-in AO hardware presets.
 *     2. Topological Graph Editor & Beam Splicer (cacaosim_bench_edit.c): Provides high-level
 *        mutation primitives (insert, clone, delete, reorder, branch-swap, rename, rewire) that
 *        automatically mint collision-free beam/SHM names and heal upstream/downstream optical
 *        continuity.
 *     3. Zero-FFT Static Topology & Spectral Photometry Analyzer (cacaosim_bench_analyze()):
 *        Validates single-producer DAG acyclicity, resolves multi-rate sensor decimation factors,
 *        and propagates 32-bin (0.40..2.40 um) Planck blackbody photon budgets across dichroics,
 *        coronagraphs, and detector passbands without allocating FFT plans, GPU buffers, or SHM.
 *     4. Multi-Rate Zero-Hop CPU/CUDA DAG Engine (cacaosim_bench_dag.c): Compiles named optical
 *        beams into pre-allocated host/GPU [OPD_um, Amplitude] slots and steps arbitrary multi-DM,
 *        multi-WFS, coronagraphic, and polychromatic benches on a single shared CUDA stream or
 *        aligned CPU arena.
 *
 * Design Rationale & Motivation:
 *   - Why fused zero-hop beam passing? Decomposing a multi-kHz AO bench into separate OS
 *     processes connected via ImageStreamIO shared-memory beam cubes incurs semaphore wakeup
 *     jitter, scheduler context switches, LLC cache thrashing, and repeated PCIe host-to-device /
 *     device-to-host copies at every optical surface. Executing the compiled topological DAG
 *     in-process keeps intermediate [OPD_um, Amplitude] wavefronts resident in GPU VRAM (on one
 *     cudaStream_t) or 64-byte aligned CPU buffers while preserving identical optical physics and
 *     full ImageStreamIO compatibility on external actuator command and camera readout streams.
 *   - Why decouple static analysis from runtime initialization? Interactive TUI configurators
 *     (cacaosim-CTRL) and CLI schematic viewers (cacaosim-bench-view) evaluate topology and
 *     photon budgets on every edit. Separating cacaosim_bench_analyze() from FFTW3f/cuFFT plan
 *     creation, CUDA context initialization, and MILK_SHM_DIR stream creation lets previews run
 *     in microseconds (< 0.1 ms) even on headless laptops without a GPU or active SHM directory.
 *   - Why fixed-capacity inline arrays? Bounding beams and nodes (CACAOSIM_BENCH_MAX_*) makes
 *     cacaosim_bench_cfg_t a self-contained Plain-Old-Data value that configurators can snapshot
 *     or copy with a single struct assignment and lets the real-time loop iterate contiguously
 *     without pointer chasing or dynamic allocation.
 */

#ifndef CACAOSIM_BENCH_TYPES_H
#define CACAOSIM_BENCH_TYPES_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "milk_runnable.h"
#include "cacaosim_types.h"
#include "adc/cacaosim_adc.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_disp.h"
#include "common/cacaosim_perturb.h"
#include "coro/cacaosim_coro.h"
#include "dm/cacaosim_dm.h"
#include "fpcam/cacaosim_fpcam.h"
#include "optic/cacaosim_optic.h"
#include "pyrwfs/cacaosim_pyrwfs.h"
#include "shwfs/cacaosim_shwfs.h"
#include "zwfs/cacaosim_zwfs.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @name Bench DAG Capacity & Identifier Bounds
 *
 * Compile-time upper bounds sizing inline arrays in cacaosim_bench_cfg_t and cacaosim_bench_ctx_t
 * so configurations and compiled DAGs require zero pointer indirection for metadata tables.
 * @{
 */
/** Maximum distinct named optical beams (entrance source + node outputs) in one .bench DAG. */
#define CACAOSIM_BENCH_MAX_BEAMS   32
/** Maximum optical hardware/sensor node sections ([<type>.<id>]) in one .bench DAG. */
#define CACAOSIM_BENCH_MAX_NODES   32
/** Maximum deformable mirror and Tip-Tilt mirror nodes addressable via fast DM slot indices. */
#define CACAOSIM_BENCH_MAX_DMS     16
/** Maximum terminal wavefront sensor and focal-plane camera nodes addressable via sensor slots. */
#define CACAOSIM_BENCH_MAX_SENSORS 16
/** Maximum NUL-terminated length [bytes] for node IDs, beam names, and SHM stream names. */
#define CACAOSIM_BENCH_NAME_LEN    64
/** Maximum NUL-terminated length [bytes] for custom FITS mask file paths or SHM specifiers. */
#define CACAOSIM_BENCH_PATH_LEN    256
/** @} */

/**
 * enum cacaosim_node_kind_t - Optical element classification in a declarative .bench DAG
 * @CACAOSIM_NODE_DM:       Reflective zonal deformable mirror ([dm.<id>]) or 2-axis Tip-Tilt
 *                          mirror ([ttm.<id>], dm_mode == 1); inline single-input/single-output
 *                          modifier subtracting actuator surface OPD from the beam.
 * @CACAOSIM_NODE_SPLITTER: Achromatic gray or spectral dichroic (LP/SP/BP) beamsplitter
 *                          ([splitter.<id>]); branches one input beam into reflected (out_refl)
 *                          and/or transmitted (out_trans) arms with independent 2D registration,
 *                          static NCPA, and pupil masks while conserving per-bin photon flux.
 * @CACAOSIM_NODE_CORO:     Coronagraphic focal-plane & Lyot-stop relay ([coro.<id>]); propagates
 *                          an input pupil beam to a post-Lyot science pupil beam (out_beam) and
 *                          an optional reflected LOWFS pupil pickoff beam (out_lowfs), optionally
 *                          expanding monochromatic input into a polychromatic [nlam] beam cube.
 * @CACAOSIM_NODE_PYRWFS:   Terminal 4-sided modulated/unmodulated Pyramid WFS + detector
 *                          ([pyrwfs.<id>]); accumulates subframes at master clock and reads out
 *                          every eff_navg ticks.
 * @CACAOSIM_NODE_SHWFS:    Terminal diffractive Shack-Hartmann lenslet array WFS + detector
 *                          ([shwfs.<id>]); accumulates lenslet PSFs and reads out every eff_navg
 *                          ticks.
 * @CACAOSIM_NODE_ZWFS:     Terminal Babinet Matrix-DFT Zernike phase-contrast WFS + detector
 *                          ([zwfs.<id>]); suited for fine cophasing and coronagraphic LOWFS.
 * @CACAOSIM_NODE_FPCAM:    Terminal focal-plane science PSF camera ([fpcam.<id>]); supports MFT
 *                          or padded FFT across monochromatic or polychromatic beams, multi-frame
 *                          integration, cumulative long-exposure PSF, and peak Strehl telemetry.
 * @CACAOSIM_NODE_WFE:      Inline static wavefront error OPD map ([wfe.<id>] / [static_wfe.<id>])
 *                          stored in physical meters [m] in SHM or synthesized from a power-law
 *                          spatial PSD and scaled into microns OPD along the beam.
 *
 * Role:
 *   Discriminates how the parser, topological compiler, spectral analyzer, bench editor, and
 *   per-tick DAG stepper interpret a cacaosim_node_cfg_t / cacaosim_bench_node_t record.
 */
typedef enum
{
    CACAOSIM_NODE_DM       = 0, /**< Zonal DM or 2-axis Tip-Tilt mirror ([dm.<id>], [ttm.<id>]) */
    CACAOSIM_NODE_SPLITTER = 1, /**< Gray or dichroic beamsplitter ([splitter.<id>]) */
    CACAOSIM_NODE_CORO     = 2, /**< Coronagraph FPM + Lyot + LOWFS pickoff ([coro.<id>]) */
    CACAOSIM_NODE_PYRWFS   = 3, /**< 4-sided Pyramid WFS + camera ([pyrwfs.<id>]) */
    CACAOSIM_NODE_SHWFS    = 4, /**< Diffractive Shack-Hartmann WFS + camera ([shwfs.<id>]) */
    CACAOSIM_NODE_ZWFS     = 5, /**< Babinet MFT Zernike WFS + camera ([zwfs.<id>]) */
    CACAOSIM_NODE_FPCAM    = 6, /**< Focal-plane science PSF camera ([fpcam.<id>]) */
    CACAOSIM_NODE_WFE      = 7, /**< Static wavefront error map in OPD [m] ([wfe.<id>]) */
    CACAOSIM_NODE_ADC      = 8, /**< Atmospheric Dispersion Compensator ([adc.<id>]) */
    CACAOSIM_NODE_OPTIC    = 9  /**< Transmissive refractive optical element ([optic.<id>]) */
} cacaosim_node_kind_t;

/**
 * struct cacaosim_node_cfg_t - Declarative configuration record for an optical node ([<type>.<id>])
 * @kind:          Optical element category (cacaosim_node_kind_t).
 * @id:            Unique section identifier within the bench (e.g. "dm0", "dichroic", "wfs_vis").
 * @in_beam:       Upstream optical beam name consumed by this node (mandatory for all kinds).
 * @out_beam:      Primary downstream optical beam produced by inline optics (DM, WFE, CORO).
 * @out_refl:      Reflected arm beam name produced by CACAOSIM_NODE_SPLITTER (optional if trans).
 * @out_trans:     Transmitted arm beam name produced by CACAOSIM_NODE_SPLITTER (optional if refl).
 * @out_lowfs:     Optional reflected LOWFS pupil pickoff beam name produced by CACAOSIM_NODE_CORO.
 * @in_cmd:        Input 2D float32 DM/TTM actuator command SHM stream name (auto-created in SHM).
 * @out_opd:       Optional output 2D float32 DM surface OPD [um] telemetry SHM stream name.
 * @in_flat:       Optional input 2D float32 static DM flat offset SHM stream name.
 * @in_wfe:        Input/auto-created 2D float32 static WFE OPD [m] SHM stream name for WFE nodes.
 * @out_cam:       Output 2D camera frame SHM stream name (uint16 or float32) for sensor nodes.
 * @out_long:      Optional output 2D float32 cumulative long-exposure PSF SHM stream (FPCAM only).
 * @in_ncpa:       Optional input 2D float32 per-sensor static NCPA OPD [um] SHM stream name.
 * @in_pup_amp:    Optional FITS path or SHM name for coronagraph pre-FPM pupil apodizer amplitude.
 * @in_pup_pha:    Optional FITS path or SHM name for coronagraph pre-FPM pupil phase/OPD mask.
 * @in_fpm_amp:    Optional FITS path or SHM name for custom coronagraph focal-plane amplitude.
 * @in_fpm_pha:    Optional FITS path or SHM name for custom coronagraph focal-plane phase/OPD.
 * @in_lyot:       Optional FITS path or SHM name for custom coronagraph Lyot-stop amplitude mask.
 * @in_lyot_pha:   Optional FITS path or SHM name for custom coronagraph Lyot-stop phase/OPD mask.
 * @ncpa_refl:     Optional 2D float32 SHM stream adding static NCPA OPD [um] on splitter refl arm.
 * @ncpa_trans:    Optional 2D float32 SHM stream adding static NCPA OPD [um] on splitter trans arm.
 * @pup_refl:      Optional 2D float32 SHM stream multiplying pupil amplitude on splitter refl arm.
 * @pup_trans:     Optional 2D float32 SHM stream multiplying pupil amplitude on splitter trans arm.
 * @tput:          Scalar optical power throughput factor [0..1] applied across all spectral bins.
 * @navg:          Integer master-clock subframes integrated per sensor readout when rate_hz <= 0.
 * @rate_hz:       Target sensor readout frame rate [Hz]; if > 0.1 Hz, overrides navg via
 *                 eff_navg = max(1, round(master_hz / rate_hz)).
 * @bw_frac:       Fractional spectral filter passband dlambda / lambda0 (e.g. 0.20 = 20% BW).
 * @qe:            Detector in-band quantum efficiency [0..1] used in photon budget integration.
 * @use_beam_flux: 1 to derive detector flux_ph from upstream 32-bin stellar spectrum; 0 for manual.
 * @wfe_rms_nm:    Synthesized pupil-plane static WFE RMS amplitude [nm OPD] when creating in_wfe.
 * @wfe_alpha:     Power-law spatial PSD amplitude exponent (PSD_amp ~ f^-alpha; default 1.6).
 * @wfe_gain:      Live dimensionless multiplier applied to the static WFE map (0 = bypass).
 * @wfe_seed:      Deterministic PRNG seed used when synthesizing the default static WFE map.
 * @reg:           2D affine pupil registration (shift_x, shift_y, rot_deg, scale) for DM/WFE/sens.
 * @reg_refl:      2D affine pupil registration applied to the splitter's reflected output arm.
 * @reg_trans:     2D affine pupil registration applied to the splitter's transmitted output arm.
 * @dm:            Hardware/influence parameters when kind == CACAOSIM_NODE_DM.
 * @split:         Spectral cutoff and efficiency parameters when kind == CACAOSIM_NODE_SPLITTER.
 * @coro:          Coronagraph mask, Lyot, and polychromatic parameters for CACAOSIM_NODE_CORO.
 * @pyrwfs:        4-sided Pyramid WFS optical & detector parameters for CACAOSIM_NODE_PYRWFS.
 * @shwfs:         Shack-Hartmann lenslet optical & detector parameters for CACAOSIM_NODE_SHWFS.
 * @zwfs:          Zernike phase-contrast WFS optical & detector parameters for CACAOSIM_NODE_ZWFS.
 * @fpcam:         Focal-plane science camera optical & detector parameters for CACAOSIM_NODE_FPCAM.
 *
 * Rationale:
 *   Keeping per-kind sub-configurations side-by-side in a flat Plain-Old-Data struct (rather than
 *   a C union or heap-allocated subclass hierarchy) lets interactive editors inspect or preserve
 *   parameters safely without union-aliasing pitfalls while keeping the entire bench copyable via
 *   trivial assignment.
 */
typedef struct
{
    cacaosim_node_kind_t kind;
    char                 id[CACAOSIM_BENCH_NAME_LEN];

    /* Beam connectivity */
    char                 in_beam[CACAOSIM_BENCH_NAME_LEN];
    char                 out_beam[CACAOSIM_BENCH_NAME_LEN];
    char                 out_refl[CACAOSIM_BENCH_NAME_LEN];
    char                 out_trans[CACAOSIM_BENCH_NAME_LEN];
    char                 out_lowfs[CACAOSIM_BENCH_NAME_LEN];

    /* Optional SHM stream names and custom FITS/SHM mask specifiers */
    char                 in_cmd[CACAOSIM_BENCH_NAME_LEN];
    char                 out_opd[CACAOSIM_BENCH_NAME_LEN];
    char                 out_state[CACAOSIM_BENCH_NAME_LEN];
    char                 in_flat[CACAOSIM_BENCH_NAME_LEN];
    char                 in_wfe[CACAOSIM_BENCH_NAME_LEN];
    char                 out_cam[CACAOSIM_BENCH_NAME_LEN];
    char                 out_long[CACAOSIM_BENCH_NAME_LEN];
    char                 out_pre_lyot[CACAOSIM_BENCH_NAME_LEN];
    char                 out_pre_lyot_long[CACAOSIM_BENCH_NAME_LEN];
    char                 in_ncpa[CACAOSIM_BENCH_NAME_LEN];
    char                 in_pup_amp[CACAOSIM_BENCH_PATH_LEN];
    char                 in_pup_pha[CACAOSIM_BENCH_PATH_LEN];
    char                 in_fpm_amp[CACAOSIM_BENCH_PATH_LEN];
    char                 in_fpm_pha[CACAOSIM_BENCH_PATH_LEN];
    char                 in_lyot[CACAOSIM_BENCH_PATH_LEN];
    char                 in_lyot_pha[CACAOSIM_BENCH_PATH_LEN];
    char                 ncpa_refl[CACAOSIM_BENCH_NAME_LEN];
    char                 ncpa_trans[CACAOSIM_BENCH_NAME_LEN];
    char                 pup_refl[CACAOSIM_BENCH_NAME_LEN];
    char                 pup_trans[CACAOSIM_BENCH_NAME_LEN];

    /* Throughput, cadence, clock skew, photometry, static WFE synthesis, and 2D registration */
    float                tput;
    uint32_t             navg;
    float                rate_hz;
    float                clock_offset_us;
    float                clock_drift_ppm;
    uint32_t             subframe_stride;
    float                sim_hz;
    float                bw_frac;
    float                qe;
    int32_t              use_beam_flux;
    int32_t              is_wfs;
    float                wfe_rms_nm;
    float                wfe_defocus_nm;
    float                wfe_alpha;
    float                wfe_gain;
    uint64_t             wfe_seed;
    cacaosim_reg_t       reg;
    cacaosim_reg_t       reg_refl;
    cacaosim_reg_t       reg_trans;

    /* Per-kind engine configurations */
    cacaosim_dm_cfg_t     dm;
    cacaosim_split_cfg_t  split;
    cacaosim_coro_cfg_t   coro;
    cacaosim_pyrwfs_cfg_t pyrwfs;
    cacaosim_shwfs_cfg_t  shwfs;
    cacaosim_zwfs_cfg_t   zwfs;
    cacaosim_fpcam_cfg_t  fpcam;
    cacaosim_adc_cfg_t    adc;
    cacaosim_optic_cfg_t  optic;
    cacaosim_optic_cfg_t  trans_optic;
} cacaosim_node_cfg_t;

/**
 * struct cacaosim_bench_cfg_t - Complete declarative representation of a multi-stage .bench file
 * @name:       Human-readable bench identifier from [bench] (e.g. "two_stage_cascaded_ao").
 * @nwf:        Square pupil-plane wavefront grid dimension [pixels] shared across all beams (>= 8).
 * @pup_diam:   Clear telescope pupil outer diameter as a fraction of @nwf (e.g. 0.9375 = 120/128).
 * @cobs:       Linear central obscuration diameter ratio D_sec / D_tel [0..1).
 * @nspider:    Number of secondary-mirror support spider vanes synthesized in fallback pupil.
 * @spider_w:   Spider vane width as a fraction of clear pupil diameter.
 * @spider_deg: Spider orientation angle [degrees] counter-clockwise from +X.
 * @tel_diam_m: Physical primary mirror diameter [m] determining collecting area for photometry.
 * @star_mag:   Guide/science star apparent V-band Vega magnitude calibrating photon arrival rate.
 * @star_teff:  Stellar effective blackbody temperature [K] shaping the 0.40..2.40 um SED.
 * @tput_tel:   Combined sky + telescope + common-fore-optics scalar transmission [0..1].
 * @master_hz:  Bench master hardware simulation tick frequency [Hz] (dt_master_s = 1 / master_hz).
 * @in_wf:      Optional input 2D float32 atmospheric turbulence stream name (e.g. "outarraypha").
 * @in_amp:     Optional input 2D float32 atmospheric scintillation amplitude stream name.
 * @in_pup:     Optional input 2D float32 entrance pupil amplitude stream (fallback synthesized).
 * @in_ncpa:    Optional input 2D float32 common-path static NCPA OPD [um] stream name.
 * @out_beam:   Name of the root optical beam emitted by the telescope aperture (default "b_pup").
 * @wf_unit:    Physical unit of @in_wf: 0 = OPD [um], 1 = phase [rad] at @ref_lambda.
 * @ref_lambda: Reference wavelength [um] converting @in_wf radians to OPD microns when wf_unit==1.
 * @turb_gain:  Default dimensionless multiplier scaling incoming atmospheric turbulence.
 * @backend:    Requested compute backend (CACAOSIM_BACKEND_AUTO / _CPU / _CUDA).
 * @n_nodes:    Number of active node configurations stored in @nodes [0..CACAOSIM_BENCH_MAX_NODES].
 * @nodes:      Declaration-ordered array of optical hardware and sensor node configurations.
 *
 * Role:
 *   Acts as the pure data AST produced by cacaosim_bench_parse_str() / cacaosim_bench_preset(),
 *   mutated in-memory by cacaosim_bench_edit.c, serialized by cacaosim_bench_format_str(), and
 *   compiled into an executable DAG by cacaosim_bench_analyze() or cacaosim_bench_init().
 */
typedef struct
{
    char                name[CACAOSIM_BENCH_NAME_LEN];
    uint32_t            nwf;
    float               pup_diam;
    float               cobs;
    int32_t             nspider;
    float               spider_w;
    float               spider_deg;
    float               spider_offset;
    float               tel_diam_m;
    float               star_mag;
    float               star_teff;
    float               tput_tel;
    float               master_hz;
    uint32_t            oversample;
    int32_t             atm_interp;
    uint32_t            telemetry_stride;
    char                in_wf[CACAOSIM_BENCH_NAME_LEN];
    char                in_amp[CACAOSIM_BENCH_NAME_LEN];
    char                in_pup[CACAOSIM_BENCH_NAME_LEN];
    char                in_ncpa[CACAOSIM_BENCH_NAME_LEN];
    char                out_beam[CACAOSIM_BENCH_NAME_LEN];
    int32_t             wf_unit;
    float                   ref_lambda;
    float                   turb_gain;
    cacaosim_perturb_cfg_t  perturb;
    cacaosim_atm_disp_cfg_t atm_disp;
    int32_t                 imr_mode;
    float                   parallactic_rate_dps;
    float                   site_alt_m;
    int32_t                 chrom_turb;
    char                    chrom_lambdas[CACAOSIM_BENCH_NAME_LEN];
    int32_t                 atmturb_fresnel;
    int32_t                 backend;

    uint32_t            n_nodes;
    cacaosim_node_cfg_t nodes[CACAOSIM_BENCH_MAX_NODES];
} cacaosim_bench_cfg_t;

/**
 * struct cacaosim_beam_slot_t - Runtime named optical beam slot with spectrum & CPU/GPU wavefronts
 * @name:   Unique beam identifier (e.g. "b_pup", "b_dm0", "b_coro_sci").
 * @spec:   Steady-state 32-bin (0.40..2.40 um) photon arrival rate spectrum [photons/s per bin].
 * @nlam:   Number of coherent spatial wavelength planes carried by this beam (1 = achromatic pupil
 *          [OPD_um, Amp]; >1 = dispersive polychromatic cube emitted by a broadband coronagraph).
 * @lam_um: Center wavelength [um] for each plane c in [0..nlam-1] when @nlam > 1.
 * @opd:    64-byte aligned host OPD cube [nlam * nwf * nwf] in microns [um] (NULL in analyze mode).
 * @amp:    64-byte aligned host pupil amplitude cube [nlam * nwf * nwf] (NULL in analyze mode).
 * @d_opd:  CUDA device OPD cube [nlam * nwf * nwf] in microns [um] when use_cuda == 1, else NULL.
 * @d_amp:  CUDA device amplitude cube [nlam * nwf * nwf] when use_cuda == 1, else NULL.
 *
 * @img_shm: Optional connected 3D float32 SHM export handle (`ID == -1` when disabled).
 * @export_shm: 1 if this beam slot is exported to SHM when `export_beams_active` is 1.
 *
 * Rationale:
 *   Representing beams in pupil space as [OPD_um, Amplitude] makes achromatic reflective DMs,
 *   static WFEs, and dichroic relays wavelength-independent single-plane operations (nlam == 1)
 *   upstream of focal-plane masks, while allowing seamless promotion to [nlam, nwf, nwf] cubes
 *   downstream of chromatic coronagraphs without changing DAG connectivity.
 */
typedef struct
{
    char            name[CACAOSIM_BENCH_NAME_LEN];
    cacaosim_spec_t spec;
    cacaosim_disp_t disp;
    float           pup_diam;
    int32_t         poly_mode;
    uint32_t        nlam;
    float           lam_um[CACAOSIM_CORO_MAX_LAMBDA];
    float          *opd;
    float          *amp;
    float          *d_opd;
    float          *d_amp;
    IMGID           img_shm;
    int32_t         export_shm;
    int32_t         owns_buf;
} cacaosim_beam_slot_t;

/**
 * struct cacaosim_bench_node_t - Compiled runtime state for one topologically sorted DAG node
 * @cfg:             Resolved node configuration copy (with inherited nwf, pup_diam, eff_flux_ph).
 * @in_idx:          Index into ctx->beams[] for the consumed upstream beam (>= 0).
 * @out_idx:         Index into ctx->beams[] for primary inline output beam, or -1 if unused.
 * @refl_idx:        Index into ctx->beams[] for splitter reflected output beam, or -1 if unused.
 * @trans_idx:       Index into ctx->beams[] for splitter transmitted output beam, or -1 if unused.
 * @lowfs_idx:       Index into ctx->beams[] for coronagraph LOWFS pickoff beam, or -1 if unused.
 * @dm_slot:         Sequential DM slot index [0..ctx->n_dms-1] for DM/TTM nodes, else -1.
 * @sensor_slot:     Sequential sensor slot index [0..ctx->n_sensors-1] for WFS/FPCAM, else -1.
 * @eff_navg:        Quantized master-clock ticks integrated per camera readout (>= 1).
 * @eff_flux_ph:     Effective incident/detected photons per camera exposure [photons/readout].
 * @eff_lambda_um:   Flux-weighted effective central wavelength [um] across the sensor passband.
 * @eff_nlam:        Resolved number of polychromatic optical slices integrated per subframe.
 * @chan_lam_um:     Flux-weighted sub-band centroid wavelengths [um] for slices [0..eff_nlam-1].
 * @chan_weight:     Normalized sub-band photoevent weights summing to 1.0 across [0..eff_nlam-1].
 * @ncam:            Square output detector dimension [pixels] (n_sub * pix_per_sub for SHWFS).
 * @out_dtype:       Detector pixel datatype (CACAOSIM_DTYPE_U16 or CACAOSIM_DTYPE_F32).
 * @ready_this_tick: 1 on master ticks when this sensor completes an eff_navg readout, else 0.
 * @has_reg:         1 if @cfg.reg is non-identity on a sensor node and requires relay resampling.
 * @reg_opd:         Host scratch OPD cube [nlam * npix_wf] for pre-sensor 2D registration.
 * @reg_amp:         Host scratch amplitude cube [nlam * npix_wf] for pre-sensor 2D registration.
 * @d_reg_opd:       Device scratch OPD cube [nlam * npix_wf] for pre-sensor 2D registration.
 * @d_reg_amp:       Device scratch amplitude cube [nlam * npix_wf] for pre-sensor 2D registration.
 * @h_ncpa_refl:     Optional host pointer to splitter reflected-arm NCPA map [npix_wf], or NULL.
 * @h_ncpa_trans:    Optional host pointer to splitter transmitted-arm NCPA map [npix_wf], or NULL.
 * @h_pup_refl:      Optional host pointer to splitter reflected-arm pupil mask [npix_wf], or NULL.
 * @h_pup_trans:     Optional host pointer to splitter transmitted-arm pupil mask [npix_wf], NULL.
 * @d_ncpa_refl:     Device copy of @h_ncpa_refl when use_cuda == 1, else NULL.
 * @d_ncpa_trans:    Device copy of @h_ncpa_trans when use_cuda == 1, else NULL.
 * @d_pup_refl:      Device copy of @h_pup_refl when use_cuda == 1, else NULL.
 * @d_pup_trans:     Device copy of @h_pup_trans when use_cuda == 1, else NULL.
 * @cmd_buf:         Owned host actuator command array [nact_x * nact_y] when connect_shm == 0.
 * @dm_opd_buf:      Owned host DM surface OPD buffer [npix_wf] when use_cuda == 0 and no out_opd.
 * @wfe_m_buf:       Owned host static WFE map [npix_wf] in meters [m] when connect_shm == 0.
 * @d_wfe_m:         Device static WFE map [npix_wf] in meters [m] when use_cuda == 1.
 * @wfe_cnt0:        Last observed SHM metadata counter md->cnt0 on @img_wfe; triggers automatic
 *                   host-to-device re-upload of @d_wfe_m whenever an external user updates SHM.
 * @cam_u16:         Owned host uint16 camera frame buffer [ncam * ncam] when connect_shm == 0.
 * @cam_f32:         Owned host float32 camera frame buffer [ncam * ncam] when connect_shm == 0.
 * @long_f32:        Owned host float32 long-exposure PSF buffer [ncam * ncam] when connect_shm==0.
 * @img_cmd:         Bound SHM handle for DM actuator commands when connect_shm == 1 (ID == -1 off).
 * @img_opd:         Bound SHM handle for optional DM OPD output when connect_shm == 1.
 * @img_flat:        Bound SHM handle for optional DM flat map input when connect_shm == 1.
 * @img_wfe:         Bound SHM handle for static WFE [m] map when connect_shm == 1.
 * @img_cam:         Bound SHM handle for sensor detector output stream when connect_shm == 1.
 * @img_long:        Bound SHM handle for FPCAM cumulative long-exposure PSF when connect_shm == 1.
 * @img_ncpa:        Bound SHM handle for optional per-sensor static NCPA map when connect_shm == 1.
 * @img_lyot:        Reserved SHM handle slot for coronagraph Lyot stream lifecycle tracking.
 * @img_ncpa_refl:   Bound SHM handle for splitter reflected-arm NCPA stream.
 * @img_ncpa_trans:  Bound SHM handle for splitter transmitted-arm NCPA stream.
 * @img_pup_refl:    Bound SHM handle for splitter reflected-arm pupil mask stream.
 * @img_pup_trans:   Bound SHM handle for splitter transmitted-arm pupil mask stream.
 * @dm_ctx:          Active DM / TTM hardware state & ZOH filter buffers (CACAOSIM_NODE_DM).
 * @coro_ctx:        Active coronagraph MFT/FFT plans & mask buffers (CACAOSIM_NODE_CORO).
 * @pyrwfs_ctx:      Active Pyramid WFS FFT plans, CUDA Graph, & accumulator (CACAOSIM_NODE_PYRWFS).
 * @shwfs_ctx:       Active Shack-Hartmann batched FFT plans & accumulator (CACAOSIM_NODE_SHWFS).
 * @zwfs_ctx:        Active Zernike WFS Babinet MFT matrices & accumulator (CACAOSIM_NODE_ZWFS).
 * @fpcam_ctx:       Active science camera MFT/FFT plans, Strehl & long-PSF (CACAOSIM_NODE_FPCAM).
 *
 * Rationale:
 *   Resolving all string beam names into integer slot indices (@in_idx, @out_idx, etc.) and
 *   pre-allocating every registration scratch buffer and SHM handle during cacaosim_bench_init()
 *   ensures cacaosim_bench_step() performs zero string lookups, zero heap allocations, and zero
 *   branching on resource initialization inside the multi-kHz hot loop.
 */
typedef struct
{
    cacaosim_node_cfg_t cfg;
    int32_t             in_idx;
    int32_t             out_idx;
    int32_t             refl_idx;
    int32_t             trans_idx;
    int32_t             lowfs_idx;
    int32_t             dm_slot;
    int32_t             sensor_slot;

    /* Effective cadence, DM delay, subframe stride, clock phase, and photon flux per readout */
    uint32_t            eff_navg;
    float               eff_delay_ticks;
    uint32_t            eff_stride;
    uint32_t            stagger_tick;
    double              clock_phase;
    double              clock_phase_init;
    uint32_t            prev_subframe_cnt;
    int32_t             alias_refl;
    int32_t             alias_trans;
    float               eff_flux_ph;
    float               eff_lambda_um;
    int32_t             eff_nlam;
    float               chan_lam_um[CACAOSIM_MAX_LAMBDA];
    float               chan_weight[CACAOSIM_MAX_LAMBDA];
    uint32_t            ncam;
    int32_t             out_dtype;
    int32_t             ready_this_tick;

    /* Optional registration relay scratch buffers for sensors */
    int32_t             has_reg;
    float              *reg_opd;
    float              *reg_amp;
    float              *d_reg_opd;
    float              *d_reg_amp;

    /* Optional static map pointers (SHM or NULL) + device copies */
    const float        *h_ncpa_refl;
    const float        *h_ncpa_trans;
    const float        *h_pup_refl;
    const float        *h_pup_trans;
    float              *d_ncpa_refl;
    float              *d_ncpa_trans;
    float              *d_pup_refl;
    float              *d_pup_trans;

    /* Host buffers when running in pure C mode (connect_shm == 0) + device WFE map */
    float              *cmd_buf;
    float              *dm_opd_buf;
    float              *wfe_m_buf;
    float              *d_wfe_m;
    uint64_t            wfe_cnt0;
    uint16_t           *cam_u16;
    float              *cam_f32;
    float              *long_f32;

    /* Connected SHM stream handles when connect_shm == 1 */
    IMGID               img_cmd;
    IMGID               img_opd;
    IMGID               img_state;
    IMGID               img_flat;
    IMGID               img_wfe;
    IMGID               img_cam;
    IMGID               img_long;
    IMGID               img_ncpa;
    IMGID               img_lyot;
    IMGID               img_pre_lyot;
    IMGID               img_pre_lyot_long;
    IMGID               img_ncpa_refl;
    IMGID               img_ncpa_trans;
    IMGID               img_pup_refl;
    IMGID               img_pup_trans;

    /* Active compute unit context (mutually exclusive per node kind) */
    union
    {
        cacaosim_dm_ctx_t     dm_ctx;
        cacaosim_adc_ctx_t    adc_ctx;
        cacaosim_optic_ctx_t  optic_ctx;
        cacaosim_coro_ctx_t   coro_ctx;
        cacaosim_pyrwfs_ctx_t pyrwfs_ctx;
        cacaosim_shwfs_ctx_t  shwfs_ctx;
        cacaosim_zwfs_ctx_t   zwfs_ctx;
        cacaosim_fpcam_ctx_t  fpcam_ctx;
    };
} cacaosim_bench_node_t;

/**
 * struct cacaosim_bench_ctx_t - Compiled runtime execution & analysis context for a .bench DAG
 * @cfg:              Snapshot of the top-level bench configuration compiled into this context.
 * @connect_shm:      1 when bound to live ImageStreamIO SHM streams; 0 for standalone pure-C mode.
 * @use_cuda:         1 when executing optical kernels on CUDA GPU via @cuda_stream; 0 for CPU.
 * @nwf:              Pupil wavefront grid linear size [pixels].
 * @npix_wf:          Total pixels per 2D pupil plane (@nwf * @nwf).
 * @dt_master_s:      Master hardware clock period [seconds] (1.0f / cfg.master_hz).
 * @tick_cnt:         Monotonically increasing count of completed cacaosim_bench_step() ticks.
 * @cuda_stream:      Opaque cudaStream_t handle shared sequentially by all GPU nodes (or NULL).
 * @fallback_pup:     Owned host anti-aliased pupil buffer [npix_wf] when no external/SHM pupil.
 * @pup_ptr:          Active read-only host entrance pupil amplitude pointer [npix_wf].
 * @ncpa_ptr:         Optional host common-path static NCPA OPD [um] pointer [npix_wf], or NULL.
 * @d_pup_amp:        Device entrance pupil amplitude [npix_wf] uploaded at init when use_cuda==1.
 * @d_ncpa_opd:       Device entrance common-path NCPA OPD [npix_wf] when use_cuda==1, else NULL.
 * @d_wf_in:          Device staging buffer [npix_wf] for per-tick incoming atmospheric wavefront.
 * @d_atm_amp:        Device staging buffer [npix_wf] for per-tick atmospheric scintillation amp.
 * @img_pup:          Entrance pupil SHM handle when connect_shm == 1 (ID == -1 if unused).
 * @img_ncpa:         Entrance common-path NCPA SHM handle when connect_shm == 1.
 * @img_wf:           Entrance atmospheric phase/OPD SHM handle (lazily reconnected each tick).
 * @img_amp:          Entrance atmospheric amplitude SHM handle (lazily reconnected each tick).
 * @n_beams:          Number of registered named optical beams in @beams [1..MAX_BEAMS].
 * @beams:            Beam table; beams[0] is always the root telescope entrance beam.
 * @n_nodes:          Number of topologically sorted optical nodes in @nodes [1..MAX_NODES].
 * @nodes:            Nodes ordered so every producer executes strictly before its consumers.
 * @n_dms:            Count of DM and TTM nodes indexed in @dm_node_idx.
 * @dm_node_idx:      Maps sequential DM slot [0..n_dms-1] -> sorted index in @nodes.
 * @n_sensors:        Count of terminal WFS and FPCAM nodes indexed in @sensor_node_idx.
 * @sensor_node_idx:  Maps sequential sensor slot [0..n_sensors-1] -> sorted index in @nodes.
 * @last_strehl_inst: Latest short-exposure peak Strehl ratio [0..1] from FPCAM readout.
 * @last_strehl_ave:  Latest cumulative long-exposure peak Strehl ratio [0..1] from FPCAM readout.
 *
 * Role:
 *   Holds either lightweight static topology + 32-bin spectral analysis results (when populated
 *   by cacaosim_bench_analyze()) or the full GPU/CPU memory arena, FFT/cuFFT/cuBLAS handles, and
 *   ImageStreamIO bindings (when initialized by cacaosim_bench_init()). Always release initialized
 *   contexts via cacaosim_bench_free().
 */
typedef struct
{
    cacaosim_bench_cfg_t  cfg;
    int32_t               connect_shm;
    int32_t               use_cuda;
    uint32_t              nwf;
    uint64_t              npix_wf;
    uint32_t              eff_oversample;
    float                 eff_master_hz;
    float                 dt_master_s;
    uint64_t              tick_cnt;
    void                 *cuda_stream;

    /* Entrance pupil, static NCPA, and dual-screen atmosphere interpolation buffers */
    float                *fallback_pup;
    const float          *pup_ptr;
    const float          *ncpa_ptr;
    float                *h_wf_prev;
    float                *h_wf_curr;
    float                *h_amp_prev;
    float                *h_amp_curr;
    float                *d_pup_amp;
    float                *d_ncpa_opd;
    float                *d_wf_in;
    float                *d_wf_prev;
    float                *d_wf_curr;
    float                *d_atm_amp;
    float                *d_amp_prev;
    float                *d_amp_curr;
    uint64_t              wf_prev_cnt0;
    uint32_t              wf_substep;
    int32_t               wf_interp_primed;
    int32_t               amp_interp_primed;
    uint32_t              wf_chrom_nwl;
    int32_t               wf_chrom_unit;
    float                 wf_chrom_wls[8];
    float                *d_wf_chrom_in;

    /* Atmospheric dispersion state & IMR parallactic tracking */
    double                  atm_disp_pa_curr_deg;
    cacaosim_atm_disp_cfg_t cached_atm_cfg;
    int32_t                 cached_atm_valid;
    cacaosim_disp_t         cached_atm_disp;

    /* Entrance-pupil vibration & thermal petaling engine */
    cacaosim_perturb_ctx_t perturb;

    /* Entrance SHM streams (when connect_shm == 1) */
    IMGID                 img_pup;
    IMGID                 img_ncpa;
    IMGID                 img_wf;
    IMGID                 img_amp;

    /* Named optical beams and topologically sorted nodes */
    uint32_t              n_beams;
    cacaosim_beam_slot_t  beams[CACAOSIM_BENCH_MAX_BEAMS];

    uint32_t              n_nodes;
    cacaosim_bench_node_t nodes[CACAOSIM_BENCH_MAX_NODES];

    /* Fast index tables mapping DM / sensor slots -> sorted node index */
    uint32_t              n_dms;
    int32_t               dm_node_idx[CACAOSIM_BENCH_MAX_DMS];
    uint32_t              n_sensors;
    int32_t               sensor_node_idx[CACAOSIM_BENCH_MAX_SENSORS];

    /* Live science Strehl telemetry (populated from primary fpcam node) */
    float                 last_strehl_inst;
    float                 last_strehl_ave;
    int32_t               export_beams_active;

    /* Lockstep step-and-shoot / temporal calibration & in-DAG wfstat liveness controls */
    int32_t               calib_fast;
    int32_t               calib_temporal;
    int32_t               calib_dm_node;
    const float          *calib_cmd_override;
    char                  calib_wfs_out[CACAOSIM_BENCH_NAME_LEN];
    int32_t               skip_fpcam;
    int32_t               wfstat_step_active;
    int32_t               wfstat_snap_active;
    int32_t               wfstat_beam_idx[3];
} cacaosim_bench_ctx_t;

/**
 * enum cacaosim_preset_t - Built-in reference AO optical bench templates
 * @CACAOSIM_PRESET_SINGLE_PYRWFS:  Classic single-conjugate AO: 20x20 DM -> 0.95 um LP dichroic ->
 *                                  2 kHz visible Pyramid WFS + 200 Hz H-band science camera.
 * @CACAOSIM_PRESET_SINGLE_SHWFS:   Two-corrector SCAO: fast TTM + 16x16 DM -> 1.00 um LP dichroic
 *                                  -> 16x16 visible Shack-Hartmann WFS + H-band science camera.
 * @CACAOSIM_PRESET_TWO_STAGE:      Cascaded multi-rate woofer/tweeter ExAO: 12x12 woofer -> J-band
 *                                  band-reflect dichroic (1 kHz J-PyWFS) -> 24x24 tweeter -> LP
 *                                  dichroic -> 2 kHz visible PyWFS + 100 Hz H-band science camera.
 * @CACAOSIM_PRESET_EXAO_CORO:      Coronagraphic ExAO: TTM + 24x24 DM -> visible HOWFS + H-band
 *                                  Lyot spot coronagraph with FPM-reflected 500 Hz Zernike LOWFS
 *                                  and post-Lyot 100 Hz coronagraphic science camera.
 * @CACAOSIM_PRESET_TRUTH_DUAL_WFS: Dual-WFS truth sensing: 20x20 DM -> LP dichroic -> 80/20 gray
 *                                  splitter feeding a 2 kHz fast PyWFS and a 100 Hz truth SHWFS.
 * @CACAOSIM_PRESET_MINIMAL:        Open-loop baseline: 8.2 m entrance pupil feeding a direct
 *                                  H-band focal-plane science camera with no active optics.
 * @CACAOSIM_PRESET_COUNT:          Total number of built-in presets for menu enumeration.
 *
 * Role:
 *   Provides ready-to-run, physically realistic reference topologies for interactive bootstrapping
 *   in cacaosim-CTRL, CLI scaffolding, and end-to-end multi-stage integration tests.
 */
typedef enum
{
    CACAOSIM_PRESET_SINGLE_PYRWFS  = 0, /**< Single-stage DM + Dichroic + PyWFS + Sci Cam */
    CACAOSIM_PRESET_SINGLE_SHWFS   = 1, /**< Single-stage TTM + DM + Dichroic + SHWFS + Sci Cam */
    CACAOSIM_PRESET_TWO_STAGE      = 2, /**< Cascaded Woofer + J-PyWFS + Tweeter + Vis-PyWFS */
    CACAOSIM_PRESET_EXAO_CORO      = 3, /**< TTM + DM + SHWFS + Lyot Coro + ZWFS LOWFS + Cam */
    CACAOSIM_PRESET_TRUTH_DUAL_WFS = 4, /**< DM + Dichroic + Gray BS -> PyWFS + Truth SHWFS */
    CACAOSIM_PRESET_MINIMAL        = 5, /**< Minimal Telescope -> Focal-Plane Science Camera */
    CACAOSIM_PRESET_COUNT          = 6
} cacaosim_preset_t;


#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_BENCH_TYPES_H */
