// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_params_build.c
 * @brief   Declarative Inspector parameter descriptor tables (`cs_params_build`)
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "tui/tui_params_internal.h"

/**
 * add_pd() - Append a scalar, boolean, string, beam, or ID parameter descriptor to @arr
 * @arr:    Destination descriptor array
 * @n:      In/out active count within @arr
 * @max_n:  Maximum capacity of @arr
 * @id:     Internal `PID_*` dispatch tag
 * @key:    `.bench` INI property name
 * @label:  Human-readable UI row title
 * @unit:   Physical/logical unit string (NULL normalized to `""`)
 * @type:   Value/widget classification (`cs_ptype_t`)
 * @min_v:  Inclusive lower clamp bound for numeric types
 * @max_v:  Inclusive upper clamp bound for numeric types
 * @step_v: Fine keyboard/wheel step increment
 * @tip:    Contextual help string displayed in status/hover tooltip (NULL normalized to `""`)
 *
 * Role:
 *   Bounds-checked builder helper used throughout `cs_params_build()` to populate `cs_param_desc_t`
 *   entries concisely.
 *
 * Rationale:
 *   Normalizing NULL `unit`/`tip` pointers to `""` and guarding `*n < max_n` keeps rendering code
 *   free of NULL checks and prevents buffer overruns if a subtab grows toward `CS_MAX_PARAMS`.
 */
static void add_pd(
    cs_param_desc_t *arr,
    int             *n,
    int              max_n,
    int              id,
    const char      *key,
    const char      *label,
    const char      *unit,
    cs_ptype_t       type,
    double           min_v,
    double           max_v,
    double           step_v,
    const char      *tip)
{
    if (*n >= max_n)
    {
        return;
    }
    cs_param_desc_t *p = &arr[(*n)++];
    memset(p, 0, sizeof(*p));
    p->id     = id;
    p->key    = key;
    p->label  = label;
    p->unit   = (unit != NULL) ? unit : "";
    p->tip    = (tip != NULL) ? tip : "";
    p->type   = type;
    p->min_v  = min_v;
    p->max_v  = max_v;
    p->step_v = step_v;
}

/**
 * add_enum_pd() - Append an enumerated-choice parameter descriptor (`<= 4` options) to @arr
 * @arr:    Destination descriptor array
 * @n:      In/out active count within @arr
 * @max_n:  Maximum capacity of @arr
 * @id:     Internal `PID_*` dispatch tag
 * @key:    `.bench` INI property name
 * @label:  Human-readable UI row title
 * @n_enum: Number of active option strings `[1..4]`
 * @e0:     Option 0 canonical string
 * @e1:     Option 1 canonical string (or NULL)
 * @e2:     Option 2 canonical string (or NULL)
 * @e3:     Option 3 canonical string (or NULL)
 * @tip:    Contextual help tooltip string
 *
 * Role:
 *   Registers discrete `CS_PTYPE_ENUM` rows (e.g., `wf_unit`, `backend`, `dm_mode`, `dyn_mode`,
 *   `splitter.mode`, `prop_mode`, `out_dtype`) supporting cyclic arrow/wheel stepping and
 *   case-insensitive string entry.
 *
 * Rationale:
 *   Embedding canonical option names directly in the descriptor lets `cs_param_step()` and
 *   `cs_param_set_str()` validate and cycle any enum generically without per-field option tables.
 */
static void add_enum_pd(
    cs_param_desc_t *arr,
    int             *n,
    int              max_n,
    int              id,
    const char      *key,
    const char      *label,
    int              n_enum,
    const char      *e0,
    const char      *e1,
    const char      *e2,
    const char      *e3,
    const char      *tip)
{
    if (*n >= max_n)
    {
        return;
    }
    cs_param_desc_t *p = &arr[(*n)++];
    memset(p, 0, sizeof(*p));
    p->id            = id;
    p->key           = key;
    p->label         = label;
    p->unit          = "";
    p->tip           = (tip != NULL) ? tip : "";
    p->type          = CS_PTYPE_ENUM;
    p->min_v         = 0.0;
    p->max_v         = (double) (n_enum - 1);
    p->step_v        = 1.0;
    p->n_enum        = n_enum;
    p->enum_names[0] = e0;
    p->enum_names[1] = e1;
    p->enum_names[2] = e2;
    p->enum_names[3] = e3;
}

static void add_enum_list_pd(
    cs_param_desc_t  *arr,
    int              *n,
    int               max_n,
    int               id,
    const char       *key,
    const char       *label,
    int               n_enum,
    const char *const names[],
    const char       *tip)
{
    if (*n >= max_n || n_enum <= 0 || n_enum > 12)
    {
        return;
    }
    cs_param_desc_t *p = &arr[(*n)++];
    memset(p, 0, sizeof(*p));
    p->id     = id;
    p->key    = key;
    p->label  = label;
    p->unit   = "";
    p->tip    = (tip != NULL) ? tip : "";
    p->type   = CS_PTYPE_ENUM;
    p->min_v  = 0.0;
    p->max_v  = (double) (n_enum - 1);
    p->step_v = 1.0;
    p->n_enum = n_enum;
    for (int i = 0; i < n_enum; i++)
    {
        p->enum_names[i] = names[i];
    }
}

/**
 * cs_params_build() - Construct active Inspector parameter descriptors for `(sel_item, subtab)`
 * @cfg:      Source `.bench` configuration (must not be NULL)
 * @sel_item: Selected item (`<= 0` or out-of-range selects `[bench]`; `1..n_nodes` selects node)
 * @subtab:   Inspector category (`0` = OPTICS, `1` = DYN/DET, `2` = SHM/WIRING)
 * @out:      Destination `cs_param_desc_t` array (must not be NULL)
 * @max_out:  Capacity of @out (`<= CS_MAX_PARAMS`)
 *
 * Role:
 *   Projects the currently selected `[bench]` or optical node configuration onto an ordered list of
 *   typed UI rows tailored to the active subtab and operating mode.
 *
 * Rationale:
 *   Evaluating conditional visibility rules live against `cfg` (e.g., hiding zonal `nact_x` and
 *   `nact_y` when `dm_mode == 1` TTM, showing `band_width` only for `dichroic_bp`, switching
 *   between analytic/vortex/custom coronagraph parameters, and hiding manual `flux_ph` when
 *   `use_beam_flux != 0`) guarantees operators only see parameters that actively affect physics.
 *
 * Return: Number of populated descriptors in @out `[0..max_out]`.
 */
int cs_params_build(
    const cacaosim_bench_cfg_t *cfg,
    int                         sel_item,
    int                         subtab,
    int                         show_advanced,
    cs_param_desc_t            *out,
    int                         max_out)
{
    if (cfg == NULL || out == NULL || max_out <= 0)
    {
        return 0;
    }
    int n = 0;

    /* Entrance [bench] section: Subtab 0=Aperture, 1=Clock/Star/Atm/Backend, 2=Entrance SHM */
    if (sel_item <= 0 || (uint32_t) (sel_item - 1) >= cfg->n_nodes)
    {
        if (subtab == 0)
        {
            add_pd(out, &n, max_out, PID_B_NAME, "name", "Bench Name", "", CS_PTYPE_STR, 0, 0, 0,
                   "Bench configuration identifier");
            add_pd(out, &n, max_out, PID_B_NWF, "nwf", "Pupil Grid Size", "px", CS_PTYPE_UINT, 16,
                   1024, 16, "Square pupil wavefront grid dimension [pixels]");
            add_pd(out, &n, max_out, PID_B_TEL_DIAM, "tel_diam_m", "Telescope Diam", "m",
                   CS_PTYPE_FLOAT, 0.2, 50.0, 0.2, "Primary mirror outer diameter [meters]");
            add_pd(out, &n, max_out, PID_B_PUP_DIAM, "pup_diam", "Pupil Fraction", "nwf",
                   CS_PTYPE_FLOAT, 0.2, 1.0, 0.0125, "Outer pupil diameter as fraction of nwf");
            add_pd(out, &n, max_out, PID_B_COBS, "cobs", "Central Obs", "frac", CS_PTYPE_FLOAT,
                   0.0, 0.90, 0.02, "Central secondary obstruction ratio [0..0.90]");
            add_pd(out, &n, max_out, PID_B_NSPIDER, "nspider", "Spider Vanes", "", CS_PTYPE_INT, 0,
                   12, 1, "Number of secondary support spider vanes");
            add_pd(out, &n, max_out, PID_B_SPIDER_W, "spider_w", "Spider Width", "D",
                   CS_PTYPE_FLOAT, 0.0, 0.15, 0.002, "Spider vane width as fraction of pupil diam");
            add_pd(out, &n, max_out, PID_B_SPIDER_DEG, "spider_deg", "Spider Angle", "deg",
                   CS_PTYPE_FLOAT, 0.0, 180.0, 5.0, "Azimuth angle of first spider vane [deg]");
            add_pd(out, &n, max_out, PID_B_SPIDER_OFF, "spider_offset", "Spider Offset", "D",
                   CS_PTYPE_FLOAT, 0.0, 0.45, 0.005,
                   "V-spider X-vertex offset fraction of pupil diam (0 = radial)");
        }
        else if (subtab == 1)
        {
            add_pd(out, &n, max_out, PID_B_MASTER_HZ, "master_hz", "Master Clock", "Hz",
                   CS_PTYPE_FLOAT, 1.0, 20000.0, 100.0, "Master bench simulation loop rate [Hz]");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_B_OVERSAMPLE, "oversample", "Oversample K", "x",
                       CS_PTYPE_UINT, 1, 64, 1,
                       "Temporal oversampling factor K (dt_int = 1/(K*master_hz))");
                add_pd(out, &n, max_out, PID_B_ATM_INTERP, "atm_interp", "Atm Sub-Interp", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Interpolate atmosphere across oversampled substeps (fused)");
                add_pd(out, &n, max_out, PID_B_TELEM_STRIDE, "telemetry_stride", "Telem Stride",
                       "ticks", CS_PTYPE_UINT, 0, 1000, 1,
                       "Decimation stride for diagnostic beam exports (0 = every tick)");
            }
            add_pd(out, &n, max_out, PID_B_STAR_MAG, "star_mag", "Guide Star Mag", "mV",
                   CS_PTYPE_FLOAT, -2.0, 22.0, 0.5, "Apparent Vega V-band magnitude");
            add_pd(out, &n, max_out, PID_B_STAR_TEFF, "star_teff", "Star Teff", "K",
                   CS_PTYPE_FLOAT, 2000.0, 35000.0, 250.0, "Blackbody effective temperature [K]");
            add_pd(out, &n, max_out, PID_B_TPUT_TEL, "tput_tel", "Telescope Tput", "",
                   CS_PTYPE_FLOAT, 0.01, 1.0, 0.05, "Entrance telescope + relay transmission");
            add_pd(out, &n, max_out, PID_B_TURB_GAIN, "turb_gain", "Turbulence Gain", "x",
                   CS_PTYPE_FLOAT, 0.0, 10.0, 0.1, "Atmospheric phase amplitude multiplier");
            add_pd(out, &n, max_out, PID_B_ATM_DISP_EN, "atm_disp_enable", "Atm Dispersion", "",
                   CS_PTYPE_BOOL, 0, 1, 1, "Enable refractive atmospheric dispersion");
            add_pd(out, &n, max_out, PID_B_ZENITH_DEG, "zenith_deg", "Zenith Angle", "deg",
                   CS_PTYPE_FLOAT, 0.0, 75.0, 5.0, "Target telescope zenith distance [deg]");
            add_pd(out, &n, max_out, PID_B_DISP_PA_DEG, "disp_pa_deg", "Dispersion PA", "deg",
                   CS_PTYPE_FLOAT, -180.0, 180.0, 5.0, "Zenith dispersion azimuth on pupil [deg]");
            if (show_advanced)
            {
                add_enum_pd(out, &n, max_out, PID_B_IMR_MODE, "imr_mode", "IMR Mode", 2,
                            "pupil_track", "field_track", NULL, NULL,
                            "Image rotator mode: pupil_track (ADI) or field_track");
                add_pd(out, &n, max_out, PID_B_PAR_RATE, "parallactic_rate_dps", "PA Rate",
                       "deg/s", CS_PTYPE_FLOAT, -1.0, 1.0, 0.01,
                       "Parallactic angle slew rate in field_track IMR mode");
                add_pd(out, &n, max_out, PID_B_SITE_ALT, "site_alt_m", "Site Altitude", "m",
                       CS_PTYPE_FLOAT, 0.0, 6000.0, 100.0,
                       "Observatory elevation [m] (Maunakea = 4205)");
                add_pd(out, &n, max_out, PID_B_ATM_PRES, "atm_pressure_hpa", "Air Pressure", "hPa",
                       CS_PTYPE_FLOAT, 300.0, 1100.0, 5.0, "Ambient pressure [hPa] (Maunakea=615)");
                add_pd(out, &n, max_out, PID_B_ATM_TEMP, "atm_temp_c", "Air Temp", "C",
                       CS_PTYPE_FLOAT, -30.0, 40.0, 1.0, "Ambient temperature [C] (Maunakea=2)");
                add_pd(out, &n, max_out, PID_B_ATM_RH, "atm_rh_pct", "Rel Humidity", "%",
                       CS_PTYPE_FLOAT, 0.0, 100.0, 5.0, "Ambient relative humidity [%]");
                add_pd(out, &n, max_out, PID_B_ATM_REF_UM, "atm_disp_ref_um", "Disp Ref Lam", "um",
                       CS_PTYPE_FLOAT, 0.38, 2.50, 0.05,
                       "Zero-shift reference wavelength for atmospheric dispersion");
                add_pd(out, &n, max_out, PID_B_CHROM_TURB, "chrom_turb", "Chrom Turb Shear", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Enable multi-wavelength chromatic turbulence shear (Bouguer ray shift)");
                add_pd(out, &n, max_out, PID_B_CHROM_LAMS, "chrom_lambdas", "Chrom Lambdas", "um",
                       CS_PTYPE_STR, 0, 0, 0, "CSV anchor wavelengths [um] for chromatic cube");
                add_enum_pd(out, &n, max_out, PID_B_ATMTURB_FRESNEL, "atmturb_fresnel",
                            "Atm Fresnel", 3, "geom", "splitstep", "rytov", NULL,
                            "Atmospheric diffraction mode (0=geom, 1=split-step, 2=Fourier Rytov)");
                add_pd(out, &n, max_out, PID_B_VIB_ENABLE, "vib_enable", "Vibrations", "",
                       CS_PTYPE_BOOL, 0, 1, 1, "Enable stochastic telescope/bench vibrations");
                add_pd(out, &n, max_out, PID_B_VIB_RMS, "vib_rms_nm", "Vib OPD RMS", "nm",
                       CS_PTYPE_FLOAT, 0.0, 500.0, 5.0, "Total vibration OPD RMS [nm]");
                add_pd(out, &n, max_out, PID_B_VIB_SEED, "vib_seed", "Vib RNG Seed", "",
                       CS_PTYPE_UINT, 1, 999999, 1, "Deterministic vibration PRNG seed");
                add_pd(out, &n, max_out, PID_B_PETAL_ENABLE, "petal_enable", "Thermal Petaling", "",
                       CS_PTYPE_BOOL, 0, 1, 1, "Enable slow thermally induced island petaling");
                add_pd(out, &n, max_out, PID_B_PETAL_RMS, "petal_rms_nm", "Petal OPD RMS", "nm",
                       CS_PTYPE_FLOAT, 0.0, 2000.0, 10.0, "Total thermal petaling OPD RMS [nm]");
                add_pd(out, &n, max_out, PID_B_PETAL_TAU, "petal_tau_s", "Petal Tau", "s",
                       CS_PTYPE_FLOAT, 0.05, 60.0, 0.5, "Thermal petaling timescale [s]");
                add_pd(out, &n, max_out, PID_B_PETAL_SEED, "petal_seed", "Petal RNG Seed", "",
                       CS_PTYPE_UINT, 1, 999999, 1, "Deterministic petaling PRNG seed");
            }
            add_enum_pd(out, &n, max_out, PID_B_WF_UNIT, "wf_unit", "Input WF Unit", 2, "um",
                        "rad", NULL, NULL, "Units of input atmosphere stream (OPD um or rad)");
            add_pd(out, &n, max_out, PID_B_REF_LAMBDA, "ref_lambda", "Phase Ref Lam", "um",
                   CS_PTYPE_FLOAT, 0.30, 3.0, 0.05, "Reference wavelength when wf_unit == rad");
            add_enum_pd(out, &n, max_out, PID_B_BACKEND, "backend", "Compute Backend", 3, "auto",
                        "cpu", "cuda", NULL, "Execution engine (0=auto, 1=CPU, 2=CUDA GPU)");
        }
        else
        {
            add_pd(out, &n, max_out, PID_B_OUT_BEAM, "out_beam", "Entrance Beam", "", CS_PTYPE_STR,
                   0, 0, 0, "Root optical beam name emitted by telescope");
            add_pd(out, &n, max_out, PID_B_IN_WF, "in_wf", "Atm Phase SHM", "shm", CS_PTYPE_STR, 0,
                   0, 0, "Input atmospheric turbulence phase/OPD stream");
            add_pd(out, &n, max_out, PID_B_IN_PUP, "in_pup", "Pupil Amp SHM", "shm", CS_PTYPE_STR,
                   0, 0, 0, "Input anti-aliased pupil amplitude stream");
            add_pd(out, &n, max_out, PID_B_IN_AMP, "in_amp", "Scint Amp SHM", "shm", CS_PTYPE_STR,
                   0, 0, 0, "Optional scintillation amplitude stream");
            add_pd(out, &n, max_out, PID_B_IN_NCPA, "in_ncpa", "Entrance NCPA", "shm", CS_PTYPE_STR,
                   0, 0, 0, "Optional entrance static NCPA OPD map [um]");
        }
        return n;
    }

    const cacaosim_node_cfg_t *nd = &cfg->nodes[sel_item - 1];

    /* Subtab 2: SHM & Beam Wiring + 2D Pupil Registration (shared across node kinds) */
    if (subtab == 2)
    {
        add_pd(out, &n, max_out, PID_N_ID, "id", "Element ID", "", CS_PTYPE_ID, 0, 0, 0,
               "Unique section identifier [<type>.<id>]");
        add_pd(out, &n, max_out, PID_N_IN_BEAM, "in", "Input Beam [w]", "beam", CS_PTYPE_BEAM, 0, 0,
               0, "Upstream optical beam (press Enter or 'w' to pick)");

        if (nd->kind == CACAOSIM_NODE_DM)
        {
            add_pd(out, &n, max_out, PID_N_OUT_BEAM, "out", "Output Beam", "beam", CS_PTYPE_STR, 0,
                   0, 0, "Downstream reflected optical beam name");
            add_pd(out, &n, max_out, PID_N_IN_CMD, "in_cmd", "Command SHM", "shm", CS_PTYPE_STR, 0,
                   0, 0, "Actuator command input SHM stream [um]");
            add_pd(out, &n, max_out, PID_N_OUT_OPD, "out_opd", "Surface OPD SHM", "shm",
                   CS_PTYPE_STR, 0, 0, 0, "Optional output 2D DM surface OPD stream");
            add_pd(out, &n, max_out, PID_N_IN_FLAT, "in_flat", "Flat Offset SHM", "shm",
                   CS_PTYPE_STR, 0, 0, 0, "Optional static flat command offset stream");
        }
        else if (nd->kind == CACAOSIM_NODE_SPLITTER)
        {
            add_pd(out, &n, max_out, PID_N_OUT_REFL, "out_refl", "Reflected Beam", "beam",
                   CS_PTYPE_STR, 0, 0, 0, "Reflected arm optical beam name");
            add_pd(out, &n, max_out, PID_N_OUT_TRANS, "out_trans", "Transmitted Beam", "beam",
                   CS_PTYPE_STR, 0, 0, 0, "Transmitted arm optical beam name");
            add_pd(out, &n, max_out, PID_BS_NCPA_REFL, "ncpa_refl", "Refl NCPA SHM", "shm",
                   CS_PTYPE_STR, 0, 0, 0, "Optional reflected arm static NCPA stream");
            add_pd(out, &n, max_out, PID_BS_NCPA_TRANS, "ncpa_trans", "Trans NCPA SHM", "shm",
                   CS_PTYPE_STR, 0, 0, 0, "Optional transmitted arm static NCPA stream");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_BS_PUP_REFL, "pup_refl", "Refl Pupil SHM", "shm",
                       CS_PTYPE_STR, 0, 0, 0, "Optional reflected arm pupil mask SHM stream");
                add_pd(out, &n, max_out, PID_BS_PUP_TRANS, "pup_trans", "Trans Pupil SHM", "shm",
                       CS_PTYPE_STR, 0, 0, 0, "Optional transmitted arm pupil mask SHM stream");
                add_pd(out, &n, max_out, PID_BS_REFL_DX, "refl_dx", "Refl Shift X", "px",
                       CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Reflected-arm lateral X shift [px]");
                add_pd(out, &n, max_out, PID_BS_REFL_DY, "refl_dy", "Refl Shift Y", "px",
                       CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Reflected-arm lateral Y shift [px]");
                add_pd(out, &n, max_out, PID_BS_REFL_ROT, "refl_rot", "Refl Rotation", "deg",
                       CS_PTYPE_FLOAT, -180.0, 180.0, 1.0, "Reflected-arm pupil clocking [deg]");
                add_pd(out, &n, max_out, PID_BS_REFL_SCALE, "refl_scale", "Refl Mag Scale", "x",
                       CS_PTYPE_FLOAT, 0.50, 1.50, 0.01, "Reflected-arm radial magnification");
                add_pd(out, &n, max_out, PID_BS_TRANS_DX, "trans_dx", "Trans Shift X", "px",
                       CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Transmitted-arm lateral X shift [px]");
                add_pd(out, &n, max_out, PID_BS_TRANS_DY, "trans_dy", "Trans Shift Y", "px",
                       CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Transmitted-arm lateral Y shift [px]");
                add_pd(out, &n, max_out, PID_BS_TRANS_ROT, "trans_rot", "Trans Rotation", "deg",
                       CS_PTYPE_FLOAT, -180.0, 180.0, 1.0, "Transmitted-arm pupil clocking [deg]");
                add_pd(out, &n, max_out, PID_BS_TRANS_SCALE, "trans_scale", "Trans Mag Scale", "x",
                       CS_PTYPE_FLOAT, 0.50, 1.50, 0.01, "Transmitted-arm radial magnification");
            }
        }
        else if (nd->kind == CACAOSIM_NODE_CORO)
        {
            add_pd(out, &n, max_out, PID_N_OUT_BEAM, "out", "Post-Lyot Beam", "beam", CS_PTYPE_STR,
                   0, 0, 0, "Post-Lyot coronagraphic output beam");
            add_pd(out, &n, max_out, PID_N_OUT_LOWFS, "out_lowfs", "LOWFS Pickoff", "beam",
                   CS_PTYPE_STR, 0, 0, 0, "Reflected FPM or Lyot stop pickoff beam for LOWFS");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_CO_OUT_PRE_LYOT, "out_pre_lyot", "Pre-Lyot SHM",
                       "shm", CS_PTYPE_STR, 0, 0, 0,
                       "Optional pre-Lyot pupil intensity telemetry SHM");
                add_pd(out, &n, max_out, PID_CO_OUT_PRE_LYOT_LONG, "out_pre_lyot_long",
                       "Pre-Lyot Avg", "shm", CS_PTYPE_STR, 0, 0, 0,
                       "Optional cumulative pre-Lyot pupil average SHM");
            }
            add_pd(out, &n, max_out, PID_CO_IN_PUP_AMP, "in_pup_amp", "Pupil Amp Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D pupil apodizer amplitude (FITS or SHM)");
            add_pd(out, &n, max_out, PID_CO_IN_PUP_PHA, "in_pup_pha", "Pupil Pha Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D pupil apodizer phase/OPD (FITS or SHM)");
            add_pd(out, &n, max_out, PID_CO_IN_FPM_AMP, "in_fpm_amp", "Focal Amp Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D focal mask amplitude (FITS or SHM)");
            add_pd(out, &n, max_out, PID_CO_IN_FPM_PHA, "in_fpm_pha", "Focal Pha Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D focal mask phase/OPD (FITS or SHM)");
            add_pd(out, &n, max_out, PID_N_IN_LYOT, "in_lyot", "Lyot Amp Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D Lyot stop amplitude (FITS or SHM)");
            add_pd(out, &n, max_out, PID_CO_IN_LYOT_PHA, "in_lyot_pha", "Lyot Pha Mask", "mask",
                   CS_PTYPE_STR, 0, 0, 0, "Custom 2D/3D Lyot stop phase/OPD (FITS or SHM)");
        }
        else if (nd->kind == CACAOSIM_NODE_WFE)
        {
            add_pd(out, &n, max_out, PID_N_OUT_BEAM, "out", "Output Beam", "beam", CS_PTYPE_STR, 0,
                   0, 0, "Downstream optical beam with static WFE applied");
            add_pd(out, &n, max_out, PID_N_IN_WFE, "in_wfe", "Static WFE SHM", "m", CS_PTYPE_STR, 0,
                   0, 0, "Input 2D static wavefront error OPD stream [meter]");
        }
        else if (nd->kind == CACAOSIM_NODE_ADC)
        {
            add_pd(out, &n, max_out, PID_N_OUT_BEAM, "out", "Output Beam", "beam", CS_PTYPE_STR, 0,
                   0, 0, "Downstream optical beam with ADC dispersion applied");
            add_pd(out, &n, max_out, PID_N_IN_CMD, "in_cmd", "ADC Cmd SHM", "shm", CS_PTYPE_STR, 0,
                   0, 0, "Optional [2x1] float32 SHM prism command/trim stream");
            add_pd(out, &n, max_out, PID_N_OUT_STATE, "out_state", "ADC State SHM", "shm",
                   CS_PTYPE_STR, 0, 0, 0, "Optional [10x1] float32 SHM live ADC telemetry stream");
        }
        else if (nd->kind == CACAOSIM_NODE_OPTIC)
        {
            add_pd(out, &n, max_out, PID_N_OUT_BEAM, "out", "Output Beam", "beam", CS_PTYPE_STR, 0,
                   0, 0, "Downstream optical beam with transmissive optic dispersion/WFE applied");
        }
        else
        {
            add_pd(out, &n, max_out, PID_N_OUT_CAM, "out_cam", "Camera SHM", "shm", CS_PTYPE_STR, 0,
                   0, 0, "Output detector frame SHM stream name");
            if (nd->kind == CACAOSIM_NODE_FPCAM)
            {
                add_pd(out, &n, max_out, PID_N_OUT_LONG, "out_long", "Long-Exp SHM", "shm",
                       CS_PTYPE_STR, 0, 0, 0, "Cumulative long-exposure PSF stream");
            }
            add_pd(out, &n, max_out, PID_N_IN_NCPA, "in_ncpa", "Arm NCPA SHM", "shm", CS_PTYPE_STR,
                   0, 0, 0, "Optional sensor-arm static NCPA OPD stream");
        }

        /* Splitters carry per-arm registration; all single-input elements share 2D reg fields */
        if (nd->kind != CACAOSIM_NODE_SPLITTER)
        {
            add_pd(out, &n, max_out, PID_N_SHIFT_X, "shift_x", "Pupil Shift X", "px",
                   CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Lateral X misregistration [pupil pixels]");
            add_pd(out, &n, max_out, PID_N_SHIFT_Y, "shift_y", "Pupil Shift Y", "px",
                   CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Lateral Y misregistration [pupil pixels]");
            add_pd(out, &n, max_out, PID_N_ROT_DEG, "rot_deg", "Pupil Rotation", "deg",
                   CS_PTYPE_FLOAT, -180.0, 180.0, 1.0, "In-plane pupil clocking angle [degrees]");
            add_pd(out, &n, max_out, PID_N_MAG_SCALE, "mag_scale", "Magnification", "x",
                   CS_PTYPE_FLOAT, 0.50, 1.50, 0.01, "Radial pupil magnification factor");
        }
        return n;
    }

    /* Node-specific Subtab 0 (1:OPTICS) and Subtab 1 (2:DYN/DET) */
    if (nd->kind == CACAOSIM_NODE_DM)
    {
        if (subtab == 0)
        {
            add_enum_pd(out, &n, max_out, PID_DM_MODE, "dm_mode", "Mirror Type", 2, "Zonal DM",
                        "2-Axis TTM", NULL, NULL, "0 = Zonal actuator grid, 1 = Tip-Tilt mirror");
            /* Zonal actuator grid dimensions & Gaussian coupling apply only when dm_mode == 0 */
            if (nd->dm.dm_mode == 0)
            {
                add_pd(out, &n, max_out, PID_DM_NACT_X, "nact_x", "Actuators X", "act",
                       CS_PTYPE_UINT, 2, 128, 2, "Actuator count along X across pupil");
                add_pd(out, &n, max_out, PID_DM_NACT_Y, "nact_y", "Actuators Y", "act",
                       CS_PTYPE_UINT, 2, 128, 2, "Actuator count along Y across pupil");
                if (show_advanced)
                {
                    add_pd(out, &n, max_out, PID_DM_DIAM, "dm_diam", "Active DM Diam", "act",
                           CS_PTYPE_FLOAT, 0.0, 128.0, 1.0,
                           "Pupil diameter in actuator pitches (0 = auto nact_x - 2)");
                }
                add_pd(out, &n, max_out, PID_DM_IF_COUPLING, "if_coupling", "IF Coupling", "",
                       CS_PTYPE_FLOAT, 0.02, 0.60, 0.02, "Gaussian inter-actuator coupling");
            }
            add_pd(out, &n, max_out, PID_DM_MAX_STROKE, "max_stroke", "Max Stroke", "um",
                   CS_PTYPE_FLOAT, 0.1, 100.0, 0.5, "Symmetric mechanical stroke clip [+/- um]");
            add_pd(out, &n, max_out, PID_DM_REFL_SCALE, "refl_scale", "OPD/Surf Scale", "x",
                   CS_PTYPE_FLOAT, 1.0, 4.0, 0.1, "OPD per surface displacement (2.0 = normal)");
            add_pd(out, &n, max_out, PID_N_TPUT, "tput", "Reflectivity", "", CS_PTYPE_FLOAT, 0.05,
                   1.0, 0.01, "Mirror optical intensity reflectivity [0..1]");
        }
        else
        {
            add_enum_pd(out, &n, max_out, PID_DM_DYN_MODE, "dyn_mode", "Servo Dynamics", 4,
                        "instant", "rc", "osc", "plate",
                        "Discrete actuator temporal & coupled plate dynamics");
            add_pd(out, &n, max_out, PID_DM_TAU_US, "tau_us", "RC Time Const", "us", CS_PTYPE_FLOAT,
                   0.0, 20000.0, 20.0, "1st-order RC settling time constant [microseconds]");
            add_pd(out, &n, max_out, PID_DM_F0_HZ, "f0_hz", "Resonance f0", "Hz", CS_PTYPE_FLOAT,
                   50.0, 50000.0, 250.0, "Natural resonance frequency [Hz] (mode 2 & 3)");
            add_pd(out, &n, max_out, PID_DM_ZETA, "zeta", "Damping Ratio", "", CS_PTYPE_FLOAT, 0.05,
                   2.0, 0.05, "2nd-order damping ratio (0.7 = critically damped)");
            if (nd->dm.dyn_mode == 3)
            {
                add_pd(out, &n, max_out, PID_DM_PITCH_MM, "act_pitch_mm", "Act Pitch", "mm",
                       CS_PTYPE_FLOAT, 0.1, 20.0, 0.1, "Physical actuator spacing [mm]");
                add_pd(out, &n, max_out, PID_DM_WAVE_C, "wave_c", "Wave Speed", "m/s",
                       CS_PTYPE_FLOAT, 0.0, 200.0, 1.0, "Membrane wave speed c_m [m/s]");
                add_pd(out, &n, max_out, PID_DM_BEND_BETA, "bend_beta", "Plate Beta", "m2/s",
                       CS_PTYPE_FLOAT, 0.0, 0.5, 0.002, "Flexural dispersion beta [m^2/s]");
                add_pd(out, &n, max_out, PID_DM_DAMP_G0, "damp_g0", "Visc Damp g0", "1/s",
                       CS_PTYPE_FLOAT, 1.0, 5000.0, 10.0, "Viscous modal decay rate [1/s]");
                add_pd(out, &n, max_out, PID_DM_DAMP_G2, "damp_g2", "KV Damp g2", "",
                       CS_PTYPE_FLOAT, 0.0, 500.0, 2.0, "Kelvin-Voigt Laplacian damping");
                add_enum_pd(out, &n, max_out, PID_DM_PLATE_DRIVE, "plate_drive", "Plate Drive", 2,
                            "disp", "force", NULL, NULL, "Displacement-calibrated or force drive");
                add_enum_pd(out, &n, max_out, PID_DM_RIM_BC, "rim_bc", "Rim Boundary", 2,
                            "clamped", "free", NULL, NULL, "Circular rim boundary condition");
            }
            add_pd(out, &n, max_out, PID_DM_DELAY, "delay_frames", "Frame Delay", "fr",
                   CS_PTYPE_FLOAT, 0.0, 7.0, 0.25, "Fractional master-clock latency [frames]");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_DM_DELAY_US, "delay_us", "Physical Delay", "us",
                       CS_PTYPE_FLOAT, 0.0, 100000.0, 25.0,
                       "Physical transport delay [us] (>0 overrides delay_frames)");
                add_pd(out, &n, max_out, PID_DM_ZOH_MEAN, "zoh_mean", "ZOH Sub-Avg", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Integrate ZOH exposure average across tick (fused)");
            }
            add_pd(out, &n, max_out, PID_DM_DAC_BITS, "dac_bits", "DAC Resolution", "bits",
                   CS_PTYPE_INT, 0, 24, 2, "Drive electronics quantization bits (0 = float)");
            add_pd(out, &n, max_out, PID_DM_NONLIN, "nonlin_quad", "Quad Nonlin", "",
                   CS_PTYPE_FLOAT, -0.5, 0.5, 0.01, "Quadratic electrostrictive nonlinearity");
        }
        return n;
    }

    if (nd->kind == CACAOSIM_NODE_SPLITTER)
    {
        if (subtab == 0)
        {
            add_enum_pd(out, &n, max_out, PID_BS_MODE, "mode", "Splitter Mode", 4, "gray",
                        "dichroic_lp", "dichroic_sp", "dichroic_bp",
                        "gray, longpass (refl<cut), shortpass (refl>cut), or band-reflect");
            /* Expose gray R/T ratios vs wavelength cutoff/bandwidth depending on splitter mode */
            if (nd->split.mode == CACAOSIM_SPLIT_GRAY)
            {
                add_pd(out, &n, max_out, PID_BS_R_GRAY, "r_gray", "Reflectance R", "",
                       CS_PTYPE_FLOAT, 0.0, 1.0, 0.05, "Achromatic reflected power fraction");
                add_pd(out, &n, max_out, PID_BS_T_GRAY, "t_gray", "Transmittance T", "",
                       CS_PTYPE_FLOAT, 0.0, 1.0, 0.05, "Achromatic transmitted power fraction");
            }
            else
            {
                add_pd(out, &n, max_out, PID_BS_LAMBDA_CUT, "lambda_cut", "Cut/Center Lam", "um",
                       CS_PTYPE_FLOAT, 0.42, 2.35, 0.05, "Dichroic cutoff or band center [um]");
                if (nd->split.mode == CACAOSIM_SPLIT_DICHROIC_BP)
                {
                    add_pd(out, &n, max_out, PID_BS_BAND_WIDTH, "band_width", "Refl Bandwidth",
                           "um", CS_PTYPE_FLOAT, 0.05, 1.20, 0.05,
                           "Reflected notch full width [um]");
                }
                add_pd(out, &n, max_out, PID_BS_ROLL_UM, "roll_um", "Edge Roll-Off", "um",
                       CS_PTYPE_FLOAT, 0.005, 0.25, 0.01, "Dichroic transition edge width [um]");
            }
        }
        else
        {
            add_pd(out, &n, max_out, PID_BS_EFF_REFL, "eff_refl", "Refl Coating Eff", "",
                   CS_PTYPE_FLOAT, 0.05, 1.0, 0.02, "Peak efficiency in reflected passband");
            add_pd(out, &n, max_out, PID_BS_EFF_TRANS, "eff_trans", "Trans Coating Eff", "",
                   CS_PTYPE_FLOAT, 0.05, 1.0, 0.02, "Peak efficiency in transmitted passband");
        }
        return n;
    }

    if (nd->kind == CACAOSIM_NODE_CORO)
    {
        if (subtab == 0)
        {
            static const char *const k_coro_modes[7] = {
                "lyot_spot", "phase_dimple", "vortex", "4qpm", "custom_mft", "custom_fft",
                "cone_pedestal"
            };
            add_enum_list_pd(out, &n, max_out, PID_CO_MODE, "mode", "FPM Architecture", 7,
                             k_coro_modes,
                             "Analytic or custom FITS/SHM focal/pupil mask propagation");
            add_pd(out, &n, max_out, PID_CO_LAMBDA, "lambda_um", "Design Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Coronagraph reference wavelength [um]");
            add_pd(out, &n, max_out, PID_CO_BW_FRAC, "bw_frac", "Bandwidth dL/L", "",
                   CS_PTYPE_FLOAT, 0.0, 0.60, 0.02, "Polychromatic fractional bandwidth dLambda/L");
            add_pd(out, &n, max_out, PID_CO_NLAMBDA, "nlambda", "Spectral Slices", "ch",
                   CS_PTYPE_INT, 0, 32, 1,
                   "Polychromatic slices (0 = auto -> 2 if bw_frac > 0, or 3D mask)");
            add_enum_pd(out, &n, max_out, PID_CO_PHA_UNIT, "pha_unit", "Mask Phase Unit", 2, "rad",
                        "um", NULL, NULL, "Unit of custom phase masks: 0 = radians, 1 = OPD [um]");
            /* Tailor focal-mask geometry rows to active analytic/vortex/MFT/FFT propagator */
            if (nd->coro.mode <= CACAOSIM_CORO_PHASE_DIMPLE)
            {
                add_pd(out, &n, max_out, PID_CO_FPM_RAD, "fpm_rad_ld", "FPM Radius", "l/D",
                       CS_PTYPE_FLOAT, 0.5, 12.0, 0.25, "Focal mask radius [lambda/D]");
                add_pd(out, &n, max_out, PID_CO_FPM_AMP, "fpm_amp", "Core Amp Trans", "",
                       CS_PTYPE_FLOAT, 0.0, 1.0, 0.05, "Inner core field amplitude transmission");
                if (nd->coro.mode == CACAOSIM_CORO_PHASE_DIMPLE)
                {
                    add_pd(out, &n, max_out, PID_CO_FPM_PHASE, "fpm_phase", "Core Phase", "rad",
                           CS_PTYPE_FLOAT, 0.0, 6.2832, 0.157, "Phase shift inside dimple [rad]");
                }
                if (show_advanced)
                {
                    add_pd(out, &n, max_out, PID_CO_NMFT, "n_mft", "FPM MFT Grid", "px",
                           CS_PTYPE_UINT, 16, 256, 8,
                           "Babinet Matrix-DFT sampling points across analytic FPM");
                }
            }
            else if (nd->coro.mode == CACAOSIM_CORO_VORTEX)
            {
                add_pd(out, &n, max_out, PID_CO_VORTEX_Q, "vortex_charge", "Vortex Charge", "l",
                       CS_PTYPE_INT, 2, 8, 2, "Topological charge l (even integer: 2, 4, 6)");
                add_pd(out, &n, max_out, PID_CO_PAD_FACTOR, "pad_factor", "FFT Pad Factor", "x",
                       CS_PTYPE_UINT, 2, 8, 1, "Zero-padded focal FFT oversampling factor");
            }
            else if (nd->coro.mode == CACAOSIM_CORO_CUSTOM_MFT)
            {
                add_pd(out, &n, max_out, PID_CO_FPM_PIXSCALE, "fpm_pixscale", "FPM Sampling",
                       "px/(l/D)", CS_PTYPE_FLOAT, 0.5, 64.0, 0.5,
                       "Custom MFT focal mask pixels per lambda_0/D");
            }
            else if (nd->coro.mode == CACAOSIM_CORO_CONE_PEDESTAL)
            {
                static const char *const k_fpm_presets[5] = {
                    "custom", "scexao_ips_170", "scexao_ips_200", "scexao_ips_240",
                    "scexao_ips_290"
                };
                add_enum_list_pd(out, &n, max_out, PID_CO_FPM_PRESET, "fpm_preset",
                                 "SCExAO FPM Preset", 5, k_fpm_presets,
                                 "SCExAO Nanoscribe IP-S cone-on-pedestal mask preset");
                add_pd(out, &n, max_out, PID_CO_FPM_MAT, "fpm_mat", "FPM Material", "",
                       CS_PTYPE_STR, 0, 0, 0,
                       "Transparent polymer/glass material (default: IP-S)");
                add_pd(out, &n, max_out, PID_CO_FPM_FNUM, "fpm_f_num", "Focal F/#", "",
                       CS_PTYPE_FLOAT, 4.0, 100.0, 0.5,
                       "Focal-plane beam f-number (28.33 for SCExAO)");
                add_pd(out, &n, max_out, PID_CO_FPM_DIAM, "fpm_diam_um", "Mask Diameter", "um",
                       CS_PTYPE_FLOAT, 10.0, 2000.0, 10.0,
                       "Cone-on-pedestal physical diameter D [um]");
                add_pd(out, &n, max_out, PID_CO_FPM_CONEH, "fpm_cone_h_um", "Cone Height", "um",
                       CS_PTYPE_FLOAT, 0.0, 100.0, 0.25, "Cone height h_cone [um] above pedestal");
                add_pd(out, &n, max_out, PID_CO_FPM_PEDH, "fpm_ped_h_um", "Pedestal Height", "um",
                       CS_PTYPE_FLOAT, 0.0, 100.0, 0.5, "Cylinder pedestal height h_ped [um]");
                if (show_advanced)
                {
                    add_pd(out, &n, max_out, PID_CO_FPM_APEX, "fpm_apex_rad_um", "Apex Radius",
                           "um", CS_PTYPE_FLOAT, 0.0, 20.0, 0.25, "Rounded apex tip radius [um]");
                    add_pd(out, &n, max_out, PID_CO_FPM_ROUGH, "fpm_rough_nm", "Roughness RMS",
                           "nm", CS_PTYPE_FLOAT, 0.0, 100.0, 0.5,
                           "Surface height roughness [nm RMS]");
                    add_pd(out, &n, max_out, PID_CO_FPM_ROUGH_SEED, "fpm_rough_seed",
                           "Roughness Seed", "", CS_PTYPE_UINT, 0, 9999999, 1,
                           "Deterministic PRNG seed for FPM roughness (0 = default)");
                    add_pd(out, &n, max_out, PID_CO_NMFT, "n_mft", "FPM MFT Grid", "px",
                           CS_PTYPE_UINT, 16, 256, 8,
                           "Babinet Matrix-DFT sampling points across cone FPM");
                }
            }
            else
            {
                add_pd(out, &n, max_out, PID_CO_PAD_FACTOR, "pad_factor", "FFT Pad Factor", "x",
                       CS_PTYPE_UINT, 2, 8, 1, "Zero-padded focal FFT oversampling factor");
            }
        }
        else
        {
            add_pd(out, &n, max_out, PID_CO_LYOT_OUTER, "lyot_outer", "Lyot Outer Stop", "D",
                   CS_PTYPE_FLOAT, 0.50, 1.0, 0.02, "Lyot stop outer diameter ratio vs pupil");
            add_pd(out, &n, max_out, PID_CO_LYOT_OBS, "lyot_obs", "Lyot Inner Obs", "D",
                   CS_PTYPE_FLOAT, 0.0, 0.80, 0.02, "Lyot stop central obstruction ratio");
            add_pd(out, &n, max_out, PID_CO_LYOT_NSP, "lyot_nspider", "Lyot Spiders", "",
                   CS_PTYPE_INT, 0, 12, 1, "Lyot spider mask vane count");
            add_pd(out, &n, max_out, PID_CO_LYOT_SPW, "lyot_spider_w", "Lyot Spider W", "D",
                   CS_PTYPE_FLOAT, 0.0, 0.15, 0.005, "Lyot spider vane width fraction");
            add_pd(out, &n, max_out, PID_CO_LYOT_SPDEG, "lyot_spider_deg", "Lyot Spid Ang", "deg",
                   CS_PTYPE_FLOAT, 0.0, 180.0, 5.0, "Lyot spider orientation angle [deg]");
            add_pd(out, &n, max_out, PID_CO_LYOT_SPOFF, "lyot_spider_offset", "Lyot Spid Off",
                   "D", CS_PTYPE_FLOAT, 0.0, 0.45, 0.005,
                   "Lyot V-spider X-vertex offset fraction of pup_diam");
            add_enum_pd(out, &n, max_out, PID_CO_LOWFS_MODE, "lowfs_mode", "LOWFS Pickoff", 2,
                        "fpm_refl", "lyot_refl", NULL, NULL,
                        "0 = FPM-absorbed light reflected, 1 = Reflective Lyot stop");
            add_pd(out, &n, max_out, PID_CO_LOWFS_PUP, "lowfs_pup_diam", "LOWFS Stop Ap",
                   "D_pup", CS_PTYPE_FLOAT, 0.05, 6.0, 0.05,
                   "LOWFS stop outer diameter [D_pup] (2.222 = 20mm mirror on 9mm pupil)");
            add_pd(out, &n, max_out, PID_CO_LOWFS_REFL, "lowfs_refl", "LOWFS Pickoff R", "",
                   CS_PTYPE_FLOAT, 0.0, 1.0, 0.05,
                   "Amplitude reflectivity into LOWFS pickoff arm");
            add_pd(out, &n, max_out, PID_N_TPUT, "tput", "Relay Tput", "", CS_PTYPE_FLOAT, 0.05,
                   1.0, 0.02, "Coronagraph relay optical throughput");
        }
        return n;
    }

    if (nd->kind == CACAOSIM_NODE_WFE)
    {
        if (subtab == 0)
        {
            add_pd(out, &n, max_out, PID_N_IN_WFE, "in_wfe", "Static WFE SHM", "m", CS_PTYPE_STR, 0,
                   0, 0, "2D static wavefront error stream in unit of OPD [meter]");
            add_pd(out, &n, max_out, PID_WFE_RMS_NM, "rms_nm", "Init Pupil RMS", "nm",
                   CS_PTYPE_FLOAT, 0.0, 5000.0, 5.0,
                   "Target pupil-weighted RMS OPD when initializing map [nm]");
            add_pd(out, &n, max_out, PID_WFE_DEFOCUS_NM, "defocus_nm", "Z4 Defocus RMS", "nm",
                   CS_PTYPE_FLOAT, -5000.0, 5000.0, 10.0,
                   "Additive smooth Zernike Z4 defocus RMS across grid [nm]");
            add_pd(out, &n, max_out, PID_WFE_ALPHA, "psd_alpha", "PSD Slope Alpha", "",
                   CS_PTYPE_FLOAT, 0.5, 4.0, 0.1,
                   "Spatial amplitude power-law exponent k^-alpha");
            add_pd(out, &n, max_out, PID_WFE_GAIN, "wfe_gain", "OPD Scale Gain", "x",
                   CS_PTYPE_FLOAT, -10.0, 10.0, 0.05,
                   "Dimensionless multiplier on input [meter] OPD map");
            add_pd(out, &n, max_out, PID_WFE_SEED, "wfe_seed", "Random Seed", "", CS_PTYPE_UINT, 1,
                   9999999, 1, "Deterministic seed for map synthesis");
            add_pd(out, &n, max_out, PID_N_TPUT, "tput", "Throughput", "", CS_PTYPE_FLOAT, 0.05,
                   1.0, 0.01, "Optical intensity transmission factor [0..1]");
        }
        else
        {
            add_pd(out, &n, max_out, PID_N_SHIFT_X, "shift_x", "Pupil Shift X", "px",
                   CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Lateral X misregistration [pupil pixels]");
            add_pd(out, &n, max_out, PID_N_SHIFT_Y, "shift_y", "Pupil Shift Y", "px",
                   CS_PTYPE_FLOAT, -32.0, 32.0, 0.25, "Lateral Y misregistration [pupil pixels]");
            add_pd(out, &n, max_out, PID_N_ROT_DEG, "rot_deg", "Pupil Rotation", "deg",
                   CS_PTYPE_FLOAT, -180.0, 180.0, 1.0, "In-plane pupil clocking angle [degrees]");
            add_pd(out, &n, max_out, PID_N_MAG_SCALE, "mag_scale", "Magnification", "x",
                   CS_PTYPE_FLOAT, 0.50, 1.50, 0.01, "Radial pupil magnification factor");
        }
        return n;
    }

    if (nd->kind == CACAOSIM_NODE_ADC)
    {
        if (subtab == 0)
        {
            static const char *const presets[4] = { "ao188", "ao188_nominal", "snell_doublet",
                                                    "ao188_zemax" };
            static const char *const modes[5]   = { "retracted", "manual", "lut", "shm",
                                                    "lut_plus_shm" };
            static const char *const bands[8]   = { "whole", "H", "J", "z",
                                                    "K'",    "K", "vis", "custom" };
            add_enum_list_pd(out, &n, max_out, PID_ADC_PRESET, "preset", "ADC Preset", 4, presets,
                             "ao188 (Table 11), ao188_nominal (Table 10), snell_doublet, or "
                             "ao188_zemax");
            add_enum_list_pd(out, &n, max_out, PID_ADC_MODE, "mode", "Control Mode", 5, modes,
                             "retracted, manual, lut, shm, or lut_plus_shm");
            add_enum_list_pd(out, &n, max_out, PID_ADC_OPT_BAND, "opt_band", "LUT Band", 8, bands,
                             "LUT optimization passband (Egner Table 11)");
            if (nd->adc.opt_band == CACAOSIM_ADC_OPT_CUSTOM)
            {
                add_pd(out, &n, max_out, PID_ADC_OPT_LAM1, "opt_lam1_um", "Band Lam Min", "um",
                       CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Custom LUT lower wavelength [um]");
                add_pd(out, &n, max_out, PID_ADC_OPT_LAM2, "opt_lam2_um", "Band Lam Max", "um",
                       CS_PTYPE_FLOAT, 0.40, 2.50, 0.05, "Custom LUT upper wavelength [um]");
            }
            add_pd(out, &n, max_out, PID_ADC_ANG1, "angle1_deg", "Manual Angle 1", "deg",
                   CS_PTYPE_FLOAT, -360.0, 360.0, 2.0, "Manual prism #1 angle [deg]");
            add_pd(out, &n, max_out, PID_ADC_ANG2, "angle2_deg", "Manual Angle 2", "deg",
                   CS_PTYPE_FLOAT, -360.0, 360.0, 2.0, "Manual prism #2 angle [deg]");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_ADC_MAN_USE_PSI, "manual_use_psi", "Manual Use Psi",
                       "", CS_PTYPE_BOOL, 0, 1, 1, "Command Egner psi instead of angle1/2");
                add_pd(out, &n, max_out, PID_ADC_MAN_PSI, "manual_psi_deg", "Manual Psi", "deg",
                       CS_PTYPE_FLOAT, -90.0, 90.0, 1.0, "Manual Egner dispersion angle psi [deg]");
            }
        }
        else
        {
            add_pd(out, &n, max_out, PID_ADC_LUT_SC_ERR, "lut_scale_err", "LUT Scale Err", "",
                   CS_PTYPE_FLOAT, -0.50, 0.50, 0.02, "Fractional LUT dispersion gain error");
            add_pd(out, &n, max_out, PID_ADC_LUT_PA_ERR, "lut_pa_err_deg", "LUT PA Error", "deg",
                   CS_PTYPE_FLOAT, -90.0, 90.0, 1.0, "Static LUT PA alignment error [deg]");
            add_pd(out, &n, max_out, PID_ADC_IDEAL_MECH, "ideal_mech", "Ideal Stages", "",
                   CS_PTYPE_BOOL, 0, 1, 1, "1=ideal; 0=Table 29 step/slew/backlash");
            add_pd(out, &n, max_out, PID_ADC_TPUT_EN, "tput_enable", "Apply Tput", "",
                   CS_PTYPE_BOOL, 0, 1, 1, "Apply AR-coated prism spectral throughput");
            add_pd(out, &n, max_out, PID_ADC_TPUT_BASE, "tput_base", "Mid-Band Tput", "",
                   CS_PTYPE_FLOAT, 0.05, 1.0, 0.01, "Mid-band optical transmission when deployed");
        }
        return n;
    }

    if (nd->kind == CACAOSIM_NODE_OPTIC)
    {
        if (subtab == 0)
        {
            static const char *const presets[9] = {
                "custom",          "ao188_hwp",     "ao188_bs_scexao",
                "ao188_bs_ircs",   "ao188_bs_ltao", "ltao_pickoff_comp",
                "nirwfs_v2",       "scexao_dm_window", "scexao_vis_ir_dichro"
            };
            add_pd(out, &n, max_out, PID_OPT_ENABLED, "enabled", "In Beam", "", CS_PTYPE_BOOL, 0,
                   1, 1, "1 = optic inserted in beam; 0 = retracted/bypass");
            add_enum_list_pd(out, &n, max_out, PID_OPT_PRESET, "preset", "Optic Preset", 9,
                             presets, "Built-in Subaru AO188/LTAO/SCExAO transmissive preset");
            add_pd(out, &n, max_out, PID_OPT_MAT1, "mat1", "Material 1", "", CS_PTYPE_STR, 0, 0, 0,
                   "Primary slab material (SiO2, Quartz, MgF2, CaF2, BaF2, ...)");
            add_pd(out, &n, max_out, PID_OPT_THICK1, "thick1_mm", "Thickness 1", "mm",
                   CS_PTYPE_FLOAT, 0.0, 100.0, 0.5, "Primary slab center thickness [mm]");
            add_pd(out, &n, max_out, PID_OPT_AOI1, "aoi1_deg", "Incidence AOI 1", "deg",
                   CS_PTYPE_FLOAT, 0.0, 75.0, 1.0, "Primary slab chief-ray incidence angle [deg]");
            add_pd(out, &n, max_out, PID_OPT_FNUM, "f_num", "Beam f-Number", "", CS_PTYPE_FLOAT,
                   -50.0, 50.0, 0.5, ">0 converging, <0 diverging, 0 collimated");
            add_pd(out, &n, max_out, PID_OPT_REFLAM, "ref_lam_um", "Ref Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Alignment / boresight reference lambda [um]");
            add_pd(out, &n, max_out, PID_OPT_SUBREF, "subtract_ref", "Chromatic Only", "",
                   CS_PTYPE_BOOL, 0, 1, 1, "1 = subtract Z(ref_lam); 0 = static + chromatic WFE");
        }
        else
        {
            add_pd(out, &n, max_out, PID_OPT_AZIM1, "azim1_deg", "Tilt Azimuth 1", "deg",
                   CS_PTYPE_FLOAT, -180.0, 180.0, 5.0, "Primary slab tilt azimuth [deg]");
            add_pd(out, &n, max_out, PID_OPT_WEDGE1, "wedge1_deg", "Wedge Angle 1", "deg",
                   CS_PTYPE_FLOAT, -10.0, 10.0, 0.05, "Primary slab back-face wedge angle [deg]");
            add_pd(out, &n, max_out, PID_OPT_NPASS, "n_pass", "Passes", "", CS_PTYPE_INT, 1, 2, 1,
                   "1 = single-pass plate, 2 = double-pass DM window");
            add_pd(out, &n, max_out, PID_OPT_BDIAM, "beam_diam_mm", "Beam Diam", "mm",
                   CS_PTYPE_FLOAT, 1.0, 200.0, 1.0, "Collimated beam diameter [mm]");
            add_pd(out, &n, max_out, PID_OPT_TPUT, "tput", "Throughput", "", CS_PTYPE_FLOAT, 0.05,
                   1.0, 0.01, "Optical intensity transmission factor when enabled");
        }
        return n;
    }

    /* Wavefront & Focal-Plane Sensors: Subtab 0 = Diffractive Optics, Subtab 1 = Readout/Flux */
    if (subtab == 0)
    {
        if (nd->kind == CACAOSIM_NODE_PYRWFS)
        {
            add_pd(out, &n, max_out, PID_S_NCAM, "ncam", "Detector Size", "px", CS_PTYPE_UINT, 16,
                   512, 16, "Square WFS camera frame size [pixels]");
            add_pd(out, &n, max_out, PID_S_LAMBDA, "lambda_um", "Center Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Sensing central wavelength [um]");
            add_pd(out, &n, max_out, PID_S_BW_FRAC, "bw_frac", "Bandwidth dL/L", "", CS_PTYPE_FLOAT,
                   0.0, 0.60, 0.02, "Fractional spectral filter width dLambda/Lambda (0 = mono)");
            add_pd(out, &n, max_out, PID_S_NLAMBDA, "nlambda", "Spectral Slices", "ch",
                   CS_PTYPE_INT, 0, 32, 1, "Polychromatic slices (0 = auto -> 2 when bw_frac > 0)");
            add_pd(out, &n, max_out, PID_PYR_MOD_RAD, "mod_rad", "Modulation Rad", "l/D",
                   CS_PTYPE_FLOAT, 0.0, 16.0, 0.5, "Tip-tilt circular modulation radius [l/D]");
            add_pd(out, &n, max_out, PID_PYR_MOD_NPTS, "mod_npts", "Modulation Pts", "pts",
                   CS_PTYPE_INT, 1, 64, 4, "Discrete points around modulation ring");
            add_pd(out, &n, max_out, PID_PYR_PUP_SEP, "pup_sep", "Pupil Separation", "ncam",
                   CS_PTYPE_FLOAT, 0.25, 0.75, 0.02, "Sub-pupil center separation fraction");
            add_pd(out, &n, max_out, PID_PYR_ROOF_LD, "roof_ld", "Roof Defect", "l/D",
                   CS_PTYPE_FLOAT, 0.0, 2.0, 0.05, "Pyramid apex roof width [lambda/D]");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_S_PAD_FACTOR, "pad_factor", "FFT Pad Factor", "x",
                       CS_PTYPE_UINT, 2, 8, 1, "Focal-plane FFT zero-padding factor");
                add_enum_pd(out, &n, max_out, PID_PYR_MOD_MODE, "mod_mode", "Subframe Mod", 3,
                            "full", "sync_arc", "interleaved", NULL,
                            "Subframe modulation partitioning across oversampled ticks");
                add_pd(out, &n, max_out, PID_PYR_MOD_REV, "mod_rev", "Mod Revolutions", "rev",
                       CS_PTYPE_INT, 1, 16, 1, "Modulation revolutions per camera exposure");
                add_pd(out, &n, max_out, PID_PYR_MOD_PHASE, "mod_phase_deg", "Mod Phase Zero",
                       "deg", CS_PTYPE_FLOAT, 0.0, 360.0, 15.0,
                       "Initial modulation ring azimuth angle [deg]");
                add_pd(out, &n, max_out, PID_PYR_FSTOP, "fstop_frac", "Field Stop Frac", "",
                       CS_PTYPE_FLOAT, 0.0, 1.0, 0.05,
                       "Focal field-stop radius fraction (fused-only)");
                add_pd(out, &n, max_out, PID_PYR_CHROM_SEP, "chrom_sep", "Chrom Pup Sep", "",
                       CS_PTYPE_FLOAT, -0.5, 0.5, 0.02,
                       "Glass dispersion d(pup_sep)/d(ln lam) (fused-only)");
                add_pd(out, &n, max_out, PID_PYR_ALIGN_CTR, "align_center_lam", "Align Ctr Lam", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Recenter (TT) and refocus (Z4) chromatic disp at WFS lambda_um");
            }
        }
        else if (nd->kind == CACAOSIM_NODE_SHWFS)
        {
            add_pd(out, &n, max_out, PID_SH_NSUB, "n_sub", "Lenslets Across", "sub", CS_PTYPE_UINT,
                   2, 64, 2, "Linear lenslet count across pupil (ncam = n_sub * pix_per_sub)");
            add_pd(out, &n, max_out, PID_SH_PIX_SUB, "pix_per_sub", "Pixels / Subap", "px",
                   CS_PTYPE_UINT, 4, 32, 2, "Detector pixels per lenslet subaperture");
            add_pd(out, &n, max_out, PID_S_LAMBDA, "lambda_um", "Center Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Sensing central wavelength [um]");
            add_pd(out, &n, max_out, PID_S_BW_FRAC, "bw_frac", "Bandwidth dL/L", "", CS_PTYPE_FLOAT,
                   0.0, 0.60, 0.02, "Fractional spectral filter width dLambda/Lambda (0 = mono)");
            add_pd(out, &n, max_out, PID_S_NLAMBDA, "nlambda", "Spectral Slices", "ch",
                   CS_PTYPE_INT, 0, 32, 1, "Polychromatic slices (0 = auto -> 2 when bw_frac > 0)");
            add_pd(out, &n, max_out, PID_S_PAD_FACTOR, "pad_factor", "Subap FFT Pad", "x",
                   CS_PTYPE_UINT, 1, 4, 1, "Subaperture Nyquist FFT padding factor");
        }
        else if (nd->kind == CACAOSIM_NODE_ZWFS)
        {
            add_pd(out, &n, max_out, PID_S_NCAM, "ncam", "Detector Size", "px", CS_PTYPE_UINT, 16,
                   512, 16, "Square Zernike WFS camera frame size [pixels]");
            add_pd(out, &n, max_out, PID_S_LAMBDA, "lambda_um", "Center Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Sensing central wavelength [um]");
            add_pd(out, &n, max_out, PID_S_BW_FRAC, "bw_frac", "Bandwidth dL/L", "", CS_PTYPE_FLOAT,
                   0.0, 0.60, 0.02, "Fractional spectral filter width dLambda/Lambda (0 = mono)");
            add_pd(out, &n, max_out, PID_S_NLAMBDA, "nlambda", "Spectral Slices", "ch",
                   CS_PTYPE_INT, 0, 32, 1, "Polychromatic slices (0 = auto -> 2 when bw_frac > 0)");
            add_pd(out, &n, max_out, PID_ZW_DIMPLE_LD, "dimple_ld", "Dimple Diam", "l/D",
                   CS_PTYPE_FLOAT, 0.4, 4.0, 0.04, "Phase-contrast dimple diameter [lambda/D]");
            add_pd(out, &n, max_out, PID_ZW_DIMPLE_RAD, "dimple_rad", "Dimple Phase", "rad",
                   CS_PTYPE_FLOAT, 0.1, 3.1416, 0.05, "Dimple phase shift [rad] (pi/2 = 1.5708)");
            add_pd(out, &n, max_out, PID_ZW_NMFT, "n_mft", "MFT Grid Pts", "px", CS_PTYPE_UINT, 16,
                   96, 8, "Babinet Matrix-DFT sampling across dimple");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_ZW_DIMPLE_AMP, "dimple_amp", "Dimple Amp Tr", "",
                       CS_PTYPE_FLOAT, 0.0, 1.0, 0.05, "Dimple field amplitude transmission");
                add_pd(out, &n, max_out, PID_ZW_ACHROM, "achrom_dimple", "Achrom Dimple", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Wavelength-independent dimple phase shift (fused-only)");
            }
        }
        else if (nd->kind == CACAOSIM_NODE_FPCAM)
        {
            add_pd(out, &n, max_out, PID_S_NCAM, "ncam", "Detector Size", "px", CS_PTYPE_UINT, 16,
                   1024, 32, "Square science PSF detector size [pixels]");
            add_enum_pd(out, &n, max_out, PID_FP_PROP_MODE, "prop_mode", "Propagator", 2, "mft",
                        "fft", NULL, NULL, "Soummer Matrix-DFT (arbitrary pixscale) or padded FFT");
            add_pd(out, &n, max_out, PID_S_LAMBDA, "lambda_um", "Center Lambda", "um",
                   CS_PTYPE_FLOAT, 0.40, 2.40, 0.05, "Science filter central wavelength [um]");
            add_pd(out, &n, max_out, PID_S_BW_FRAC, "bw_frac", "Bandwidth dL/L", "", CS_PTYPE_FLOAT,
                   0.0, 0.60, 0.02, "Fractional filter bandwidth dLambda/Lambda (0 = mono)");
            add_pd(out, &n, max_out, PID_S_NLAMBDA, "nlambda", "Spectral Slices", "ch",
                   CS_PTYPE_INT, 0, 32, 1, "Polychromatic slices (0 = auto -> 2 when bw_frac > 0)");
            add_pd(out, &n, max_out, PID_FP_PIXSCALE, "pixscale_ld", "Sampling", "px/lD",
                   CS_PTYPE_FLOAT, 1.0, 10.0, 0.25, "Detector pixels per lambda/D (MFT mode)");
            if (show_advanced)
            {
                add_pd(out, &n, max_out, PID_S_PAD_FACTOR, "pad_factor", "FFT Pad Factor", "x",
                       CS_PTYPE_UINT, 2, 8, 1, "Zero-padding factor when prop_mode == fft");
                add_pd(out, &n, max_out, PID_FP_IS_WFS, "is_wfs", "Focal-Plane WFS", "",
                       CS_PTYPE_BOOL, 0, 1, 1,
                       "Keep active as WFS during calib_fast / skip_fpcam (fused)");
            }
        }
    }
    else
    {
        add_pd(out, &n, max_out, PID_S_NAVG, "navg", "Subframe Avg", "ticks", CS_PTYPE_UINT, 1,
               1000, 1, "Master ticks co-added per detector readout");
        add_pd(out, &n, max_out, PID_S_RATE_HZ, "rate_hz", "Target Rate", "Hz", CS_PTYPE_FLOAT, 0.0,
               20000.0, 50.0, "Optional explicit camera rate [Hz] (0 = use navg)");
        if (show_advanced)
        {
            add_pd(out, &n, max_out, PID_S_CLOCK_OFF, "clock_offset_us", "Clock Offset", "us",
                   CS_PTYPE_FLOAT, -100000.0, 100000.0, 10.0,
                   "Static camera trigger phase offset vs master clock (fused)");
            add_pd(out, &n, max_out, PID_S_CLOCK_DRIFT, "clock_drift_ppm", "Clock Drift", "ppm",
                   CS_PTYPE_FLOAT, -5000.0, 5000.0, 10.0,
                   "Relative camera oscillator clock drift [ppm] (fused)");
            add_pd(out, &n, max_out, PID_S_SUB_STRIDE, "subframe_stride", "Subframe Stride",
                   "ticks", CS_PTYPE_UINT, 0, 64, 1,
                   "Optical propagation decimation stride (0 = auto, fused)");
            add_pd(out, &n, max_out, PID_S_SIM_HZ, "sim_hz", "Optical Sim Rate", "Hz",
                   CS_PTYPE_FLOAT, 0.0, 50000.0, 100.0,
                   "Target propagation sampling rate [Hz] deriving stride (fused)");
        }
        add_pd(out, &n, max_out, PID_S_QE, "qe", "Quantum Eff", "", CS_PTYPE_FLOAT, 0.05, 1.0, 0.05,
               "Detector quantum efficiency [e-/photon]");
        if (show_advanced)
        {
            add_pd(out, &n, max_out, PID_N_TPUT, "tput", "Arm Throughput", "", CS_PTYPE_FLOAT, 0.01,
                   1.0, 0.02, "Sensor-arm optical intensity throughput (fused)");
        }
        add_pd(out, &n, max_out, PID_S_USE_BFLUX, "use_beam_flux", "Auto Star Flux", "",
               CS_PTYPE_BOOL, 0, 1, 1, "Derive flux from stellar spectrum & upstream optics");
        /* Manual photon budget row is exposed when auto flux is off or Advanced is enabled */
        if (!nd->use_beam_flux || show_advanced)
        {
            add_pd(out, &n, max_out, PID_S_FLUX_PH, "flux_ph", "Manual Flux", "ph/fr",
                   CS_PTYPE_FLOAT, 0.0, 1.0e10, 1000.0, "Manual photon count per exposure");
        }
        add_pd(out, &n, max_out, PID_S_RON_E, "ron_e", "Readout Noise", "e-", CS_PTYPE_FLOAT, 0.0,
               100.0, 0.2, "Detector RMS readout noise [electrons/pixel]");
        if (show_advanced)
        {
            add_pd(out, &n, max_out, PID_S_DARK_E, "dark_e", "Dark Current", "e-/fr",
                   CS_PTYPE_FLOAT, 0.0, 10000.0, 0.5, "Dark current + sky background [e-/px/fr]");
            add_pd(out, &n, max_out, PID_S_GAIN_EADU, "gain_eadu", "Conv Gain", "e-/ADU",
                   CS_PTYPE_FLOAT, 0.01, 100.0, 0.1, "Detector conversion gain [e-/ADU]");
            add_pd(out, &n, max_out, PID_S_BIAS_ADU, "bias_adu", "Bias Pedestal", "ADU",
                   CS_PTYPE_FLOAT, 0.0, 32768.0, 10.0, "Electronic bias offset [ADU]");
            add_pd(out, &n, max_out, PID_S_SAT_ADU, "sat_adu", "Saturation Cap", "ADU",
                   CS_PTYPE_FLOAT, 100.0, 1.0e7, 1000.0, "Detector saturation ceiling [ADU]");
            add_pd(out, &n, max_out, PID_S_SHUTTER, "shutter", "Optical Shutter", "", CS_PTYPE_BOOL,
                   0, 1, 1, "Open sky light (ON) or dark/bias frame only (OFF)");
        }
        add_pd(out, &n, max_out, PID_S_PHOT_NOISE, "photon_noise", "Photon Shot", "",
               CS_PTYPE_BOOL, 0, 1, 1, "Enable Poisson photon shot noise");
        add_enum_pd(out, &n, max_out, PID_S_OUT_DTYPE, "out_dtype", "Pixel Dtype", 2, "uint16",
                    "float32", NULL, NULL, "Output SHM pixel format (ADU uint16 or float32)");
        if (show_advanced)
        {
            add_pd(out, &n, max_out, PID_S_RNG_SEED, "rng_seed", "Detector Seed", "", CS_PTYPE_UINT,
                   1, 99999999, 1, "Deterministic per-detector PRNG seed");
        }
    }

    return n;
}

