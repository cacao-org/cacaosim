// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_fps_io.h
 * @brief   Shared MILK FPS input-stream binding, beam photometry, dispersion, and registration I/O
 *
 * Eliminates duplicated stream-opening, fallback-pupil synthesis, polychromatic beam keyword
 * probing, 2D affine registration relay, and lazy stream reconnection boilerplate across
 * `cacaosim_pyrwfs_FPS.c`, `cacaosim_shwfs_FPS.c`, `cacaosim_zwfs_FPS.c`, and
 * `cacaosim_fpcam_FPS.c`. All hot-loop functions perform zero heap allocations.
 */

#ifndef CACAOSIM_FPS_IO_H
#define CACAOSIM_FPS_IO_H

#include <stdint.h>

#include "milk_runnable.h"
#include "COREMOD_memory/COREMOD_memory.h"
#include "common/cacaosim_beam.h"
#include "common/cacaosim_disp.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Input stream names bound by a sensor FPS compute unit. */
typedef struct
{
    const char *in_pup;
    const char *in_beam;
    const char *in_dm;
    const char *in_wf;
    const char *in_amp;
    const char *in_ncpa;
} cacaosim_fps_in_names_t;

/** Persistent per-run SHM stream handles, fallback pupil, and registration scratch. */
typedef struct
{
    uint32_t                nwf;
    uint64_t                npix;
    cacaosim_fps_in_names_t names;
    IMGID                   img_pup;
    IMGID                   img_beam;
    IMGID                   img_dm;
    IMGID                   img_wf;
    IMGID                   img_amp;
    IMGID                   img_ncpa;
    float                  *fallback_pup;
    const float            *pup_ptr;
    const float            *ncpa_ptr;
    cacaosim_reg_t          reg;
    float                  *reg_buf;
    float                   beam_lam[CACAOSIM_MAX_LAMBDA];
    uint32_t                init_b_nwl;
    cacaosim_disp_t         b_disp;
    cacaosim_disp_t         b_disp_reg;
    uint64_t                reg_dgen;
} cacaosim_fps_sensor_io_t;

/** Resolved per-frame optical inputs returned by `cacaosim_fps_sensor_poll()`. */
typedef struct
{
    int                    is_beam;
    float                  eff_flux;
    int                    has_dyn_weights;
    float                  dyn_weights[CACAOSIM_MAX_LAMBDA];
    const float           *b_opd;
    const float           *b_amp;
    const float           *beam_lam;
    int                    beam_lam_updated;
    uint32_t               b_nwl;
    uint64_t               b_stride;
    const cacaosim_disp_t *eff_disp;
    float                  b_diam;
    int32_t                b_pmode;
    const float           *dm_ptr;
    const float           *wf_ptr;
    const float           *amp_ptr;
} cacaosim_fps_frame_t;

/** Connect input SHM streams, synthesize fallback pupil if needed, and allocate reg scratch. */
int cacaosim_fps_sensor_open(
    cacaosim_fps_sensor_io_t      *io,
    const cacaosim_fps_in_names_t *names,
    uint32_t                       req_nwf,
    float                          pup_diam,
    const cacaosim_reg_t          *reg);

/** Release all SHM handles, fallback pupil, and registration scratch owned by @io. */
void cacaosim_fps_sensor_close(cacaosim_fps_sensor_io_t *io);

/**
 * @brief Probe initial polychromatic wavelengths and 32-bin spectrum from `io->img_beam`.
 *
 * Updates `@nlambda`, optional `@lambda_um`, `@has_ext_chan` / `@has_ext_lam` / `@has_ext_weight`
 * flags, and destination wavelength/weight arrays prior to sensor engine initialization.
 */
void cacaosim_fps_sensor_probe_beam(
    cacaosim_fps_sensor_io_t *io,
    float                    *io_lambda_um,
    float                     bw_frac,
    float                     qe,
    int                       use_beam_flux,
    int32_t                  *io_nlambda,
    int                      *out_has_in_lam,
    float                    *out_in_lam,
    int                      *out_has_ext_lam,
    float                    *out_ext_lam,
    int                      *out_has_ext_weight,
    float                    *out_ext_weight);

/**
 * @brief Hot-loop per-tick input poll (zero allocations): reconnects lazy streams, reads beam
 *        photometry/dispersion/wavelengths, applies optional 2D registration, or resolves split
 *        `in_wf`/`in_dm`/`in_amp` pointers.
 */
void cacaosim_fps_sensor_poll(
    cacaosim_fps_sensor_io_t *io,
    cacaosim_fps_frame_t     *fr,
    float                     lambda_um,
    float                     bw_frac,
    float                     qe,
    int32_t                   eff_nlam,
    int                       use_beam_flux,
    float                     flux_ph,
    uint32_t                  navg,
    float                     frame_rate,
    float                     dt_exp);

/** Return the primary upstream trigger `IMAGE *` (`in_beam` > `in_dm` > `in_wf` > NULL). */
IMAGE *cacaosim_fps_sensor_trig_src(const cacaosim_fps_sensor_io_t *io);

#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_FPS_IO_H */
