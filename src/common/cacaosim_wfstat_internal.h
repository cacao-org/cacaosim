// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_wfstat_internal.h
 * @brief   Internal stream-descriptor tables shared across `cacaosim_wfstat_{core,ctrl,io}.c`
 */

#ifndef CACAOSIM_WFSTAT_INTERNAL_H
#define CACAOSIM_WFSTAT_INTERNAL_H

#include "common/cacaosim_wfstat_core.h"

typedef struct
{
    const char *key;
    const char *stream_name;
    int         kind; /* 0=dm_opd, 1=dm_cmd, 2=wfs_raw, 3=wfs_sig, 4=psf_inst, 5=coro_pre_lyot */
} wfstat_extra_def_t;

typedef struct
{
    const char *key;
    const char *stream_name;
} wfstat_strehl_def_t;

#define WFSTAT_EXTRA_WFS2_IDX    2
#define WFSTAT_EXTRA_DM1_OPD_IDX 5
#define WFSTAT_EXTRA_DM2_OPD_IDX 7

extern const wfstat_extra_def_t  cacaosim_wfstat_extra_defs[CACAOSIM_WFSTAT_NB_EXTRA];
extern const wfstat_strehl_def_t cacaosim_wfstat_strehl_defs[CACAOSIM_WFSTAT_NB_STREHL];

#endif /* CACAOSIM_WFSTAT_INTERNAL_H */
