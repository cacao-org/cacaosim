# SPDX-FileCopyrightText: 2026 Olivier Guyon et al
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Shared physical constants, band definitions, and spectral grid parameters."""

RAD2MAS = 206264.806247 * 1000.0
TEL_DIAM_M = 8.2

BANDS = {
    "vis": {
        "label": "Visible (0.75 um)",
        "lam_um": 0.75,
        "pixscale_ld": 2.20,
        "stg1_ctrl_ld": 30.0,
        "stg2_ctrl_ld": 23.0,
    },
    "nir": {
        "label": "Near-IR H (1.65 um)",
        "lam_um": 1.65,
        "pixscale_ld": 2.50,
        "stg1_ctrl_ld": 30.0,
        "stg2_ctrl_ld": 23.0,
    },
}

STAGES = [
    ("dl", "Diffraction-Limited"),
    ("raw", "Uncorrected (Open-Loop)"),
    ("stg1", "Stage 1 Only (AO3k)"),
    ("final", "Stage 1 + 2 (AO3k + SCExAO)"),
]

SPEC_NSPEC = 32
SPEC_MIN_UM = 0.40
SPEC_MAX_UM = 2.40
SPEC_DL_UM = (SPEC_MAX_UM - SPEC_MIN_UM) / SPEC_NSPEC

