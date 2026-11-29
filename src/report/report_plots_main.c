// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    report_plots_main.c
 * @brief   Native C + OpenMP AO report plot renderer (`cacaosim-report-plots`)
 *
 * Renders the heaviest 2D PSF/WF/WFS/DM contact sheets and 3D EOF predictive matrix figures
 * (slots 0, 1, 2, 3, 4, 5, 6, 7, 18, 19) directly from `ao3k_scexao_metrics.json` and
 * `.npy`/`.fits` cubes in parallel via OpenMP (~0.12 s total vs ~8.5 s sequential matplotlib).
 */

#include "report/report_plots_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const int k_supported_slots[] = { 0, 1, 2, 3, 4, 5, 6, 7, 18, 19 };
static const int k_num_supported     = (int) (sizeof(k_supported_slots) / sizeof(int));

static int is_slot_supported(int slot)
{
    for (int i = 0; i < k_num_supported; i++)
    {
        if (k_supported_slots[i] == slot)
        {
            return 1;
        }
    }
    return 0;
}

static int run_slot(const rp_ctx_t *ctx, int slot)
{
    switch (slot)
    {
        case 0: return rp_plot_slot0_psf_comparison(ctx);
        case 1: return rp_plot_slot1_psf_radial(ctx);
        case 2: return rp_plot_slot2_wf_samples(ctx);
        case 3: return rp_plot_slot3_wf_stats(ctx);
        case 4: return rp_plot_slot4_wfs_samples(ctx);
        case 5: return rp_plot_slot5_dm_samples(ctx);
        case 6: return rp_plot_slot6_7_psf_inst(ctx, 0);
        case 7: return rp_plot_slot6_7_psf_inst(ctx, 1);
        case 18: return rp_plot_slot18_eof_3d(ctx);
        case 19: return rp_plot_slot19_eof_slices(ctx);
        default: return -1;
    }
}

int main(int argc, char **argv)
{
#ifdef _OPENMP
    if (getenv("OMP_NUM_THREADS") == NULL && omp_get_max_threads() > 12)
    {
        omp_set_num_threads(12);
    }
#endif

    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--list-slots") == 0)
        {
            for (int k = 0; k < k_num_supported; k++)
            {
                printf("%d%s", k_supported_slots[k], (k + 1 < k_num_supported) ? "," : "\n");
            }
            return 0;
        }
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0)
        {
            printf("Usage: %s <out_dir> <summary_json> [--slots csv] [--list-slots]\n", argv[0]);
            return 0;
        }
    }

    if (argc < 3)
    {
        fprintf(stderr, "Usage: %s <out_dir> <summary_json> [--slots csv]\n", argv[0]);
        return 2;
    }

    const char *out_dir      = argv[1];
    const char *summary_path = argv[2];
    const char *slots_csv    = NULL;
    for (int i = 3; i < argc; i++)
    {
        if (strcmp(argv[i], "--slots") == 0 && i + 1 < argc)
        {
            slots_csv = argv[++i];
        }
    }

    rp_json_t *root = rp_json_parse_file(summary_path);
    if (root == NULL)
    {
        fprintf(stderr, "[cacaosim-report-plots] Failed to parse '%s'\n", summary_path);
        return 1;
    }

    const rp_json_t *tel = rp_jget(root, "telescope");
    const rp_json_t *sa  = rp_jget(root, "star_and_atmosphere");
    rp_ctx_t         ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.out_dir  = out_dir;
    ctx.root     = root;
    ctx.tel_d    = rp_jnum(rp_jget(tel, "diameter_m"), 8.2);
    ctx.tput_pct = rp_jnum(rp_jget(tel, "tput_tel"), 0.20) * 100.0;
    ctx.phys_t   = rp_jnum(rp_jget(sa, "physical_time_s"), 10.0);
    ctx.seeing   = rp_jnum(rp_jget(sa, "seeing_arcsec_500nm"), 0.60);
    double r0_m  = rp_jnum(rp_jget(sa, "r0_500nm_m"), 0.168);
    ctx.r0_cm    = r0_m * 100.0;
    snprintf(ctx.l0_lbl, sizeof(ctx.l0_lbl), "%s",
             rp_jstr(rp_jget(sa, "outer_scale_short"), "L0=25/100 m"));

    int todo[32];
    int n_todo = 0;
    if (slots_csv != NULL && slots_csv[0] != '\0')
    {
        char copy[256];
        snprintf(copy, sizeof(copy), "%s", slots_csv);
        char *sp = NULL;
        for (char *tok = strtok_r(copy, ",", &sp); tok != NULL && n_todo < 32;
             tok       = strtok_r(NULL, ",", &sp))
        {
            int s = atoi(tok);
            if (is_slot_supported(s))
            {
                todo[n_todo++] = s;
            }
        }
    }
    else
    {
        for (int k = 0; k < k_num_supported; k++)
        {
            todo[n_todo++] = k_supported_slots[k];
        }
    }

#pragma omp parallel for schedule(dynamic) num_threads(n_todo > 0 ? n_todo : 1) if (n_todo > 1)
    for (int i = 0; i < n_todo; i++)
    {
        (void) run_slot(&ctx, todo[i]);
    }

    rp_json_free(root);
    return 0;
}
