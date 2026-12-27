// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    test_dm.c
 * @brief   Deformable mirror dynamics, ZOH/2nd-order physics, and temporal oversampling tests
 */

#include <cblas.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "milkcacaosim.h"
#include "validate/test_harness.h"

/**
 * @brief Section 3: Validate DM fractional delay, piston normalization, ZOH dynamics & GPU parity.
 *
 * Role:
 *   Validates five hardware invariants of `cacaosim_dm_*`:
 *     1. Fractional `2.5`-frame command ring-buffer interpolation (`[0, 0, 0.5, 1.0]` step).
 *     2. Gather-stencil partition-of-unity interior piston (`1.0 um` stroke -> `2.0 um` OPD).
 *     3. Exact 1st-order Zero-Order-Hold (ZOH) exponential step `1 - exp(-dt / tau)` at `dt = tau`.
 *     4. Exact 2nd-order ZOH underdamped resonance peak overshoot `1 + exp(-pi*zeta/sqrt(1-z^2))`.
 *     5. Pointwise CPU vs CUDA OPD surface agreement (`max |CPU - CUDA| < 1e-6 um`).
 *
 * Rationale:
 *   - Fractional frame delays (`delay_frames = 2.5`) occur whenever RTC compute + camera transfer
 *     time is not an integer multiple of `1 / master_hz`; linear ring interpolation reproduces the
 *     exact phase margin degradation in Bode stability tests.
 *   - Partition-of-unity normalization ensures uniform actuator commands produce pure optical
 *     piston without artificial actuator-pitch print-through ripples.
 *   - Exact matrix-exponential ZOH state updates remain unconditionally stable and exact even when
 *     `dt >= tau` or near resonance `f_0`, where forward-Euler integration diverges or distorts Q.
 */
void test_dm_physics(void)
{
    printf("\n=== 3. DM Hardware Simulator (Delay, ZOH Dynamics, Gather IF) ===\n");
    cacaosim_dm_cfg_t cfg = {
        .nact_x       = 20,
        .nact_y       = 20,
        .nwf          = 128,
        .dm_diam      = 0.9375f,
        .if_coupling  = 0.22f,
        .refl_scale   = 2.0f,
        .max_stroke   = 5.0f,
        .dac_bits     = 0,
        .nonlin_quad  = 0.0f,
        .dyn_mode     = 0,
        .dt_sec       = 0.0005f,
        .tau_sec      = 0.0005f,
        .f0_hz        = 1000.0f,
        .zeta         = 0.50f,
        .delay_frames = 2.5f,
        .backend      = CACAOSIM_BACKEND_CPU,
    };

    cacaosim_dm_ctx_t ctx;
    cacaosim_dm_init(&ctx, &cfg, NULL);

    float *cmd     = (float *) cacaosim_aligned_calloc(400, sizeof(float));
    float *opd_cpu = (float *) cacaosim_aligned_calloc(128 * 128, sizeof(float));
    for (int i = 0; i < 400; i++)
    {
        cmd[i] = 1.0f;
    }

    /* Fractional 2.5-frame pure delay on unit step: k=0->0, k=1->0, k=2->0.5, k=3->1.0 */
    float seq[4];
    for (int k = 0; k < 4; k++)
    {
        cacaosim_dm_step_actuators(&ctx, cmd, 2.5f, 0.0f, 5.0f);
        seq[k] = ctx.act_pos[0];
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "y=[%.2f, %.2f, %.2f, %.2f] vs [0, 0, 0.5, 1]", seq[0], seq[1],
             seq[2], seq[3]);
    check_cond(fabsf(seq[0]) < 1e-6f && fabsf(seq[1]) < 1e-6f && fabsf(seq[2] - 0.5f) < 1e-6f &&
                   fabsf(seq[3] - 1.0f) < 1e-6f,
               "Fractional 2.5-frame command ring delay", buf);

    /* Interior piston normalization: cmd=1.0 um * refl_scale=2.0 -> OPD=2.0 um */
    cacaosim_dm_render_opd_cpu(&ctx, NULL, opd_cpu);
    float center_opd = opd_cpu[64 * 128 + 64];
    snprintf(buf, sizeof(buf), "center OPD=%.6f um vs 2.000000 um", center_opd);
    check_cond(fabsf(center_opd - 2.0f) < 1e-4f,
               "Gather-stencil interior piston = 2.0 * stroke", buf);

    /* 1st-order ZOH step response: after 1 step with dt == tau, pos = 1 - exp(-1) */
    cacaosim_dm_reset(&ctx);
    ctx.cfg.dyn_mode = 1;
    cacaosim_dm_step_actuators(&ctx, cmd, 0.0f, 0.0005f, 5.0f);
    float exp_rc = 1.0f - expf(-1.0f);
    snprintf(buf, sizeof(buf), "pos(dt=tau)=%.6f vs 1-1/e=%.6f", ctx.act_pos[0], exp_rc);
    check_cond(fabsf(ctx.act_pos[0] - exp_rc) < 1e-6f,
               "1st-order ZOH exact exponential step", buf);

    /* 2nd-order ZOH underdamped peak overshoot: Mp = exp(-pi*zeta/sqrt(1-zeta^2)) */
    cacaosim_dm_reset(&ctx);
    ctx.cfg.dyn_mode = 2;
    ctx.cfg.dt_sec   = 0.00005f;
    ctx.cfg.f0_hz    = 1000.0f;
    ctx.cfg.zeta     = 0.50f;
    float peak       = 0.0f;
    for (int k = 0; k < 400; k++)
    {
        cacaosim_dm_step_actuators(&ctx, cmd, 0.0f, 0.0f, 5.0f);
        if (ctx.act_pos[0] > peak)
        {
            peak = ctx.act_pos[0];
        }
    }
    float th_peak = 1.0f + expf(-CACAOSIM_PI_F * 0.5f / sqrtf(1.0f - 0.25f));
    snprintf(buf, sizeof(buf), "peak=%.5f vs analytic %.5f", peak, th_peak);
    check_cond(fabsf(peak - th_peak) < 0.003f,
               "2nd-order ZOH resonance overshoot", buf);

    if (cacaosim_cuda_available())
    {
        for (int i = 0; i < 400; i++)
        {
            cmd[i] = 0.4f * sinf(0.37f * (float) i);
        }
        ctx.cfg.dyn_mode = 0;
        cacaosim_dm_reset(&ctx);
        cacaosim_dm_step(&ctx, cmd, NULL, 0.0f, 0.0f, 5.0f, opd_cpu);

        cacaosim_dm_cfg_t gcfg = cfg;
        gcfg.delay_frames      = 0.0f;
        gcfg.backend           = CACAOSIM_BACKEND_CUDA;
        cacaosim_dm_ctx_t gctx;
        cacaosim_dm_init(&gctx, &gcfg, NULL);
        float *opd_gpu = (float *) cacaosim_aligned_calloc(128 * 128, sizeof(float));
        cacaosim_dm_step(&gctx, cmd, NULL, 0.0f, 0.0f, 5.0f, opd_gpu);

        double max_diff = 0.0;
        for (int p = 0; p < 128 * 128; p++)
        {
            double d = fabs((double) opd_cpu[p] - (double) opd_gpu[p]);
            if (d > max_diff)
            {
                max_diff = d;
            }
        }
        snprintf(buf, sizeof(buf), "max |CPU - CUDA| = %.3e um", max_diff);
        check_cond(gctx.use_cuda && max_diff < 1e-6, "DM OPD CPU vs CUDA parity", buf);
        cacaosim_dm_free(&gctx);
        free(opd_gpu);
    }

    /* 3b. Coupled 2D circular-rim flexural+membrane plate PDE (dyn_mode == 3, ALPAO 64x64) */
    {
        const uint32_t pnact = 64u;
        const uint32_t pnwf  = 128u;
        cacaosim_dm_cfg_t pcfg = {
            .nact_x        = pnact,
            .nact_y        = pnact,
            .nwf           = pnwf,
            .dm_diam       = 0.984375f,
            .if_coupling   = 0.20f,
            .refl_scale    = 2.0f,
            .max_stroke    = 8.0f,
            .dac_bits      = 0,
            .nonlin_quad   = 0.0f,
            .dyn_mode      = 3,
            .dt_sec        = 5.0e-5f, /* 20 kHz */
            .tau_sec       = 2.0e-5f, /* 20 us voice-coil current step */
            .f0_hz         = 1000.0f,
            .act_pitch_mm  = 1.5f,
            .wave_c_ms     = 14.0f,
            .bend_beta_m2s = 0.0085f,
            .damp_g0       = 195.0f,
            .damp_g2       = 1.5f,
            .plate_drive   = 1,
            .rim_bc        = 1,
            .delay_frames  = 0.0f,
            .backend       = CACAOSIM_BACKEND_CPU,
        };
        cacaosim_dm_ctx_t pctx;
        int init_ok = (cacaosim_dm_init(&pctx, &pcfg, NULL) == 0);
        float *pcmd = (float *) cacaosim_aligned_calloc(pnact * pnact, sizeof(float));
        float *popd = (float *) cacaosim_aligned_calloc(pnwf * pnwf, sizeof(float));

        /* Store 440 frames (22 ms at 20 kHz) of 64x64 actuator displacement; poke at fr = 40 */
        const uint32_t nfr = 440u;
        float *hist        = (float *) calloc((size_t) nfr * pnact * pnact, sizeof(float));
        const uint32_t px  = 19u;
        const uint32_t py  = 42u;

        for (uint32_t fr = 0; fr < nfr; fr++)
        {
            if (fr == 40u)
            {
                pcmd[py * pnact + px] = 5.0f; /* ~0.91 um peak physical poke (force drive) */
            }
            cacaosim_dm_step_actuators(&pctx, pcmd, 0.0f, 2.0e-5f, 8.0f);
            memcpy(&hist[(size_t) fr * pnact * pnact], pctx.act_pos_render,
                   pnact * pnact * sizeof(float));
        }

        /* Measure 1 ms consecutive-exposure boxcar diff in far ring (18..36 act from poke) */
        double peak_5ms_nm  = 0.0;
        double peak_18ms_nm = 0.0;
        for (uint32_t ay = 0; ay < pnact; ay++)
        {
            for (uint32_t ax = 0; ax < pnact; ax++)
            {
                float rc = hypotf((float) ax - 31.5f, (float) ay - 31.5f);
                float rp = hypotf((float) ax - (float) px, (float) ay - (float) py);
                if (rc <= 30.5f && rp >= 18.0f && rp <= 36.0f)
                {
                    uint32_t id = ay * pnact + ax;
                    double   c5 = 0.0, p5 = 0.0, c18 = 0.0, p18 = 0.0;
                    for (uint32_t j = 0; j < 20u; j++)
                    {
                        c5  += (double) hist[(140u - j) * pnact * pnact + id];
                        p5  += (double) hist[(120u - j) * pnact * pnact + id];
                        c18 += (double) hist[(400u - j) * pnact * pnact + id];
                        p18 += (double) hist[(380u - j) * pnact * pnact + id];
                    }
                    double d5  = fabs(c5 - p5) * (1000.0 / 20.0);
                    double d18 = fabs(c18 - p18) * (1000.0 / 20.0);
                    if (d5 > peak_5ms_nm)
                    {
                        peak_5ms_nm = d5;
                    }
                    if (d18 > peak_18ms_nm)
                    {
                        peak_18ms_nm = d18;
                    }
                }
            }
        }
        /* Continue 800 more steps (60 ms total) to check continuous-facesheet static coupling */
        for (uint32_t k = 0; k < 800u; k++)
        {
            cacaosim_dm_step_actuators(&pctx, pcmd, 0.0f, 2.0e-5f, 8.0f);
        }
        float poke_dc  = pctx.act_pos[py * pnact + px];
        float nb_ratio = pctx.act_pos[py * pnact + px + 1u] / fmaxf(poke_dc, 1e-6f);

        /* Verify static CG solver (calib_fast) matches t->inf dynamic plate PDE equilibrium */
        float *stat_ref = (float *) calloc(pnact * pnact, sizeof(float));
        memcpy(stat_ref, pctx.act_pos, pnact * pnact * sizeof(float));
        cacaosim_dm_reset(&pctx);
        cacaosim_dm_step_static_plate(&pctx, pcmd, NULL, 8.0f, popd);
        float max_stat_err = 0.0f;
        for (uint32_t a = 0; a < pnact * pnact; a++)
        {
            float e = fabsf(pctx.act_pos_render[a] - stat_ref[a]);
            if (e > max_stat_err)
            {
                max_stat_err = e;
            }
        }
        free(stat_ref);

        /* Verify exact uniform piston DC = 1.0000 with force drive + free circular rim */
        cacaosim_dm_reset(&pctx);
        for (uint32_t a = 0; a < pnact * pnact; a++)
        {
            pcmd[a] = 1.0f;
        }
        cacaosim_dm_step_static_plate(&pctx, pcmd, NULL, 8.0f, popd);
        float piston_stat = pctx.act_pos_render[32u * pnact + 32u];
        cacaosim_dm_reset(&pctx);
        for (uint32_t k = 0; k < 1200u; k++)
        {
            cacaosim_dm_step_actuators(&pctx, pcmd, 0.0f, 2.0e-5f, 8.0f);
        }
        float piston_dc = pctx.act_pos[32u * pnact + 32u];

        /* Verify Catmull-Rom bicubic plate render: zero double-smoothing & flat piston */
        double      opd_piston_err = 0.0;
        const float pctr           = 0.5f * (float) (pnwf - 1u);
        const float r_in_px        = 0.40f * (float) pnwf;
        for (uint32_t jy = 0u; jy < pnwf; jy++)
        {
            for (uint32_t ix = 0u; ix < pnwf; ix++)
            {
                if (hypotf((float) ix - pctr, (float) jy - pctr) <= r_in_px)
                {
                    double e = fabs((double) popd[jy * pnwf + ix] - 2.0);
                    if (e > opd_piston_err)
                    {
                        opd_piston_err = e;
                    }
                }
            }
        }
        memset(pcmd, 0, pnact * pnact * sizeof(float));
        pcmd[py * pnact + px] = 5.0f;
        cacaosim_dm_step_static_plate(&pctx, pcmd, NULL, 8.0f, popd);
        float opd_peak = 0.0f;
        for (uint32_t p = 0; p < pnwf * pnwf; p++)
        {
            if (popd[p] > opd_peak)
            {
                opd_peak = popd[p];
            }
        }
        /* At 2 px/act with half-pixel grid offset (dx=dy=0.25 act), Catmull-Rom peak is ~0.87*2w
         * vs ~0.72*2w with Gaussian double-smoothing (if_coupling=0.20). */
        float exp_peak = 2.0f * poke_dc;
        float pk_ratio = opd_peak / fmaxf(exp_peak, 1e-6f);

        snprintf(buf, sizeof(buf),
                 "5ms=%.2fnm, 18ms=%.2fnm, nb/ctr=%.3f, piston=%.5f, cg_err=%.2e, "
                 "opd_pk/2w=%.3f, pis_err=%.1e, nsub=%u",
                 peak_5ms_nm, peak_18ms_nm, nb_ratio, piston_dc, max_stat_err, pk_ratio,
                 opd_piston_err, pctx.plate_nsub);
        check_cond(init_ok && peak_5ms_nm >= 2.0 && peak_5ms_nm <= 15.0 && peak_18ms_nm < 1.2 &&
                       peak_18ms_nm < 0.30 * peak_5ms_nm && nb_ratio >= 0.25f &&
                       nb_ratio <= 0.50f && fabsf(piston_dc - 1.0f) < 1e-3f &&
                       fabsf(piston_stat - 1.0f) < 1e-5f && max_stat_err < 2.0e-4f &&
                       pk_ratio >= 0.85f && pk_ratio <= 1.02f && opd_piston_err < 1e-5,
                   "DM plate PDE 64x64 ripples, decay & static DC", buf);

        /* Verify CPU vs CUDA parity for coupled 64x64 plate PDE + 16-tap gather */
        if (cacaosim_cuda_available())
        {
            cacaosim_dm_reset(&pctx);
            cacaosim_dm_cfg_t pgcfg = pcfg;
            pgcfg.backend           = CACAOSIM_BACKEND_CUDA;
            cacaosim_dm_ctx_t pgctx;
            int               g_ok = (cacaosim_dm_init(&pgctx, &pgcfg, NULL) == 0);
            float            *g_opd = (float *) cacaosim_aligned_calloc(pnwf * pnwf, sizeof(float));

            memset(pcmd, 0, pnact * pnact * sizeof(float));
            pcmd[py * pnact + px] = 5.0f;
            for (uint32_t fr = 0; fr < 80u; fr++)
            {
                cacaosim_dm_step(&pctx, pcmd, NULL, 0.0f, 2.0e-5f, 8.0f, popd);
                cacaosim_dm_step(&pgctx, pcmd, NULL, 0.0f, 2.0e-5f, 8.0f, g_opd);
            }
            double max_d = 0.0;
            for (uint32_t p = 0; p < pnwf * pnwf; p++)
            {
                double d = fabs((double) popd[p] - (double) g_opd[p]);
                if (d > max_d)
                {
                    max_d = d;
                }
            }
            snprintf(buf, sizeof(buf), "max |CPU - CUDA| = %.3e um (plate_cuda=%d)", max_d,
                     pgctx.plate_use_cuda);
            check_cond(g_ok && pgctx.plate_use_cuda && max_d < 1e-5,
                       "DM plate PDE 64x64 CPU vs CUDA parity", buf);
            cacaosim_dm_free(&pgctx);
            free(g_opd);
        }

        /* Verify .bench parse/format round-trip for dyn_mode = "plate" */
        static const char *const plate_ini =
            "[bench]\n"
            "nwf = 64\n"
            "master_hz = 2000.0\n"
            "out_beam = b_in\n"
            "[dm.ao3k]\n"
            "in = b_in\n"
            "out = b_out\n"
            "in_cmd = dm01disp\n"
            "nact_x = 64\n"
            "nact_y = 64\n"
            "dyn_mode = \"plate\"\n"
            "tau_us = 200\n"
            "f0_hz = 950\n"
            "act_pitch_mm = 1.5\n"
            "wave_c = 22\n"
            "bend_beta = 0.025\n"
            "damp_g0 = 150\n"
            "damp_g2 = 12\n"
            "plate_drive = \"force\"\n"
            "rim_bc = \"free\"\n";
        cacaosim_bench_cfg_t b1, b2;
        char                 berr[128] = "";
        char                 bfmt[4096];
        int                  rt_ok = 0;
        if (cacaosim_bench_parse_str(plate_ini, &b1, berr, sizeof(berr)) == 0 &&
            cacaosim_bench_format_str(&b1, bfmt, sizeof(bfmt)) > 0 &&
            cacaosim_bench_parse_str(bfmt, &b2, berr, sizeof(berr)) == 0)
        {
            const cacaosim_dm_cfg_t *d2 = &b2.nodes[0].dm;
            rt_ok = (d2->dyn_mode == 3 && fabsf(d2->f0_hz - 950.0f) < 1e-2f &&
                     fabsf(d2->wave_c_ms - 22.0f) < 1e-2f &&
                     fabsf(d2->bend_beta_m2s - 0.025f) < 1e-4f &&
                     fabsf(d2->damp_g0 - 150.0f) < 1e-2f &&
                     fabsf(d2->damp_g2 - 12.0f) < 1e-2f && d2->plate_drive == 1 &&
                     d2->rim_bc == 1);
        }
        check_cond(rt_ok, ".bench dyn_mode=plate parse/format round-trip",
                   rt_ok ? "plate_drive=force, rim_bc=free" : berr);

        cacaosim_dm_free(&pctx);
        free(hist);
        free(popd);
        free(pcmd);
    }

    cacaosim_dm_free(&ctx);
    free(opd_cpu);
    free(cmd);
}


/**
 * @brief Section 15: Validate multi-rate temporal oversampling physics across WFS, DM, & clocks.
 *
 * Role:
 *   Verifies all four temporal-fidelity mechanisms enabled when running the optical simulation at
 *   `oversample = 2..4x` above the fastest WFS frame rate:
 *     1. Sub-frame WFS exposure integration: exact `100%, 75%, 50%, 25%, 0%` step-arrival weights
 *        and `sinc(pi * f * T_exp)` high-frequency temporal roll-off vs `1x` aliasing.
 *     2. DM analytical ZOH subframe-mean (`act_pos_render`) matching continuum `1 - (tau/T) *
 *        (1 - exp(-T/tau))` across `K = 1, 2, 4` (eliminating right-endpoint stroke bias) plus
 *        fractional-frame `delay_us` transport latency (`625 us = 1.25` base frames).
 *     3. Pyramid WFS subframe modulation (`sync_arc` & `interleaved` vs `full` + `calib_fast`
 *        static parity on CPU and CUDA, plus physical mid-exposure modulation-phase cross-talk).
 *     4. Stage-1 / Stage-2 fractional clock offset (`clock_offset_us`), clock drift
 *        (`clock_drift_ppm`), and CPU/CUDA linear wavefront interpolation (`beam_init_lerp`).
 *
 * Rationale:
 *   Operating at `1x` WFS frame rate collapses detector boxcar integration to an impulse sample,
 *   evaluates right-endpoint DM settling, quantizes pure delays to integer frames, and forces
 *   synchronous inter-stage clocks. These deterministic analytical tests guarantee that `2..4x`
 *   oversampling reproduces exact continuum temporal physics without steady-state bias.
 */
void test_temporal_oversampling_physics(void)
{
    printf("\n=== 15. Multi-Rate Temporal Oversampling Physics ===\n");

    char det[192];
    char err[256];

    /* --- 15a. WFS mid-frame step arrival partitioning & sinc(pi * f * T_exp) roll-off --- */
    {
        static const char *const ini_step =
            "[bench]\n"
            "nwf = 64\n"
            "pup_diam = 0.90\n"
            "master_hz = 1000.0\n"
            "oversample = 4\n"
            "atm_interp = 0\n"
            "out_beam = b_in\n"
            "wf_unit = 0\n"
            "backend = cpu\n"
            "[pyrwfs.wfs]\n"
            "in = b_in\n"
            "out_cam = csim_wfs\n"
            "ncam = 32\n"
            "lambda_um = 0.75\n"
            "mod_rad = 3.0\n"
            "mod_npts = 8\n"
            "mod_mode = full\n"
            "flux_ph = 1.0e6\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = float32\n";

        cacaosim_bench_cfg_t bcfg;
        cacaosim_bench_ctx_t bctx;
        int rc = cacaosim_bench_parse_str(ini_step, &bcfg, err, sizeof(err));
        if (rc == 0)
        {
            rc = cacaosim_bench_init(&bctx, &bcfg, NULL, 0, err, sizeof(err));
        }

        const uint32_t nwf  = 64;
        const size_t   npix = (size_t) nwf * nwf;
        const size_t   ncam = 32u * 32u;
        float *wf_zero      = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *wf_tilt      = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *wf_osc       = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *im_ref       = (float *) calloc(ncam, sizeof(float));
        float *im_full      = (float *) calloc(ncam, sizeof(float));

        for (uint32_t y = 0; y < nwf; y++)
        {
            for (uint32_t x = 0; x < nwf; x++)
            {
                float xn                = ((float) x - 31.5f) / 28.8f;
                wf_tilt[y * nwf + x]    = 0.015f * xn;
            }
        }

        int s_wfs = (rc == 0) ? cacaosim_bench_find_sensor(&bctx, "wfs") : -1;
        if (rc == 0 && s_wfs >= 0)
        {
            for (int k = 0; k < 4; k++)
            {
                cacaosim_bench_step(&bctx, wf_zero, NULL, 1.0f, NULL);
            }
            memcpy(im_ref, cacaosim_bench_sensor_f32(&bctx, s_wfs), ncam * sizeof(float));

            for (int k = 0; k < 4; k++)
            {
                cacaosim_bench_step(&bctx, wf_tilt, NULL, 1.0f, NULL);
            }
            memcpy(im_full, cacaosim_bench_sensor_f32(&bctx, s_wfs), ncam * sizeof(float));

            double norm2     = 0.0;
            double max_w_err = 0.0;
            for (size_t i = 0; i < ncam; i++)
            {
                double di = (double) im_full[i] - (double) im_ref[i];
                norm2 += di * di;
            }

            double meas_w[5] = { 0 };
            for (int m = 0; m <= 4; m++)
            {
                for (int k = 0; k < 4; k++)
                {
                    const float *w = (k >= m) ? wf_tilt : wf_zero;
                    cacaosim_bench_step(&bctx, w, NULL, 1.0f, NULL);
                }
                const float *im_m = cacaosim_bench_sensor_f32(&bctx, s_wfs);
                double       dot  = 0.0;
                for (size_t i = 0; i < ncam; i++)
                {
                    dot += ((double) im_m[i] - (double) im_ref[i]) *
                           ((double) im_full[i] - (double) im_ref[i]);
                }
                meas_w[m]   = (norm2 > 1e-20) ? (dot / norm2) : -1.0;
                double w_th = 1.0 - 0.25 * (double) m;
                max_w_err   = fmax(max_w_err, fabs(meas_w[m] - w_th));
            }
            snprintf(det, sizeof(det), "weights=[%.2f,%.2f,%.2f,%.2f,%.2f], max|err|=%.2e",
                     meas_w[0], meas_w[1], meas_w[2], meas_w[3], meas_w[4], max_w_err);
            check_cond(max_w_err < 1e-5, "WFS 4x subframe step-arrival weights", det);

            /*
             * 1 cycle / T_exp sinusoid sampled at midpoint phases pi/4, 3pi/4, 5pi/4, 7pi/4:
             * Project onto antisymmetric push-pull slope mode 0.5*(I(+w) - I(-w)) so quadratic
             * intra-frame optical-gain drop (even in w) is separated from linear slope (odd in w).
             */
            float *im_neg = (float *) calloc(ncam, sizeof(float));
            for (size_t i = 0; i < npix; i++)
            {
                wf_osc[i] = -wf_tilt[i];
            }
            for (int k = 0; k < 4; k++)
            {
                cacaosim_bench_step(&bctx, wf_osc, NULL, 1.0f, NULL);
            }
            memcpy(im_neg, cacaosim_bench_sensor_f32(&bctx, s_wfs), ncam * sizeof(float));

            double lin_n2 = 0.0;
            for (size_t i = 0; i < ncam; i++)
            {
                double dl = 0.5 * ((double) im_full[i] - (double) im_neg[i]);
                lin_n2 += dl * dl;
            }

            for (int k = 0; k < 4; k++)
            {
                float s = sinf(2.0f * CACAOSIM_PI_F * ((float) k + 0.5f) * 0.25f);
                for (size_t i = 0; i < npix; i++)
                {
                    wf_osc[i] = s * wf_tilt[i];
                }
                cacaosim_bench_step(&bctx, wf_osc, NULL, 1.0f, NULL);
            }
            const float *im_osc = cacaosim_bench_sensor_f32(&bctx, s_wfs);
            double       dot_o  = 0.0;
            for (size_t i = 0; i < ncam; i++)
            {
                double dl = 0.5 * ((double) im_full[i] - (double) im_neg[i]);
                dot_o += ((double) im_osc[i] - (double) im_ref[i]) * dl;
            }
            double gain_4x = (lin_n2 > 1e-20) ? fabs(dot_o / lin_n2) : 1.0;

            /* Compare against 1x impulse sampling at t_0 (phase pi/4 -> sin = 0.7071 alias) */
            bcfg.oversample = 1;
            cacaosim_bench_ctx_t bctx_1x;
            cacaosim_bench_init(&bctx_1x, &bcfg, NULL, 0, err, sizeof(err));
            float s0 = sinf(0.25f * CACAOSIM_PI_F);
            for (size_t i = 0; i < npix; i++)
            {
                wf_osc[i] = s0 * wf_tilt[i];
            }
            cacaosim_bench_step(&bctx_1x, wf_osc, NULL, 1.0f, NULL);
            const float *im_1x = cacaosim_bench_sensor_f32(&bctx_1x, 0);
            double       dot_1 = 0.0;
            for (size_t i = 0; i < ncam; i++)
            {
                double dl = 0.5 * ((double) im_full[i] - (double) im_neg[i]);
                dot_1 += ((double) im_1x[i] - (double) im_ref[i]) * dl;
            }
            double gain_1x = (lin_n2 > 1e-20) ? fabs(dot_1 / lin_n2) : 0.0;
            cacaosim_bench_free(&bctx_1x);
            free(im_neg);

            snprintf(det, sizeof(det), "|G(f_exp)|: 4x=%.2e vs 1x_alias=%.3f", gain_4x, gain_1x);
            check_cond(gain_4x < 1e-5 && gain_1x > 0.65,
                       "WFS sinc(pi*f*T) null vs 1x Nyquist aliasing", det);
            cacaosim_bench_free(&bctx);
        }
        else
        {
            check_cond(0, "WFS 4x subframe step-arrival weights", err);
        }

        free(im_full);
        free(im_ref);
        free(wf_osc);
        free(wf_tilt);
        free(wf_zero);
    }

    /* --- 15b. DM analytical ZOH subframe-mean & fractional-frame delay_us invariance --- */
    {
        const double T_sec   = 0.0005;
        const double tau_sec = 0.0002;
        const double exact_m = 1.0 - (tau_sec / T_sec) * (1.0 - exp(-T_sec / tau_sec));
        const double r_end   = 1.0 - exp(-T_sec / tau_sec);

        double max_zoh_err = 0.0;
        double no_mean_1x  = 0.0;
        const int ks[3]    = { 1, 2, 4 };
        for (int idx = 0; idx < 3; idx++)
        {
            int               K    = ks[idx];
            cacaosim_dm_cfg_t dcfg = {
                .nact_x = 4, .nact_y = 4, .nwf = 32, .dm_diam = 0.9f, .if_coupling = 0.2f,
                .refl_scale = 1.0f, .max_stroke = 10.0f, .dac_bits = 0, .dyn_mode = 1,
                .dt_sec = (float) (T_sec / (double) K), .tau_sec = (float) tau_sec,
                .delay_sec = 0.0f, .no_zoh_mean = 0, .backend = CACAOSIM_BACKEND_CPU
            };
            cacaosim_dm_ctx_t dm;
            cacaosim_dm_init(&dm, &dcfg, NULL);
            float cmd[16];
            float opd[32 * 32];
            for (int a = 0; a < 16; a++)
            {
                cmd[a] = 1.0f;
            }
            double sum_render = 0.0;
            for (int k = 0; k < K; k++)
            {
                cacaosim_dm_step(&dm, cmd, NULL, 0.0f, (float) tau_sec, 10.0f, opd);
                sum_render += (double) dm.act_pos_render[5];
            }
            sum_render /= (double) K;
            max_zoh_err = fmax(max_zoh_err, fabs(sum_render - exact_m));
            cacaosim_dm_free(&dm);
        }

        /* Verify legacy right-endpoint mode (`no_zoh_mean = 1`) reproduces `1 - exp(-T/tau)` */
        {
            cacaosim_dm_cfg_t dcfg = {
                .nact_x = 4, .nact_y = 4, .nwf = 32, .dm_diam = 0.9f, .if_coupling = 0.2f,
                .refl_scale = 1.0f, .max_stroke = 10.0f, .dac_bits = 0, .dyn_mode = 1,
                .dt_sec = (float) T_sec, .tau_sec = (float) tau_sec, .no_zoh_mean = 1,
                .backend = CACAOSIM_BACKEND_CPU
            };
            cacaosim_dm_ctx_t dm;
            cacaosim_dm_init(&dm, &dcfg, NULL);
            float cmd[16];
            float opd[32 * 32];
            for (int a = 0; a < 16; a++)
            {
                cmd[a] = 1.0f;
            }
            cacaosim_dm_step(&dm, cmd, NULL, 0.0f, (float) tau_sec, 10.0f, opd);
            no_mean_1x = (double) dm.act_pos_render[5];
            cacaosim_dm_free(&dm);
        }

        snprintf(det, sizeof(det), "exact=%.5f, max|err(K=1,2,4)|=%.2e (no_mean=%.5f)", exact_m,
                 max_zoh_err, no_mean_1x);
        check_cond(max_zoh_err < 1e-5 && fabs(no_mean_1x - r_end) < 1e-5,
                   "DM analytical ZOH subframe-mean (K=1,2,4)", det);

        /* Verify 2nd-order underdamped ZOH subframe-mean matches fine K=64 quadrature */
        double m2_k[2]       = { 0.0, 0.0 };
        const int ks2[2]     = { 1, 64 };
        for (int idx = 0; idx < 2; idx++)
        {
            int               K    = ks2[idx];
            cacaosim_dm_cfg_t dcfg = {
                .nact_x = 4, .nact_y = 4, .nwf = 32, .dm_diam = 0.9f, .if_coupling = 0.2f,
                .refl_scale = 1.0f, .max_stroke = 10.0f, .dac_bits = 0, .dyn_mode = 2,
                .dt_sec = (float) (T_sec / (double) K), .f0_hz = 2200.0f, .zeta = 0.55f,
                .no_zoh_mean = 0, .backend = CACAOSIM_BACKEND_CPU
            };
            cacaosim_dm_ctx_t dm;
            cacaosim_dm_init(&dm, &dcfg, NULL);
            float cmd[16];
            float opd[32 * 32];
            for (int a = 0; a < 16; a++)
            {
                cmd[a] = 1.0f;
            }
            for (int k = 0; k < K; k++)
            {
                cacaosim_dm_step(&dm, cmd, NULL, 0.0f, 0.0001f, 10.0f, opd);
                m2_k[idx] += (double) dm.act_pos_render[5];
            }
            m2_k[idx] /= (double) K;
            cacaosim_dm_free(&dm);
        }
        snprintf(det, sizeof(det), "K=1: %.6f vs K=64: %.6f (|diff|=%.2e)", m2_k[0], m2_k[1],
                 fabs(m2_k[0] - m2_k[1]));
        check_cond(fabs(m2_k[0] - m2_k[1]) < 1e-5,
                   "DM 2nd-order ZOH exact subframe-mean integral", det);

        /* Fractional-frame delay_us = 625 us at 2 kHz x 4 = 8 kHz (5.0 sub-ticks = 1.25 frames) */
        static const char *const ini_dly =
            "[bench]\n"
            "nwf = 64\n"
            "pup_diam = 0.90\n"
            "master_hz = 2000.0\n"
            "oversample = 4\n"
            "out_beam = b_in\n"
            "backend = cpu\n"
            "[dm.dm0]\n"
            "in = b_in\n"
            "out = b_dm\n"
            "in_cmd = dm00disp\n"
            "nact_x = 8\n"
            "nact_y = 8\n"
            "dac_bits = 0\n"
            "dyn_mode = 0\n"
            "delay_us = 625.0\n"
            "[pyrwfs.wfs]\n"
            "in = b_dm\n"
            "out_cam = csim_wfs\n"
            "ncam = 32\n"
            "lambda_um = 0.75\n"
            "mod_rad = 3.0\n"
            "mod_npts = 8\n"
            "mod_mode = full\n"
            "flux_ph = 1.0e6\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "bias_adu = 0.0\n"
            "out_dtype = float32\n";

        cacaosim_bench_cfg_t dly_cfg;
        cacaosim_bench_ctx_t dly_ctx;
        if (cacaosim_bench_parse_str(ini_dly, &dly_cfg, err, sizeof(err)) == 0 &&
            cacaosim_bench_init(&dly_ctx, &dly_cfg, NULL, 0, err, sizeof(err)) == 0)
        {
            const size_t ncam = 32u * 32u;
            float *im0        = (float *) calloc(ncam, sizeof(float));
            float *im_ss      = (float *) calloc(ncam, sizeof(float));
            float *cmd        = cacaosim_bench_dm_cmd_ptr(&dly_ctx, 0);

            /* Settle zero baseline */
            for (int k = 0; k < 12; k++)
            {
                cacaosim_bench_step(&dly_ctx, NULL, NULL, 0.0f, NULL);
            }
            memcpy(im0, cacaosim_bench_sensor_f32(&dly_ctx, 0), ncam * sizeof(float));

            /* Apply small poke at start of frame 0 (sub-tick 0); delay = 5 sub-ticks */
            cmd[27] = 0.01f;
            double resp[3] = { 0.0, 0.0, 0.0 };
            float *fr_buf[3];
            for (int f = 0; f < 3; f++)
            {
                fr_buf[f] = (float *) calloc(ncam, sizeof(float));
                for (int k = 0; k < 4; k++)
                {
                    cacaosim_bench_step(&dly_ctx, NULL, NULL, 0.0f, NULL);
                }
                memcpy(fr_buf[f], cacaosim_bench_sensor_f32(&dly_ctx, 0), ncam * sizeof(float));
            }
            memcpy(im_ss, fr_buf[2], ncam * sizeof(float));

            double n2 = 0.0;
            for (size_t i = 0; i < ncam; i++)
            {
                double d = (double) im_ss[i] - (double) im0[i];
                n2 += d * d;
            }
            for (int f = 0; f < 3; f++)
            {
                double dot = 0.0;
                for (size_t i = 0; i < ncam; i++)
                {
                    dot += ((double) fr_buf[f][i] - (double) im0[i]) *
                           ((double) im_ss[i] - (double) im0[i]);
                }
                resp[f] = (n2 > 1e-20) ? (dot / n2) : -1.0;
                free(fr_buf[f]);
            }
            snprintf(det, sizeof(det), "fr[0..2]=[%.3f, %.3f, %.3f] (expect 0, 0.75, 1)", resp[0],
                     resp[1], resp[2]);
            check_cond(fabs(resp[0]) < 1e-5 && fabs(resp[1] - 0.75) < 1e-4 &&
                           fabs(resp[2] - 1.0) < 1e-5,
                       "DM delay_us=625us fractional 1.25-frame step", det);

            free(im_ss);
            free(im0);
            cacaosim_bench_free(&dly_ctx);
        }
    }

    /* --- 15c. Pyramid WFS subframe modulation (`sync_arc`, `interleaved`, `calib_fast`) --- */
    {
        const uint32_t nwf  = 64;
        const uint32_t ncam = 32;
        const size_t   npix = (size_t) nwf * nwf;
        const size_t   nc2  = (size_t) ncam * ncam;
        float *pup          = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *wf_ab        = (float *) cacaosim_aligned_calloc(npix, sizeof(float));
        float *wf_zero      = (float *) cacaosim_aligned_calloc(npix, sizeof(float));

        cacaosim_pupil_cfg_t pcfg = { .nwf = nwf, .pup_diam = 0.90f, .cobs = 0.30f };
        cacaosim_make_pupil(&pcfg, pup);
        cacaosim_make_ncpa(nwf, 0.90f, pup, 0.07f, 314ULL, wf_ab);

        float *im_ref_full = (float *) calloc(nc2, sizeof(float));
        float *im_tmp      = (float *) calloc(nc2, sizeof(float));

        int      has_gpu     = cacaosim_cuda_available();
        int      nb          = has_gpu ? 2 : 1;
        double   max_rel_mod = 0.0;
        for (int bi = 0; bi < nb; bi++)
        {
            int32_t backend = (bi == 0) ? CACAOSIM_BACKEND_CPU : CACAOSIM_BACKEND_CUDA;
            for (int mode = 0; mode <= 2; mode++)
            {
                cacaosim_pyrwfs_cfg_t p_cfg = {
                    .nwf = nwf, .pad_factor = 2, .ncam = ncam, .pup_diam = 0.90f,
                    .lambda_um = 0.75f, .mod_rad_ld = 3.0f, .mod_npts = 16, .pup_sep = 0.50f,
                    .fstop_frac = 0.45f, .wf_unit = CACAOSIM_WFUNIT_OPD_UM, .ref_lambda = 0.75f,
                    .mod_subframe_mode = mode, .mod_rev = 1, .mod_subframes = 4u,
                    .backend = backend,
                    .det = { .flux_ph = 1.0e5f, .shutter = 1, .photon_noise = 0, .ron_e = 0.0f,
                             .gain_eadu = 1.0f, .bias_adu = 0.0f, .sat_adu = 1.0e9f,
                             .out_dtype = 1 }
                };
                cacaosim_pyrwfs_ctx_t p_ctx;
                cacaosim_pyrwfs_init(&p_ctx, &p_cfg, pup, NULL, NULL);
                for (int k = 0; k < 4; k++)
                {
                    cacaosim_pyrwfs_accum_subframe(&p_ctx, pup, NULL, wf_ab, NULL, NULL, NULL,
                                                   1.0f, 3.0f);
                }
                cacaosim_pyrwfs_readout(&p_ctx, &p_cfg.det, NULL, im_tmp);

                if (bi == 0 && mode == 0)
                {
                    memcpy(im_ref_full, im_tmp, nc2 * sizeof(float));
                }
                else
                {
                    double d2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < nc2; i++)
                    {
                        double d = (double) im_tmp[i] - (double) im_ref_full[i];
                        d2 += d * d;
                        r2 += (double) im_ref_full[i] * (double) im_ref_full[i];
                    }
                    max_rel_mod = fmax(max_rel_mod, sqrt(d2 / fmax(r2, 1e-20)));
                }

                /* Also verify 1-tick `force_full_mod = 1` (used by `.calib_fast`) on `sync_arc` */
                if (mode == CACAOSIM_PYRMOD_SYNC_ARC)
                {
                    p_ctx.force_full_mod = 1;
                    cacaosim_pyrwfs_accum_subframe(&p_ctx, pup, NULL, wf_ab, NULL, NULL, NULL,
                                                   1.0f, 3.0f);
                    cacaosim_pyrwfs_readout(&p_ctx, &p_cfg.det, NULL, im_tmp);
                    double d2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < nc2; i++)
                    {
                        double d = (double) im_tmp[i] - (double) im_ref_full[i];
                        d2 += d * d;
                        r2 += (double) im_ref_full[i] * (double) im_ref_full[i];
                    }
                    max_rel_mod = fmax(max_rel_mod, sqrt(d2 / fmax(r2, 1e-20)));
                }
                cacaosim_pyrwfs_free(&p_ctx);
            }
        }
        snprintf(det, sizeof(det), "max rel L2 (sync_arc/interleaved/calib_fast%s) = %.2e",
                 has_gpu ? " CPU+CUDA" : " CPU", max_rel_mod);
        check_cond(max_rel_mod < 1e-5,
                   "PyWFS sync_arc/interleaved static parity", det);

        /* Half-exposure transient poke: `sync_arc` captures physical piezo-arc cross-talk */
        float *im_flat = (float *) calloc(nc2, sizeof(float));
        float *im_sync = (float *) calloc(nc2, sizeof(float));
        float *im_fhalf = (float *) calloc(nc2, sizeof(float));
        for (int mode = 0; mode <= 1; mode++)
        {
            cacaosim_pyrwfs_cfg_t p_cfg = {
                .nwf = nwf, .pad_factor = 2, .ncam = ncam, .pup_diam = 0.90f, .lambda_um = 0.75f,
                .mod_rad_ld = 3.0f, .mod_npts = 16, .pup_sep = 0.50f, .fstop_frac = 0.45f,
                .wf_unit = CACAOSIM_WFUNIT_OPD_UM, .ref_lambda = 0.75f,
                .mod_subframe_mode = mode, .mod_rev = 1, .mod_subframes = 4u,
                .backend = CACAOSIM_BACKEND_CPU,
                .det = { .flux_ph = 1.0e5f, .shutter = 1, .photon_noise = 0, .ron_e = 0.0f,
                         .gain_eadu = 1.0f, .bias_adu = 0.0f, .sat_adu = 1.0e9f, .out_dtype = 1 }
            };
            cacaosim_pyrwfs_ctx_t p_ctx;
            cacaosim_pyrwfs_init(&p_ctx, &p_cfg, pup, NULL, NULL);
            if (mode == 0)
            {
                for (int k = 0; k < 4; k++)
                {
                    cacaosim_pyrwfs_accum_subframe(&p_ctx, pup, NULL, wf_zero, NULL, NULL, NULL,
                                                   0.0f, 3.0f);
                }
                cacaosim_pyrwfs_readout(&p_ctx, &p_cfg.det, NULL, im_flat);
            }
            for (int k = 0; k < 4; k++)
            {
                const float *w = (k < 2) ? wf_ab : wf_zero;
                cacaosim_pyrwfs_accum_subframe(&p_ctx, pup, NULL, w, NULL, NULL, NULL, 1.0f, 3.0f);
            }
            cacaosim_pyrwfs_readout(&p_ctx, &p_cfg.det, NULL, (mode == 0) ? im_fhalf : im_sync);
            cacaosim_pyrwfs_free(&p_ctx);
        }
        double diff_xtalk = 0.0, ref_sig = 0.0;
        for (size_t i = 0; i < nc2; i++)
        {
            double ds = (double) im_sync[i] - (double) im_flat[i];
            double df = (double) im_fhalf[i] - (double) im_flat[i];
            diff_xtalk += (ds - df) * (ds - df);
            ref_sig    += df * df;
        }
        double rel_xtalk = sqrt(diff_xtalk / fmax(ref_sig, 1e-20));
        snprintf(det, sizeof(det), "half-frame arc vs full-ring rel L2 = %.3f (> 0.05)",
                 rel_xtalk);
        check_cond(rel_xtalk > 0.05, "PyWFS sync_arc captures mid-frame arc cross-talk", det);

        free(im_fhalf);
        free(im_sync);
        free(im_flat);
        free(im_tmp);
        free(im_ref_full);
        free(wf_zero);
        free(wf_ab);
        free(pup);
    }

    /* --- 15d. Stage-1/Stage-2 clock skew (`clock_offset_us`), drift, & lerp parity --- */
    {
        static const char *const ini_clk =
            "[bench]\n"
            "nwf = 64\n"
            "pup_diam = 0.90\n"
            "master_hz = 2000.0\n"
            "oversample = 4\n"
            "out_beam = b_in\n"
            "backend = cpu\n"
            "[splitter.sp]\n"
            "in = b_in\n"
            "out_refl = b1\n"
            "out_trans = b2\n"
            "mode = gray\n"
            "r_gray = 0.5\n"
            "t_gray = 0.5\n"
            "[pyrwfs.wfs1]\n"
            "in = b1\n"
            "out_cam = csim_wfs1\n"
            "ncam = 32\n"
            "mod_rad = 0.0\n"
            "clock_offset_us = 0.0\n"
            "clock_drift_ppm = 0.0\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "out_dtype = float32\n"
            "[pyrwfs.wfs2]\n"
            "in = b2\n"
            "out_cam = csim_wfs2\n"
            "ncam = 32\n"
            "mod_rad = 0.0\n"
            "clock_offset_us = 250.0\n"
            "clock_drift_ppm = 10000.0\n"
            "photon_noise = 0\n"
            "ron_e = 0.0\n"
            "out_dtype = float32\n";

        cacaosim_bench_cfg_t ccfg;
        cacaosim_bench_ctx_t cctx;
        if (cacaosim_bench_parse_str(ini_clk, &ccfg, err, sizeof(err)) == 0 &&
            cacaosim_bench_init(&cctx, &ccfg, NULL, 0, err, sizeof(err)) == 0)
        {
            int s1 = cacaosim_bench_find_sensor(&cctx, "wfs1");
            int s2 = cacaosim_bench_find_sensor(&cctx, "wfs2");
            int first_rd1 = -1, first_rd2 = -1;
            for (int t = 0; t < 400; t++)
            {
                uint64_t p1 = cctx.nodes[cctx.sensor_node_idx[s1]].pyrwfs_ctx.frame_seq;
                uint64_t p2 = cctx.nodes[cctx.sensor_node_idx[s2]].pyrwfs_ctx.frame_seq;
                cacaosim_bench_step(&cctx, NULL, NULL, 0.0f, NULL);
                if (first_rd1 < 0 &&
                    cctx.nodes[cctx.sensor_node_idx[s1]].pyrwfs_ctx.frame_seq > p1)
                {
                    first_rd1 = t;
                }
                if (first_rd2 < 0 &&
                    cctx.nodes[cctx.sensor_node_idx[s2]].pyrwfs_ctx.frame_seq > p2)
                {
                    first_rd2 = t;
                }
            }
            uint64_t tot1 = cctx.nodes[cctx.sensor_node_idx[s1]].pyrwfs_ctx.frame_seq;
            uint64_t tot2 = cctx.nodes[cctx.sensor_node_idx[s2]].pyrwfs_ctx.frame_seq;
            snprintf(det, sizeof(det), "first_tick=(%d vs %d), readouts_100fr=(%lu vs %lu)",
                     first_rd1, first_rd2, (unsigned long) tot1, (unsigned long) tot2);
            check_cond(first_rd1 == 3 && first_rd2 == 1 && tot1 == 100u && tot2 == 101u,
                       "Inter-stage clock_offset_us & clock_drift_ppm", det);
            cacaosim_bench_free(&cctx);
        }

        /* Linear wavefront interpolation CPU vs CUDA parity */
        const uint32_t nwf_l = 64u;
        const size_t   np    = (size_t) nwf_l * nwf_l;
        float *pup = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        float *w0  = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        float *w1  = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        float *oc  = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        float *ac  = (float *) cacaosim_aligned_calloc(np, sizeof(float));
        for (size_t i = 0; i < np; i++)
        {
            pup[i] = 0.85f;
            w0[i]  = 0.1f * sinf((float) i * 0.03f);
            w1[i]  = -0.2f * cosf((float) i * 0.05f);
        }
        cacaosim_beam_init_lerp_cpu(pup, NULL, w0, w1, 0.375f, NULL, 0.5f, nwf_l, oc, ac);
        double max_lerp_err = 0.0;
        for (size_t i = 0; i < np; i++)
        {
            double ref = 0.5 * (0.625 * (double) w0[i] + 0.375 * (double) w1[i]);
            max_lerp_err = fmax(max_lerp_err, fabs((double) oc[i] - ref));
        }
        if (cacaosim_cuda_available())
        {
            float *dp  = cacaosim_cuda_alloc_f32(np);
            float *d0  = cacaosim_cuda_alloc_f32(np);
            float *d1  = cacaosim_cuda_alloc_f32(np);
            float *do_ = cacaosim_cuda_alloc_f32(np);
            float *da  = cacaosim_cuda_alloc_f32(np);
            float *hg  = (float *) calloc(np, sizeof(float));
            cacaosim_cuda_h2d_f32(dp, pup, np, NULL);
            cacaosim_cuda_h2d_f32(d0, w0, np, NULL);
            cacaosim_cuda_h2d_f32(d1, w1, np, NULL);
            cacaosim_cuda_beam_init_lerp(dp, NULL, d0, d1, 0.375f, NULL, 0.5f, nwf_l, do_, da,
                                         NULL);
            cacaosim_cuda_d2h_f32(hg, do_, np, NULL);
            cacaosim_cuda_stream_sync(NULL);
            for (size_t i = 0; i < np; i++)
            {
                max_lerp_err = fmax(max_lerp_err, fabs((double) hg[i] - (double) oc[i]));
            }
            free(hg);
            cacaosim_cuda_free_f32(da);
            cacaosim_cuda_free_f32(do_);
            cacaosim_cuda_free_f32(d1);
            cacaosim_cuda_free_f32(d0);
            cacaosim_cuda_free_f32(dp);
        }
        snprintf(det, sizeof(det), "max |err| = %.2e", max_lerp_err);
        check_cond(max_lerp_err < 1e-6, "Sub-tick linear WF interpolation parity", det);
        free(ac);
        free(oc);
        free(w1);
        free(w0);
        free(pup);
    }
}


