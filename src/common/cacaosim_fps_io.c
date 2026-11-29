// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_fps_io.c
 * @brief   Shared MILK FPS input-stream binding, beam photometry, dispersion, and registration I/O
 */

#include <stdlib.h>
#include <string.h>

#include "common/cacaosim_fps_io.h"
#include "pupil/cacaosim_pupil.h"

static void connect_if_named(const char *name, IMGID *out)
{
    out->ID = -1;
    if (name != NULL && name[0] != '\0')
    {
        *out = stream_connect(name);
    }
}

static const float *valid_f32_2d(const IMGID *img, uint32_t nwf)
{
    if (img->ID != -1 && img->md->datatype == _DATATYPE_FLOAT && img->md->size[0] == nwf)
    {
        return img->im->array.F;
    }
    return NULL;
}

int cacaosim_fps_sensor_open(
    cacaosim_fps_sensor_io_t      *io,
    const cacaosim_fps_in_names_t *names,
    uint32_t                       req_nwf,
    float                          pup_diam,
    const cacaosim_reg_t          *reg)
{
    memset(io, 0, sizeof(*io));
    io->names      = *names;
    io->img_pup.ID = io->img_beam.ID = io->img_dm.ID = -1;
    io->img_wf.ID = io->img_amp.ID = io->img_ncpa.ID = -1;
    io->init_b_nwl                                   = 1u;

    connect_if_named(names->in_pup, &io->img_pup);
    io->nwf  = (io->img_pup.ID != -1) ? io->img_pup.md->size[0] : req_nwf;
    io->npix = (uint64_t) io->nwf * io->nwf;

    if (io->img_pup.ID != -1 && io->img_pup.md->datatype == _DATATYPE_FLOAT)
    {
        io->pup_ptr = io->img_pup.im->array.F;
    }
    else
    {
        io->fallback_pup = (float *) cacaosim_aligned_calloc((size_t) io->npix, sizeof(float));
        if (io->fallback_pup == NULL)
        {
            cacaosim_fps_sensor_close(io);
            return -1;
        }
        cacaosim_pupil_cfg_t pcfg = {
            .nwf        = io->nwf,
            .pup_diam   = pup_diam,
            .cobs       = 0.30f,
            .nspider    = 4,
            .spider_w   = 0.01f,
            .spider_deg = 45.0f,
        };
        cacaosim_make_pupil(&pcfg, io->fallback_pup);
        io->pup_ptr = io->fallback_pup;
    }

    if (names->in_beam != NULL && names->in_beam[0] != '\0')
    {
        io->img_beam = stream_connect(names->in_beam);
        if (io->img_beam.ID == -1)
        {
            imgid_free(&io->img_beam);
            io->img_beam = cacaosim_beam_shm_create(names->in_beam, io->nwf, 2);
            if (io->img_beam.ID != -1)
            {
                cacaosim_beam_shm_init_kw(io->img_beam.im);
            }
        }
    }

    connect_if_named(names->in_dm, &io->img_dm);
    connect_if_named(names->in_wf, &io->img_wf);
    connect_if_named(names->in_amp, &io->img_amp);
    connect_if_named(names->in_ncpa, &io->img_ncpa);
    io->ncpa_ptr = valid_f32_2d(&io->img_ncpa, io->nwf);

    if (reg != NULL)
    {
        io->reg = *reg;
        if (!cacaosim_reg_is_identity(&io->reg))
        {
            io->reg_buf = (float *) cacaosim_aligned_calloc(
                (size_t) CACAOSIM_MAX_LAMBDA * io->npix * 2u, sizeof(float));
        }
    }
    return 0;
}

void cacaosim_fps_sensor_close(cacaosim_fps_sensor_io_t *io)
{
    if (io == NULL)
    {
        return;
    }
    free(io->reg_buf);
    free(io->fallback_pup);
    io->reg_buf      = NULL;
    io->fallback_pup = NULL;

    IMGID *imgs[6] = {
        &io->img_ncpa, &io->img_amp, &io->img_wf, &io->img_dm, &io->img_beam, &io->img_pup,
    };
    for (int i = 0; i < 6; i++)
    {
        if (imgs[i]->ID != -1)
        {
            imgid_free(imgs[i]);
            imgs[i]->ID = -1;
        }
    }
}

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
    float                    *out_ext_weight)
{
    if (io == NULL || io->img_beam.ID == -1)
    {
        return;
    }
    float b_wl0 = 0.0f;
    float b_wl1 = 0.0f;
    if (cacaosim_beam_shm_read_poly_kw(io->img_beam.im, &io->init_b_nwl, &b_wl0, &b_wl1) &&
        io->init_b_nwl > 1u)
    {
        if (io->init_b_nwl > CACAOSIM_MAX_LAMBDA)
        {
            io->init_b_nwl = CACAOSIM_MAX_LAMBDA;
        }
        if (!cacaosim_beam_shm_read_poly_wls(io->img_beam.im, io->init_b_nwl, io->beam_lam))
        {
            for (uint32_t c = 0; c < io->init_b_nwl; c++)
            {
                float t         = (float) c / (float) (io->init_b_nwl - 1u);
                io->beam_lam[c] = (b_wl0 > 0.05f && b_wl1 > 0.05f) ? (b_wl0 + (b_wl1 - b_wl0) * t)
                                                                   : *io_lambda_um;
            }
        }
        if (out_has_in_lam != NULL && out_in_lam != NULL)
        {
            *out_has_in_lam = 1;
            memcpy(out_in_lam, io->beam_lam, io->init_b_nwl * sizeof(float));
        }
        if (*io_nlambda <= 0)
        {
            *io_nlambda = (int32_t) io->init_b_nwl;
            if (out_has_ext_lam != NULL && out_ext_lam != NULL && out_has_in_lam != NULL)
            {
                *out_has_ext_lam = 1;
                memcpy(out_ext_lam, io->beam_lam, io->init_b_nwl * sizeof(float));
            }
        }
        if (*io_lambda_um <= 0.05f && b_wl0 > 0.05f && b_wl1 > 0.05f)
        {
            *io_lambda_um = 0.5f * (b_wl0 + b_wl1);
        }
    }

    cacaosim_spec_t init_spec;
    if (use_beam_flux && cacaosim_beam_shm_read_spec(io->img_beam.im, &init_spec))
    {
        int32_t nl      = cacaosim_resolve_nlambda(*io_nlambda, io->init_b_nwl, bw_frac);
        *io_nlambda     = nl;
        int    have_lam = (out_has_ext_lam != NULL && *out_has_ext_lam != 0);
        float *lam_dst  = have_lam ? NULL : out_ext_lam;
        cacaosim_spec_sample_band(&init_spec, *io_lambda_um, bw_frac, nl, 0.001f, qe, lam_dst,
                                  out_ext_weight, NULL);
        if (out_has_ext_lam != NULL)
        {
            *out_has_ext_lam = 1;
        }
        if (out_has_ext_weight != NULL)
        {
            *out_has_ext_weight = 1;
        }
    }
}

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
    float                     dt_exp)
{
    memset(fr, 0, sizeof(*fr));
    fr->eff_flux = flux_ph;

    if (io->img_dm.ID == -1 && io->names.in_dm != NULL && io->names.in_dm[0] != '\0')
    {
        io->img_dm = stream_connect(io->names.in_dm);
    }
    if (io->img_wf.ID == -1 && io->names.in_wf != NULL && io->names.in_wf[0] != '\0')
    {
        io->img_wf = stream_connect(io->names.in_wf);
    }
    if (io->img_amp.ID == -1 && io->names.in_amp != NULL && io->names.in_amp[0] != '\0')
    {
        io->img_amp = stream_connect(io->names.in_amp);
    }

    if (io->img_beam.ID != -1 && cacaosim_beam_shm_is_valid(io->img_beam.im, io->nwf))
    {
        fr->is_beam = 1;

        cacaosim_spec_t b_spec;
        if (use_beam_flux && flux_ph >= 0.0f &&
            cacaosim_beam_shm_read_spec(io->img_beam.im, &b_spec))
        {
            uint32_t nav = (navg >= 1u) ? navg : 1u;
            float    dts = (frame_rate > 0.1f) ? (1.0f / frame_rate)
                                               : ((dt_exp > 1e-7f) ? dt_exp : 0.001f);
            fr->eff_flux = cacaosim_spec_sample_band(&b_spec, lambda_um, bw_frac, eff_nlam,
                                                     dts * (float) nav, qe, NULL, fr->dyn_weights,
                                                     NULL);
            fr->has_dyn_weights = 1;
        }

        uint32_t b_nwl = (io->img_beam.md->size[2] >= 4u) ? (io->img_beam.md->size[2] / 2u) : 1u;
        if (b_nwl > CACAOSIM_MAX_LAMBDA)
        {
            b_nwl = CACAOSIM_MAX_LAMBDA;
        }
        if (b_nwl > 1u && cacaosim_beam_shm_read_poly_wls(io->img_beam.im, b_nwl, io->beam_lam))
        {
            io->init_b_nwl       = b_nwl;
            fr->beam_lam_updated = 1;
        }
        fr->b_nwl    = b_nwl;
        fr->beam_lam = (io->init_b_nwl == b_nwl && b_nwl > 1u) ? io->beam_lam : NULL;

        cacaosim_beam_shm_read_disp(io->img_beam.im, &io->b_disp);
        fr->eff_disp = &io->b_disp;
        if (io->reg_buf != NULL)
        {
            if (cacaosim_disp_any_active(&io->b_disp))
            {
                if (io->b_disp.gen != io->reg_dgen || !cacaosim_disp_any_active(&io->b_disp_reg))
                {
                    cacaosim_disp_apply_reg(&io->b_disp, &io->reg, &io->b_disp_reg);
                    io->b_disp_reg.gen = io->b_disp.gen;
                    io->reg_dgen       = io->b_disp.gen;
                }
                fr->eff_disp = &io->b_disp_reg;
            }
            else
            {
                io->b_disp_reg.active     = 0;
                io->b_disp_reg.wfe_active = 0;
                io->b_disp_reg.pup_active = 0;
            }
        }
        fr->b_diam   = cacaosim_beam_shm_read_diam(io->img_beam.im, 8.0f);
        fr->b_pmode  = cacaosim_beam_shm_read_poly_mode(io->img_beam.im, b_nwl);
        fr->b_opd    = io->img_beam.im->array.F;
        fr->b_amp    = io->img_beam.im->array.F + io->npix;
        fr->b_stride = io->npix * 2u;

        if (io->reg_buf != NULL)
        {
            for (uint32_t c = 0; c < b_nwl; c++)
            {
                cacaosim_beam_relay_cpu(fr->b_opd + (uint64_t) c * fr->b_stride,
                                        fr->b_amp + (uint64_t) c * fr->b_stride, NULL, NULL,
                                        &io->reg, io->nwf,
                                        io->reg_buf + (uint64_t) c * fr->b_stride,
                                        io->reg_buf + (uint64_t) c * fr->b_stride + io->npix);
            }
            fr->b_opd = io->reg_buf;
            fr->b_amp = io->reg_buf + io->npix;
        }
        return;
    }

    fr->dm_ptr  = valid_f32_2d(&io->img_dm, io->nwf);
    fr->wf_ptr  = valid_f32_2d(&io->img_wf, io->nwf);
    fr->amp_ptr = valid_f32_2d(&io->img_amp, io->nwf);
}

IMAGE *cacaosim_fps_sensor_trig_src(const cacaosim_fps_sensor_io_t *io)
{
    if (io->img_beam.ID != -1)
    {
        return io->img_beam.im;
    }
    if (io->img_dm.ID != -1)
    {
        return io->img_dm.im;
    }
    return (io->img_wf.ID != -1) ? io->img_wf.im : NULL;
}
