// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    cacaosim_video.c
 * @brief   Fast OpenMP RGB24->YUV420p converter and streaming H.264/MP4 pipe to `ffmpeg`
 */

#include "common/cacaosim_raster.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

struct cs_video_writer
{
    int      pipe_fd;
    pid_t    child_pid;
    int      w;
    int      h;
    size_t   yuv_bytes;
    uint8_t *yuv_buf;
};

static int cs_is_executable(const char *path)
{
    return (path != NULL && path[0] != '\0' && access(path, X_OK) == 0);
}

int cs_video_find_ffmpeg(char *out_path, size_t cap)
{
    if (out_path == NULL || cap == 0u)
    {
        return -1;
    }
    const char *env_ff = getenv("FFMPEG_BIN");
    if (cs_is_executable(env_ff))
    {
        snprintf(out_path, cap, "%s", env_ff);
        return 0;
    }
    /* Search PATH */
    const char *path_env = getenv("PATH");
    if (path_env != NULL)
    {
        char copy[4096];
        snprintf(copy, sizeof(copy), "%s", path_env);
        char *saveptr = NULL;
        for (char *tok = strtok_r(copy, ":", &saveptr); tok != NULL;
             tok       = strtok_r(NULL, ":", &saveptr))
        {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/ffmpeg", tok);
            if (cs_is_executable(cand))
            {
                snprintf(out_path, cap, "%s", cand);
                return 0;
            }
        }
    }
    /* Check common user install locations */
    const char *home = getenv("HOME");
    if (home != NULL)
    {
        static const char *rel_cands[] = {
            ".local/bin/ffmpeg",
            ".local/envs/cacao/bin/ffmpeg",
            "miniforge3/bin/ffmpeg",
        };
        for (size_t i = 0; i < sizeof(rel_cands) / sizeof(rel_cands[0]); i++)
        {
            char cand[1024];
            snprintf(cand, sizeof(cand), "%s/%s", home, rel_cands[i]);
            if (cs_is_executable(cand))
            {
                snprintf(out_path, cap, "%s", cand);
                return 0;
            }
        }
    }
    return -1;
}

void cs_ras_to_yuv420p(const cs_raster_t *r, uint8_t *yuv_out)
{
    if (r == NULL || r->rgb == NULL || yuv_out == NULL || r->w <= 0 || r->h <= 0)
    {
        return;
    }
    const int      w     = r->w & ~1;
    const int      h     = r->h & ~1;
    const int      cw    = w / 2;
    const int      ch    = h / 2;
    const size_t   y_sz  = (size_t) w * (size_t) h;
    const size_t   uv_sz = (size_t) cw * (size_t) ch;
    uint8_t       *y_p   = yuv_out;
    uint8_t       *u_p   = yuv_out + y_sz;
    uint8_t       *v_p   = yuv_out + y_sz + uv_sz;
    const uint8_t *rgb   = r->rgb;
    const size_t   row_s = (size_t) r->w * 3u;

    /* Fixed-point BT.601 studio-swing RGB24 -> planar YUV420p */
    for (int y = 0; y < h; y++)
    {
        const uint8_t *srow = rgb + (size_t) y * row_s;
        uint8_t       *drow = y_p + (size_t) y * (size_t) w;
        for (int x = 0; x < w; x++)
        {
            int R   = srow[3 * x];
            int G   = srow[3 * x + 1];
            int B   = srow[3 * x + 2];
            int yv  = ((66 * R + 129 * G + 25 * B + 128) >> 8) + 16;
            drow[x] = (uint8_t) (yv < 0 ? 0 : (yv > 255 ? 255 : yv));
        }
    }

    for (int cy = 0; cy < ch; cy++)
    {
        const uint8_t *r0 = rgb + (size_t) (2 * cy) * row_s;
        const uint8_t *r1 = r0 + row_s;
        uint8_t       *du = u_p + (size_t) cy * (size_t) cw;
        uint8_t       *dv = v_p + (size_t) cy * (size_t) cw;
        for (int cx = 0; cx < cw; cx++)
        {
            int x0 = 6 * cx;
            int R  = (r0[x0] + r0[x0 + 3] + r1[x0] + r1[x0 + 3] + 2) >> 2;
            int G  = (r0[x0 + 1] + r0[x0 + 4] + r1[x0 + 1] + r1[x0 + 4] + 2) >> 2;
            int B  = (r0[x0 + 2] + r0[x0 + 5] + r1[x0 + 2] + r1[x0 + 5] + 2) >> 2;
            int uv = ((-38 * R - 74 * G + 112 * B + 128) >> 8) + 128;
            int vv = ((112 * R - 94 * G - 18 * B + 128) >> 8) + 128;
            du[cx] = (uint8_t) (uv < 0 ? 0 : (uv > 255 ? 255 : uv));
            dv[cx] = (uint8_t) (vv < 0 ? 0 : (vv > 255 ? 255 : vv));
        }
    }
}

cs_video_writer_t *cs_video_open(
    const char *out_mp4,
    int         w,
    int         h,
    double      fps,
    int         crf,
    const char *preset,
    int         threads)
{
    if (out_mp4 == NULL || out_mp4[0] == '\0' || w < 2 || h < 2 || fps <= 0.0)
    {
        return NULL;
    }
    char ffmpeg[1024];
    if (cs_video_find_ffmpeg(ffmpeg, sizeof(ffmpeg)) != 0)
    {
        return NULL;
    }

    int ew = w & ~1;
    int eh = h & ~1;

    /* Ensure parent directory exists */
    const char *slash = strrchr(out_mp4, '/');
    if (slash != NULL && slash > out_mp4)
    {
        char   dir[1024];
        size_t dlen = (size_t) (slash - out_mp4);
        if (dlen < sizeof(dir))
        {
            memcpy(dir, out_mp4, dlen);
            dir[dlen] = '\0';
            (void) cs_mkdir_p(dir);
        }
    }

    int pfd[2];
    if (pipe(pfd) != 0)
    {
        return NULL;
    }

    char dim_str[32], fps_str[32], crf_str[16], thr_str[16];
    snprintf(dim_str, sizeof(dim_str), "%dx%d", ew, eh);
    snprintf(fps_str, sizeof(fps_str), "%.4f", fps);
    snprintf(crf_str, sizeof(crf_str), "%d", (crf > 0 && crf <= 51) ? crf : 18);
    snprintf(thr_str, sizeof(thr_str), "%d", (threads > 0) ? threads : 16);
    const char *use_preset = (preset != NULL && preset[0] != '\0') ? preset : "superfast";

    pid_t pid = fork();
    if (pid < 0)
    {
        close(pfd[0]);
        close(pfd[1]);
        return NULL;
    }
    if (pid == 0)
    {
        /* Child: connect stdin to pipe read end, silence stdout/stderr */
        dup2(pfd[0], STDIN_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0)
        {
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        const char *argv_ff[] = {
            ffmpeg,       "-y",           "-loglevel", "error",      "-f",      "rawvideo",
            "-vcodec",    "rawvideo",     "-pix_fmt",  "yuv420p",    "-s",      dim_str,
            "-r",         fps_str,        "-i",        "-",          "-an",     "-c:v",
            "libx264",    "-preset",      use_preset,  "-threads",   thr_str,   "-crf",
            crf_str,      "-pix_fmt",     "yuv420p",   "-movflags",  "+faststart",
            out_mp4,      NULL,
        };
        execv(ffmpeg, (char *const *) argv_ff);
        _exit(127);
    }

    close(pfd[0]);
    signal(SIGPIPE, SIG_IGN);

    cs_video_writer_t *vw = (cs_video_writer_t *) calloc(1u, sizeof(cs_video_writer_t));
    if (vw == NULL)
    {
        close(pfd[1]);
        waitpid(pid, NULL, 0);
        return NULL;
    }
    vw->pipe_fd   = pfd[1];
    vw->child_pid = pid;
    vw->w         = ew;
    vw->h         = eh;
    vw->yuv_bytes = (size_t) ew * (size_t) eh * 3u / 2u;
    vw->yuv_buf   = (uint8_t *) malloc(vw->yuv_bytes);
    if (vw->yuv_buf == NULL)
    {
        close(pfd[1]);
        waitpid(pid, NULL, 0);
        free(vw);
        return NULL;
    }
    return vw;
}

static int cs_write_all(int fd, const uint8_t *buf, size_t n)
{
    size_t off = 0u;
    while (off < n)
    {
        ssize_t w = write(fd, buf + off, n - off);
        if (w < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            return -1;
        }
        off += (size_t) w;
    }
    return 0;
}

int cs_video_write_yuv420p(cs_video_writer_t *vw, const uint8_t *yuv, size_t nbytes)
{
    if (vw == NULL || yuv == NULL || nbytes != vw->yuv_bytes)
    {
        return -1;
    }
    return cs_write_all(vw->pipe_fd, yuv, nbytes);
}

int cs_video_write_frame(cs_video_writer_t *vw, const cs_raster_t *frame)
{
    if (vw == NULL || frame == NULL || frame->rgb == NULL)
    {
        return -1;
    }
    if ((frame->w & ~1) != vw->w || (frame->h & ~1) != vw->h)
    {
        return -1;
    }
    cs_ras_to_yuv420p(frame, vw->yuv_buf);
    return cs_write_all(vw->pipe_fd, vw->yuv_buf, vw->yuv_bytes);
}

int cs_video_close(cs_video_writer_t *vw)
{
    if (vw == NULL)
    {
        return -1;
    }
    close(vw->pipe_fd);
    int status = 0;
    int rc     = -1;
    if (waitpid(vw->child_pid, &status, 0) >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0)
    {
        rc = 0;
    }
    free(vw->yuv_buf);
    free(vw);
    return rc;
}
