/* Frame interpolation, optical flow / scene-cut readback and target-FPS conversion.
 *
 * Reuses afmf-linux's frame generation (src/framegen*.c, FidelityFX Optical Flow + afmf_interpolate)
 * offscreen, without a swapchain. https://github.com/serialexperimentslainnnn/afmf-linux
 * GPL-3.0-only (see LICENSE).
 */
#include <math.h>
#include <string.h>

#include "ffxvk.h"

void ffxvk_vfi_free(struct ffxvk_ctx *c)
{
    if (c->fg) { afmf_framegen_destroy(&c->dev, c->fg); c->fg = NULL; }
    if (c->cur_img) vkDestroyImage(c->device, c->cur_img, NULL);
    if (c->cur_mem) vkFreeMemory(c->device, c->cur_mem, NULL);
    c->cur_img = VK_NULL_HANDLE;
    c->cur_mem = VK_NULL_HANDLE;
    for (uint32_t k = 0; k < AFMF_MAX_COMPANIONS; k++) {
        if (c->out_imgs[k]) vkDestroyImage(c->device, c->out_imgs[k], NULL);
        if (c->out_mems[k]) vkFreeMemory(c->device, c->out_mems[k], NULL);
        c->out_imgs[k] = VK_NULL_HANDLE;
        c->out_mems[k] = VK_NULL_HANDLE;
        c->out_layouts[k] = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    ffxvk_free_buffer(c, &c->upload_buf, &c->upload_mem, &c->upload_ptr);
    ffxvk_free_buffer(c, &c->readback_buf, &c->readback_mem, &c->readback_ptr);
    c->fg_w = c->fg_h = 0;
}

static void set_modes(const char *perf, const char *search, const char *fast, int hud)
{
    g_cfg.performance = perf && !strcmp(perf, "quality")       ? AFMF_PERFORMANCE_QUALITY
                        : perf && !strcmp(perf, "performance") ? AFMF_PERFORMANCE_FAST
                                                               : AFMF_PERFORMANCE_AUTO;
    g_cfg.search_mode = search && !strcmp(search, "standard") ? AFMF_SEARCH_STANDARD
                        : search && !strcmp(search, "high")   ? AFMF_SEARCH_HIGH
                                                              : AFMF_SEARCH_AUTO;
    g_cfg.fast_motion = fast && !strcmp(fast, "repeat") ? AFMF_RESPONSE_REPEAT_FRAMES
                                                        : AFMF_RESPONSE_BLENDED_FRAMES;
    g_cfg.hud_detect = hud != 0;
}

/* Staging images and buffers per size; the framegen object per size and configuration. */
static int ensure_fg(struct ffxvk_ctx *c, uint32_t w, uint32_t h)
{
    if (w < 128 || h < 128) { ffxvk_set_err("width and height must be >= 128 pixels"); return -1; }
    if (c->fg_w != w || c->fg_h != h) {
        ffxvk_vfi_free(c);
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkResult r = ffxvk_make_image(c, w, h, VK_FORMAT_R8G8B8A8_UNORM, 1, usage, &c->cur_img, &c->cur_mem);
        c->cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        for (uint32_t k = 0; k < AFMF_MAX_COMPANIONS && r == VK_SUCCESS; k++)
            r = ffxvk_make_image(c, w, h, VK_FORMAT_R8G8B8A8_UNORM, 1, usage, &c->out_imgs[k], &c->out_mems[k]);
        VkDeviceSize bytes = (VkDeviceSize)w * h * 4;
        if (r == VK_SUCCESS)
            r = ffxvk_make_buffer(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &c->upload_buf, &c->upload_mem, &c->upload_ptr);
        if (r == VK_SUCCESS)
            r = ffxvk_make_buffer(c, bytes * AFMF_MAX_COMPANIONS, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  &c->readback_buf, &c->readback_mem, &c->readback_ptr);
        if (r != VK_SUCCESS) {
            ffxvk_set_err("allocating %ux%u frame resources failed (VkResult %d)", w, h, r);
            ffxvk_vfi_free(c);
            return -1;
        }
        c->fg_w = w;
        c->fg_h = h;
    }
    int perf = g_cfg.performance, search = g_cfg.search_mode;
    if (!c->fg || c->fg_perf != perf || c->fg_search != search) {
        if (c->fg) { afmf_framegen_destroy(&c->dev, c->fg); c->fg = NULL; }
        VkExtent2D ext = {w, h};
        c->fg = afmf_framegen_create(&c->dev, VK_FORMAT_R8G8B8A8_UNORM, ext, 1, NULL, 0,
                                     AFMF_MAX_COMPANIONS, false, false);
        if (!c->fg) {
            ffxvk_set_err("afmf_framegen_create failed (unsupported format/subgroup limits or pipeline build)");
            return -1;
        }
        c->fg_perf = perf;
        c->fg_search = search;
    }
    return 0;
}

/* Upload one RGB8 frame into cur_img and leave it in TRANSFER_SRC_OPTIMAL. */
static int upload_frame(struct ffxvk_ctx *c, const uint8_t *rgb)
{
    size_t pixels = (size_t)c->fg_w * c->fg_h;
    uint32_t *dst = c->upload_ptr;
    for (size_t p = 0; p < pixels; p++)
        dst[p] = 0xFF000000u | rgb[p * 3] | ((uint32_t)rgb[p * 3 + 1] << 8) | ((uint32_t)rgb[p * 3 + 2] << 16);
    if (ffxvk_begin(c)) return -1;
    ffxvk_image_barrier(c->cmd, c->cur_img, c->cur_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        c->cur_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_READ_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {c->fg_w, c->fg_h, 1}};
    vkCmdCopyBufferToImage(c->cmd, c->upload_buf, c->cur_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    ffxvk_image_barrier(c->cmd, c->cur_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c->cur_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    return ffxvk_submit(c);
}

/* Reset SCD/ring state and pre-roll frame 0 six times (history only). FidelityFX IsSceneChanged()
 * is unconditionally true for FrameIndex() <= 5 and checks the low 4 bits of its shift-register
 * history, so six passes put the first real pair past both. */
static int seed_history(struct ffxvk_ctx *c, const uint8_t *rgb)
{
    if (upload_frame(c, rgb)) return -1;
    c->fg->initialized = false;
    c->fg->frame_index = 0;
    for (int pass = 0; pass < 6; pass++) {
        if (ffxvk_begin(c)) return -1;
        afmf_framegen_record(&c->dev, c->fg, c->cmd, 0, c->cur_img, 0, NULL, NULL, 0);
        if (ffxvk_submit(c)) return -1;
    }
    return 0;
}

/* Record "interpolate `m` evenly spaced frames between the previous and the current frame" into
 * out_imgs, which are left in TRANSFER_SRC_OPTIMAL. */
static void record_pair(struct ffxvk_ctx *c, uint32_t m)
{
    for (uint32_t k = 0; k < m; k++) {
        ffxvk_image_barrier(c->cmd, c->out_imgs[k], c->out_layouts[k], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            c->out_layouts[k] == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_READ_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    afmf_framegen_record(&c->dev, c->fg, c->cmd, 0, c->cur_img, 0, m ? c->out_imgs : NULL, NULL, m);
    for (uint32_t k = 0; k < m; k++) {
        ffxvk_image_barrier(c->cmd, c->out_imgs[k], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_TRANSFER_READ_BIT);
        c->out_layouts[k] = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
}

static void rgba_to_rgb(uint8_t *dst, const uint8_t *src, size_t pixels)
{
    for (size_t p = 0; p < pixels; p++) {
        uint32_t px;
        memcpy(&px, src + p * 4, 4);
        dst[p * 3] = px & 0xFF;
        dst[p * 3 + 1] = (px >> 8) & 0xFF;
        dst[p * 3 + 2] = (px >> 16) & 0xFF;
    }
}

int ffxvk_vfi_run(void *ptr, const uint8_t *in_rgb, int32_t width, int32_t height, int32_t n_frames,
                  int32_t multiplier, const char *perf_mode, const char *search_mode,
                  const char *fast_motion, int32_t hud_detect, uint8_t *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    if (n_frames < 2) { ffxvk_set_err("need at least 2 frames to interpolate"); return -1; }
    if (multiplier < 2 || multiplier > 4) { ffxvk_set_err("multiplier must be 2, 3 or 4"); return -1; }
    set_modes(perf_mode, search_mode, fast_motion, hud_detect);
    uint32_t w = width, h = height, m = multiplier - 1;
    if (ensure_fg(c, w, h)) return -1;

    size_t pixels = (size_t)w * h, frame_rgb = pixels * 3, frame_rgba = pixels * 4;
    if (seed_history(c, in_rgb)) return -1;
    memcpy(out_rgb, in_rgb, frame_rgb);

    for (int32_t i = 1; i < n_frames; i++) {
        const uint8_t *src = in_rgb + (size_t)i * frame_rgb;
        if (upload_frame(c, src) || ffxvk_begin(c)) return -1;
        record_pair(c, m);
        for (uint32_t k = 0; k < m; k++) {
            VkBufferImageCopy region = {.bufferOffset = k * frame_rgba,
                                        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                        .imageExtent = {w, h, 1}};
            vkCmdCopyImageToBuffer(c->cmd, c->out_imgs[k], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   c->readback_buf, 1, &region);
        }
        if (ffxvk_submit(c)) return -1;
        for (uint32_t k = 0; k < m; k++)
            rgba_to_rgb(out_rgb + ((size_t)(i - 1) * multiplier + 1 + k) * frame_rgb,
                        (const uint8_t *)c->readback_ptr + k * frame_rgba, pixels);
        memcpy(out_rgb + (size_t)i * multiplier * frame_rgb, src, frame_rgb);
    }
    return (n_frames - 1) * multiplier + 1;
}

/* Size of the flow grid for a frame size and mode: one vector per (8 * scale)^2 screen pixels. */
int ffxvk_flow_grid_info(void *ptr, int32_t width, int32_t height, const char *perf_mode,
                         int32_t *grid_w, int32_t *grid_h, int32_t *scale)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    set_modes(perf_mode, "auto", "blend", 0);
    if (ensure_fg(c, width, height)) return -1;
    *grid_w = c->fg->flow_size[0].width;
    *grid_h = c->fg->flow_size[0].height;
    *scale = c->fg->flow_scale;
    return 0;
}

struct scd { float score; uint32_t history; };

/* Small host buffer holding the detector output followed by the flow grid. */
struct readback { VkBuffer buf; VkDeviceMemory mem; void *ptr; };
#define SCD_BYTES 256u

static int readback_create(struct ffxvk_ctx *c, struct readback *rb)
{
    size_t size = SCD_BYTES + (size_t)c->fg->flow_size[0].width * c->fg->flow_size[0].height * 4;
    memset(rb, 0, sizeof(*rb));
    VkResult r = ffxvk_make_buffer(c, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb->buf, &rb->mem, &rb->ptr);
    if (r != VK_SUCCESS) {
        ffxvk_set_err("allocating flow readback failed (VkResult %d)", r);
        ffxvk_free_buffer(c, &rb->buf, &rb->mem, &rb->ptr);
        return -1;
    }
    return 0;
}

static void record_readback(struct ffxvk_ctx *c, struct readback *rb, int with_flow)
{
    afmf_sync(&c->dev, c->cmd);
    VkBufferImageCopy scd = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                             .imageExtent = {AFMF_SCD_SLOTS, 1, 1}};
    vkCmdCopyImageToBuffer(c->cmd, c->fg->scd_output.image, VK_IMAGE_LAYOUT_GENERAL, rb->buf, 1, &scd);
    if (with_flow) {
        VkBufferImageCopy flow = {.bufferOffset = SCD_BYTES,
                                  .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                  .imageExtent = {c->fg->flow_size[0].width, c->fg->flow_size[0].height, 1}};
        vkCmdCopyImageToBuffer(c->cmd, c->fg->flow_out.image, VK_IMAGE_LAYOUT_GENERAL, rb->buf, 1, &flow);
    }
}

/* Slot 0 is the change value (a float stored in a uint), slot 1 the shift register of cuts. */
static struct scd read_scd(const struct readback *rb)
{
    struct scd s;
    memcpy(&s.score, rb->ptr, 4);
    memcpy(&s.history, (const uint8_t *)rb->ptr + 4, 4);
    return s;
}

/* Scene-change values (and, with compute_flow, backward flow in screen pixels: prev = cur + v)
 * for each of the n_frames - 1 transitions. */
int ffxvk_flow_scd_run(void *ptr, const uint8_t *in_rgb, int32_t width, int32_t height, int32_t n_frames,
                       int32_t compute_flow, const char *perf_mode, float *out_flow_xy,
                       float *out_scd_score, uint32_t *out_history_bits)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    set_modes(perf_mode, "auto", "blend", 0);
    if (ensure_fg(c, width, height)) return -1;
    struct readback rb;
    if (readback_create(c, &rb)) return -1;

    size_t frame_rgb = (size_t)width * height * 3;
    size_t cells = (size_t)c->fg->flow_size[0].width * c->fg->flow_size[0].height;
    int rc = -1;
    if (seed_history(c, in_rgb)) goto done;
    for (int32_t i = 1; i < n_frames; i++) {
        if (upload_frame(c, in_rgb + (size_t)i * frame_rgb) || ffxvk_begin(c)) goto done;
        /* The block search only runs when a frame is being generated, so ask for one and drop it. */
        record_pair(c, compute_flow ? 1 : 0);
        record_readback(c, &rb, compute_flow);
        if (ffxvk_submit(c)) goto done;
        struct scd s = read_scd(&rb);
        out_scd_score[i - 1] = s.score;
        out_history_bits[i - 1] = s.history;
        if (compute_flow) {
            const int16_t *v = (const int16_t *)((const uint8_t *)rb.ptr + SCD_BYTES);
            float *dst = out_flow_xy + (size_t)(i - 1) * cells * 2;
            for (size_t k = 0; k < cells * 2; k++)
                dst[k] = (float)v[k] * (float)c->fg->flow_scale;
        }
    }
    rc = 0;
done:
    ffxvk_free_buffer(c, &rb.buf, &rb.mem, &rb.ptr);
    return rc;
}

/* Interpolate pair (prev, cur) at `n` arbitrary phases, into out[idx[k]]. Call right after
 * record_pair() has been submitted, so flow and colour ring hold this pair. */
static int interpolate_phases(struct ffxvk_ctx *c, const float *phase, const int32_t *idx, int32_t n,
                              uint8_t *out_rgb)
{
    struct afmf_framegen *fg = c->fg;
    uint32_t p = (fg->frame_index - 1u) & 1u;
    size_t pixels = (size_t)fg->extent.width * fg->extent.height;
    for (int32_t base = 0; base < n; base += AFMF_MAX_COMPANIONS) {
        uint32_t m = n - base < (int32_t)AFMF_MAX_COMPANIONS ? (uint32_t)(n - base) : AFMF_MAX_COMPANIONS;
        if (ffxvk_begin(c)) return -1;
        afmf_sync(&c->dev, c->cmd);
        for (uint32_t k = 0; k < m; k++)
            afmf_framegen_record_interpolate(&c->dev, fg, c->cmd, 0, fg->output_sets[p][k], fg->variant,
                                             phase[base + k], k + 1 == m);
        afmf_sync(&c->dev, c->cmd);
        for (uint32_t k = 0; k < m; k++) {
            VkBufferImageCopy region = {.bufferOffset = k * pixels * 4,
                                        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                        .imageExtent = {fg->extent.width, fg->extent.height, 1}};
            vkCmdCopyImageToBuffer(c->cmd, fg->outputs[k].image, VK_IMAGE_LAYOUT_GENERAL, c->readback_buf, 1, &region);
        }
        if (ffxvk_submit(c)) return -1;
        for (uint32_t k = 0; k < m; k++)
            rgba_to_rgb(out_rgb + (size_t)idx[base + k] * pixels * 3,
                        (const uint8_t *)c->readback_ptr + k * pixels * 4, pixels);
    }
    return 0;
}

/* Output frame j sits `phase[j]` of the way from input frame pair[j] to pair[j] + 1. pair[] must be
 * non-decreasing. Across a scene cut (score > cut_threshold >= 0) the nearer real frame is held. */
int ffxvk_target_fps_run(void *ptr, const uint8_t *in_rgb, int32_t width, int32_t height, int32_t n_frames,
                         int32_t n_out, const int32_t *pair, const float *phase, const char *perf_mode,
                         const char *search_mode, const char *fast_motion, int32_t hud_detect,
                         float cut_threshold, uint8_t *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    set_modes(perf_mode, search_mode, fast_motion, hud_detect);
    if (ensure_fg(c, width, height)) return -1;
    struct readback rb;
    if (readback_create(c, &rb)) return -1;

    size_t frame_rgb = (size_t)width * height * 3;
    int rc = -1;
    int32_t j = 0;
    if (seed_history(c, in_rgb)) goto done;
    for (int32_t i = 1; i < n_frames; i++) {
        if (upload_frame(c, in_rgb + (size_t)i * frame_rgb) || ffxvk_begin(c)) goto done;
        record_pair(c, 1);
        record_readback(c, &rb, 0);
        if (ffxvk_submit(c)) goto done;
        int cut = cut_threshold >= 0.0f && read_scd(&rb).score > cut_threshold;

        float phases[64];
        int32_t idx[64], n = 0;
        for (; j < n_out && pair[j] == i - 1; j++) {
            float t = phase[j];
            if (t < 1e-4f || t > 1.0f - 1e-4f || cut) {
                memcpy(out_rgb + (size_t)j * frame_rgb, in_rgb + (size_t)(t < 0.5f ? i - 1 : i) * frame_rgb, frame_rgb);
                continue;
            }
            phases[n] = t;
            idx[n++] = j;
            if (n == 64) {
                if (interpolate_phases(c, phases, idx, n, out_rgb)) goto done;
                n = 0;
            }
        }
        if (n && interpolate_phases(c, phases, idx, n, out_rgb)) goto done;
    }
    rc = j;
done:
    ffxvk_free_buffer(c, &rb.buf, &rb.mem, &rb.ptr);
    return rc;
}
