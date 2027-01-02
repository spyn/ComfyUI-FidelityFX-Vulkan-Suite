/* ffxvk: offscreen Vulkan compute behind the ComfyUI FidelityFX nodes. GPL-3.0-only (see LICENSE). */
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#include "config.h"
#include "framegen.h"
#include "framegen_internal.h"
#include "layer.h"

struct fx_state; /* node_fx.c: pipelines and samplers, built on first use */

struct ffxvk_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    char device_name[256];
    struct afmf_device dev;

    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;

    /* Frame generation state (VFI, flow, target FPS). */
    struct afmf_framegen *fg;
    uint32_t fg_w, fg_h;
    int fg_perf, fg_search;
    VkImage cur_img;
    VkDeviceMemory cur_mem;
    VkImageLayout cur_layout;
    VkImage out_imgs[AFMF_MAX_COMPANIONS];
    VkDeviceMemory out_mems[AFMF_MAX_COMPANIONS];
    VkImageLayout out_layouts[AFMF_MAX_COMPANIONS];
    VkBuffer upload_buf, readback_buf;
    VkDeviceMemory upload_mem, readback_mem;
    void *upload_ptr, *readback_ptr;

    struct fx_state *fx;
};

extern struct afmf_config g_cfg;

void ffxvk_set_err(const char *fmt, ...);
void ffxvk_clear_err(void);
int ffxvk_has_err(void);

VkResult ffxvk_make_buffer(struct ffxvk_ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
                           VkBuffer *buf, VkDeviceMemory *mem, void **mapped);
void ffxvk_free_buffer(struct ffxvk_ctx *c, VkBuffer *buf, VkDeviceMemory *mem, void **mapped);
VkResult ffxvk_make_image(struct ffxvk_ctx *c, uint32_t w, uint32_t h, VkFormat format, uint32_t mips,
                          VkImageUsageFlags usage, VkImage *img, VkDeviceMemory *mem);
void ffxvk_image_barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                         VkAccessFlags src_a, VkAccessFlags dst_a);
int ffxvk_begin(struct ffxvk_ctx *c);
int ffxvk_submit(struct ffxvk_ctx *c); /* end, submit, wait */

void ffxvk_vfi_free(struct ffxvk_ctx *c);
void ffxvk_fx_free(struct ffxvk_ctx *c);
