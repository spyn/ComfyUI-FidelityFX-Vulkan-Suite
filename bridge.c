/*
 * bridge.c — offscreen Vulkan frame interpolation bridge for ComfyUI.
 *
 * Reuses afmf-linux's framegen implementation (src/framegen*.c) offscreen without
 * a swapchain or window. Takes RGB8 frames in host memory, runs FidelityFX Optical
 * Flow + afmf_interpolate on Vulkan compute, and writes real + generated RGB8 frames.
 *
 * Based on afmf-linux (https://github.com/serialexperimentslainnnn/afmf-linux).
 * Licensed under GPL-3.0-only (see LICENSE).
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "config.h"
#include "framegen.h"
#include "framegen_internal.h"
#include "layer.h"

struct afmf_node_ctx {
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

    struct afmf_framegen *fg;
    uint32_t fg_w, fg_h;
    int fg_perf;
    int fg_search;

    VkImage cur_img;
    VkDeviceMemory cur_mem;
    VkImageLayout cur_layout;

    VkImage out_imgs[AFMF_MAX_COMPANIONS];
    VkDeviceMemory out_mems[AFMF_MAX_COMPANIONS];
    VkImageLayout out_layouts[AFMF_MAX_COMPANIONS];

    VkBuffer upload_buf;
    VkDeviceMemory upload_mem;
    void *upload_ptr;
    VkBuffer readback_buf;
    VkDeviceMemory readback_mem;
    void *readback_ptr;
};

static struct afmf_config g_cfg;
static char g_err[512];

const char *afmf_node_last_error(void) { return g_err; }
const struct afmf_config *afmf_config_get(void) { return &g_cfg; }

static void set_err(const char *msg) {
    snprintf(g_err, sizeof(g_err), "%s", msg);
}

static void set_err_vk(const char *what, VkResult r) {
    snprintf(g_err, sizeof(g_err), "%s failed (VkResult %d)", what, (int)r);
}

static void init_cfg_base(void) {
    memset(&g_cfg, 0, sizeof(g_cfg));
    const char *lv = getenv("AFMF_NODE_LOG");
    g_cfg.log_level = lv ? atoi(lv) : 0;
    g_cfg.interpolate = true;
    g_cfg.search_mode = AFMF_SEARCH_AUTO;
    g_cfg.fast_motion = AFMF_RESPONSE_BLENDED_FRAMES;
    g_cfg.performance = AFMF_PERFORMANCE_AUTO;
    g_cfg.dump_dir = NULL;
    g_cfg.profile = false;
    g_cfg.static_block_sad = 128;
    g_cfg.direct_output = false;
    g_cfg.hud_detect = false;
    g_cfg.direct_ingest = false;
    g_cfg.sad_int16 = true;
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                                 VkMemoryPropertyFlags flags) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    }
    return UINT32_MAX;
}

static VkResult make_buffer(struct afmf_node_ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkBuffer *buf, VkDeviceMemory *mem, void **mapped) {
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult r = vkCreateBuffer(c->device, &bi, NULL, buf);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, *buf, &mr);
    uint32_t mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX)
        mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    /* Readback is read pixel by pixel on the CPU: uncached memory made that ~20x slower. Prefer HOST_CACHED. */
    if (usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT) {
        uint32_t cm = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (cm != UINT32_MAX) mt = cm;
    }
    if (mt == UINT32_MAX) { set_err("no host-visible memory type for buffer"); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    r = vkAllocateMemory(c->device, &ai, NULL, mem);
    if (r != VK_SUCCESS) return r;
    r = vkBindBufferMemory(c->device, *buf, *mem, 0);
    if (r != VK_SUCCESS) return r;
    return vkMapMemory(c->device, *mem, 0, VK_WHOLE_SIZE, 0, mapped);
}

static VkResult make_image(struct afmf_node_ctx *c, uint32_t w, uint32_t h, VkImageUsageFlags usage,
                           VkImage *img, VkDeviceMemory *mem) {
    VkImageCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult r = vkCreateImage(c->device, &ii, NULL, img);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, *img, &mr);
    uint32_t mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, 0);
    if (mt == UINT32_MAX) { set_err("no memory type for image"); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    r = vkAllocateMemory(c->device, &ai, NULL, mem);
    if (r != VK_SUCCESS) return r;
    return vkBindImageMemory(c->device, *img, *mem, 0);
}

static void barrier_img(VkCommandBuffer cmd, VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                        VkAccessFlags src_a, VkAccessFlags dst_a) {
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = src_a,
        .dstAccessMask = dst_a,
        .oldLayout = old_l,
        .newLayout = new_l,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
}

static void free_fg_resources(struct afmf_node_ctx *c) {
    if (c->fg) { afmf_framegen_destroy(&c->dev, c->fg); c->fg = NULL; }
    if (c->cur_img) { vkDestroyImage(c->device, c->cur_img, NULL); c->cur_img = VK_NULL_HANDLE; }
    if (c->cur_mem) { vkFreeMemory(c->device, c->cur_mem, NULL); c->cur_mem = VK_NULL_HANDLE; }
    for (uint32_t k = 0; k < AFMF_MAX_COMPANIONS; k++) {
        if (c->out_imgs[k]) { vkDestroyImage(c->device, c->out_imgs[k], NULL); c->out_imgs[k] = VK_NULL_HANDLE; }
        if (c->out_mems[k]) { vkFreeMemory(c->device, c->out_mems[k], NULL); c->out_mems[k] = VK_NULL_HANDLE; }
        c->out_layouts[k] = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    if (c->upload_buf) { vkDestroyBuffer(c->device, c->upload_buf, NULL); c->upload_buf = VK_NULL_HANDLE; }
    if (c->upload_mem) {
        if (c->upload_ptr) vkUnmapMemory(c->device, c->upload_mem);
        vkFreeMemory(c->device, c->upload_mem, NULL);
        c->upload_mem = VK_NULL_HANDLE;
        c->upload_ptr = NULL;
    }
    if (c->readback_buf) { vkDestroyBuffer(c->device, c->readback_buf, NULL); c->readback_buf = VK_NULL_HANDLE; }
    if (c->readback_mem) {
        if (c->readback_ptr) vkUnmapMemory(c->device, c->readback_mem);
        vkFreeMemory(c->device, c->readback_mem, NULL);
        c->readback_mem = VK_NULL_HANDLE;
        c->readback_ptr = NULL;
    }
}

void afmf_node_destroy(void *ptr) {
    struct afmf_node_ctx *c = (struct afmf_node_ctx *)ptr;
    if (!c) return;
    if (c->device) vkDeviceWaitIdle(c->device);
    free_fg_resources(c);
    if (c->device) {
        afmf_framegen_pipelines_destroy(&c->dev);
        if (c->fence) vkDestroyFence(c->device, c->fence, NULL);
        if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        vkDestroyDevice(c->device, NULL);
    }
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    pthread_mutex_destroy(&c->dev.lock);
    free(c);
}

static void load_device_fns(struct afmf_device *dev, VkDevice device) {
    #define L(field, name) dev->fns.field = (PFN_##name)vkGetDeviceProcAddr(device, #name)
    L(destroy_device, vkDestroyDevice);
    L(get_device_queue, vkGetDeviceQueue);
    L(get_device_queue2, vkGetDeviceQueue2);
    L(create_image, vkCreateImage);
    L(destroy_image, vkDestroyImage);
    L(get_image_memory_requirements, vkGetImageMemoryRequirements);
    L(allocate_memory, vkAllocateMemory);
    L(free_memory, vkFreeMemory);
    L(bind_image_memory, vkBindImageMemory);
    L(create_semaphore, vkCreateSemaphore);
    L(destroy_semaphore, vkDestroySemaphore);
    L(create_fence, vkCreateFence);
    L(destroy_fence, vkDestroyFence);
    L(wait_for_fences, vkWaitForFences);
    L(reset_fences, vkResetFences);
    L(create_command_pool, vkCreateCommandPool);
    L(destroy_command_pool, vkDestroyCommandPool);
    L(allocate_command_buffers, vkAllocateCommandBuffers);
    L(begin_command_buffer, vkBeginCommandBuffer);
    L(end_command_buffer, vkEndCommandBuffer);
    L(cmd_pipeline_barrier, vkCmdPipelineBarrier);
    L(cmd_copy_image, vkCmdCopyImage);
    L(queue_submit, vkQueueSubmit);
    L(queue_submit2, vkQueueSubmit2);
    L(queue_submit2_khr, vkQueueSubmit2KHR);
    L(queue_bind_sparse, vkQueueBindSparse);
    L(queue_wait_idle, vkQueueWaitIdle);
    L(device_wait_idle, vkDeviceWaitIdle);
    L(create_shader_module, vkCreateShaderModule);
    L(destroy_shader_module, vkDestroyShaderModule);
    L(create_descriptor_set_layout, vkCreateDescriptorSetLayout);
    L(destroy_descriptor_set_layout, vkDestroyDescriptorSetLayout);
    L(create_pipeline_layout, vkCreatePipelineLayout);
    L(destroy_pipeline_layout, vkDestroyPipelineLayout);
    L(create_compute_pipelines, vkCreateComputePipelines);
    L(destroy_pipeline, vkDestroyPipeline);
    L(create_descriptor_pool, vkCreateDescriptorPool);
    L(destroy_descriptor_pool, vkDestroyDescriptorPool);
    L(allocate_descriptor_sets, vkAllocateDescriptorSets);
    L(update_descriptor_sets, vkUpdateDescriptorSets);
    L(create_image_view, vkCreateImageView);
    L(destroy_image_view, vkDestroyImageView);
    L(create_sampler, vkCreateSampler);
    L(destroy_sampler, vkDestroySampler);
    L(create_buffer, vkCreateBuffer);
    L(destroy_buffer, vkDestroyBuffer);
    L(get_buffer_memory_requirements, vkGetBufferMemoryRequirements);
    L(bind_buffer_memory, vkBindBufferMemory);
    L(map_memory, vkMapMemory);
    L(unmap_memory, vkUnmapMemory);
    L(cmd_bind_pipeline, vkCmdBindPipeline);
    L(cmd_bind_descriptor_sets, vkCmdBindDescriptorSets);
    L(cmd_dispatch, vkCmdDispatch);
    L(cmd_push_constants, vkCmdPushConstants);
    L(cmd_clear_color_image, vkCmdClearColorImage);
    L(cmd_copy_image_to_buffer, vkCmdCopyImageToBuffer);
    L(cmd_execute_commands, vkCmdExecuteCommands);
    L(create_query_pool, vkCreateQueryPool);
    L(destroy_query_pool, vkDestroyQueryPool);
    L(cmd_reset_query_pool, vkCmdResetQueryPool);
    L(cmd_write_timestamp, vkCmdWriteTimestamp);
    L(get_query_pool_results, vkGetQueryPoolResults);
    #undef L
}

void *afmf_node_create(int device_index) {
    init_cfg_base();
    struct afmf_node_ctx *c = calloc(1, sizeof(*c));
    if (!c) { set_err("out of host memory"); return NULL; }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ComfyUI-AFMF-VFI",
        .applicationVersion = 1,
        .pEngineName = "afmf-vfi",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkResult r = vkCreateInstance(&ii, NULL, &c->instance);
    if (r != VK_SUCCESS) { set_err_vk("vkCreateInstance (is libvulkan + an ICD installed?)", r); free(c); return NULL; }

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(c->instance, &ndev, NULL);
    if (ndev == 0) { set_err("no Vulkan physical devices found in container"); afmf_node_destroy(c); return NULL; }
    VkPhysicalDevice *phys = calloc(ndev, sizeof(*phys));
    vkEnumeratePhysicalDevices(c->instance, &ndev, phys);

    int chosen = -1;
    if (device_index >= 0 && (uint32_t)device_index < ndev) {
        chosen = device_index;
    } else {
        /* Prefer AMD (vendorID 0x1002) non-CPU, then any non-CPU, then first. Never llvmpipe. */
        for (int pass = 0; pass < 2 && chosen < 0; pass++) {
            for (uint32_t i = 0; i < ndev; i++) {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(phys[i], &p);
                bool cpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
                if (pass == 0 && p.vendorID == 0x1002 && !cpu) { chosen = (int)i; break; }
                if (pass == 1 && !cpu) { chosen = (int)i; break; }
            }
        }
        if (chosen < 0) chosen = 0;
    }
    c->physical = phys[chosen];
    free(phys);

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c->physical, &props);
    snprintf(c->device_name, sizeof(c->device_name), "%s", props.deviceName);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        fprintf(stderr, "[ComfyUI-AFMF-VFI] WARNING: selected CPU Vulkan device '%s'; "
                        "set device_index to your RADV GPU index.\n", props.deviceName);
    }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->physical, &nqf, NULL);
    VkQueueFamilyProperties *qfs = calloc(nqf, sizeof(*qfs));
    vkGetPhysicalDeviceQueueFamilyProperties(c->physical, &nqf, qfs);
    c->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++) {
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->queue_family = i; break; }
    }
    free(qfs);
    if (c->queue_family == UINT32_MAX) { set_err("device has no compute queue family"); afmf_node_destroy(c); return NULL; }

    VkPhysicalDeviceSubgroupProperties subp = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 p2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &subp,
    };
    vkGetPhysicalDeviceProperties2(c->physical, &p2);

    VkPhysicalDeviceFeatures enabled;
    vkGetPhysicalDeviceFeatures(c->physical, &enabled);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .pEnabledFeatures = &enabled,
    };
    r = vkCreateDevice(c->physical, &dci, NULL, &c->device);
    if (r != VK_SUCCESS) { set_err_vk("vkCreateDevice", r); afmf_node_destroy(c); return NULL; }

    vkGetDeviceQueue(c->device, c->queue_family, 0, &c->queue);
    c->dev.handle = c->device;
    c->dev.physical_device = c->physical;
    c->dev.api_version = props.apiVersion < VK_API_VERSION_1_3 ? props.apiVersion : VK_API_VERSION_1_3;
    if (c->dev.api_version < VK_API_VERSION_1_1) c->dev.api_version = VK_API_VERSION_1_1;
    vkGetPhysicalDeviceMemoryProperties(c->physical, &c->dev.memory_properties);
    c->dev.limits = props.limits;
    c->dev.subgroup = subp;
    c->dev.shader_int16 = enabled.shaderInt16 ? true : false;
    c->dev.storage_write_without_format = false;
    c->dev.set_loader_data = NULL;
    load_device_fns(&c->dev, c->device);
    c->dev.ifns.get_format_properties = vkGetPhysicalDeviceFormatProperties;
    pthread_mutex_init(&c->dev.lock, NULL);

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->queue_family,
    };
    r = vkCreateCommandPool(c->device, &pci, NULL, &c->cmd_pool);
    if (r != VK_SUCCESS) { set_err_vk("vkCreateCommandPool", r); afmf_node_destroy(c); return NULL; }
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    r = vkAllocateCommandBuffers(c->device, &cai, &c->cmd);
    if (r != VK_SUCCESS) { set_err_vk("vkAllocateCommandBuffers", r); afmf_node_destroy(c); return NULL; }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    r = vkCreateFence(c->device, &fci, NULL, &c->fence);
    if (r != VK_SUCCESS) { set_err_vk("vkCreateFence", r); afmf_node_destroy(c); return NULL; }

    return c;
}

const char *afmf_node_device_name(void *ptr) {
    struct afmf_node_ctx *c = (struct afmf_node_ctx *)ptr;
    return c ? c->device_name : "none";
}

static VkResult submit_and_wait(struct afmf_node_ctx *c) {
    VkResult r = vkEndCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) { set_err_vk("vkEndCommandBuffer", r); return r; }
    vkResetFences(c->device, 1, &c->fence);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    r = vkQueueSubmit(c->queue, 1, &si, c->fence);
    if (r != VK_SUCCESS) { set_err_vk("vkQueueSubmit", r); return r; }
    r = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) set_err_vk("vkWaitForFences (device lost or GPU hang)", r);
    return r;
}

/* Upload one RGB8 frame into cur_img and leave it in TRANSFER_SRC_OPTIMAL. */
static VkResult upload_frame(struct afmf_node_ctx *c, const uint8_t *rgb, uint32_t w, uint32_t h) {
    size_t pixels = (size_t)w * h;
    uint32_t *dst = (uint32_t *)c->upload_ptr;
    for (size_t p = 0; p < pixels; p++) {
        dst[p] = 0xFF000000u | (uint32_t)rgb[p * 3] |
                 ((uint32_t)rgb[p * 3 + 1] << 8) | ((uint32_t)rgb[p * 3 + 2] << 16);
    }
    VkMappedMemoryRange mr = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = c->upload_mem,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkFlushMappedMemoryRanges(c->device, 1, &mr);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VkResult r = vkBeginCommandBuffer(c->cmd, &bi);
    if (r != VK_SUCCESS) return r;

    VkAccessFlags src_a = c->cur_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_READ_BIT;
    barrier_img(c->cmd, c->cur_img, c->cur_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                src_a, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageExtent = {w, h, 1},
    };
    vkCmdCopyBufferToImage(c->cmd, c->upload_buf, c->cur_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    barrier_img(c->cmd, c->cur_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    c->cur_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    return submit_and_wait(c);
}

/* Reset SCD/ring state and pre-roll frame 0 six times (history only, count=0).
 * FidelityFX IsSceneChanged() returns true unconditionally for FrameIndex() <= 5 and
 * checks the low 4 bits of its shift-register history afterwards. Six history passes
 * of frame 0 push frame_index to 6, populate both luma/color parities with frame 0,
 * and flush cold-start bits out of the low nibble, so pair (f0, f1) interpolates. */
static int seed_history(struct afmf_node_ctx *c, const uint8_t *rgb, uint32_t w, uint32_t h) {
    if (upload_frame(c, rgb, w, h) != VK_SUCCESS) {
        if (!g_err[0]) set_err("seed upload failed");
        return -1;
    }
    c->fg->initialized = false;
    c->fg->frame_index = 0;
    for (int pass = 0; pass < 6; pass++) {
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(c->cmd, &bi) != VK_SUCCESS) {
            set_err("warm-up begin cmd failed");
            return -1;
        }
        afmf_framegen_record(&c->dev, c->fg, c->cmd, 0, c->cur_img, 0, NULL, NULL, 0);
        if (submit_and_wait(c) != VK_SUCCESS)
            return -1;
    }
    return 0;
}

int afmf_node_run(void *ptr, const uint8_t *in_rgb, int32_t width, int32_t height, int32_t n_frames,
                  int32_t multiplier, const char *perf_mode, const char *search_mode,
                  const char *fast_motion, int32_t hud_detect, uint8_t *out_rgb) {
    struct afmf_node_ctx *c = (struct afmf_node_ctx *)ptr;
    if (!c) { set_err("null context"); return -1; }
    g_err[0] = '\0';
    if (width < 128 || height < 128) { set_err("width and height must be >= 128 pixels"); return -1; }
    if (n_frames < 2) { set_err("need at least 2 frames to interpolate"); return -1; }
    if (multiplier < 2 || multiplier > 4) { set_err("multiplier must be 2, 3 or 4"); return -1; }

    if (perf_mode && strcmp(perf_mode, "quality") == 0) g_cfg.performance = AFMF_PERFORMANCE_QUALITY;
    else if (perf_mode && strcmp(perf_mode, "performance") == 0) g_cfg.performance = AFMF_PERFORMANCE_FAST;
    else g_cfg.performance = AFMF_PERFORMANCE_AUTO;

    if (search_mode && strcmp(search_mode, "standard") == 0) g_cfg.search_mode = AFMF_SEARCH_STANDARD;
    else if (search_mode && strcmp(search_mode, "high") == 0) g_cfg.search_mode = AFMF_SEARCH_HIGH;
    else g_cfg.search_mode = AFMF_SEARCH_AUTO;

    g_cfg.fast_motion = (fast_motion && strcmp(fast_motion, "repeat") == 0)
                            ? AFMF_RESPONSE_REPEAT_FRAMES : AFMF_RESPONSE_BLENDED_FRAMES;
    g_cfg.hud_detect = hud_detect != 0;

    uint32_t w = (uint32_t)width, h = (uint32_t)height;
    int perf = g_cfg.performance;
    int search = g_cfg.search_mode;
    uint32_t m = (uint32_t)(multiplier - 1);

    if (!c->fg || c->fg_w != w || c->fg_h != h) {
        free_fg_resources(c);
        VkResult r = make_image(c, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                &c->cur_img, &c->cur_mem);
        if (r != VK_SUCCESS) { set_err_vk("create staging image", r); return -1; }
        c->cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        for (uint32_t k = 0; k < AFMF_MAX_COMPANIONS; k++) {
            r = make_image(c, w, h, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           &c->out_imgs[k], &c->out_mems[k]);
            if (r != VK_SUCCESS) { set_err_vk("create target image", r); return -1; }
            c->out_layouts[k] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        VkDeviceSize bytes = (VkDeviceSize)w * h * 4;
        r = make_buffer(c, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &c->upload_buf, &c->upload_mem, &c->upload_ptr);
        if (r != VK_SUCCESS) { set_err_vk("create upload buffer", r); return -1; }
        r = make_buffer(c, bytes * AFMF_MAX_COMPANIONS, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        &c->readback_buf, &c->readback_mem, &c->readback_ptr);
        if (r != VK_SUCCESS) { set_err_vk("create readback buffer", r); return -1; }
    }

    if (!c->fg || c->fg_w != w || c->fg_h != h || c->fg_perf != perf || c->fg_search != search) {
        if (c->fg) { afmf_framegen_destroy(&c->dev, c->fg); c->fg = NULL; }
        VkExtent2D ext = {w, h};
        c->fg = afmf_framegen_create(&c->dev, VK_FORMAT_R8G8B8A8_UNORM, ext, 1, NULL, 0,
                                     AFMF_MAX_COMPANIONS, false, false);
        if (!c->fg) {
            set_err("afmf_framegen_create returned NULL (unsupported format/subgroup limits or pipeline build failed)");
            return -1;
        }
        c->fg_w = w;
        c->fg_h = h;
        c->fg_perf = perf;
        c->fg_search = search;
    }

    size_t frame_rgb = (size_t)w * h * 3;
    size_t frame_rgba = (size_t)w * h * 4;

    if (seed_history(c, in_rgb, w, h) != 0) return -1;
    memcpy(out_rgb, in_rgb, frame_rgb);

    for (int32_t i = 1; i < n_frames; i++) {
        const uint8_t *src = in_rgb + (size_t)i * frame_rgb;
        if (upload_frame(c, src, w, h) != VK_SUCCESS)
            return -1;

        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (vkBeginCommandBuffer(c->cmd, &bi) != VK_SUCCESS) { set_err("begin cmd failed"); return -1; }

        for (uint32_t k = 0; k < m; k++) {
            VkAccessFlags sa = c->out_layouts[k] == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_READ_BIT;
            barrier_img(c->cmd, c->out_imgs[k], c->out_layouts[k], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        sa, VK_ACCESS_TRANSFER_WRITE_BIT);
        }

        afmf_framegen_record(&c->dev, c->fg, c->cmd, 0, c->cur_img, 0, c->out_imgs, NULL, m);

        for (uint32_t k = 0; k < m; k++) {
            barrier_img(c->cmd, c->out_imgs[k], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT);
            c->out_layouts[k] = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            VkBufferImageCopy region = {
                .bufferOffset = k * frame_rgba,
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageExtent = {w, h, 1},
            };
            vkCmdCopyImageToBuffer(c->cmd, c->out_imgs[k], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   c->readback_buf, 1, &region);
        }

        if (submit_and_wait(c) != VK_SUCCESS) return -1;
        VkMappedMemoryRange mr = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = c->readback_mem,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        vkInvalidateMappedMemoryRanges(c->device, 1, &mr);

        const uint8_t *rb = (const uint8_t *)c->readback_ptr;
        for (uint32_t k = 0; k < m; k++) {
            const uint32_t *s32 = (const uint32_t *)(rb + k * frame_rgba);
            uint8_t *dst = out_rgb + ((size_t)(i - 1) * multiplier + 1 + k) * frame_rgb;
            size_t pixels = (size_t)w * h;
            for (size_t p = 0; p < pixels; p++) {
                uint32_t px = s32[p];
                dst[p * 3] = (uint8_t)(px & 0xFF);
                dst[p * 3 + 1] = (uint8_t)((px >> 8) & 0xFF);
                dst[p * 3 + 2] = (uint8_t)((px >> 16) & 0xFF);
            }
        }
        memcpy(out_rgb + (size_t)i * multiplier * frame_rgb, src, frame_rgb);
    }

    return (n_frames - 1) * multiplier + 1;
}
