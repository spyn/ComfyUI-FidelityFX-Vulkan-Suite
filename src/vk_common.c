/* Instance, device, queue and memory helpers shared by every node. GPL-3.0-only (see LICENSE). */
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ffxvk.h"

/* afmf-linux reads its settings through afmf_config_get(); its config.c is not linked. */
struct afmf_config g_cfg;
static char g_err[512];

const struct afmf_config *afmf_config_get(void) { return &g_cfg; }
const char *ffxvk_last_error(void) { return g_err; }
void ffxvk_clear_err(void) { g_err[0] = '\0'; }
int ffxvk_has_err(void) { return g_err[0] != '\0'; }

void ffxvk_set_err(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
}

static void init_cfg(void)
{
    memset(&g_cfg, 0, sizeof(g_cfg));
    const char *lv = getenv("AFMF_NODE_LOG");
    g_cfg.log_level = lv ? atoi(lv) : 0;
    g_cfg.interpolate = true;
    g_cfg.search_mode = AFMF_SEARCH_AUTO;
    g_cfg.fast_motion = AFMF_RESPONSE_BLENDED_FRAMES;
    g_cfg.performance = AFMF_PERFORMANCE_AUTO;
    g_cfg.static_block_sad = 128;
    g_cfg.sad_int16 = true;
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                                 VkMemoryPropertyFlags flags)
{
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & flags) == flags)
            return i;
    return UINT32_MAX;
}

VkResult ffxvk_make_buffer(struct ffxvk_ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
                           VkBuffer *buf, VkDeviceMemory *mem, void **mapped)
{
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
    VkResult r = vkCreateBuffer(c->device, &bi, NULL, buf);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, *buf, &mr);
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mt = UINT32_MAX;
    /* Readback is read pixel by pixel on the CPU: uncached memory made that ~20x slower. */
    if (usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT)
        mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, hv | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (mt == UINT32_MAX) mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, hv);
    if (mt == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = mr.size, .memoryTypeIndex = mt};
    r = vkAllocateMemory(c->device, &ai, NULL, mem);
    if (r != VK_SUCCESS) return r;
    r = vkBindBufferMemory(c->device, *buf, *mem, 0);
    if (r != VK_SUCCESS || !mapped) return r;
    return vkMapMemory(c->device, *mem, 0, VK_WHOLE_SIZE, 0, mapped);
}

void ffxvk_free_buffer(struct ffxvk_ctx *c, VkBuffer *buf, VkDeviceMemory *mem, void **mapped)
{
    if (*buf) vkDestroyBuffer(c->device, *buf, NULL);
    if (*mem) vkFreeMemory(c->device, *mem, NULL); /* also unmaps */
    *buf = VK_NULL_HANDLE;
    *mem = VK_NULL_HANDLE;
    if (mapped) *mapped = NULL;
}

VkResult ffxvk_make_image(struct ffxvk_ctx *c, uint32_t w, uint32_t h, VkFormat format, uint32_t mips,
                          VkImageUsageFlags usage, VkImage *img, VkDeviceMemory *mem)
{
    VkImageCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = format,
        .extent = {w, h, 1}, .mipLevels = mips, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult r = vkCreateImage(c->device, &ii, NULL, img);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(c->device, *img, &mr);
    uint32_t mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = find_memory_type(&c->dev.memory_properties, mr.memoryTypeBits, 0);
    if (mt == UINT32_MAX) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                               .allocationSize = mr.size, .memoryTypeIndex = mt};
    r = vkAllocateMemory(c->device, &ai, NULL, mem);
    if (r != VK_SUCCESS) return r;
    return vkBindImageMemory(c->device, *img, *mem, 0);
}

void ffxvk_image_barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                         VkAccessFlags src_a, VkAccessFlags dst_a)
{
    VkImageMemoryBarrier b = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = src_a, .dstAccessMask = dst_a,
        .oldLayout = old_l, .newLayout = new_l, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &b);
}

int ffxvk_begin(struct ffxvk_ctx *c)
{
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkResult r = vkBeginCommandBuffer(c->cmd, &bi);
    if (r != VK_SUCCESS) { ffxvk_set_err("vkBeginCommandBuffer failed (VkResult %d)", r); return -1; }
    return 0;
}

int ffxvk_submit(struct ffxvk_ctx *c)
{
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    VkResult r = vkEndCommandBuffer(c->cmd);
    if (r != VK_SUCCESS) { ffxvk_set_err("vkEndCommandBuffer failed (VkResult %d)", r); return -1; }
    vkResetFences(c->device, 1, &c->fence);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    r = vkQueueSubmit(c->queue, 1, &si, c->fence);
    if (r != VK_SUCCESS) { ffxvk_set_err("vkQueueSubmit failed (VkResult %d)", r); return -1; }
    r = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, UINT64_MAX);
    if (r != VK_SUCCESS) { ffxvk_set_err("vkWaitForFences failed (VkResult %d): device lost or GPU hang", r); return -1; }
    return 0;
}

void ffxvk_context_destroy(void *ptr)
{
    struct ffxvk_ctx *c = ptr;
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        ffxvk_fx_free(c);
        ffxvk_vfi_free(c);
        afmf_framegen_pipelines_destroy(&c->dev);
        if (c->fence) vkDestroyFence(c->device, c->fence, NULL);
        if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        vkDestroyDevice(c->device, NULL);
        pthread_mutex_destroy(&c->dev.lock);
    }
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}

static void load_device_fns(struct afmf_device *dev, VkDevice device)
{
#define L(field, name) dev->fns.field = (PFN_##name)vkGetDeviceProcAddr(device, #name)
    L(destroy_device, vkDestroyDevice); L(get_device_queue, vkGetDeviceQueue);
    L(get_device_queue2, vkGetDeviceQueue2); L(create_image, vkCreateImage); L(destroy_image, vkDestroyImage);
    L(get_image_memory_requirements, vkGetImageMemoryRequirements); L(allocate_memory, vkAllocateMemory);
    L(free_memory, vkFreeMemory); L(bind_image_memory, vkBindImageMemory); L(create_semaphore, vkCreateSemaphore);
    L(destroy_semaphore, vkDestroySemaphore); L(create_fence, vkCreateFence); L(destroy_fence, vkDestroyFence);
    L(wait_for_fences, vkWaitForFences); L(reset_fences, vkResetFences); L(create_command_pool, vkCreateCommandPool);
    L(destroy_command_pool, vkDestroyCommandPool); L(allocate_command_buffers, vkAllocateCommandBuffers);
    L(begin_command_buffer, vkBeginCommandBuffer); L(end_command_buffer, vkEndCommandBuffer);
    L(cmd_pipeline_barrier, vkCmdPipelineBarrier); L(cmd_copy_image, vkCmdCopyImage); L(queue_submit, vkQueueSubmit);
    L(queue_submit2, vkQueueSubmit2); L(queue_submit2_khr, vkQueueSubmit2KHR); L(queue_bind_sparse, vkQueueBindSparse);
    L(queue_wait_idle, vkQueueWaitIdle); L(device_wait_idle, vkDeviceWaitIdle);
    L(create_shader_module, vkCreateShaderModule); L(destroy_shader_module, vkDestroyShaderModule);
    L(create_descriptor_set_layout, vkCreateDescriptorSetLayout);
    L(destroy_descriptor_set_layout, vkDestroyDescriptorSetLayout);
    L(create_pipeline_layout, vkCreatePipelineLayout); L(destroy_pipeline_layout, vkDestroyPipelineLayout);
    L(create_compute_pipelines, vkCreateComputePipelines); L(destroy_pipeline, vkDestroyPipeline);
    L(create_descriptor_pool, vkCreateDescriptorPool); L(destroy_descriptor_pool, vkDestroyDescriptorPool);
    L(allocate_descriptor_sets, vkAllocateDescriptorSets); L(update_descriptor_sets, vkUpdateDescriptorSets);
    L(create_image_view, vkCreateImageView); L(destroy_image_view, vkDestroyImageView);
    L(create_sampler, vkCreateSampler); L(destroy_sampler, vkDestroySampler); L(create_buffer, vkCreateBuffer);
    L(destroy_buffer, vkDestroyBuffer); L(get_buffer_memory_requirements, vkGetBufferMemoryRequirements);
    L(bind_buffer_memory, vkBindBufferMemory); L(map_memory, vkMapMemory); L(unmap_memory, vkUnmapMemory);
    L(cmd_bind_pipeline, vkCmdBindPipeline); L(cmd_bind_descriptor_sets, vkCmdBindDescriptorSets);
    L(cmd_dispatch, vkCmdDispatch); L(cmd_push_constants, vkCmdPushConstants);
    L(cmd_clear_color_image, vkCmdClearColorImage); L(cmd_copy_image_to_buffer, vkCmdCopyImageToBuffer);
    L(cmd_execute_commands, vkCmdExecuteCommands); L(create_query_pool, vkCreateQueryPool);
    L(destroy_query_pool, vkDestroyQueryPool); L(cmd_reset_query_pool, vkCmdResetQueryPool);
    L(cmd_write_timestamp, vkCmdWriteTimestamp); L(get_query_pool_results, vkGetQueryPoolResults);
#undef L
}

const char *ffxvk_device_name(void *ptr)
{
    struct ffxvk_ctx *c = ptr;
    return c ? c->device_name : "none";
}

#define FAIL(...) do { ffxvk_set_err(__VA_ARGS__); ffxvk_context_destroy(c); return NULL; } while (0)

void *ffxvk_context_create(int device_index)
{
    ffxvk_clear_err();
    init_cfg();
    struct ffxvk_ctx *c = calloc(1, sizeof(*c));
    if (!c) { ffxvk_set_err("out of host memory"); return NULL; }

    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "ComfyUI-FidelityFX-Vulkan",
                             .applicationVersion = 1, .pEngineName = "ffxvk", .engineVersion = 1,
                             .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkResult r = vkCreateInstance(&ii, NULL, &c->instance);
    if (r != VK_SUCCESS) FAIL("vkCreateInstance failed (VkResult %d): is libvulkan and an ICD installed?", r);

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(c->instance, &ndev, NULL);
    if (ndev == 0) FAIL("no Vulkan physical devices found");
    VkPhysicalDevice phys[16];
    if (ndev > 16) ndev = 16;
    vkEnumeratePhysicalDevices(c->instance, &ndev, phys);

    int chosen = -1;
    if (device_index >= 0) {
        if ((uint32_t)device_index >= ndev) FAIL("device_index %d out of range (%u Vulkan devices)", device_index, ndev);
        chosen = device_index;
    } else {
        /* AMD GPU first, then any GPU, then whatever is there (with a warning). */
        for (int pass = 0; pass < 2 && chosen < 0; pass++)
            for (uint32_t i = 0; i < ndev && chosen < 0; i++) {
                VkPhysicalDeviceProperties p;
                vkGetPhysicalDeviceProperties(phys[i], &p);
                if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && (pass == 1 || p.vendorID == 0x1002))
                    chosen = (int)i;
            }
        if (chosen < 0) chosen = 0;
    }
    c->physical = phys[chosen];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c->physical, &props);
    snprintf(c->device_name, sizeof(c->device_name), "%s", props.deviceName);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
        fprintf(stderr, "[ComfyUI-FidelityFX-Vulkan] WARNING: selected CPU Vulkan device '%s'; "
                        "set device_index to your GPU.\n", props.deviceName);

    uint32_t nqf = 16;
    VkQueueFamilyProperties qfs[16];
    vkGetPhysicalDeviceQueueFamilyProperties(c->physical, &nqf, qfs);
    c->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; i++)
        if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->queue_family = i; break; }
    if (c->queue_family == UINT32_MAX) FAIL("device has no compute queue family");

    VkPhysicalDeviceSubgroupProperties subp = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subp};
    vkGetPhysicalDeviceProperties2(c->physical, &p2);

    VkPhysicalDeviceFeatures enabled;
    vkGetPhysicalDeviceFeatures(c->physical, &enabled);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = c->queue_family, .queueCount = 1, .pQueuePriorities = &prio};
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
                              .pQueueCreateInfos = &qci, .pEnabledFeatures = &enabled};
    r = vkCreateDevice(c->physical, &dci, NULL, &c->device);
    if (r != VK_SUCCESS) FAIL("vkCreateDevice failed (VkResult %d)", r);

    vkGetDeviceQueue(c->device, c->queue_family, 0, &c->queue);
    c->dev.handle = c->device;
    c->dev.physical_device = c->physical;
    c->dev.api_version = props.apiVersion < VK_API_VERSION_1_3 ? props.apiVersion : VK_API_VERSION_1_3;
    if (c->dev.api_version < VK_API_VERSION_1_1) c->dev.api_version = VK_API_VERSION_1_1;
    vkGetPhysicalDeviceMemoryProperties(c->physical, &c->dev.memory_properties);
    c->dev.limits = props.limits;
    c->dev.subgroup = subp;
    c->dev.shader_int16 = enabled.shaderInt16 ? true : false;
    load_device_fns(&c->dev, c->device);
    c->dev.ifns.get_format_properties = vkGetPhysicalDeviceFormatProperties;
    pthread_mutex_init(&c->dev.lock, NULL);

    VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                   .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                   .queueFamilyIndex = c->queue_family};
    r = vkCreateCommandPool(c->device, &pci, NULL, &c->cmd_pool);
    if (r != VK_SUCCESS) FAIL("vkCreateCommandPool failed (VkResult %d)", r);
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = c->cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = 1};
    r = vkAllocateCommandBuffers(c->device, &cai, &c->cmd);
    if (r != VK_SUCCESS) FAIL("vkAllocateCommandBuffers failed (VkResult %d)", r);
    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    r = vkCreateFence(c->device, &fci, NULL, &c->fence);
    if (r != VK_SUCCESS) FAIL("vkCreateFence failed (VkResult %d)", r);
    return c;
}
