/* Post-processing effects from FidelityFX SDK 1.1.4: CAS, FSR1 (EASU + RCAS), Lens, Depth of Field.
 * All images are RGBA32F, so ComfyUI's float frames pass through without 8-bit quantisation.
 * GPL-3.0-only (see LICENSE); the shaders are AMD's, MIT (see THIRD_PARTY_NOTICES.md). */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ffxvk.h"
#include "ffxvk_spirv.h"

enum { T_SAMPLED, T_STORAGE, T_SAMPLER, T_UBO, T_SSBO };
static const VkDescriptorType VK_TYPES[] = {
    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
};

enum { P_CAS, P_EASU, P_RCAS, P_LENS, P_DOF_DEPTH, P_DOF_COLOR, P_DOF_DILATE, P_DOF_BLUR, P_DOF_COMPOSITE, P_COUNT };

struct binding { uint32_t binding, type, count; };
struct fx_pass {
    const uint32_t *code;
    const size_t *size;
    uint32_t push;
    struct binding b[10];
};

#define CODE(n) .code = n##_spv, .size = &n##_spv_size
#define SAMPLERS {1000, T_SAMPLER, 1}, {1001, T_SAMPLER, 1}
static const struct fx_pass PASSES[P_COUNT] = {
    [P_CAS] = {CODE(cas_sharpen), .push = 4, .b = {{0, T_SAMPLED, 1}, {1, T_STORAGE, 1}}},
    [P_EASU] = {CODE(ffx_fsr1_easu_pass), .b = {{0, T_SAMPLED, 1}, {2000, T_STORAGE, 1}, {2001, T_STORAGE, 1}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_RCAS] = {CODE(ffx_fsr1_rcas_pass), .b = {{0, T_SAMPLED, 1}, {2000, T_STORAGE, 1}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_LENS] = {CODE(lens), .push = 20, .b = {{0, T_SAMPLED, 1}, {1, T_STORAGE, 1}, SAMPLERS}},
    [P_DOF_DEPTH] = {CODE(ffx_dof_downsample_depth_pass), .b = {{0, T_SAMPLED, 1}, {2000, T_STORAGE, 1}, {2001, T_SSBO, 1}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_DOF_COLOR] = {CODE(ffx_dof_downsample_color_pass), .b = {{0, T_SAMPLED, 1}, {1, T_SAMPLED, 1}, {2000, T_STORAGE, 4}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_DOF_DILATE] = {CODE(ffx_dof_dilate_pass), .b = {{2000, T_STORAGE, 1}, {2001, T_STORAGE, 1}, {2002, T_SSBO, 1}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_DOF_BLUR] = {CODE(ffx_dof_blur_pass), .b = {{0, T_SAMPLED, 1}, {1, T_SAMPLED, 1}, {2000, T_STORAGE, 1}, {2001, T_STORAGE, 1}, {2002, T_SSBO, 1}, {3000, T_UBO, 1}, SAMPLERS}},
    [P_DOF_COMPOSITE] = {CODE(ffx_dof_composite_pass), .b = {{0, T_SAMPLED, 1}, {1, T_SAMPLED, 1}, {2, T_SAMPLED, 1}, {2000, T_STORAGE, 1}, {2001, T_STORAGE, 1}, {2002, T_STORAGE, 1}, {3000, T_UBO, 1}, SAMPLERS}},
};

struct pipe { VkDescriptorSetLayout set_layout; VkPipelineLayout layout; VkPipeline pipeline; };
struct fx_state { struct pipe pipes[P_COUNT]; VkSampler linear, point; VkDescriptorPool pool; };

void ffxvk_fx_free(struct ffxvk_ctx *c)
{
    struct fx_state *s = c->fx;
    if (!s) return;
    for (int i = 0; i < P_COUNT; i++) {
        if (s->pipes[i].pipeline) vkDestroyPipeline(c->device, s->pipes[i].pipeline, NULL);
        if (s->pipes[i].layout) vkDestroyPipelineLayout(c->device, s->pipes[i].layout, NULL);
        if (s->pipes[i].set_layout) vkDestroyDescriptorSetLayout(c->device, s->pipes[i].set_layout, NULL);
    }
    if (s->linear) vkDestroySampler(c->device, s->linear, NULL);
    if (s->point) vkDestroySampler(c->device, s->point, NULL);
    if (s->pool) vkDestroyDescriptorPool(c->device, s->pool, NULL);
    free(s);
    c->fx = NULL;
}

#define VK(call) do { VkResult r_ = (call); if (r_ != VK_SUCCESS) { \
    ffxvk_set_err(#call " failed (VkResult %d)", r_); return -1; } } while (0)

static int fx_init(struct ffxvk_ctx *c)
{
    if (c->fx) return 0;
    struct fx_state *s = calloc(1, sizeof(*s));
    if (!s) { ffxvk_set_err("out of host memory"); return -1; }
    c->fx = s;
    for (int point = 0; point < 2; point++) {
        VkFilter f = point ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        VkSamplerCreateInfo si = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = f, .minFilter = f,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .maxLod = VK_LOD_CLAMP_NONE,
            .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        };
        VK(vkCreateSampler(c->device, &si, NULL, point ? &s->point : &s->linear));
    }
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 32}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 16}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8},
    };
    VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                     .maxSets = 8, .poolSizeCount = 5, .pPoolSizes = sizes};
    VK(vkCreateDescriptorPool(c->device, &pi, NULL, &s->pool));
    return 0;
}

static int fx_pipe(struct ffxvk_ctx *c, int id)
{
    struct pipe *p = &c->fx->pipes[id];
    const struct fx_pass *d = &PASSES[id];
    if (p->pipeline) return 0;
    VkDescriptorSetLayoutBinding lb[10];
    uint32_t n = 0;
    for (; n < 10 && d->b[n].count; n++)
        lb[n] = (VkDescriptorSetLayoutBinding){.binding = d->b[n].binding, .descriptorType = VK_TYPES[d->b[n].type],
                                               .descriptorCount = d->b[n].count, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                          .bindingCount = n, .pBindings = lb};
    VK(vkCreateDescriptorSetLayout(c->device, &li, NULL, &p->set_layout));
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, d->push};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &p->set_layout, .pushConstantRangeCount = d->push ? 1 : 0,
                                     .pPushConstantRanges = &pc};
    VK(vkCreatePipelineLayout(c->device, &pl, NULL, &p->layout));
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = *d->size, .pCode = d->code};
    VkShaderModule mod;
    VK(vkCreateShaderModule(c->device, &mi, NULL, &mod));
    VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = p->layout,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = mod, .pName = "main"},
    };
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &p->pipeline);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (r != VK_SUCCESS) { ffxvk_set_err("compute pipeline %d failed (VkResult %d)", id, r); return -1; }
    return 0;
}

/* An image kept in GENERAL for its whole life, with one view of all mips and one per mip. */
struct img { VkImage image; VkDeviceMemory mem; VkImageView all, mip[4]; uint32_t w, h, mips; };

/* Everything one effect call allocates; released by job_end(). */
struct job {
    struct ffxvk_ctx *c;
    struct img img[10];
    uint32_t n_img;
    VkBuffer up, down, ubo, ssbo;
    VkDeviceMemory up_mem, down_mem, ubo_mem, ssbo_mem;
    void *up_ptr, *down_ptr, *ubo_ptr;
    int fresh; /* images still need their first layout transition */
};

static void job_end(struct job *j)
{
    struct ffxvk_ctx *c = j->c;
    for (uint32_t i = 0; i < j->n_img; i++) {
        struct img *m = &j->img[i];
        for (int k = 0; k < 4; k++)
            if (m->mip[k]) vkDestroyImageView(c->device, m->mip[k], NULL);
        if (m->all) vkDestroyImageView(c->device, m->all, NULL);
        if (m->image) vkDestroyImage(c->device, m->image, NULL);
        if (m->mem) vkFreeMemory(c->device, m->mem, NULL);
    }
    ffxvk_free_buffer(c, &j->up, &j->up_mem, &j->up_ptr);
    ffxvk_free_buffer(c, &j->down, &j->down_mem, &j->down_ptr);
    ffxvk_free_buffer(c, &j->ubo, &j->ubo_mem, &j->ubo_ptr);
    ffxvk_free_buffer(c, &j->ssbo, &j->ssbo_mem, NULL);
}

static int job_begin(struct job *j, struct ffxvk_ctx *c, VkDeviceSize up_bytes, VkDeviceSize down_bytes)
{
    memset(j, 0, sizeof(*j));
    j->c = c;
    j->fresh = 1;
    if (fx_init(c)) return -1;
    VK(ffxvk_make_buffer(c, up_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &j->up, &j->up_mem, &j->up_ptr));
    VK(ffxvk_make_buffer(c, down_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &j->down, &j->down_mem, &j->down_ptr));
    VK(ffxvk_make_buffer(c, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &j->ubo, &j->ubo_mem, &j->ubo_ptr));
    return 0;
}

static struct img *job_image(struct job *j, uint32_t w, uint32_t h, VkFormat format, uint32_t mips)
{
    struct ffxvk_ctx *c = j->c;
    struct img *m = &j->img[j->n_img++];
    m->w = w;
    m->h = h;
    m->mips = mips;
    VkResult r = ffxvk_make_image(c, w, h, format, mips,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                  &m->image, &m->mem);
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = m->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
    if (r == VK_SUCCESS) r = vkCreateImageView(c->device, &vi, NULL, &m->all);
    for (uint32_t k = 0; k < mips && r == VK_SUCCESS; k++) {
        vi.subresourceRange.baseMipLevel = k;
        vi.subresourceRange.levelCount = 1;
        r = vkCreateImageView(c->device, &vi, NULL, &m->mip[k]);
    }
    if (r != VK_SUCCESS) { ffxvk_set_err("creating %ux%u effect image failed (VkResult %d)", w, h, r); return NULL; }
    return m;
}

static void sync_all(struct job *j)
{
    VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                          .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(j->c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

static int frame_begin(struct job *j)
{
    if (ffxvk_begin(j->c)) return -1;
    vkResetDescriptorPool(j->c->device, j->c->fx->pool, 0);
    if (j->fresh) {
        for (uint32_t i = 0; i < j->n_img; i++)
            ffxvk_image_barrier(j->c->cmd, j->img[i].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                0, VK_ACCESS_MEMORY_WRITE_BIT);
        j->fresh = 0;
    }
    return 0;
}

static void upload(struct job *j, struct img *m, VkDeviceSize offset)
{
    VkBufferImageCopy region = {.bufferOffset = offset, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {m->w, m->h, 1}};
    vkCmdCopyBufferToImage(j->c->cmd, j->up, m->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    sync_all(j);
}

static int frame_end(struct job *j, struct img *result)
{
    VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                .imageExtent = {result->w, result->h, 1}};
    vkCmdCopyImageToBuffer(j->c->cmd, result->image, VK_IMAGE_LAYOUT_GENERAL, j->down, 1, &region);
    return ffxvk_submit(j->c);
}

/* One compute pass. `res` lists the images for the pass's image bindings, in declaration order. */
static int dispatch(struct job *j, int id, struct img *const *res, const void *push, uint32_t x, uint32_t y)
{
    struct ffxvk_ctx *c = j->c;
    if (fx_pipe(c, id)) return -1;
    const struct fx_pass *d = &PASSES[id];
    struct pipe *p = &c->fx->pipes[id];
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                      .descriptorPool = c->fx->pool, .descriptorSetCount = 1,
                                      .pSetLayouts = &p->set_layout};
    VK(vkAllocateDescriptorSets(c->device, &ai, &set));
    VkDescriptorImageInfo ii[10][4];
    VkDescriptorBufferInfo bi[10];
    VkWriteDescriptorSet w[10];
    uint32_t n = 0;
    for (; n < 10 && d->b[n].count; n++) {
        const struct binding *b = &d->b[n];
        w[n] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
                                      .dstBinding = b->binding, .descriptorCount = b->count,
                                      .descriptorType = VK_TYPES[b->type]};
        if (b->type == T_SAMPLED || b->type == T_STORAGE) {
            struct img *m = *res++;
            for (uint32_t k = 0; k < b->count; k++)
                ii[n][k] = (VkDescriptorImageInfo){
                    .imageView = b->type == T_SAMPLED ? m->all : m->mip[k < m->mips ? k : 0],
                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
            w[n].pImageInfo = ii[n];
        } else if (b->type == T_SAMPLER) {
            ii[n][0] = (VkDescriptorImageInfo){.sampler = b->binding == 1001 ? c->fx->point : c->fx->linear};
            w[n].pImageInfo = ii[n];
        } else {
            bi[n] = (VkDescriptorBufferInfo){b->type == T_UBO ? j->ubo : j->ssbo, 0, VK_WHOLE_SIZE};
            w[n].pBufferInfo = &bi[n];
        }
    }
    vkUpdateDescriptorSets(c->device, n, w, 0, NULL);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, NULL);
    if (d->push) vkCmdPushConstants(c->cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, d->push, push);
    vkCmdDispatch(c->cmd, x, y, 1);
    sync_all(j);
    return 0;
}

static void rgb_to_rgba(float *dst, const float *src, size_t pixels)
{
    for (size_t p = 0; p < pixels; p++) {
        dst[p * 4] = src[p * 3];
        dst[p * 4 + 1] = src[p * 3 + 1];
        dst[p * 4 + 2] = src[p * 3 + 2];
        dst[p * 4 + 3] = 1.0f;
    }
}

static void rgba_to_rgb(float *dst, const float *src, size_t pixels)
{
    for (size_t p = 0; p < pixels; p++)
        memcpy(dst + p * 3, src + p * 4, 3 * sizeof(float));
}

#define GROUPS(n, size) (((n) + (size) - 1) / (size))
#define CHECK(x) do { if (x) goto done; } while (0)

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

/* RCAS constants: sharpness in stops, 0 = strongest. cbFSR1 is const0..3 + sample0 (uvec4 each). */
static void rcas_constants(void *ubo, float stops)
{
    uint32_t con[20] = {0};
    float s = exp2f(-stops);
    con[0] = fbits(s);
    union { float f; uint32_t u; } in = {s};
    uint32_t sign = (in.u >> 16) & 0x8000, mant = in.u & 0x7fffff;
    int32_t ex = (int32_t)((in.u >> 23) & 0xff) - 127 + 15;
    uint32_t half = ex <= 0 ? sign : ex >= 31 ? sign | 0x7c00 : sign | ((uint32_t)ex << 10) | (mant >> 13);
    con[1] = half | (half << 16);
    memcpy(ubo, con, sizeof con);
}

/* method 0 = CAS (sharpness 0..1), 1 = RCAS (sharpness = stops). */
int ffxvk_sharpen(void *ptr, const float *in_rgb, int32_t width, int32_t height, int32_t n_frames,
                  int32_t method, float sharpness, float *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    uint32_t w = width, h = height;
    size_t px = (size_t)w * h;
    struct job j;
    int rc = -1;
    CHECK(job_begin(&j, c, px * 16, px * 16));
    struct img *src = job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1);
    struct img *dst = src ? job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    CHECK(!dst);
    if (method == 1) rcas_constants(j.ubo_ptr, sharpness);
    for (int32_t i = 0; i < n_frames; i++) {
        rgb_to_rgba(j.up_ptr, in_rgb + i * px * 3, px);
        CHECK(frame_begin(&j));
        upload(&j, src, 0);
        struct img *res[] = {src, dst};
        CHECK(dispatch(&j, method ? P_RCAS : P_CAS, res, &sharpness, GROUPS(w, 16), GROUPS(h, 16)));
        CHECK(frame_end(&j, dst));
        rgba_to_rgb(out_rgb + i * px * 3, j.down_ptr, px);
    }
    rc = 0;
done:
    job_end(&j);
    return rc;
}

/* EASU to out_w x out_h, then RCAS when rcas_stops >= 0. */
int ffxvk_fsr1(void *ptr, const float *in_rgb, int32_t width, int32_t height, int32_t n_frames,
               int32_t out_width, int32_t out_height, float rcas_stops, float *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    uint32_t w = width, h = height, ow = out_width, oh = out_height;
    size_t px = (size_t)w * h, opx = (size_t)ow * oh;
    struct job j;
    int rc = -1;
    CHECK(job_begin(&j, c, px * 16, opx * 16));
    struct img *src = job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1);
    struct img *up = src ? job_image(&j, ow, oh, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    struct img *sharp = up ? job_image(&j, ow, oh, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    CHECK(!sharp);

    /* ffxFsrPopulateEasuConstants(), viewport = input size. sample0.x = 0: no squaring. */
    float rx = (float)w / ow, ry = (float)h / oh, iw = 1.0f / w, ih = 1.0f / h;
    float easu[20] = {rx, ry, 0.5f * rx - 0.5f, 0.5f * ry - 0.5f, iw, ih, iw, -ih,
                      -iw, 2 * ih, iw, 2 * ih, 0, 4 * ih, 0, 0, 0, 0, 0, 0};
    for (int32_t i = 0; i < n_frames; i++) {
        rgb_to_rgba(j.up_ptr, in_rgb + i * px * 3, px);
        memcpy(j.ubo_ptr, easu, sizeof easu);
        CHECK(frame_begin(&j));
        upload(&j, src, 0);
        struct img *res[] = {src, up, up};
        CHECK(dispatch(&j, P_EASU, res, NULL, GROUPS(ow, 16), GROUPS(oh, 16)));
        if (rcas_stops >= 0.0f) {
            /* The UBO is shared, so finish EASU before rewriting it. */
            CHECK(ffxvk_submit(c));
            rcas_constants(j.ubo_ptr, rcas_stops);
            CHECK(frame_begin(&j));
            sync_all(&j);
            struct img *rres[] = {up, sharp};
            CHECK(dispatch(&j, P_RCAS, rres, NULL, GROUPS(ow, 16), GROUPS(oh, 16)));
        }
        CHECK(frame_end(&j, rcas_stops >= 0.0f ? sharp : up));
        rgba_to_rgb(out_rgb + i * opx * 3, j.down_ptr, opx);
    }
    rc = 0;
done:
    job_end(&j);
    return rc;
}

int ffxvk_lens(void *ptr, const float *in_rgb, int32_t width, int32_t height, int32_t n_frames,
               float grain_amount, float grain_scale, const uint32_t *seeds, float chrom_ab,
               float vignette, float *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    uint32_t w = width, h = height;
    size_t px = (size_t)w * h;
    struct job j;
    int rc = -1;
    CHECK(job_begin(&j, c, px * 16, px * 16));
    struct img *src = job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1);
    struct img *dst = src ? job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    CHECK(!dst);
    for (int32_t i = 0; i < n_frames; i++) {
        struct { float scale, amount; uint32_t seed; float vignette, chrom_ab; } push = {
            grain_scale, grain_amount, seeds[i], vignette, chrom_ab};
        rgb_to_rgba(j.up_ptr, in_rgb + i * px * 3, px);
        CHECK(frame_begin(&j));
        upload(&j, src, 0);
        struct img *res[] = {src, dst};
        CHECK(dispatch(&j, P_LENS, res, &push, GROUPS(w, 8), GROUPS(h, 8)));
        CHECK(frame_end(&j, dst));
        rgba_to_rgb(out_rgb + i * px * 3, j.down_ptr, px);
    }
    rc = 0;
done:
    job_end(&j);
    return rc;
}

/* `coc` is the signed blur radius per pixel in half-resolution pixels, positive = nearer than the
 * focal plane. It is handed to AMD's passes as their depth input with cocScale 1 and bias 0, which
 * with FFX_DOF_OPTION_REVERSE_DEPTH makes "larger = nearer" consistent. */
int ffxvk_dof(void *ptr, const float *in_rgb, const float *coc, int32_t width, int32_t height,
              int32_t n_frames, float coc_limit, int32_t max_rings, float *out_rgb)
{
    struct ffxvk_ctx *c = ptr;
    ffxvk_clear_err();
    if (!c) { ffxvk_set_err("null context"); return -1; }
    uint32_t w = width, h = height, hw = (w + 1) / 2, hh = (h + 1) / 2;
    uint32_t tx = GROUPS(w, 8), ty = GROUPS(h, 8);
    size_t px = (size_t)w * h;
    struct job j;
    int rc = -1;
    CHECK(job_begin(&j, c, px * 16 + px * 4, px * 16));
    {
        VkResult r = ffxvk_make_buffer(c, 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | 0x2 /* TRANSFER_DST */,
                                       &j.ssbo, &j.ssbo_mem, NULL);
        if (r != VK_SUCCESS) { ffxvk_set_err("DoF globals buffer failed (VkResult %d)", r); goto done; }
    }
    struct img *color = job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1);
    struct img *depth = color ? job_image(&j, w, h, VK_FORMAT_R32_SFLOAT, 1) : NULL;
    struct img *bilat = depth ? job_image(&j, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, 4) : NULL;
    struct img *radius = bilat ? job_image(&j, tx, ty + 1, VK_FORMAT_R32G32_SFLOAT, 1) : NULL;
    struct img *dilated = radius ? job_image(&j, tx, ty + 1, VK_FORMAT_R32G32_SFLOAT, 1) : NULL;
    struct img *near_ = dilated ? job_image(&j, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    struct img *far_ = near_ ? job_image(&j, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    struct img *out = far_ ? job_image(&j, w, h, VK_FORMAT_R32G32B32A32_SFLOAT, 1) : NULL;
    CHECK(!out);

    struct {
        float coc_scale, coc_bias;
        uint32_t half[2], full[2];
        float half_rcp[2], coc_limit;
        uint32_t max_rings;
    } cb = {1.0f, 0.0f, {hw, hh}, {w, h}, {1.0f / hw, 1.0f / hh}, coc_limit, (uint32_t)max_rings};
    memcpy(j.ubo_ptr, &cb, sizeof cb);

    for (int32_t i = 0; i < n_frames; i++) {
        rgb_to_rgba(j.up_ptr, in_rgb + i * px * 3, px);
        memcpy((uint8_t *)j.up_ptr + px * 16, coc + i * px, px * 4);
        CHECK(frame_begin(&j));
        vkCmdFillBuffer(c->cmd, j.ssbo, 0, VK_WHOLE_SIZE, 0);
        upload(&j, color, 0);
        upload(&j, depth, px * 16);
        struct img *a[] = {depth, radius};
        CHECK(dispatch(&j, P_DOF_DEPTH, a, NULL, GROUPS(tx, 8), GROUPS(ty, 8)));
        struct img *b[] = {color, depth, bilat};
        CHECK(dispatch(&j, P_DOF_COLOR, b, NULL, GROUPS(w, 64), GROUPS(h, 64)));
        struct img *d[] = {radius, dilated};
        CHECK(dispatch(&j, P_DOF_DILATE, d, NULL, GROUPS(tx, 8), GROUPS(ty, 8)));
        struct img *e[] = {bilat, dilated, near_, far_};
        CHECK(dispatch(&j, P_DOF_BLUR, e, NULL, GROUPS(hw, 8), GROUPS(hh, 8)));
        struct img *f[] = {depth, dilated, color, near_, far_, out};
        CHECK(dispatch(&j, P_DOF_COMPOSITE, f, NULL, GROUPS(hw, 8), GROUPS(hh, 8)));
        CHECK(frame_end(&j, out));
        rgba_to_rgb(out_rgb + i * px * 3, j.down_ptr, px);
    }
    rc = 0;
done:
    job_end(&j);
    return rc;
}
