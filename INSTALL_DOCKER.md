# Docker install

Add to your ComfyUI Dockerfile (Ubuntu 24.04 base; ComfyUI in `/app/comfyui`, unprivileged user `aiuser` — change to
match yours), with this repository cloned as `ComfyUI-FidelityFX-Vulkan-Suite/` in the build context:

```dockerfile
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libvulkan1 mesa-vulkan-drivers vulkan-tools \
        git build-essential python3 libvulkan-dev glslang-tools ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --chown=aiuser:aiuser ComfyUI-FidelityFX-Vulkan-Suite /app/comfyui/custom_nodes/ComfyUI-FidelityFX-Vulkan-Suite
USER aiuser
RUN /app/comfyui/custom_nodes/ComfyUI-FidelityFX-Vulkan-Suite/install.sh
```

The container needs the GPU: `--device /dev/dri` (plus `--device /dev/kfd` for ROCm) and the host's numeric `video` and
`render` group IDs (`--group-add`).

## Problems
- **Nodes missing, no error:** with `--base-directory /somewhere`, ComfyUI reads custom nodes from
  `/somewhere/custom_nodes`, not from the ComfyUI folder. Put or symlink the folder there.
- **`libffxvk.so not found`:** run `install.sh`.
- **`vkCreateInstance` fails or no device:** check `vulkaninfo --summary` inside the container. If you set
  `VK_ICD_FILENAMES`, the file must exist (`ls /usr/share/vulkan/icd.d/`; Ubuntu 24.04 has `radeon_icd.json`, some
  Mesa packages `radeon_icd.x86_64.json`).
- **Warning about a CPU device (llvmpipe):** the container cannot open `/dev/dri/renderD*`; fix the group IDs, or set
  `device_index`.
- **`afmf_framegen_create failed`:** set `AFMF_NODE_LOG=3` and read stderr.
