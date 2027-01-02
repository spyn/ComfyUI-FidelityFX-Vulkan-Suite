# ComfyUI-FidelityFX-Vulkan-Suite

ComfyUI nodes that run **AMD FidelityFX** effects in **Vulkan compute**, offscreen (no window, swapchain or Vulkan
layer), next to PyTorch on the same GPU. All nodes share one Vulkan context and one library, `libffxvk.so`.

Not affiliated with or endorsed by AMD. This is not the AFMF or FSR feature of AMD's graphics driver.

> **Developed heavily with AI.** The code, documentation and benchmarks in this repository were largely produced with
> AI assistance. Review the code before relying on it.

## Nodes

| Node (category `FidelityFX-Vulkan/...`) | What it does |
|---|---|
| **AFMF Frame Interpolation** (`Flow`) | 2x, 3x or 4x frame rate |
| **FFX Target FPS Converter** (`Flow`) | any higher frame rate, e.g. 24 to 30 fps |
| **FFX Optical Flow & Motion Mask** (`Flow`) | motion mask and flow colour image |
| **FFX Scene Cut Detector** (`Flow`) | first frame of each new shot, and the score per transition |
| **FFX Temporal Deflicker** (`PostFX`) | blends each frame with the motion-compensated previous one where they agree |
| **FFX CAS / RCAS Sharpen** (`Upscale`) | contrast adaptive sharpening |
| **FFX FSR1 Spatial Upscale** (`Upscale`) | 1x to 4x, edge-adaptive, with optional RCAS |
| **FFX Lens FX** (`PostFX`) | film grain, chromatic aberration, vignette |
| **FFX Depth of Field** (`PostFX`) | bokeh blur from a depth map |

Each node's inputs have tooltips and the node has a description.

## Know before you use it
- **Frame interpolation is very fast but clearly below RIFE and FILM in quality.** Fast motion and fine repeating
  detail (railings, spokes) tear. Use it for previews; use RIFE or FILM for final renders.
- **Optical flow is per 8x8 block** (16x16 in performance mode), so motion masks are blocky, and noisy on flat areas.
- **FSR 1 is not a learned upscaler.** It is quick and keeps edges clean; do not expect new detail.
- **Deflicker** only blends areas that already agree, so it softens small shimmer and leaves large brightness jumps.
- **Depth of Field** wants white = near (as Depth Anything outputs); otherwise set `invert_depth`.
- **Interpolate one shot at a time**, or use the Target FPS node, which holds frames across detected cuts.
- VFI and Target FPS process 8-bit RGB; the other effects keep float precision.

## Requirements
- Linux, and an AMD GPU with the RADV Vulkan driver. **Tested only on Strix Halo (Radeon 8060S), Ubuntu 24.04, Mesa
  25.2.8.**
- A working ComfyUI (the nodes use its `torch` and `numpy`).
- Ubuntu/Debian packages:

```sh
sudo apt install git build-essential python3 libvulkan-dev glslang-tools libvulkan1 mesa-vulkan-drivers vulkan-tools
```

## Install
```sh
cd ComfyUI/custom_nodes
git clone https://github.com/spyn/ComfyUI-FidelityFX-Vulkan-Suite.git
./ComfyUI-FidelityFX-Vulkan-Suite/install.sh    # downloads pinned afmf-linux and FidelityFX SDK, compiles libffxvk.so
```
Restart ComfyUI. Check with `vulkaninfo --summary` that your GPU is listed with driver `radv`.

**Updating:** `git pull` does not rebuild the library, so run `install.sh` again afterwards and restart ComfyUI. If you
have the earlier `ComfyUI-AFMF-VFI` folder, delete it and install as above.

Docker, and problems such as nodes not showing up: [INSTALL_DOCKER.md](INSTALL_DOCKER.md).

## Use
Every node takes and returns ordinary `IMAGE` batches.

- Finish generated video: `VAE Decode -> AFMF -> CAS Sharpen -> Lens FX -> Create Video -> Save Video`
- Depth of field: `images -> (a depth estimation node) -> depth_map`, then `images + depth_map -> Depth of Field`
- Existing file: [workflows/video_2x_api.json](workflows/video_2x_api.json),
  [workflows/video_2x_sharpen_grain_api.json](workflows/video_2x_sharpen_grain_api.json)

**Set `fps` on Create Video to the new rate** (source fps x `multiplier`, or `target_fps`), or you get slow motion.

**Coming from ComfyUI-AFMF-VFI:** the node is now `FFXVK_AFMF_VFI`. There is no alias for the old
`AfmfOpticalFlowVFI` name, so add the node again in saved workflows. Its output is unchanged.

## Performance
On Strix Halo, each node handles a 16-frame 512x512 batch in about 16-52 ms. AFMF interpolation is roughly 3-15x
faster than RIFE 4.26 on ROCm, at clearly lower quality (about 7-13 dB midpoint PSNR behind). Tables and method:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Development
```sh
python tests/test_ffxvk_nodes.py        # after install.sh, with ComfyUI's Python
```

## Licence
GPL-3.0-only (see [LICENSE](LICENSE)), following afmf-linux. Third-party components:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
