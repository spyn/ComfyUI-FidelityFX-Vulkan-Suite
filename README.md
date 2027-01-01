# ComfyUI-AFMF-VFI

A ComfyUI node that interpolates video frames with **AMD FidelityFX Optical Flow** in **Vulkan compute**, offscreen
(no window, swapchain or Vulkan layer). It reuses the frame generation code of
[afmf-linux](https://github.com/serialexperimentslainnnn/afmf-linux).

Node: **AFMF Optical Flow Interpolation (Vulkan)**, category `video/interpolation`.

**It is very fast and uses little GPU memory, but its picture quality is clearly below RIFE and FILM.** Good for quick
high-frame-rate previews; for final renders use RIFE or FILM. Numbers below.

Not affiliated with or endorsed by AMD. This is not the AFMF feature of AMD's graphics driver.

> **Developed heavily with AI.** The code, documentation and benchmarks in this repository were largely produced with
> AI assistance. Review the code before relying on it.

## Requirements
- Linux, and an AMD GPU with the RADV Vulkan driver. **Tested only on Strix Halo (Radeon 8060S), Ubuntu 24.04, Mesa 25.2.8.**
- A working ComfyUI (the node uses its `torch` and `numpy`).
- Ubuntu/Debian packages:

```sh
sudo apt install git build-essential python3 libvulkan-dev glslang-tools libvulkan1 mesa-vulkan-drivers vulkan-tools
```

## Install
```sh
cd ComfyUI/custom_nodes
git clone https://github.com/spyn/ComfyUI-AFMF-VFI.git
./ComfyUI-AFMF-VFI/install.sh        # downloads a pinned afmf-linux commit and compiles libafmfnode.so
```
Restart ComfyUI. Check with `vulkaninfo --summary` that your GPU is listed with driver `radv`.

Docker, and problems such as the node not showing up: [INSTALL_DOCKER.md](INSTALL_DOCKER.md).

## Use
The node takes a batch of frames and returns `(N - 1) * multiplier + 1` frames; your original frames stay in place.

- Generated video: `VAE Decode -> AFMF -> Create Video -> Save Video`
- Existing file: `Load Video -> Get Video Components -> AFMF -> Create Video -> Save Video`
  ([workflows/video_2x_api.json](workflows/video_2x_api.json))

**Set `fps` on Create Video to the source frame rate times `multiplier`.** Otherwise you get slow motion.
Interpolate each shot separately, so nothing is blended across a scene cut.

| Input | Default | Meaning |
|---|---|---|
| `multiplier` | 2 | 2, 3 or 4 |
| `performance_mode` | auto | `quality`, or `performance` (half-resolution flow) |
| `search_mode` | auto | optical flow search range |
| `fast_motion_response` | blend | `repeat` avoids ghosting where motion cannot be tracked |
| `hud_detect` | off | for game overlays |
| `device_index` | -1 | -1 picks an AMD GPU; set a Vulkan device index to override |

Frames must be at least 128x128. Processing is 8-bit RGB.

## Findings
Strix Halo, 2x unless noted, median of 5 runs after a warm-up. RIFE 4.26 and FILM (fp16) are ComfyUI's built-in
interpolation node on ROCm. Details: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Case (input -> output frames) | AFMF | RIFE | FILM |
|---|---|---|---|
| 640x640, 13 -> 25 | **57 ms** | 174 ms | 2718 ms |
| 640x640 4x, 7 -> 25 | **47 ms** | 248 ms | 2489 ms |
| 832x480, 33 -> 65 | **69 ms** | 810 ms | 7308 ms |
| 832x480 4x, 33 -> 129 | **88 ms** | 1691 ms | 12975 ms |
| 1280x720, 17 -> 33 | **71 ms** | 751 ms | 7962 ms |

| Midpoint PSNR (higher is better) | AFMF | RIFE | FILM |
|---|---|---|---|
| Synthetic scene, 2x | 37.2 dB | 49.7 dB | 50.3 dB |
| Synthetic scene, 4x | 32.5 dB | 45.4 dB | 40.1 dB |
| Real generated clip, held-out frames | 17.2 dB | 24.1 dB | 24.2 dB |

- **Artifacts:** on fast or complex motion AFMF tears dark patches around moving objects (below). None of 36 setting
  combinations helped (16.8-17.2 dB on the real clip).
- **Memory:** AFMF 27-265 MB of GPU memory, RIFE 421-683 MB, FILM 5-11 GB.
- **Readback memory matters:** the first version of the bridge read results from uncached, host-visible memory and was
  13-60x slower (1859 ms instead of 69 ms for the 832x480 case). `bridge.c` now prefers `HOST_CACHED` memory for the
  readback buffer; output is bit-identical.
- **Warm-up:** FidelityFX reports a scene change for its first frames and returns zero motion. The bridge feeds the
  first frame six times before each batch so that the first gaps are interpolated properly. Do not remove this.

![Withheld real frames against RIFE, FILM and AFMF, 2x zoom](docs/images/holdout_zoom.png)

## Licence
GPL-3.0-only (see [LICENSE](LICENSE)), following afmf-linux. The build also compiles AMD FidelityFX SDK shaders
(MIT licence) from the afmf-linux checkout; none of that code is stored in this repository.
