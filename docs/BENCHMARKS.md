# Benchmarks

Strix Halo APU (Radeon 8060S, unified memory): Ubuntu 24.04 container, Mesa 25.2.8 RADV, torch 2.16 nightly (ROCm 10.3),
ComfyUI commit 8b0f10715. Measured 2027-01-02.

## All nodes
16 frames of 512x512 as a normal CPU `IMAGE` batch, 1 warm-up and 5 timed runs (`benchmarks/benchmark_nodes.py`). Times
are whole node calls, including conversion and any PyTorch work.

| Node | Case | Median ms (16 frames in) | Frames out / s | RSS delta of first run MB |
|---|---|---|---|---|
| `FFXVK_AFMF_VFI` | 2x | 28 | 1099 | 162 |
| `FFXVK_TargetFPS` | 24->30 | 22 | 898 | 0 |
| `FFXVK_OpticalFlowMask` | quality | 35 | 461 | 4 |
| `FFXVK_SceneCutDetect` |  | 16 | 1004 | 0 |
| `FFXVK_TemporalDeflicker` |  | 52 | 310 | 2 |
| `FFXVK_Sharpen` | CAS | 18 | 868 | 0 |
| `FFXVK_Sharpen` | RCAS | 22 | 731 | 0 |
| `FFXVK_FSR1Upscale` | 512->1024 | 39 | 407 | 0 |
| `FFXVK_LensFX` | grain+CA+vignette | 22 | 726 | 0 |
| `FFXVK_DepthOfField` | max_blur 24 | 45 | 354 | -30 |

RSS changes are noisy (the allocator returns memory between runs). Vulkan memory is not in these figures.

## Frame interpolation against RIFE and FILM
Measured 2027-01-02 on a Strix Halo APU (Radeon 8060S, unified memory): Ubuntu 24.04 container, Mesa 25.2.8 RADV,
torch 2.16 nightly (ROCm 10.3), ComfyUI commit 8b0f10715. RIFE `rife_v4.26` and FILM `film_net_fp16` from
[Comfy-Org/Frame-Interpolation](https://huggingface.co/Comfy-Org/Frame-Interpolation), run with ComfyUI's built-in
`FrameInterpolate` node in fp16.

### Method
- One process per method and case, sequential, no other GPU jobs queued. 1 warm-up and 5 timed runs,
  `torch.cuda.synchronize()` around each call.
- Synthetic: an analytic textured scene moving 6.4 x 2.1 px per ground-truth frame; every other (2x) or three of four
  (4x) frames withheld.
- Real: one 33-frame 832x480 clip from Wan 2.2 TI2V 5B (panning camera, railings, cyclist). For "holdout" the odd frames
  are withheld. It is a single, hard clip.
- AFMF times are with the `HOST_CACHED` readback, from the previous single-node release (same output, bit for bit;
  this release measures the same or faster: 60 ms for the 832x480 2x case). RIFE and FILM were timed in the same session, before that change.
- GPU memory is the system-wide amdgpu GTT + VRAM counter, sampled every 5 ms. "Torch peak" does not see Vulkan memory.
- AFMF's lower temporal L1 on the real clip (0.173 against 0.212 for the real frames) is smearing, not smoother motion.

### Reproduce
Put 33 PNG frames of one shot in `benchmarks/results/source/` and the two weight files in
`ComfyUI/models/frame_interpolation/`, then run `benchmarks/run.sh` with ComfyUI's Python (`PYTHON=...`).
`benchmarks/check_afmf.py` is a quick correctness check of the node.

### Tables
| Case | Method | Device/Backend | Input -> Output (NxWxH) | Median ms (min-max) | Out fps | Generated fps | Torch peak alloc / reserved MB | Peak RSS delta MB | GTT+VRAM peak delta MB | Midpoint PSNR dB |
|---|---|---|---|---|---|---|---|---|---|---|
| syn2x | RIFE 4.26 (ROCm) | 8060S ROCm | 13x640x640 -> 25x640x640 | 174 (172-176) | 143.4 | 68.8 | 229 / 356 | 439 | 441 | 49.68 |
| syn2x | FILM fp16 (ROCm) | 8060S ROCm | 13x640x640 -> 25x640x640 | 2718 (2714-2725) | 9.2 | 4.4 | 2605 / 5144 | 349 | 5203 | 50.32 |
| syn2x | AFMF (Vulkan) | 8060S Vulkan RADV | 13x640x640 -> 25x640x640 | 57 (52-68) | 437.3 | 209.9 | 236 / 236 | 220 | 265 | 37.23 |
| syn4x | RIFE 4.26 (ROCm) | 8060S ROCm | 7x640x640 -> 25x640x640 | 248 (246-251) | 100.8 | 72.6 | 384 / 516 | 440 | 601 | 45.39 |
| syn4x | FILM fp16 (ROCm) | 8060S ROCm | 7x640x640 -> 25x640x640 | 2489 (2486-2497) | 10.0 | 7.2 | 2616 / 5144 | 348 | 5203 | 40.07 |
| syn4x | AFMF (Vulkan) | 8060S Vulkan RADV | 7x640x640 -> 25x640x640 | 47 (40-56) | 535.7 | 385.7 | 236 / 236 | 203 | 265 | 32.49 |
| real2x_holdout | RIFE 4.26 (ROCm) | 8060S ROCm | 17x832x480 -> 33x832x480 | 488 (385-515) | 67.7 | 32.8 | 234 / 328 | 518 | 421 | 24.10 |
| real2x_holdout | FILM fp16 (ROCm) | 8060S ROCm | 17x832x480 -> 33x832x480 | 3647 (3630-3725) | 9.0 | 4.4 | 2546 / 5028 | 422 | 5095 | 24.18 |
| real2x_holdout | AFMF (Vulkan) | 8060S Vulkan RADV | 17x832x480 -> 33x832x480 | 42 (37-58) | 782.1 | 379.2 | 0 / 0 | 390 | 27 | 17.23 |
| real2x | RIFE 4.26 (ROCm) | 8060S ROCm | 33x832x480 -> 65x832x480 | 810 (759-962) | 80.3 | 39.5 | 235 / 328 | 812 | 421 | - |
| real2x | FILM fp16 (ROCm) | 8060S ROCm | 33x832x480 -> 65x832x480 | 7308 (7291-7365) | 8.9 | 4.4 | 2546 / 5028 | 715 | 5095 | - |
| real2x | AFMF (Vulkan) | 8060S Vulkan RADV | 33x832x480 -> 65x832x480 | 69 (65-74) | 940.3 | 462.9 | 0 / 0 | 759 | 27 | - |
| real4x | RIFE 4.26 (ROCm) | 8060S ROCm | 33x832x480 -> 129x832x480 | 1691 (1600-1789) | 76.3 | 56.8 | 397 / 586 | 1400 | 679 | - |
| real4x | FILM fp16 (ROCm) | 8060S ROCm | 33x832x480 -> 129x832x480 | 12975 (12913-13002) | 9.9 | 7.4 | 2555 / 5028 | 1301 | 5095 | - |
| real4x | AFMF (Vulkan) | 8060S Vulkan RADV | 33x832x480 -> 129x832x480 | 88 (82-98) | 1469.2 | 1093.3 | 0 / 0 | 1416 | 27 | - |
| hd2x | RIFE 4.26 (ROCm) | 8060S ROCm | 17x1280x720 -> 33x1280x720 | 751 (732-777) | 44.0 | 21.3 | 413 / 590 | 921 | 683 | - |
| hd2x | FILM fp16 (ROCm) | 8060S ROCm | 17x1280x720 -> 33x1280x720 | 7962 (7899-8010) | 4.1 | 2.0 | 5672 / 11292 | 826 | 11359 | - |
| hd2x | AFMF (Vulkan) | 8060S Vulkan RADV | 17x1280x720 -> 33x1280x720 | 71 (66-78) | 464.0 | 225.0 | 0 / 0 | 880 | 54 | - |

| Quality case | Method | Mean PSNR dB | First-gap PSNR dB | Worst frame dB | Temporal L1 (ground truth) | Repeat-frame ref dB | Cross-fade ref dB |
|---|---|---|---|---|---|---|---|
| syn2x | RIFE 4.26 (ROCm) | 49.68 | 49.98 | 48.26 | 0.1236 (0.1246) | 19.10 | 21.94 |
| syn2x | FILM fp16 (ROCm) | 50.32 | 50.29 | 49.60 | 0.1244 (0.1246) | 19.10 | 21.94 |
| syn2x | AFMF (Vulkan) | 37.23 | 36.24 | 35.91 | 0.1226 (0.1246) | 19.10 | 21.94 |
| syn4x | RIFE 4.26 (ROCm) | 45.39 | 45.93 | 39.43 | 0.1234 (0.1246) | 16.92 | 19.49 |
| syn4x | FILM fp16 (ROCm) | 40.07 | 39.77 | 35.44 | 0.1248 (0.1246) | 16.92 | 19.49 |
| syn4x | AFMF (Vulkan) | 32.49 | 32.26 | 29.54 | 0.1198 (0.1246) | 16.92 | 19.49 |
| real2x_holdout | RIFE 4.26 (ROCm) | 24.10 | 32.14 | 14.20 | 0.2117 (0.2124) | 12.87 | 14.46 |
| real2x_holdout | FILM fp16 (ROCm) | 24.18 | 32.02 | 14.19 | 0.2129 (0.2124) | 12.87 | 14.46 |
| real2x_holdout | AFMF (Vulkan) | 17.23 | 24.61 | 11.74 | 0.1734 (0.2124) | 12.87 | 14.46 |

| Case | Method | Load ms | Warm-up (first call) ms |
|---|---|---|---|
| syn2x | RIFE 4.26 (ROCm) | 36 | 446 |
| syn2x | FILM fp16 (ROCm) | 24 | 2865 |
| syn2x | AFMF (Vulkan) | 0 | 85 |
| syn4x | RIFE 4.26 (ROCm) | 12 | 516 |
| syn4x | FILM fp16 (ROCm) | 20 | 2629 |
| syn4x | AFMF (Vulkan) | 0 | 73 |
| real2x_holdout | RIFE 4.26 (ROCm) | 30 | 675 |
| real2x_holdout | FILM fp16 (ROCm) | 36 | 3741 |
| real2x_holdout | AFMF (Vulkan) | 0 | 73 |
| real2x | RIFE 4.26 (ROCm) | 14 | 1174 |
| real2x | FILM fp16 (ROCm) | 20 | 7472 |
| real2x | AFMF (Vulkan) | 0 | 83 |
| real4x | RIFE 4.26 (ROCm) | 18 | 1895 |
| real4x | FILM fp16 (ROCm) | 24 | 13081 |
| real4x | AFMF (Vulkan) | 0 | 102 |
| hd2x | RIFE 4.26 (ROCm) | 24 | 1064 |
| hd2x | FILM fp16 (ROCm) | 101 | 8179 |
| hd2x | AFMF (Vulkan) | 0 | 106 |
