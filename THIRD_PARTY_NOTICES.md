# Third-party notices

This repository is GPL-3.0-only (see `LICENSE`). It does not contain the sources below; `install.sh` downloads pinned
commits and compiles them into `libffxvk.so`.

| Component | Used for | Licence |
|---|---|---|
| [afmf-linux](https://github.com/serialexperimentslainnnn/afmf-linux) `dcea1f03` | frame generation code and interpolation shaders; `src/node_vfi.c` and `src/vk_common.c` build on it | GPL-3.0-only |
| FidelityFX Optical Flow (vendored in afmf-linux) | optical flow and scene-change detection | MIT, `licenses/FidelityFX-OpticalFlow-*` |
| [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) 1.1.4 `c6efa6bf` | CAS, FSR 1, Lens and Depth of Field shaders | MIT, `licenses/FidelityFX-SDK-1.1.4-LICENSE.txt` |

FidelityFX is Copyright (C) 2024 Advanced Micro Devices, Inc. `shaders/cas_sharpen.comp` and `shaders/lens.comp` are
wrappers around AMD's headers; their callbacks follow AMD's GLSL callback files.

AMD, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc. This project is not affiliated with or
endorsed by AMD.
