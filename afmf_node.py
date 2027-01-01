import atexit
import ctypes
from pathlib import Path
import threading

import numpy as np
import torch

_NODE_DIR = Path(__file__).resolve().parent
_LOCK = threading.Lock()
_CONTEXTS = {}


def _load_lib():
    so_path = _NODE_DIR / "libafmfnode.so"
    if not so_path.is_file():
        raise RuntimeError(
            f"libafmfnode.so not found in {_NODE_DIR}. "
            "Build it with build_bridge.py during the Docker image build (see INSTALL_DOCKER.md)."
        )
    lib = ctypes.CDLL(str(so_path))  # CDLL releases the GIL during afmf_node_run
    lib.afmf_node_create.restype = ctypes.c_void_p
    lib.afmf_node_create.argtypes = [ctypes.c_int]
    lib.afmf_node_destroy.restype = None
    lib.afmf_node_destroy.argtypes = [ctypes.c_void_p]
    lib.afmf_node_device_name.restype = ctypes.c_char_p
    lib.afmf_node_device_name.argtypes = [ctypes.c_void_p]
    lib.afmf_node_last_error.restype = ctypes.c_char_p
    lib.afmf_node_last_error.argtypes = []
    lib.afmf_node_run.restype = ctypes.c_int
    lib.afmf_node_run.argtypes = [
        ctypes.c_void_p,                # ctx
        ctypes.POINTER(ctypes.c_uint8), # in_rgb
        ctypes.c_int32,                 # width
        ctypes.c_int32,                 # height
        ctypes.c_int32,                 # n_frames
        ctypes.c_int32,                 # multiplier
        ctypes.c_char_p,                # performance_mode
        ctypes.c_char_p,                # search_mode
        ctypes.c_char_p,                # fast_motion_response
        ctypes.c_int32,                 # hud_detect
        ctypes.POINTER(ctypes.c_uint8), # out_rgb
    ]
    return lib


_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def _get_context(device_index):
    lib = _get_lib()
    ctx = _CONTEXTS.get(device_index)
    if ctx is None:
        ctx = lib.afmf_node_create(int(device_index))
        if not ctx:
            raise RuntimeError(f"AFMF Vulkan init failed: {lib.afmf_node_last_error().decode(errors='replace')}")
        _CONTEXTS[device_index] = ctx
        print(f"[ComfyUI-AFMF-VFI] Using Vulkan device: {lib.afmf_node_device_name(ctx).decode(errors='replace')}")
    return ctx


def _cleanup():
    lib = _LIB
    if lib is None:
        return
    for ctx in list(_CONTEXTS.values()):
        try:
            lib.afmf_node_destroy(ctx)
        except Exception:
            pass
    _CONTEXTS.clear()


atexit.register(_cleanup)


class AfmfOpticalFlowVFI:
    """Frame interpolation with afmf-linux's FidelityFX Optical Flow + interpolator via Vulkan compute."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "multiplier": ("INT", {
                    "default": 2, "min": 2, "max": 4, "step": 1,
                    "tooltip": "Output frame rate multiplier (2 = double, 3 = triple, 4 = quadruple). Set VideoCombine frame_rate to input_fps * multiplier.",
                }),
                "performance_mode": (["auto", "quality", "performance"], {
                    "default": "auto",
                    "tooltip": "auto: full-res flow below 1440p, half-res above. quality: 8px blocks. performance: half-res flow, 16px blocks, faster.",
                }),
                "search_mode": (["auto", "standard", "high"], {
                    "default": "auto",
                    "tooltip": "Optical flow pyramid search range. high tracks larger motion at slightly higher cost.",
                }),
                "fast_motion_response": (["blend", "repeat"], {
                    "default": "blend",
                    "tooltip": "What to show where motion cannot be tracked or after scene cuts. 'repeat' avoids cross-cut ghosting.",
                }),
                "hud_detect": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Game HUD/overlay preservation. Leave False for most AI video.",
                }),
                "device_index": ("INT", {
                    "default": -1, "min": -1, "max": 64, "step": 1,
                    "tooltip": "-1 auto-selects an AMD non-CPU Vulkan GPU (e.g. Strix Halo RADV). Override only if auto-picks wrong.",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "interpolate"
    CATEGORY = "video/interpolation"
    DESCRIPTION = (
        "Interpolates intermediate frames between consecutive images using AMD FidelityFX Optical Flow "
        "via Vulkan compute (offscreen, no window needed). Outputs (N - 1) * multiplier + 1 frames so timing "
        "at (input_fps * multiplier) is unchanged. Does not speed up diffusion sampling."
    )

    def interpolate(self, images, multiplier, performance_mode, search_mode, fast_motion_response, hud_detect, device_index):
        n_in, h, w, _ = images.shape
        if n_in < 2:
            raise ValueError("AFMF Optical Flow VFI needs at least 2 input frames.")
        if h < 128 or w < 128:
            raise ValueError(f"Frame size {w}x{h} is too small; minimum is 128x128.")

        # Tensor [N,H,W,C] float 0..1 -> contiguous uint8 RGB on CPU
        rgb_t = (images[..., :3].detach().to("cpu").float().clamp_(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8)
        in_np = np.ascontiguousarray(rgb_t.numpy(), dtype=np.uint8)
        out_count = (n_in - 1) * int(multiplier) + 1
        out_np = np.empty((out_count, h, w, 3), dtype=np.uint8)

        in_ptr = in_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        out_ptr = out_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        with _LOCK:
            lib = _get_lib()
            ctx = _get_context(int(device_index))
            written = lib.afmf_node_run(
                ctx, in_ptr, int(w), int(h), int(n_in), int(multiplier),
                str(performance_mode).encode("utf-8"),
                str(search_mode).encode("utf-8"),
                str(fast_motion_response).encode("utf-8"),
                1 if hud_detect else 0,
                out_ptr,
            )
            if written != out_count:
                raise RuntimeError(
                    f"AFMF interpolation failed: {lib.afmf_node_last_error().decode(errors='replace')}"
                )

        out_tensor = torch.from_numpy(out_np).to(device=images.device, dtype=images.dtype).div_(255.0)
        return (out_tensor,)


NODE_CLASS_MAPPINGS = {
    "AfmfOpticalFlowVFI": AfmfOpticalFlowVFI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AfmfOpticalFlowVFI": "AFMF Optical Flow Interpolation (Vulkan)",
}
