"""ctypes loader for libffxvk.so and the shared Vulkan context used by every node."""
import atexit
import ctypes as C
import threading
from pathlib import Path

import numpy as np
import torch

CATEGORY = "FidelityFX-Vulkan"
TAG = "[ComfyUI-FidelityFX-Vulkan]"

_LOCK = threading.Lock()  # CDLL releases the GIL, and a context is not thread safe
_CONTEXTS = {}
_LIB = None

_P = C.c_void_p
_I = C.c_int32
_F = C.c_float
_S = C.c_char_p
_U8 = C.POINTER(C.c_uint8)
_F32 = C.POINTER(C.c_float)
_I32 = C.POINTER(C.c_int32)
_U32 = C.POINTER(C.c_uint32)

_SIGNATURES = {
    "ffxvk_context_create": (_P, [C.c_int]),
    "ffxvk_context_destroy": (None, [_P]),
    "ffxvk_device_name": (_S, [_P]),
    "ffxvk_last_error": (_S, []),
    "ffxvk_vfi_run": (C.c_int, [_P, _U8, _I, _I, _I, _I, _S, _S, _S, _I, _U8]),
    "ffxvk_flow_grid_info": (C.c_int, [_P, _I, _I, _S, _I32, _I32, _I32]),
    "ffxvk_flow_scd_run": (C.c_int, [_P, _U8, _I, _I, _I, _I, _S, _F32, _F32, _U32]),
    "ffxvk_target_fps_run": (C.c_int, [_P, _U8, _I, _I, _I, _I, _I32, _F32, _S, _S, _S, _I, _F, _U8]),
    "ffxvk_sharpen": (C.c_int, [_P, _F32, _I, _I, _I, _I, _F, _F32]),
    "ffxvk_fsr1": (C.c_int, [_P, _F32, _I, _I, _I, _I, _I, _F, _F32]),
    "ffxvk_lens": (C.c_int, [_P, _F32, _I, _I, _I, _F, _F, _U32, _F, _F, _F32]),
    "ffxvk_dof": (C.c_int, [_P, _F32, _F32, _I, _I, _I, _F, _I, _F32]),
}


def _lib():
    global _LIB
    if _LIB is None:
        path = Path(__file__).resolve().parent / "libffxvk.so"
        if not path.is_file():
            raise RuntimeError(f"libffxvk.so not found in {path.parent}. Build it with install.sh (see README.md).")
        lib = C.CDLL(str(path))
        for name, (restype, argtypes) in _SIGNATURES.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes
        _LIB = lib
    return _LIB


def ptr(array):
    """C pointer to a contiguous numpy array of uint8, float32, int32 or uint32."""
    kind = {np.uint8: C.c_uint8, np.float32: C.c_float, np.int32: C.c_int32, np.uint32: C.c_uint32}[array.dtype.type]
    return array.ctypes.data_as(C.POINTER(kind))


def call(device_index, name, *args):
    """Run lib.<name>(ctx, *args) on the shared context of a device; raise on failure."""
    with _LOCK:
        lib = _lib()
        key = int(device_index)
        ctx = _CONTEXTS.get(key)
        if ctx is None:
            ctx = lib.ffxvk_context_create(key)
            if not ctx:
                raise RuntimeError(f"Vulkan init failed: {lib.ffxvk_last_error().decode(errors='replace')}")
            _CONTEXTS[key] = ctx
            print(f"{TAG} Initialized shared Vulkan context on {lib.ffxvk_device_name(ctx).decode(errors='replace')}",
                  flush=True)
        result = getattr(lib, name)(ctx, *args)
        if result < 0:
            raise RuntimeError(f"{name} failed: {lib.ffxvk_last_error().decode(errors='replace')}")
        return result


@atexit.register
def _cleanup():
    for ctx in _CONTEXTS.values():
        _LIB.ffxvk_context_destroy(ctx)
    _CONTEXTS.clear()


def check_images(images, min_frames=1, min_size=1):
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError("expected an IMAGE batch [N, H, W, C] with at least 3 channels")
    n, h, w = images.shape[:3]
    if n < min_frames:
        raise ValueError(f"need at least {min_frames} frames, got {n}")
    if h < min_size or w < min_size:
        raise ValueError(f"frame size {w}x{h} is too small; minimum is {min_size}x{min_size}")
    return n, h, w


def to_rgb8(images):
    # clamp() copies, so the in-place steps never touch the caller's tensor.
    t = images[..., :3].detach().cpu().float().clamp(0, 1).mul_(255.0).add_(0.5).to(torch.uint8)
    return np.ascontiguousarray(t.numpy())


def to_rgb32f(images):
    return np.ascontiguousarray(images[..., :3].detach().cpu().float().clamp(0, 1).numpy())


def from_rgb8(array, like):
    return torch.from_numpy(array).to(device=like.device, dtype=like.dtype).div_(255.0)


def from_rgb32f(array, like):
    return torch.from_numpy(array).to(device=like.device, dtype=like.dtype).clamp_(0, 1)


def compute_device(like):
    """Where to do tensor maths: ComfyUI's GPU when available (IMAGE batches usually live on the CPU)."""
    try:
        import comfy.model_management
        return comfy.model_management.get_torch_device()
    except ImportError:
        return like.device


DEVICE_INPUT = ("INT", {"default": -1, "min": -1, "max": 64,
                        "tooltip": "-1 picks an AMD GPU. Set a Vulkan device index to override."})
PERF_MODES = ["auto", "quality", "performance"]
