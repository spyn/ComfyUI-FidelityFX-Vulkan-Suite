"""Frame interpolation (2-4x) and arbitrary target-FPS conversion."""
import math

import numpy as np

from .vk_common import CATEGORY, DEVICE_INPUT, PERF_MODES, call, check_images, from_rgb8, ptr, to_rgb8

SCENE_CUT_THRESHOLD = 0.45  # AMD's CrossedSceneChangeThreshold default

_MOTION_INPUTS = {
    "search_mode": (["auto", "standard", "high"], {"default": "auto", "tooltip": "'high' tracks larger motion."}),
    "fast_motion_response": (["blend", "repeat"], {
        "default": "blend", "tooltip": "Where motion cannot be tracked: blend the frames, or repeat the previous one."}),
    "hud_detect": ("BOOLEAN", {"default": False, "tooltip": "Keeps static game HUDs sharp. Leave off for video."}),
}


def _performance(default):
    return (PERF_MODES, {"default": default, "tooltip": "performance: half-resolution optical flow, faster."})


class FFXVK_AFMF_VFI:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "multiplier": ("INT", {"default": 2, "min": 2, "max": 4,
                                   "tooltip": "Set Create Video fps to the source fps times this."}),
            "performance_mode": _performance("auto"),
            **_MOTION_INPUTS,
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Flow"
    DESCRIPTION = ("Interpolates between consecutive frames with FidelityFX Optical Flow in Vulkan compute. "
                   "Outputs (N - 1) * multiplier + 1 frames. Processes 8-bit RGB. Frames must be at least 128x128.")

    def run(self, images, multiplier, performance_mode, search_mode, fast_motion_response, hud_detect, device_index):
        n, h, w = check_images(images, min_frames=2, min_size=128)
        src = to_rgb8(images)
        out = np.empty(((n - 1) * multiplier + 1, h, w, 3), np.uint8)
        call(device_index, "ffxvk_vfi_run", ptr(src), w, h, n, multiplier, performance_mode.encode(),
             search_mode.encode(), fast_motion_response.encode(), int(hud_detect), ptr(out))
        return (from_rgb8(out, images),)


class FFXVK_TargetFPS:
    @classmethod
    def INPUT_TYPES(cls):
        fps = {"min": 1.0, "max": 1000.0, "step": 0.001}
        return {"required": {
            "images": ("IMAGE",),
            "input_fps": ("FLOAT", {"default": 24.0, **fps}),
            "target_fps": ("FLOAT", {"default": 30.0, **fps}),
            "performance_mode": _performance("auto"),
            **_MOTION_INPUTS,
            "skip_scene_cuts": ("BOOLEAN", {"default": True,
                                            "tooltip": "Hold the nearer real frame instead of blending across a cut."}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Flow"
    DESCRIPTION = ("Converts to a higher frame rate at any ratio (e.g. 24 to 30). Output has "
                   "round((N - 1) * target_fps / input_fps) + 1 frames. Set Create Video fps to target_fps.")

    def run(self, images, input_fps, target_fps, performance_mode, search_mode, fast_motion_response, hud_detect,
            skip_scene_cuts, device_index):
        if not target_fps > input_fps:
            raise ValueError(f"target_fps ({target_fps}) must be higher than input_fps ({input_fps}). "
                             "To lower the frame rate, drop frames or interpolate with RIFE first.")
        n, h, w = check_images(images, min_frames=2, min_size=128)
        count = round((n - 1) * target_fps / input_fps) + 1
        # Position of every output frame in source-frame units, then (pair, phase).
        position = np.minimum(np.arange(count, dtype=np.float64) * input_fps / target_fps, n - 1)
        pair = np.minimum(np.floor(position + 1e-6), n - 2).astype(np.int32)
        phase = np.clip(position - pair, 0.0, 1.0).astype(np.float32)
        src = to_rgb8(images)
        out = np.empty((count, h, w, 3), np.uint8)
        written = call(device_index, "ffxvk_target_fps_run", ptr(src), w, h, n, count, ptr(pair), ptr(phase),
                       performance_mode.encode(), search_mode.encode(), fast_motion_response.encode(),
                       int(hud_detect), SCENE_CUT_THRESHOLD if skip_scene_cuts else -1.0, ptr(out))
        if written != count:
            raise RuntimeError(f"target-FPS conversion wrote {written} of {count} frames")
        return (from_rgb8(out, images),)


NODE_CLASS_MAPPINGS = {"FFXVK_AFMF_VFI": FFXVK_AFMF_VFI, "FFXVK_TargetFPS": FFXVK_TargetFPS}
NODE_DISPLAY_NAME_MAPPINGS = {"FFXVK_AFMF_VFI": "AFMF Frame Interpolation (Vulkan)",
                              "FFXVK_TargetFPS": "FFX Target FPS Converter"}
