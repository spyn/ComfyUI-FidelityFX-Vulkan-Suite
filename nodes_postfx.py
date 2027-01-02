"""Lens effects and depth of field."""
import numpy as np
import torch
import torch.nn.functional as F

from .vk_common import CATEGORY, DEVICE_INPUT, call, check_images, from_rgb32f, ptr, to_rgb32f

_DOF_RINGS = 10  # AMD's quality setting: rings in the blur kernel


class FFXVK_LensFX:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "grain_amount": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01,
                                       "tooltip": "0.1 to 0.3 is clearly visible."}),
            "grain_scale": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 16.0, "step": 0.1,
                                      "tooltip": "Grain size in pixels."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            "animate_grain": ("BOOLEAN", {"default": True, "tooltip": "New grain on every frame."}),
            "chrom_ab": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Chromatic aberration; 0.02 to 0.1 is subtle."}),
            "vignette": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.01, "tooltip": "0 = off."}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/PostFX"
    DESCRIPTION = ("FidelityFX Lens: film grain, chromatic aberration and vignette. Apply grain after frame "
                   "interpolation; it also hides optical-flow shimmer.")

    def run(self, images, grain_amount, grain_scale, seed, animate_grain, chrom_ab, vignette, device_index):
        n, h, w = check_images(images, min_size=2)
        if grain_amount == 0 and chrom_ab == 0 and vignette == 0:
            return (images,)
        seeds = np.array([(seed + (i * 2654435761 if animate_grain else 0)) % 2**32 for i in range(n)], np.uint32)
        src = to_rgb32f(images)
        out = np.empty_like(src)
        call(device_index, "ffxvk_lens", ptr(src), w, h, n, grain_amount, grain_scale, ptr(seeds), chrom_ab,
             vignette, ptr(out))
        return (from_rgb32f(out, images),)


class FFXVK_DepthOfField:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "depth_map": ("IMAGE", {"tooltip": "Depth in the first channel, white = near. One map, or one per frame."}),
            "focus": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                "tooltip": "Depth value that stays sharp."}),
            "focus_range": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "tooltip": "Half-width of the sharp band."}),
            "max_blur_px": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 96.0, "step": 1.0,
                                      "tooltip": "Blur radius at the depth furthest from focus."}),
            "invert_depth": ("BOOLEAN", {"default": False, "tooltip": "Use when black is near."}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/PostFX"
    DESCRIPTION = ("FidelityFX Depth of Field driven by a monocular depth map (white = near, as Depth Anything "
                   "outputs; set invert_depth otherwise). Pixels within focus_range of focus stay sharp; blur "
                   "grows linearly to max_blur_px at the depth furthest from focus.")

    def run(self, images, depth_map, focus, focus_range, max_blur_px, invert_depth, device_index):
        n, h, w = check_images(images, min_size=16)
        if depth_map.shape[0] not in (1, n):
            raise ValueError(f"depth_map has {depth_map.shape[0]} frames; give 1 or {n}")
        depth = depth_map[..., 0].detach().cpu().float()[:, None]
        if depth.shape[-2:] != (h, w):
            depth = F.interpolate(depth, size=(h, w), mode="bilinear", align_corners=False)
        depth = depth[:, 0].clamp(0, 1).expand(n, -1, -1)
        if invert_depth:
            depth = 1.0 - depth
        # Signed circle of confusion in half-resolution pixels, positive = nearer than focus.
        span = max(max(focus, 1.0 - focus) - focus_range, 1e-3)
        amount = (((depth - focus).abs() - focus_range) / span).clamp(0, 1)
        coc = np.ascontiguousarray((amount * torch.sign(depth - focus) * (max_blur_px / 2)).numpy(), np.float32)
        src = to_rgb32f(images)
        out = np.empty_like(src)
        call(device_index, "ffxvk_dof", ptr(src), ptr(coc), w, h, n, max_blur_px / 2, _DOF_RINGS, ptr(out))
        return (from_rgb32f(out, images),)


NODE_CLASS_MAPPINGS = {"FFXVK_LensFX": FFXVK_LensFX, "FFXVK_DepthOfField": FFXVK_DepthOfField}
NODE_DISPLAY_NAME_MAPPINGS = {"FFXVK_LensFX": "FFX Lens FX (Grain / CA / Vignette)",
                              "FFXVK_DepthOfField": "FFX Depth of Field (Bokeh)"}
