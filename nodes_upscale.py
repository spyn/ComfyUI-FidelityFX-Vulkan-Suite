"""Spatial upscaling and sharpening (FSR1, CAS, RCAS)."""
import numpy as np

from .vk_common import CATEGORY, DEVICE_INPUT, call, check_images, from_rgb32f, ptr, to_rgb32f

_SHARPNESS = ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "0 = off."})


def rcas_stops(sharpness):
    """RCAS takes sharpness in stops, 0 being strongest."""
    return (1.0 - sharpness) * 2.0


class FFXVK_Sharpen:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "method": (["CAS", "RCAS"], {"default": "CAS"}),
                             "sharpness": _SHARPNESS, "device_index": DEVICE_INPUT}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Upscale"
    DESCRIPTION = ("FidelityFX Contrast Adaptive Sharpening, or FSR1's RCAS, at the same size. Works on the "
                   "sRGB-encoded values as they are. sharpness 0 returns the input unchanged.")

    def run(self, images, method, sharpness, device_index):
        n, h, w = check_images(images)
        if sharpness == 0:
            return (images,)
        src = to_rgb32f(images)
        out = np.empty_like(src)
        amount = rcas_stops(sharpness) if method == "RCAS" else sharpness
        call(device_index, "ffxvk_sharpen", ptr(src), w, h, n, int(method == "RCAS"), amount, ptr(out))
        return (from_rgb32f(out, images),)


class FFXVK_FSR1Upscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",),
                             "scale_by": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05}),
                             "sharpness": _SHARPNESS, "device_index": DEVICE_INPUT}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Upscale"
    DESCRIPTION = ("FSR 1 spatial upscaling (EASU, then RCAS when sharpness > 0). Output size is "
                   "round(width * scale_by) x round(height * scale_by). It is fast, not a learned upscaler.")

    def run(self, images, scale_by, sharpness, device_index):
        n, h, w = check_images(images)
        scale = max(1.0, scale_by)
        out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
        src = to_rgb32f(images)
        out = np.empty((n, out_h, out_w, 3), np.float32)
        call(device_index, "ffxvk_fsr1", ptr(src), w, h, n, out_w, out_h,
             rcas_stops(sharpness) if sharpness > 0 else -1.0, ptr(out))
        return (from_rgb32f(out, images),)


NODE_CLASS_MAPPINGS = {"FFXVK_Sharpen": FFXVK_Sharpen, "FFXVK_FSR1Upscale": FFXVK_FSR1Upscale}
NODE_DISPLAY_NAME_MAPPINGS = {"FFXVK_Sharpen": "FFX CAS / RCAS Sharpen",
                              "FFXVK_FSR1Upscale": "FFX FSR1 Spatial Upscale"}
