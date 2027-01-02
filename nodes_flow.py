"""Nodes built on the optical flow and scene-change readback: motion mask, cut detector, deflicker."""
import ctypes as C
import json

import numpy as np
import torch
import torch.nn.functional as F

from .vk_common import (CATEGORY, DEVICE_INPUT, PERF_MODES, call, check_images, compute_device, ptr, to_rgb8)


def flow_and_scores(images, performance_mode, device_index, want_flow=True):
    """Returns (flow [N-1, gh, gw, 2] or None, block, scores [N-1]).

    Flow is backward and in screen pixels (prev = cur + v), one vector per block x block pixels.
    """
    n, h, w = check_images(images, min_frames=2, min_size=128)
    src = to_rgb8(images)
    flow, block = None, 0
    if want_flow:
        gw, gh, scale = C.c_int32(), C.c_int32(), C.c_int32()
        call(device_index, "ffxvk_flow_grid_info", w, h, performance_mode.encode(),
             C.byref(gw), C.byref(gh), C.byref(scale))
        flow = np.empty((n - 1, gh.value, gw.value, 2), np.float32)
        block = 8 * scale.value
    scores = np.empty(n - 1, np.float32)
    history = np.empty(n - 1, np.uint32)
    call(device_index, "ffxvk_flow_scd_run", ptr(src), w, h, n, int(want_flow), performance_mode.encode(),
         ptr(flow) if want_flow else None, ptr(scores), ptr(history))
    return flow, block, scores


def full_resolution(grid, block, h, w, device):
    """Upsample one block-flow field [gh, gw, 2] to [H, W, 2]. Values are already in screen pixels."""
    t = torch.from_numpy(grid).to(device).permute(2, 0, 1)[None]
    t = F.interpolate(t, size=(grid.shape[0] * block, grid.shape[1] * block), mode="bilinear", align_corners=False)
    return t[0, :, :h, :w].permute(1, 2, 0)


def hsv_wheel(angle, value):
    """Fully saturated colour for an angle in radians."""
    hue = (angle / (2 * torch.pi)) % 1.0
    k = (torch.stack([hue * 6 + 5, hue * 6 + 3, hue * 6 + 1], -1)) % 6
    return value[..., None] * (1 - torch.clamp(torch.minimum(k, 4 - k), 0, 1))


class FFXVK_OpticalFlowMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "threshold_px": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 512.0, "step": 0.5,
                                       "tooltip": "Motion per frame, in pixels, where the mask starts."}),
            "softness_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 512.0, "step": 0.5,
                                      "tooltip": "Ramp width; 0 gives a hard mask."}),
            "performance_mode": (PERF_MODES, {"default": "quality"}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("motion_mask", "flow_vis")
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Flow"
    DESCRIPTION = ("Motion mask and colour-wheel visualisation from optical flow. Both outputs have N frames: "
                   "frame 0 repeats the first interval, frame i shows motion from frame i-1 to i. Hue is the "
                   "direction content moves, brightness its speed. Vectors are per 8 px block (16 px in "
                   "performance mode).")

    def run(self, images, threshold_px, softness_px, performance_mode, device_index):
        n, h, w = images.shape[:3]
        flow, block, _ = flow_and_scores(images, performance_mode, device_index)
        dev = compute_device(images)
        mags = np.linalg.norm(flow, axis=-1)
        top = max(20.0, float(np.percentile(mags, 95)))
        masks = torch.empty((n, h, w), dtype=torch.float32)
        vis = torch.empty((n, h, w, 3), dtype=images.dtype)
        for i in range(n - 1):
            v = full_resolution(flow[i], block, h, w, dev)
            mag = v.norm(dim=-1)
            if softness_px > 0:
                mask = ((mag - threshold_px) / softness_px).clamp(0, 1)
            else:
                mask = (mag > threshold_px).float()
            forward = -v
            masks[i + 1] = mask.cpu()
            vis[i + 1] = hsv_wheel(torch.atan2(forward[..., 1], forward[..., 0]), (mag / top).clamp(0, 1)).cpu()
        masks[0], vis[0] = masks[1], vis[1]
        return (masks, vis.to(images.device))


class FFXVK_SceneCutDetect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 100.0, "step": 0.01}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("cut_indices", "scores_json")
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/Flow"
    DESCRIPTION = ("FidelityFX scene-change detector. cut_indices lists the first frame of each new shot "
                   "(frame 0 is never listed). To interpolate without blending across cuts, split the batch "
                   "with ImageFromBatch (start_index, length), run AFMF on each shot and batch the results.")

    def run(self, images, threshold, device_index):
        _, _, scores = flow_and_scores(images, "auto", device_index, want_flow=False)
        cuts = ",".join(str(i + 1) for i, s in enumerate(scores) if s > threshold)
        return (cuts, json.dumps([round(float(s), 6) for s in scores]))


class FFXVK_TemporalDeflicker:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Most weight given to the motion-compensated previous frame."}),
            "diff_sensitivity": ("FLOAT", {"default": 20.0, "min": 0.1, "max": 200.0, "step": 0.1,
                                           "tooltip": "Higher keeps changed areas closer to the current frame."}),
            "performance_mode": (PERF_MODES, {"default": "performance"}),
            "reset_on_scene_cut": ("BOOLEAN", {"default": True}),
            "scene_cut_threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 100.0, "step": 0.01}),
            "device_index": DEVICE_INPUT,
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CATEGORY + "/PostFX"
    DESCRIPTION = ("Reduces frame-to-frame shimmer: each frame is blended with the previous output, warped along "
                   "the optical flow, only where the two already agree.")

    def run(self, images, strength, diff_sensitivity, performance_mode, reset_on_scene_cut, scene_cut_threshold,
            device_index):
        n, h, w = images.shape[:3]
        if strength == 0 or n < 2:
            return (images,)
        flow, block, scores = flow_and_scores(images, performance_mode, device_index)
        dev = compute_device(images)
        ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                                torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
        out = images.clone()
        prev = images[0, ..., :3].to(dev).float()
        for i in range(1, n):
            cur = images[i, ..., :3].to(dev).float()
            if reset_on_scene_cut and scores[i - 1] > scene_cut_threshold:
                prev = cur
                continue
            v = full_resolution(flow[i - 1], block, h, w, dev)
            grid = torch.stack([(xs + v[..., 0]) / (w - 1) * 2 - 1, (ys + v[..., 1]) / (h - 1) * 2 - 1], -1)
            warped = F.grid_sample(prev.permute(2, 0, 1)[None], grid[None], mode="bilinear",
                                   padding_mode="border", align_corners=True)[0].permute(1, 2, 0)
            weight = strength * torch.exp(-(warped - cur).abs().mean(-1, keepdim=True) * diff_sensitivity)
            prev = (1 - weight) * cur + weight * warped
            out[i, ..., :3] = prev.to(device=out.device, dtype=out.dtype)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "FFXVK_OpticalFlowMask": FFXVK_OpticalFlowMask,
    "FFXVK_SceneCutDetect": FFXVK_SceneCutDetect,
    "FFXVK_TemporalDeflicker": FFXVK_TemporalDeflicker,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FFXVK_OpticalFlowMask": "FFX Optical Flow & Motion Mask",
    "FFXVK_SceneCutDetect": "FFX Scene Cut Detector",
    "FFXVK_TemporalDeflicker": "FFX Temporal Deflicker",
}
