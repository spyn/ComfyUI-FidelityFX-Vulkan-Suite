"""ComfyUI-FidelityFX-Vulkan-Suite: FidelityFX effects as ComfyUI nodes, run in offscreen Vulkan compute."""
from . import nodes_flow, nodes_postfx, nodes_upscale, nodes_vfi

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _module in (nodes_vfi, nodes_flow, nodes_upscale, nodes_postfx):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
