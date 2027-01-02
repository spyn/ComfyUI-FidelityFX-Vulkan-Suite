"""Time every node on a 16-frame 512x512 batch: 1 warm-up + 5 runs, median. Run with ComfyUI's Python.

    python benchmarks/benchmark_nodes.py [--pack <dir with libffxvk.so>] [--json out.json]
"""
import argparse, importlib, json, statistics, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--pack", type=Path, default=Path(__file__).resolve().parents[1])
ap.add_argument("--json", type=Path)
args = ap.parse_args()
sys.path.insert(0, str(args.pack.resolve().parent))
N = {k: v() for k, v in importlib.import_module(args.pack.resolve().name).NODE_CLASS_MAPPINGS.items()}


def rss_kb():
    return int(next(l for l in open("/proc/self/status") if l.startswith("VmRSS")).split()[1])


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# A textured scene panning 6 px per frame; IMAGE batches live on the CPU, as in ComfyUI.
tex = F.interpolate(torch.rand(1, 3, 66, 80, generator=torch.Generator().manual_seed(1)), scale_factor=8,
                    mode="bicubic")[0].clamp(0, 1)
x = torch.stack([tex[:, :512, 6 * i:6 * i + 512].permute(1, 2, 0) for i in range(16)]).clone()
depth = torch.linspace(0, 1, 512).view(1, 512, 1, 1).expand(1, 512, 512, 3)
motion = ("auto", "blend", False)
CASES = [
    ("FFXVK_AFMF_VFI", "2x", lambda: N["FFXVK_AFMF_VFI"].run(x, 2, "auto", *motion, -1)[0].shape[0]),
    ("FFXVK_TargetFPS", "24->30", lambda: N["FFXVK_TargetFPS"].run(x, 24, 30, "auto", *motion, True, -1)[0].shape[0]),
    ("FFXVK_OpticalFlowMask", "quality", lambda: N["FFXVK_OpticalFlowMask"].run(x, 8, 4, "quality", -1)[0].shape[0]),
    ("FFXVK_SceneCutDetect", "", lambda: N["FFXVK_SceneCutDetect"].run(x, .45, -1) and 16),
    ("FFXVK_TemporalDeflicker", "", lambda: N["FFXVK_TemporalDeflicker"].run(x, .35, 20, "performance", True, .45, -1)[0].shape[0]),
    ("FFXVK_Sharpen", "CAS", lambda: N["FFXVK_Sharpen"].run(x, "CAS", .3, -1)[0].shape[0]),
    ("FFXVK_Sharpen", "RCAS", lambda: N["FFXVK_Sharpen"].run(x, "RCAS", .3, -1)[0].shape[0]),
    ("FFXVK_FSR1Upscale", "512->1024", lambda: N["FFXVK_FSR1Upscale"].run(x, 2.0, .2, -1)[0].shape[0]),
    ("FFXVK_LensFX", "grain+CA+vignette", lambda: N["FFXVK_LensFX"].run(x, .15, 2, 0, True, .1, .3, -1)[0].shape[0]),
    ("FFXVK_DepthOfField", "max_blur 24", lambda: N["FFXVK_DepthOfField"].run(x, depth, .5, .08, 24, False, -1)[0].shape[0]),
]
results = []
print("| Node | Case | Median ms (16 frames in) | Frames out / s | RSS delta of first run MB |\n|---|---|---|---|---|")
for node, case, call in CASES:
    before = rss_kb()
    frames = call()
    sync()
    delta = (rss_kb() - before) / 1024
    times = []
    for _ in range(5):
        sync()
        t = time.perf_counter()
        call()
        sync()
        times.append((time.perf_counter() - t) * 1000)
    ms = statistics.median(times)
    results.append({"node": node, "case": case, "median_ms": ms, "times_ms": times, "frames_out": frames,
                    "rss_delta_mb": delta})
    print(f"| `{node}` | {case} | {ms:.0f} | {frames / ms * 1000:.0f} | {delta:.0f} |", flush=True)
if args.json:
    args.json.write_text(json.dumps(results, indent=1))
