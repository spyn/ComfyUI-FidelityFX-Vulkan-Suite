"""Functional tests for all nodes. Run with ComfyUI's Python, from anywhere:
    python tests/test_ffxvk_nodes.py [--pack <dir with libffxvk.so>] [--reference v1_reference.pt]
"""
import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--pack", type=Path, default=Path(__file__).resolve().parents[1])
ap.add_argument("--reference", type=Path, help="outputs of the previous AFMF node, for the regression check")
args = ap.parse_args()
sys.path.insert(0, str(args.pack.resolve().parent))
pack = importlib.import_module(args.pack.resolve().name)
N = {k: v() for k, v in pack.NODE_CLASS_MAPPINGS.items()}
FAILED = []


def test(fn):
    try:
        print(f"PASS {fn.__name__}: {fn() or ''}", flush=True)
    except Exception as e:
        FAILED.append(fn.__name__)
        print(f"FAIL {fn.__name__}: {e!r}", flush=True)
        traceback.print_exc(limit=2)


def texture(h, w, seed, cell=8):
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(1, 3, h // cell + 2, w // cell + 2, generator=g)
    return F.interpolate(low, scale_factor=cell, mode="bicubic")[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0)


def pan(n, h, w, step, seed=7, cell=8):
    """n frames of a texture whose content moves `step` pixels right per frame."""
    tex = texture(h, w + abs(step) * n, seed, cell)
    offsets = [(n - 1 - i) * step if step > 0 else i * -step for i in range(n)]
    return torch.stack([tex[:, o:o + w] for o in offsets])


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-12)))


def edges(x):
    return float((x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean())


def finite(x):
    assert torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "values outside [0,1] or not finite"


def vfi(images, m=2, perf="auto", search="auto", fast="blend"):
    return N["FFXVK_AFMF_VFI"].run(images, m, perf, search, fast, False, -1)[0]


def afmf_regression():
    if not args.reference:
        return "skipped (no --reference)"
    notes = []
    for name, case in torch.load(args.reference, weights_only=False).items():
        out = vfi(case["in"], *case["args"])
        diff = float((out - case["out"]).abs().max()) * 255
        assert out.shape == case["out"].shape and diff <= 1.5, f"{name}: max diff {diff:.2f}/255"
        notes.append(f"{name} max diff {diff:.2f}/255")
    return ", ".join(notes)


def afmf_basic():
    x = pan(4, 256, 384, 6)
    for m in (2, 3, 4):
        out = vfi(x, m)
        assert out.shape[0] == 3 * m + 1
        assert (out[::m] - x).abs().max() <= 1 / 255, "real frames changed"
        finite(out)
    return "counts and real frames ok at 2x/3x/4x"


def flow_mask():
    result = {}
    for step in (16, -16):
        x = pan(6, 320, 448, step)
        flow_mod = importlib.import_module(args.pack.resolve().name + ".nodes_flow")
        flow, block, _ = flow_mod.flow_and_scores(x, "quality", -1)
        vx = float(torch.from_numpy(flow)[:, 4:-4, 4:-4, 0].median())
        mask, vis = N["FFXVK_OpticalFlowMask"].run(x, 8.0, 4.0, "quality", -1)
        assert mask.shape == (6, 320, 448) and vis.shape == (6, 320, 448, 3)
        finite(vis)
        assert abs(vx + step) < 2, f"backward vx {vx} for motion {step}"
        assert mask.mean() > 0.9, f"moving texture mask {mask.mean():.2f}"
        result[step] = (vx, float(mask.mean()), vis[1, 100:200, 100:300].mean((0, 1)).tolist())
    still = pan(4, 320, 448, 0)
    m0 = float(N["FFXVK_OpticalFlowMask"].run(still, 8.0, 4.0, "quality", -1)[0].mean())
    assert m0 < 0.01, f"static mask {m0}"
    return (f"vx {result[16][0]:.1f} / {result[-16][0]:.1f} for +16/-16 px, mask {result[16][1]:.2f}, static {m0:.4f}, "
            f"colour right {[round(v, 2) for v in result[16][2]]} left {[round(v, 2) for v in result[-16][2]]}")


def scene_cut():
    a = pan(8, 320, 448, 2, seed=1, cell=16) * 0.5
    b = pan(8, 320, 448, 2, seed=99, cell=16) * 0.5 + 0.5
    cuts, scores = N["FFXVK_SceneCutDetect"].run(torch.cat([a, b]), 0.45, -1)
    s = json.loads(scores)
    assert len(s) == 15
    assert cuts == "8", f"cuts={cuts!r} scores={s}"
    none = N["FFXVK_SceneCutDetect"].run(a, 0.45, -1)[0]
    assert none == "", none
    return f"cut_indices={cuts}, cut score {s[7]}, max other {max(v for i, v in enumerate(s) if i != 7)}; all {s}"


def deflicker():
    gt = pan(12, 512, 512, 4, cell=32) * 0.8 + 0.1
    jitter = (torch.rand(12, 1, 1, 1, generator=torch.Generator().manual_seed(3)) - 0.5) * 0.1
    x = (gt + jitter).clamp(0, 1)
    node = N["FFXVK_TemporalDeflicker"]
    out = node.run(x, 0.35, 20.0, "performance", True, 0.45, -1)[0]
    assert torch.equal(node.run(x, 0.0, 20.0, "performance", True, 0.45, -1)[0], x)
    finite(out)
    flicker = lambda v: float((v - gt).mean((1, 2, 3)).diff().diff().var())
    assert psnr(out, gt) > psnr(x, gt), f"{psnr(out, gt):.2f} <= {psnr(x, gt):.2f}"
    assert flicker(out) < flicker(x)
    return (f"PSNR {psnr(x, gt):.2f} -> {psnr(out, gt):.2f} dB, brightness 2nd-difference variance "
            f"{flicker(x):.2e} -> {flicker(out):.2e}")


def sharpen():
    x = pan(2, 300, 401, 3, cell=12)
    blurred = F.avg_pool2d(x.permute(0, 3, 1, 2), 3, 1, 1, count_include_pad=False).permute(0, 2, 3, 1)
    node, notes = N["FFXVK_Sharpen"], []
    for method, s in (("CAS", 0.3), ("RCAS", 0.2), ("CAS", 1.0), ("RCAS", 1.0)):
        assert torch.equal(node.run(blurred, method, 0.0, -1)[0], blurred)
        out = node.run(blurred, method, s, -1)[0]
        assert out.shape == blurred.shape
        finite(out)
        shift = float(out.mean() - blurred.mean())
        assert abs(shift) < 0.03 and edges(out) > edges(blurred), f"{method} {s}: {shift} {edges(out)}"
        notes.append(f"{method} {s}: edges x{edges(out) / edges(blurred):.2f}, mean {shift:+.4f}")
    return "; ".join(notes)


def fsr1():
    gt = pan(2, 256, 256, 2, cell=6)
    small = F.interpolate(gt.permute(0, 3, 1, 2), scale_factor=0.5, mode="bicubic", antialias=True).clamp(0, 1)
    bicubic = F.interpolate(small, scale_factor=2, mode="bicubic").clamp(0, 1).permute(0, 2, 3, 1)
    small = small.permute(0, 2, 3, 1)
    node, notes = N["FFXVK_FSR1Upscale"], []
    for s in (0.0, 0.2):
        out = node.run(small, 2.0, s, -1)[0]
        assert out.shape == (2, 256, 256, 3)
        finite(out)
        assert psnr(out, gt) > 25
        notes.append(f"sharpness {s}: PSNR {psnr(out, gt):.2f} dB, edges {edges(out):.4f}")
    assert node.run(small, 1.5, 0.2, -1)[0].shape == (2, 192, 192, 3)
    flat = node.run(torch.full((1, 97, 131, 3), 0.25), 3.0, 0.5, -1)[0]
    assert (flat - 0.25).abs().max() < 0.01, "flat image not preserved"
    return f"{'; '.join(notes)}; bicubic PSNR {psnr(bicubic, gt):.2f} dB, edges {edges(bicubic):.4f}"


def lens():
    x = pan(3, 301, 403, 0, cell=12)
    node = N["FFXVK_LensFX"]
    run = lambda img, g=0.0, animate=True, ca=0.0, v=0.0: node.run(img, g, 2.0, 5, animate, ca, v, -1)[0]
    assert torch.equal(run(x), x)
    tiny = run(x, v=1e-6)
    assert (tiny - x).abs().max() < 2e-3, f"vignette ~0 changes the image: {(tiny - x).abs().max()}"
    a, b = run(x, 0.3, False), run(x, 0.3, False)
    assert torch.equal(a, b) and torch.equal(a[0], a[1])
    g = run(x, 0.3, True)
    finite(g)
    assert (g[0] - g[1]).abs().mean() > 1e-3, "grain does not change between frames"
    flat = torch.full((1, 256, 384, 3), 0.5)
    v = run(flat, v=0.8)[0]
    corners = torch.stack([v[:32, :32], v[:32, -32:], v[-32:, :32], v[-32:, -32:]]).mean()
    centre = v[96:160, 160:224].mean()
    assert corners < centre <= 0.501, (corners, centre)
    ca = run(x, ca=0.5)
    finite(ca)
    assert (ca - x).abs().mean() > 1e-3
    return f"grain frame diff {(g[0] - g[1]).abs().mean():.4f}, vignette corner {corners:.3f} centre {centre:.3f}"


def dof():
    x = texture(384, 512, 11, cell=4)[None]
    node = N["FFXVK_DepthOfField"]
    run = lambda d, inv=False, focus=0.5: node.run(x, d, focus, 0.08, 24.0, inv, -1)[0]
    flat = torch.full((1, 384, 512, 3), 0.5)
    sharp = run(flat)
    blurred = run(torch.zeros(1, 384, 512, 3))
    finite(sharp), finite(blurred)
    assert psnr(sharp, x) > 40 and edges(blurred) < 0.5 * edges(x), (psnr(sharp, x), edges(blurred), edges(x))
    split = flat.clone()
    split[:, :, 256:] = 0.0
    sides = lambda o: (edges(o[:, :, 32:200]) / edges(x[:, :, 32:200]), edges(o[:, :, 312:480]) / edges(x[:, :, 312:480]))
    left, right = sides(run(split))
    assert left > 0.9 and right < 0.5, (left, right)
    # Inverted, the right half reads as near and the focus value 0.5 maps to itself: put focus on the
    # right half's inverted depth so the roles swap.
    inv_left, inv_right = sides(run(split, True, 1.0))
    assert inv_right > 0.9 and inv_left < 0.5, (inv_left, inv_right)
    near = flat.clone()
    near[:, :, 256:] = 1.0
    nl, nr = sides(run(near))
    assert nl > 0.9 and nr < 0.5, ("near side not blurred", nl, nr)
    return (f"in focus PSNR {psnr(sharp, x):.1f} dB; all-far keeps {edges(blurred) / edges(x):.2f} of edges; "
            f"split far {left:.2f}/{right:.2f}, inverted {inv_left:.2f}/{inv_right:.2f}, near {nl:.2f}/{nr:.2f}")


def target_fps():
    n, step = 13, 12
    base = texture(256, 512, 21, cell=16) * 0.25 + 0.2
    frames = []
    for i in range(n):  # a bright textured square moving `step` px per frame over a static background
        f = base.clone()
        f[96:160, 32 + step * i:96 + step * i] = texture(64, 64, 5, cell=8) * 0.3 + 0.7
        frames.append(f)
    x = torch.stack(frames)
    node = N["FFXVK_TargetFPS"]
    out = node.run(x, 24.0, 30.0, "auto", "auto", "blend", False, True, -1)[0]
    m = round((n - 1) * 30 / 24) + 1
    assert out.shape[0] == m
    assert abs((m - 1) / 30 - (n - 1) / 24) <= 1 / 24
    finite(out)
    errors = []
    for k in range(m):
        cols = ((out[k, 104:152].mean(-1) - base[104:152].mean(-1)) > 0.2).float().sum(0)
        centre = float((cols * torch.arange(512)).sum() / cols.sum())
        errors.append(abs(centre - (63.5 + step * 24 / 30 * k)))
    mean = sum(errors) / m
    assert mean < 4, errors
    for fps in (24.0, 12.0):
        try:
            node.run(x, 24.0, fps, "auto", "auto", "blend", False, True, -1)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    up = node.run(x, 24.0, 120.0, "auto", "auto", "blend", False, True, -1)[0]
    assert up.shape[0] == 61 and (up[::5] - x).abs().max() <= 1 / 255
    return f"{n} frames @24 -> {m} @30, position error mean {mean:.2f} px max {max(errors):.2f} px"


def one_context():
    run = N["FFXVK_Sharpen"].run
    run(torch.rand(1, 140, 140, 3), "CAS", 0.5, -1)
    vk = importlib.import_module(args.pack.resolve().name + ".vk_common")
    assert len(vk._CONTEXTS) == 1
    return "one context for every node"


for t in (afmf_regression, afmf_basic, flow_mask, scene_cut, deflicker, sharpen, fsr1, lens, dof, target_fps,
          one_context):
    test(t)
print(f"{len(FAILED)} failed: {FAILED}" if FAILED else "all passed")
sys.exit(bool(FAILED))
