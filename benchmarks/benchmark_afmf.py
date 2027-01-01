"""AFMF (Vulkan) vs ComfyUI's built-in RIFE / FILM (ROCm/CUDA) frame interpolation benchmark.

One process per (method, case) so memory peaks do not contaminate each other. See run.sh.
Environment: COMFYUI_DIR, VFI_WEIGHTS_DIR (rife_v4.26.safetensors, film_net_fp16.safetensors),
SOURCE_DIR (33 PNG frames of one shot), OUTPUT_DIR. GPU memory counters are amdgpu sysfs (Linux).

Alignment: N inputs, multiplier m -> (N-1)*m+1 outputs, output[i*m] == input[i] (asserted).
"""
import argparse, glob, json, math, os, statistics, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
COMFY = os.environ.get("COMFYUI_DIR", str(HERE.parents[2]))  # <ComfyUI>/custom_nodes/<this repo>/benchmarks
WEIGHTS_DIR = os.environ.get("VFI_WEIGHTS_DIR", COMFY + "/models/frame_interpolation")
SOURCE = os.environ.get("SOURCE_DIR", str(HERE / "results" / "source"))
OUTDIR = Path(os.environ.get("OUTPUT_DIR", str(HERE / "results" / "visuals")))
AFMF_DIR = str(HERE.parent)
WEIGHTS = {"rife": "rife_v4.26.safetensors", "film": "film_net_fp16.safetensors"}
CASES = ["syn2x", "syn4x", "real2x_holdout", "real2x", "real4x", "hd2x"]
METHODS = ["rife", "film", "afmf"]


def synth(w, h, n, dx=6.4, dy=2.1, seed=1234):
    """Analytic textured scene sampled at (x + t*dx, y + t*dy): exact sub-pixel motion, no resampling."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    waves = []  # (fx, fy, phase, amp[3])
    for period, amp, count in ((400, .16, 4), (130, .11, 6), (48, .07, 8), (21, .045, 8), (11, .025, 6)):
        for _ in range(count):
            a = rng.uniform(0, 2 * math.pi)
            f = 2 * math.pi / (period * rng.uniform(.75, 1.3))
            waves.append((f * math.cos(a), f * math.sin(a), rng.uniform(0, 2 * math.pi), amp * rng.uniform(-1, 1, 3)))
    ndisc = max(12, w * h // 14000)
    discs = [(rng.uniform(-40, w + dx * n + 40), rng.uniform(-40, h + dy * n + 40), rng.uniform(6, 28),
              rng.uniform(0, 1, 3)) for _ in range(ndisc)]
    frames = []
    for t in range(n):
        x, y = xx + t * dx, yy + t * dy
        img = np.full((h, w, 3), .5)
        for fx, fy, ph, amp in waves:
            img += np.sin(fx * x + fy * y + ph)[..., None] * amp
        for cx, cy, r, col in discs:  # soft-edged discs give sharp structure
            x0, x1 = max(0, int(cx - t * dx - r - 2)), min(w, int(cx - t * dx + r + 3))
            y0, y1 = max(0, int(cy - t * dy - r - 2)), min(h, int(cy - t * dy + r + 3))
            if x0 >= x1 or y0 >= y1:
                continue
            a = np.clip(r - np.hypot(x[y0:y1, x0:x1] - cx, y[y0:y1, x0:x1] - cy) + .5, 0, 1)[..., None]
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + col * a
        frames.append(np.clip(img, 0, 1).astype(np.float32))
    return torch.from_numpy(np.stack(frames))


def real_frames():
    from PIL import Image
    files = sorted(glob.glob(SOURCE + "/*.png"))
    assert len(files) == 33, len(files)
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]).astype(np.float32) / 255)


def build_case(name):
    """-> (inputs, multiplier, ground_truth_or_None, input_device)"""
    if name in ("syn2x", "syn4x"):
        gt = synth(640, 640, 25)
        m = 2 if name == "syn2x" else 4
        return gt[::m].clone(), m, gt, "cuda"
    if name == "hd2x":
        return synth(1280, 720, 17), 2, None, "cpu"
    f = real_frames()  # CPU, as VAE Decode hands IMAGE tensors to nodes
    if name == "real2x_holdout":
        return f[::2].clone(), 2, f, "cpu"
    return f, (2 if name == "real2x" else 4), None, "cpu"


def load_method(method):
    if method == "afmf":
        import importlib.util
        spec = importlib.util.spec_from_file_location("afmfpkg", AFMF_DIR + "/__init__.py",
                                                      submodule_search_locations=[AFMF_DIR])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["afmfpkg"] = mod
        spec.loader.exec_module(mod)
        node = mod.NODE_CLASS_MAPPINGS["AfmfOpticalFlowVFI"]()
        # node defaults
        return (lambda x, m: node.interpolate(x, m, "auto", "auto", "blend", False, -1)[0]), {
            "backend": "Vulkan compute (RADV)", "settings": "performance=auto search=auto fast_motion=blend hud=off"}
    sys.path.insert(0, COMFY)
    import folder_paths
    folder_paths.add_model_folder_path("frame_interpolation", WEIGHTS_DIR)
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate, FrameInterpolationModelLoader
    patcher = FrameInterpolationModelLoader.execute(WEIGHTS[method]).args[0]
    info = {"backend": "PyTorch ROCm (built-in FrameInterpolate)", "weights": WEIGHTS[method],
            "load_device": str(patcher.load_device), "dtype": str(patcher.model_dtype())}
    assert patcher.load_device.type == "cuda", "baseline would run on CPU"

    def call(x, m):
        out = FrameInterpolate.execute(patcher, x, m).args[0]
        p = next(patcher.model.parameters())
        assert p.device.type == "cuda", "model weights not on GPU after run"
        return out
    return call, info


def sysfs(name):
    for p in glob.glob("/sys/class/drm/card*/device/" + name):
        return int(open(p).read())
    return None


def status_kb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1])


class Sampler(threading.Thread):
    """Peak of the (system-wide) amdgpu GTT + VRAM counters, every 5 ms."""
    def __init__(self):
        super().__init__(daemon=True)
        self.base = self.now()
        self.peak = self.base
        self.stop = threading.Event()

    def now(self):
        return (sysfs("mem_info_gtt_used") or 0) + (sysfs("mem_info_vram_used") or 0)

    def run(self):
        while not self.stop.wait(.005):
            self.peak = max(self.peak, self.now())


def psnr(a, b):
    return 10 * math.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


def quality(out, gt, m):
    mids = [t for t in range(out.shape[0]) if t % m]
    per = [psnr(out[t], gt[t]) for t in mids]
    r = {"midpoint_psnr_db": statistics.mean(per), "first_gap_psnr_db": statistics.mean(per[:m - 1]),
         "min_psnr_db": min(per), "per_frame_psnr_db": [round(v, 2) for v in per]}
    # reference points: do nothing (repeat previous input) and plain cross-fade
    rep = [psnr(gt[t - t % m], gt[t]) for t in mids]
    lin = [psnr(gt[t - t % m] * (1 - (t % m) / m) + gt[t - t % m + m] * ((t % m) / m), gt[t]) for t in mids]
    r["ref_repeat_psnr_db"], r["ref_crossfade_psnr_db"] = statistics.mean(rep), statistics.mean(lin)
    return r


def smooth_l1(v):
    return float((v[2:] - 2 * v[1:-1] + v[:-2]).abs().mean())


def run_one(method, case, out_path, runs):
    x, m, gt, dev = build_case(case)
    x = x.to(dev)
    torch.zeros(1, device="cuda").add_(1)  # ROCm runtime initialised before the memory baseline
    if method != "afmf":  # import ComfyUI before the memory baseline: only weights + inference count
        sys.path.insert(0, COMFY)
        import folder_paths, comfy_extras.nodes_frame_interpolation  # noqa: F401
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_alloc, t_res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    open("/proc/self/clear_refs", "w").write("5")  # reset VmHWM
    rss0 = status_kb("VmRSS")
    sampler = Sampler()
    sampler.start()

    def timed():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = call(x, m)
        torch.cuda.synchronize()
        return y, (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    call, info = load_method(method)
    load_ms = (time.perf_counter() - t0) * 1000
    _, warm_ms = timed()
    times = []
    for _ in range(runs):
        y, dt = timed()
        times.append(dt)
    sampler.stop.set()
    sampler.join()
    rss_peak = status_kb("VmHWM")

    n_out = (x.shape[0] - 1) * m + 1
    assert y.shape == (n_out,) + x.shape[1:], (y.shape, n_out)
    y = y.float().cpu()
    xc = x.cpu()
    orig_err = float((y[::m] - xc).abs().max()) * 255
    assert orig_err <= 1.5, orig_err

    med = statistics.median(times)
    res = {"method": method, "case": case, "device": torch.cuda.get_device_name(0), **info, "multiplier": m,
           "input_device": dev, "input_shape": list(x.shape), "output_shape": list(y.shape),
           "load_ms": load_ms, "warmup_ms": warm_ms, "times_ms": times, "median_ms": med,
           "mean_ms": statistics.mean(times), "min_ms": min(times), "max_ms": max(times),
           "out_fps": n_out / (med / 1000), "gen_fps": (n_out - x.shape[0]) / (med / 1000),
           "torch_peak_alloc_mb": (torch.cuda.max_memory_allocated() - t_alloc) / 2**20,
           "torch_peak_reserved_mb": (torch.cuda.max_memory_reserved() - t_res) / 2**20,
           "rss_peak_delta_mb": (rss_peak - rss0) / 1024,
           "gtt_vram_peak_delta_mb": (sampler.peak - sampler.base) / 2**20,
           "smooth_l1": smooth_l1(y)}
    if gt is not None:
        res["quality"] = quality(y, gt.float(), m)
        res["gt_smooth_l1"] = smooth_l1(gt)
    if case.startswith(("real", "syn")):
        np.save(out_path.replace(".json", ".npy"), (y.numpy() * 255 + .5).astype(np.uint8))
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"{method:5s} {case:15s} median {med:8.1f} ms  {res['out_fps']:7.1f} out fps"
          + (f"  mid PSNR {res['quality']['midpoint_psnr_db']:.2f} dB" if gt is not None else ""), flush=True)


# ------------------------------------------------------------------ report
def label(img, text):
    from PIL import Image, ImageDraw
    bar = Image.new("RGB", (img.width, 24), (0, 0, 0))
    ImageDraw.Draw(bar).text((8, 6), text, fill=(255, 255, 255))
    out = Image.new("RGB", (img.width, img.height + 24))
    out.paste(bar, (0, 0))
    out.paste(img, (0, 24))
    return out


def hstack(imgs):
    from PIL import Image
    out = Image.new("RGB", (sum(i.width for i in imgs) + 4 * (len(imgs) - 1), max(i.height for i in imgs)), (255, 255, 255))
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.width + 4
    return out


def vstack(imgs):
    from PIL import Image
    out = Image.new("RGB", (max(i.width for i in imgs), sum(i.height for i in imgs) + 4 * (len(imgs) - 1)), (255, 255, 255))
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + 4
    return out


def video(frames, names, path, fps):
    first = hstack([label(__import__("PIL.Image").Image.fromarray(f[0]), n) for f, n in zip(frames, names)])
    w, h = first.width + first.width % 2, first.height + first.height % 2
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(path)],
                         stdin=subprocess.PIPE)
    from PIL import Image
    for t in range(len(frames[0])):
        row = hstack([label(Image.fromarray(f[t]), n) for f, n in zip(frames, names)])
        canvas = Image.new("RGB", (w, h))
        canvas.paste(row, (0, 0))
        p.stdin.write(canvas.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def report(bench):
    from PIL import Image
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res = {(r["case"], r["method"]): r for r in (json.load(open(f)) for f in glob.glob(bench + "/*.json"))}
    names = {"rife": "RIFE 4.26 (ROCm)", "film": "FILM fp16 (ROCm)", "afmf": "AFMF (Vulkan)"}
    load = lambda c, m: np.load(f"{bench}/{c}_{m}.npy")
    # side-by-side videos: 24 fps source -> 48 fps (2x) / 96 fps (4x), plus half-speed copies
    for case, fps in (("real2x", 48), ("real4x", 96)):
        f = [load(case, m) for m in METHODS]
        video(f, [names[m] for m in METHODS], OUTDIR / f"{case}_side_by_side.mp4", fps)
        video(f, [names[m] for m in METHODS], OUTDIR / f"{case}_side_by_side_slowmo.mp4", fps // 4)
        video([f[0], f[2]], [names["rife"], names["afmf"]], OUTDIR / f"{case}_rife_left_afmf_right.mp4", fps)
    # contact sheet: withheld real frames vs each method's reconstruction, worst and first gaps
    gt = (real_frames().numpy() * 255 + .5).astype(np.uint8)
    hold = {m: load("real2x_holdout", m) for m in METHODS}
    worst = 1 + 2 * int(np.argmin(res["real2x_holdout", "afmf"]["quality"]["per_frame_psnr_db"]))
    picks = list(dict.fromkeys([1, 5, 15, worst]))
    rows = [hstack([label(Image.fromarray(gt[t]), f"real frame {t} (withheld)")]
                   + [label(Image.fromarray(hold[m][t]), f"{names[m]} {psnr(torch.from_numpy(hold[m][t] / 255), torch.from_numpy(gt[t] / 255)):.1f} dB") for m in METHODS])
            for t in picks]
    vstack(rows).save(OUTDIR / "holdout_contact_sheet.png")
    # 2x zoom on the area with the largest AFMF error in each picked frame
    crops = []
    for t in picks:
        err = np.abs(hold["afmf"][t].astype(float) - gt[t]).mean(2)
        H, W = err.shape
        _, y0, x0 = max((err[y:y + 160, x:x + 200].sum(), y, x) for y in range(0, H - 159, 20) for x in range(0, W - 199, 20))
        cut = lambda a: Image.fromarray(a[y0:y0 + 160, x0:x0 + 200]).resize((400, 320), Image.NEAREST)
        crops.append(hstack([label(cut(gt[t]), f"real {t} zoom")] + [label(cut(hold[m][t]), names[m]) for m in METHODS]))
    vstack(crops).save(OUTDIR / "holdout_zoom.png")
    # consecutive frames of the 2x output, one row per method
    sheet = []
    for m in METHODS:
        f = load("real2x", m)
        sheet.append(hstack([label(Image.fromarray(f[t]).resize((416, 240)), f"{names[m]} out {t}" + (" (generated)" if t % 2 else "")) for t in range(0, 7)]))
    vstack(sheet).save(OUTDIR / "real2x_consecutive_sheet.png")
    syn = {m: load("syn2x", m) for m in METHODS}
    g = (synth(640, 640, 25).numpy() * 255 + .5).astype(np.uint8)
    vstack([hstack([label(Image.fromarray(g[t]), f"ground truth {t}")] + [label(Image.fromarray(syn[m][t]), names[m]) for m in METHODS])
            for t in (1, 11)]).save(OUTDIR / "synthetic_contact_sheet.png")

    json.dump([res[c, m] for c in CASES for m in METHODS], open(bench + "/../benchmark_results.json", "w"), indent=1)
    shape = lambda s: f"{s[0]}x{s[2]}x{s[1]}"
    md = ["| Case | Method | Device/Backend | Input -> Output (NxWxH) | Median ms (min-max) | Out fps | Generated fps | Torch peak alloc / reserved MB | Peak RSS delta MB | GTT+VRAM peak delta MB | Midpoint PSNR dB |",
          "|" + "---|" * 11]
    for c in CASES:
        for m in METHODS:
            r = res[c, m]
            q = r.get("quality")
            md.append(f"| {c} | {names[m]} | GPU, {'Vulkan RADV' if m == 'afmf' else 'ROCm'} | {shape(r['input_shape'])} -> {shape(r['output_shape'])} "
                      f"| {r['median_ms']:.0f} ({r['min_ms']:.0f}-{r['max_ms']:.0f}) | {r['out_fps']:.1f} | {r['gen_fps']:.1f} "
                      f"| {r['torch_peak_alloc_mb']:.0f} / {r['torch_peak_reserved_mb']:.0f} | {r['rss_peak_delta_mb']:.0f} | {r['gtt_vram_peak_delta_mb']:.0f} "
                      f"| {('%.2f' % q['midpoint_psnr_db']) if q else '-'} |")
    md += ["", "| Quality case | Method | Mean PSNR dB | First-gap PSNR dB | Worst frame dB | Temporal L1 (ground truth) | Repeat-frame ref dB | Cross-fade ref dB |", "|" + "---|" * 8]
    for c in ("syn2x", "syn4x", "real2x_holdout"):
        for m in METHODS:
            r = res[c, m]
            q = r["quality"]
            md.append(f"| {c} | {names[m]} | {q['midpoint_psnr_db']:.2f} | {q['first_gap_psnr_db']:.2f} | {q['min_psnr_db']:.2f} "
                      f"| {r['smooth_l1']:.4f} ({r['gt_smooth_l1']:.4f}) | {q['ref_repeat_psnr_db']:.2f} | {q['ref_crossfade_psnr_db']:.2f} |")
    md += ["", "| Case | Method | Load ms | Warm-up (first call) ms |", "|---|---|---|---|"]
    md += [f"| {c} | {names[m]} | {res[c, m]['load_ms']:.0f} | {res[c, m]['warmup_ms']:.0f} |" for c in CASES for m in METHODS]
    Path(bench, "..", "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--case", choices=CASES)
    ap.add_argument("--out")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--report")
    a = ap.parse_args()
    with torch.inference_mode():
        report(a.report) if a.report else run_one(a.method, a.case, a.out, a.runs)
