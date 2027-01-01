"""Health checks for the node (needs a GPU with torch.cuda): python benchmarks/check_afmf.py"""
import importlib.util, sys, torch
from pathlib import Path
d = str(Path(__file__).resolve().parent.parent)
spec = importlib.util.spec_from_file_location("afmfpkg", d + "/__init__.py", submodule_search_locations=[d])
m = importlib.util.module_from_spec(spec); sys.modules["afmfpkg"] = m; spec.loader.exec_module(m)
node = m.NODE_CLASS_MAPPINGS["AfmfOpticalFlowVFI"]()
torch.manual_seed(0)
def check(shape, mult, perf="auto", search="auto", fast="blend", hud=False):
    x = torch.rand(shape, device="cuda")
    (y,) = node.interpolate(x, mult, perf, search, fast, hud, -1)
    n = (shape[0] - 1) * mult + 1
    assert y.shape == (n,) + shape[1:], y.shape
    assert y.dtype == x.dtype and y.device == x.device
    assert 0 <= y.min() and y.max() <= 1
    e0 = (y[0] - x[0]).abs().max().item() * 255; e1 = (y[-1] - x[-1]).abs().max().item() * 255
    assert e0 <= 1.5 and e1 <= 1.5, (e0, e1)
    # every original must sit unchanged at index i*mult
    eo = max((y[i * mult] - x[i]).abs().max().item() * 255 for i in range(shape[0]))
    assert eo <= 1.5, eo
    print("PASS", shape, "x%d" % mult, perf, search, fast, "hud=%s" % hud, "->", tuple(y.shape), "max orig err %.2f/255" % eo)
for k in (2, 3, 4):
    check((5, 256, 320, 3), k)
check((4, 384, 512, 3), 2, "performance", "high", "repeat", True)
check((3, 480, 832, 3), 4, "quality", "standard")
check((5, 256, 320, 3), 2)
