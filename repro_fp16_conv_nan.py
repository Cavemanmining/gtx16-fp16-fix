#!/usr/bin/env python3
"""Do half-precision (fp16) convolutions return NaN on this GPU, and does the cuDNN errata file fix it?

    python repro_fp16_conv_nan.py                  # uses errata_gtx16xx_cudnn91002.json next to this script
    python repro_fp16_conv_nan.py path/to/errata.json

Run it with the SAME Python that your tool uses (its venv or embedded Python), so the PyTorch and cuDNN versions are
the ones your tool really loads. On a machine with several GPUs, select the GTX 16xx / MX card first
(Linux: CUDA_VISIBLE_DEVICES=1 python ...; Windows cmd: set CUDA_VISIBLE_DEVICES=1).

The script starts two fresh Python processes, because cuDNN reads the errata file once per process:
    stock : CUDNN_ERRATA_JSON_FILE not set
    fixed : CUDNN_ERRATA_JSON_FILE pointing at the errata file
Each process runs two fp16 convolutions and compares them with fp32 on the same fp16-rounded inputs.
Needs PyTorch with CUDA and well under 1 GB of GPU memory. Prints NaN counts, timings and a one-line verdict.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ERRATA = os.path.join(HERE, "errata_gtx16xx_cudnn91002.json")
TESTED_CUDNN = 91002        # cuDNN 9.10.2: the only version the rules in the errata file apply to
SEED = 20261201
CALLS = 7                   # timed calls per convolution (median reported), after one warm-up call

# (label, conv dims, in channels, out channels, kernel, side or length, stride)
# Inputs are built exactly as in our verification runs. On our GTX 1660 SUPER (PyTorch 2.13.0+cu126, cuDNN 9.10.2)
# stock fp16 returned 2,097,540 and 480,292 NaN, the same count in every process, and 0 with the errata file.
SHAPES = [
    ("conv2d 512->512 3x3, 128x128 (SD/SDXL VAE)", 2, 512, 512, 3, 128, 1),
    ("conv1d 1280->1280 k3 s2, 3000 (Whisper large)", 1, 1280, 1280, 3, 3000, 2),
]


def child():
    import statistics
    import time

    import torch
    import torch.nn.functional as F

    info = {"torch": torch.__version__, "cuda_ok": torch.cuda.is_available(),
            "errata_env": os.environ.get("CUDNN_ERRATA_JSON_FILE", "")}
    if not info["cuda_ok"]:
        print("RESULT " + json.dumps(info), flush=True)
        return
    info["gpu"] = torch.cuda.get_device_name(0)
    info["cap"] = "%d.%d" % torch.cuda.get_device_capability(0)
    info["cudnn"] = torch.backends.cudnn.version()
    torch.backends.cudnn.benchmark = False      # cuDNN's heuristic choice, as in our tests
    dev = torch.device("cuda")

    def timed(fn):
        y = fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(CALLS):
            del y
            t0 = time.perf_counter()
            y = fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        return y, statistics.median(times)

    rows = []
    for label, nd, cin, cout, k, size, stride in SHAPES:
        g = torch.Generator().manual_seed(SEED)
        bound = 1.0 / (cin * k ** nd) ** 0.5
        x = torch.randn(1, cin, *([size] * nd), generator=g).half().to(dev)
        w = ((torch.rand(cout, cin, *([k] * nd), generator=g) * 2 - 1) * bound).half().to(dev)
        b = ((torch.rand(cout, generator=g) * 2 - 1) * bound).half().to(dev)
        x32, w32, b32 = x.float(), w.float(), b.float()
        conv = F.conv2d if nd == 2 else F.conv1d
        with torch.no_grad():
            ref, ms32 = timed(lambda: conv(x32, w32, b32, stride=stride, padding=k // 2))
            y, ms16 = timed(lambda: conv(x, w, b, stride=stride, padding=k // 2))
            yf = y.float()
            finite = torch.isfinite(yf)
            err = None
            if bool(finite.any()):
                err = float((yf - ref)[finite].pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        rows.append({"label": label, "numel": y.numel(), "nan": int(torch.isnan(yf).sum()), "inf": int(torch.isinf(yf).sum()),
                     "rel_err": err, "ms16": ms16, "ms32": ms32})
        del x, w, b, x32, w32, b32, ref, y, yf, finite
        torch.cuda.empty_cache()
    info["rows"] = rows
    print("RESULT " + json.dumps(info), flush=True)


def run(mode, errata):
    env = dict(os.environ)
    env.pop("CUDNN_ERRATA_JSON_FILE", None)
    if mode == "fixed":
        env["CUDNN_ERRATA_JSON_FILE"] = errata
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    tail = (p.stderr or p.stdout or "")[-1500:]
    sys.exit("[%s run] the test process failed (exit code %s):\n%s" % (mode, p.returncode, tail))


def broken(r):
    """NaN/Inf, or a finite result that is far off fp32 (fp16 rounding alone gives about 3e-4)."""
    return r["nan"] > 0 or r["inf"] > 0 or r["rel_err"] is None or r["rel_err"] > 1e-2


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child()
        return
    errata = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ERRATA
    if not os.path.isfile(errata):
        sys.exit("errata file not found: " + errata)
    with open(errata) as f:
        n_rules = len(json.load(f).get("rules", []))
    print("errata file: %s (%d rules)" % (errata, n_rules))

    stock = run("stock", errata)
    fixed = run("fixed", errata)
    if not stock.get("cuda_ok"):
        sys.exit("PyTorch %s sees no CUDA GPU. Run this with your tool's Python on the machine with the GTX 16xx card."
                 % stock["torch"])
    print("PyTorch %s, cuDNN %s, GPU: %s (compute capability %s)\n"
          % (stock["torch"], stock["cudnn"], stock["gpu"], stock["cap"]))
    print("%-48s %-6s %22s %9s %9s  %s" % ("fp16 convolution", "run", "NaN in the result", "fp16 ms", "fp32 ms", "error vs fp32"))
    for i, rs in enumerate(stock["rows"]):
        for name, r in (("stock", rs), ("fixed", fixed["rows"][i])):
            nan = "%d of %d" % (r["nan"], r["numel"])
            err = "n/a" if r["rel_err"] is None else "%.1e" % r["rel_err"]
            print("%-48s %-6s %22s %9.2f %9.2f  %s%s" % (r["label"], name, nan, r["ms16"], r["ms32"], err,
                                                        "   <- wrong" if broken(r) else ""))
    print()

    stock_bad = any(broken(r) for r in stock["rows"])
    fixed_bad = any(broken(r) for r in fixed["rows"])
    if not stock_bad:
        print("VERDICT: no NaN even without the file. This setup does not show the bug; you do not need the file.")
    elif not fixed_bad:
        print("VERDICT: stock fp16 convolutions are wrong here, and the errata file fixes them.")
    elif stock["cudnn"] != TESTED_CUDNN:
        print("VERDICT: stock fp16 convolutions are wrong here, and the file did not help: its rules only apply to cuDNN %d "
              "(9.10.2) and this is cuDNN %s, so cuDNN ignored them. The engine list has to be made for this version "
              "(see the README)." % (TESTED_CUDNN, stock["cudnn"]))
    else:
        print("VERDICT: the file did not fix it on this setup, although the cuDNN version matches ours. "
              "Please report this output.")
    if stock_bad and not fixed_bad:
        print("Note: on our card fixed fp16 convolutions were still about 1.5x slower than fp32 for 3x3 layers. The file "
              "buys correct fp16 results (and fp16's memory saving), not a speed-up over fp32.")


if __name__ == "__main__":
    main()
