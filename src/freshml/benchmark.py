"""Single-image CPU latency and weight size of each backbone.

CPU, because the deployed service has no GPU. Weights are random: speed and size
do not depend on their values. Run on an otherwise idle machine.

Usage:
    python -m freshml.benchmark
"""

import argparse
import io
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from freshml.models import build_model
from freshml.plots import BLUE, tidy

MODELS = {
    "Small CNN": "small_cnn",
    "MobileNetV3-Large": "mobilenetv3_large_100",
    "EfficientNet-B0": "efficientnet_b0",
}


@torch.no_grad()
def measure(name: str, image_size: int = 224, repeats: int = 100, threads: int = 2) -> dict:
    torch.set_num_threads(threads)
    model = build_model(name).eval()
    image = torch.randn(1, 3, image_size, image_size)
    for _ in range(10):  # warm-up
        model(image)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        model(image)
        times.append((time.perf_counter() - started) * 1000)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "weights_mb": buffer.getbuffer().nbytes / 1e6,
        "parameters_millions": sum(p.numel() for p in model.parameters()) / 1e6,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--threads", type=int, default=2, help="like a 2-vCPU server")
    args = parser.parse_args()

    results = {label: measure(name, threads=args.threads) for label, name in MODELS.items()}
    payload = {"machine": platform.processor() or platform.machine(), "threads": args.threads,
               "models": results}
    (args.reports / "metrics" / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for axis, key, title, form in (
        (axes[0], "median_ms", "CPU latency per image (ms, median)", "%.1f"),
        (axes[1], "weights_mb", "Weight file size (MB)", "%.1f"),
    ):
        bars = axis.barh(list(results), [r[key] for r in results.values()], color=BLUE, height=0.6)
        axis.bar_label(bars, fmt=form, padding=3, fontsize=9)
        axis.set_title(title, fontsize=10)
        axis.set_xlim(0, max(r[key] for r in results.values()) * 1.18)
        tidy(axis, grid="x")
    axes[0].invert_yaxis()
    figure.suptitle(f"Inference cost on this Mac's CPU, {args.threads} threads")
    figure.tight_layout()
    figure.savefig(args.reports / "figures" / "benchmark.png", dpi=160)
    plt.close(figure)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
