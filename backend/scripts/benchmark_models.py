"""Benchmark a local consented image; results are inference timings, not webcam latency."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.models import PoseTracker, decode_image, select_device  # noqa: E402
from app.settings import Settings  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("image", type=Path)
parser.add_argument("--iterations", type=int, default=30)
args = parser.parse_args()
if not 5 <= args.iterations <= 1000:
    parser.error("iterations must be between 5 and 1000")
settings = Settings()
device, hardware = select_device(settings.model_device)
tracker = PoseTracker(settings, device)
image = decode_image(args.image.read_bytes())
tracker.observe(image)
timings, counts = [], []
for _ in range(args.iterations):
    start = time.perf_counter()
    observations = tracker.observe(image)
    timings.append((time.perf_counter() - start) * 1000)
    counts.append(len(observations))
print(
    json.dumps(
        {
            "device": device,
            "hardware": hardware,
            "iterations": args.iterations,
            "input_shape": list(image.shape),
            "people_detected_range": [min(counts), max(counts)],
            "p50_ms": float(np.percentile(timings, 50)),
            "p95_ms": float(np.percentile(timings, 95)),
            "throughput_fps": 1000 / float(np.mean(timings)),
            "scope": "static-image pose+tracking; excludes face, PoseC3D, network and notifications",
        },
        indent=2,
    )
)
