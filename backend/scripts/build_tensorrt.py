"""Build TensorRT FP16 engines for the YOLO models (pose tracker and phone detector).

Engines are tied to this GPU and to the installed TensorRT version: rebuild after
changing either, or after changing POSE_INPUT_SIZE. Each build takes a few minutes.
The app uses the engines when TENSORRT_ENABLED=true in .env, and the .pt weights
otherwise or when an engine is missing.

    backend\\.venv\\Scripts\\python.exe backend\\scripts\\build_tensorrt.py
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.objects import MAX_HAND_REGIONS  # noqa: E402
from app.settings import Settings  # noqa: E402


def build(weights: Path, batch: int, shape: list[int]):
    from ultralytics import YOLO

    onnx = weights.with_suffix(".onnx")
    keep_onnx = onnx.exists()  # Only remove the intermediate ONNX file this build makes.
    started = time.monotonic()
    # Dynamic shapes: rectangular frames run at their own letterboxed size (e.g. 544x960
    # for 16:9), anything up to twice `shape`. FP16 uses the GPU's tensor cores.
    engine = YOLO(str(weights)).export(
        format="engine", imgsz=shape, half=True, dynamic=True, batch=batch, device=0
    )
    if not keep_onnx:
        onnx.unlink(missing_ok=True)
    print(f"Built {Path(engine).name} in {time.monotonic() - started:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["pose", "phone"], help="Build one engine only")
    args = parser.parse_args()
    settings = Settings()
    width = settings.pose_input_size
    # Optimized for 16:9 camera frames at the configured width (stride 32).
    shape = [max(32, round(width * 9 / 16 / 32) * 32), width]
    models = {
        "pose": (settings.resolved(settings.yolo_pose_weights), 1),
        # One full frame, or up to MAX_HAND_REGIONS zoomed hand crops in one batch.
        "phone": (settings.resolved(settings.object_model_path), MAX_HAND_REGIONS),
    }
    for name, (weights, batch) in models.items():
        if args.only and name != args.only:
            continue
        if not weights.is_file():
            print(f"Skipping {name}: {weights} not found")
            continue
        build(weights, batch, shape)


if __name__ == "__main__":
    main()
