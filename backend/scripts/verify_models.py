"""Explicit downloads and model smoke tests. Never run automatically at app startup."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.models import FaceRecognizer, PoseTracker, select_device  # noqa: E402
from app.settings import Settings  # noqa: E402


POSE_WEIGHTS = {
    "yolo11n-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
    # YOLO26 requires ultralytics>=8.4.
    "yolo26x-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt",
    "yolo26s-pose.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt",
}


def download_pose(settings):
    path = settings.resolved(settings.yolo_pose_weights)
    if path.name not in POSE_WEIGHTS:
        raise ValueError(
            f"Automatic download supports {', '.join(POSE_WEIGHTS)} only; "
            "provide other weights manually"
        )
    url = POSE_WEIGHTS[path.name]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".download")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(path)
    return {
        "file": path.name,
        "source": url,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-pose", action="store_true")
    parser.add_argument("--smoke-pose", action="store_true")
    parser.add_argument("--smoke-face", action="store_true")
    parser.add_argument(
        "--image", type=Path, help="Optional local, consented evaluation image; never uploaded"
    )
    parser.add_argument("--output", type=Path, help="Write a JSON verification report")
    args = parser.parse_args()
    settings = Settings()
    report = {"python": platform.python_version(), "platform": platform.platform(), "models": {}}
    for package in [
        "torch",
        "torchvision",
        "ultralytics",
        "opencv-python",
        "onnxruntime",
        "onnxruntime-gpu",
        "mmaction2",
        "mmcv",
        "mmengine",
    ]:
        try:
            report[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report[package] = "not installed"
    failed = False
    try:
        device, hardware = select_device(settings.model_device)
        report.update(device=device, hardware=hardware)
        if args.download_pose:
            report["models"]["pose_download"] = download_pose(settings)
        if args.smoke_pose:
            import numpy as np

            from app.models import decode_image

            tracker = PoseTracker(settings, device)
            image = (
                decode_image(args.image.read_bytes())
                if args.image
                else np.zeros((360, 640, 3), dtype=np.uint8)
            )
            began = time.perf_counter()
            observations = tracker.observe(image)
            report["models"]["pose_smoke"] = {
                "passed": True,
                "people_detected": len(observations),
                "processing_ms": (time.perf_counter() - began) * 1000,
                "input": "provided local image" if args.image else "blank synthetic image",
                "note": "Smoke tests loading/tracking execution; not an accuracy evaluation",
            }
        if args.smoke_face:
            model = FaceRecognizer(settings, device)
            import numpy as np

            from app.models import decode_image

            image = (
                decode_image(args.image.read_bytes())
                if args.image
                else np.zeros((360, 640, 3), dtype=np.uint8)
            )
            began = time.perf_counter()
            faces = model.faces(image)
            vector = model.embedding(np.zeros((112, 112, 3), dtype=np.uint8))
            report["models"]["face_smoke"] = {
                "passed": True,
                "faces_detected": len(faces),
                "input": "provided local image" if args.image else "blank synthetic image",
                "aligned_face_embeddings": sum(f.normed_embedding is not None for f in faces),
                "synthetic_embedding_dimensions": len(vector),
                "synthetic_embedding_norm": float(np.linalg.norm(vector)),
                "processing_ms": (time.perf_counter() - began) * 1000,
                "model_id": model.model_id,
                "runtime": model.runtime_status,
                "weights": model.model_hashes,
                "note": "Exercises YuNet and AuraFace; not an identity accuracy evaluation",
            }
    except Exception as exc:
        report["error"] = str(exc)
        failed = True
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
