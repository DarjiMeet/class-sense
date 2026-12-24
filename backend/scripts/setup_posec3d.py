"""Download, verify and enable the experimental PoseC3D action classifier.

1. Fetch the official MMAction2 v1.1.0 config, checkpoint, label map, license and demo
   video into backend/models/posec3d/ and check their pinned SHA256 hashes.
2. Write live_ntu60.py: the original config with its one-clip validation pipeline as the
   test pipeline (the ten-clip, doubled-view test pipeline is too slow for live use).
3. Track the two people in the official demo with the configured YOLO pose model.
4. Run the ORIGINAL test pipeline on both people; it must rank "hugging other person" first.
5. Run the live path separately for each person, and check mixed-track input is rejected.
6. Write the verification report and confirm the normal startup gate accepts it.
7. Only then enable PoseC3D in the .env the backend reads (the project root's .env).

Run from the project root:  backend/.venv/Scripts/python.exe backend/scripts/setup_posec3d.py
"""

import argparse
import io
import json
import platform
import re
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.posec3d import (  # noqa: E402
    CHECKPOINT_SHA256,
    CLIP_LEN,
    LABELS_SHA256,
    PoseC3DAdapter,
    build_annotation,
    file_sha256,
    load_recognizer,
    scores_of,
    top_labels,
)
from app.schemas import Keypoint, PoseTrackObservation  # noqa: E402
from app.settings import Settings  # noqa: E402

ASSET_DIR = ROOT / "backend/models/posec3d"
ORIGINAL = "original/configs/skeleton/posec3d/slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint.py"
# raw.githubusercontent.com is blocked on some networks where GitHub's archive host is not,
# so repository files come from the tagged source archive.
ARCHIVE_URL = "https://codeload.github.com/open-mmlab/mmaction2/zip/refs/tags/v1.1.0"
ARCHIVE_FILES = {
    "configs/skeleton/posec3d/slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint.py": (
        ORIGINAL,
        "0188344bfdc04a2d7aee8c0e71742a6398778647866fe64cdb4f4ac2cc2483cb",
    ),
    "configs/_base_/default_runtime.py": (
        "original/configs/_base_/default_runtime.py",
        "2fc41b80935384afa11e3c29620c18bee393230375f3e4fc12aa6c4bf2f2ab7d",
    ),
    "tools/data/skeleton/label_map_ntu60.txt": ("label_map_ntu60.txt", LABELS_SHA256),
    "LICENSE": ("LICENSE", "02c5c55e19772184872c6c455553b15e4acac4b3a757550e7374f47723868ce1"),
    "demo/demo_skeleton.mp4": (
        "demo_skeleton.mp4",
        "0f82b816da14d6098438d606d961613fa67a38d19e091ca88006605a7df85a7f",
    ),
}
CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmaction/v1.0/skeleton/posec3d/"
    "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint/"
    "slowonly_r50_8xb16-u48-240e_ntu60-xsub-keypoint_20220815-38db104b.pth"
)
EXPECTED_DEMO_LABEL = "hugging other person"
ENV = {
    "POSEC3D_ENABLED": "true",
    "POSEC3D_CONFIG_PATH": "./backend/models/posec3d/live_ntu60.py",
    "POSEC3D_CHECKPOINT_PATH": "./backend/models/posec3d/ntu60.pth",
    "POSEC3D_LABEL_MAP_PATH": "./backend/models/posec3d/label_map_ntu60.txt",
    "POSEC3D_VERIFICATION_PATH": "./backend/models/posec3d/verification.json",
    "POSEC3D_INTERVAL_SECONDS": "3",
}


def step(message):
    print(f"\n== {message}", flush=True)


def fetch_assets():
    pinned = {dst: sha for dst, sha in ARCHIVE_FILES.values()}
    pinned["ntu60.pth"] = CHECKPOINT_SHA256
    stale = [
        n
        for n, sha in pinned.items()
        if not (ASSET_DIR / n).is_file() or file_sha256(ASSET_DIR / n) != sha
    ]
    if any(n != "ntu60.pth" for n in stale):
        print(f"downloading {ARCHIVE_URL}")
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ARCHIVE_URL).read())) as archive:
            prefix = archive.namelist()[0].split("/")[0]
            for source, (dst, _) in ARCHIVE_FILES.items():
                (ASSET_DIR / dst).parent.mkdir(parents=True, exist_ok=True)
                (ASSET_DIR / dst).write_bytes(archive.read(f"{prefix}/{source}"))
    if "ntu60.pth" in stale:
        print(f"downloading {CHECKPOINT_URL}")
        partial = ASSET_DIR / "ntu60.pth.download"
        urllib.request.urlretrieve(CHECKPOINT_URL, partial)
        partial.replace(ASSET_DIR / "ntu60.pth")
    for name, sha in pinned.items():
        actual = file_sha256(ASSET_DIR / name)
        if actual != sha:
            raise SystemExit(f"Hash mismatch for {name}: {actual}. Refusing to continue.")
        print(f"ok  {name}  {sha[:16]}...")


def write_live_config():
    from mmengine.config import Config

    config = Config.fromfile(str(ASSET_DIR / ORIGINAL))
    config.test_pipeline = config.val_pipeline
    config.test_dataloader.dataset.pipeline = config.val_pipeline
    live = ASSET_DIR / "live_ntu60.py"
    config.dump(str(live))
    clips = Config.fromfile(str(live)).test_pipeline[0]["num_clips"]
    print(f"wrote {live.name} (test pipeline: {clips} clip)")
    return live


def track_demo_people(settings, device):
    """Pose histories of the two longest tracks in the official demo video."""
    import cv2
    from ultralytics import YOLO

    weights = settings.resolved(settings.yolo_pose_weights)
    model = YOLO(str(weights), task="pose")
    capture = cv2.VideoCapture(str(ASSET_DIR / "demo_skeleton.mp4"))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    tracks, frame_count, shape = {}, 0, None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        shape = frame.shape[:2]
        result = model.track(
            frame, persist=True, tracker="bytetrack.yaml", device=device, verbose=False
        )[0]
        if result.boxes is not None and result.boxes.id is not None:
            for track, box, conf, points, scores in zip(
                result.boxes.id.int().tolist(),
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.keypoints.xy.cpu().numpy(),
                result.keypoints.conf.cpu().numpy(),
            ):
                pose = PoseTrackObservation(
                    track_id=track,
                    bbox_xyxy=tuple(float(v) for v in box),
                    bbox_score=float(conf),
                    keypoints=[
                        Keypoint(x=float(x), y=float(y), score=float(s))
                        for (x, y), s in zip(points, scores)
                    ],
                )
                tracks.setdefault(track, []).append((frame_count, pose))
        frame_count += 1
    people = sorted(tracks.values(), key=len, reverse=True)[:2]
    print(
        f"{weights.name}: {frame_count} frames at {fps:.0f} FPS, {len(tracks)} tracks, "
        f"two longest cover {[len(p) for p in people]} frames"
    )
    if len(people) < 2:
        raise SystemExit("Expected two tracked people in the official demo")
    return people, frame_count, shape


def official_check(people, frame_count, shape, device):
    """The unmodified ten-clip test pipeline on both people together."""
    import numpy as np
    from mmaction.apis import inference_recognizer

    keypoint = np.zeros((2, frame_count, 17, 2), np.float32)
    score = np.zeros((2, frame_count, 17), np.float32)
    for m, person in enumerate(people):
        for frame, pose in person:
            keypoint[m, frame] = [[k.x, k.y] for k in pose.keypoints]
            score[m, frame] = [k.score for k in pose.keypoints]
    annotation = dict(
        frame_dir="",
        total_frames=frame_count,
        img_shape=shape,
        original_shape=shape,
        keypoint=keypoint,
        keypoint_score=score,
        label=-1,
        start_index=0,
        modality="Pose",
    )
    model = load_recognizer(ASSET_DIR / ORIGINAL, ASSET_DIR / "ntu60.pth", device)
    labels = (ASSET_DIR / "label_map_ntu60.txt").read_text().splitlines()
    top = top_labels(scores_of(inference_recognizer(model, annotation)), labels)
    passed = top[0]["label"] == EXPECTED_DEMO_LABEL
    print(f"official pipeline top-3: {top} -> {'PASS' if passed else 'FAIL'}")
    return passed, top


def uniform(person):
    import numpy as np

    return [person[i][1] for i in np.linspace(0, len(person) - 1, CLIP_LEN).round().astype(int)]


def per_person_check(people, shape, live_config, device):
    """The live one-clip path, separately for each person; mixed tracks must be rejected."""
    from mmaction.apis import inference_recognizer

    model = load_recognizer(live_config, ASSET_DIR / "ntu60.pth", device)
    labels = (ASSET_DIR / "label_map_ntu60.txt").read_text().splitlines()
    results = []
    for person in people:
        # The pipeline transforms annotations in place, so each run gets a fresh one.
        inference_recognizer(model, build_annotation(uniform(person), shape))  # Warm-up.
        start = time.perf_counter()
        annotation = build_annotation(uniform(person), shape)
        top = top_labels(scores_of(inference_recognizer(model, annotation)), labels)
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        results.append({"track_id": person[0][1].track_id, "top3": top, "ms": elapsed})
        print(
            f"track {person[0][1].track_id}: {top[0]['label']} ({top[0]['score']}) in {elapsed} ms"
        )
    mixed = [pose for pair in zip(uniform(people[0]), uniform(people[1])) for pose in pair]
    try:
        build_annotation(mixed[:CLIP_LEN], shape)
        rejected = False
    except ValueError:
        rejected = True
    print(f"mixed-track input rejected: {rejected}")
    return all(len(r["top3"]) == 3 for r in results) and rejected, results, rejected


def update_env(path):
    text = path.read_text() if path.exists() else ""
    for key, value in ENV.items():
        line = f"{key}={value}"
        if re.search(rf"(?m)^{key}=.*$", text):
            text = re.sub(rf"(?m)^{key}=.*$", line, text)
        else:
            text += ("" if text.endswith("\n") or not text else "\n") + line + "\n"
    path.write_text(text)
    print(f"enabled PoseC3D in {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but PyTorch reports no CUDA device")
    device = "cuda:0" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    settings = Settings()
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    step("1. Official assets")
    fetch_assets()
    step("2. Live one-clip config")
    live = write_live_config()
    step(f"3. Demo pose histories ({device})")
    people, frame_count, shape = track_demo_people(settings, device)
    step("4. Original test pipeline on the official demo")
    official_passed, official_top = official_check(people, frame_count, shape, device)
    step("5. Live path, one person at a time")
    per_person_passed, per_person, mixed_rejected = per_person_check(people, shape, live, device)

    step("6. Verification report and startup gate")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": "PoseC3D SlowOnly R50, NTU60 cross-subject, COCO17 keypoints",
        "device": device,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            name: metadata.version(name)
            for name in ("torch", "mmaction2", "mmcv-lite", "mmengine", "ultralytics")
        },
        "pose_weights": settings.resolved(settings.yolo_pose_weights).name,
        "config_sha256": file_sha256(live),
        "original_config_sha256": file_sha256(ASSET_DIR / ORIGINAL),
        "checkpoint_sha256": file_sha256(ASSET_DIR / "ntu60.pth"),
        "labels_sha256": file_sha256(ASSET_DIR / "label_map_ntu60.txt"),
        "checkpoint_loading": "torch.load(weights_only=True), strict state_dict match",
        "official_sample_expected": EXPECTED_DEMO_LABEL,
        "official_sample_top3": official_top,
        "official_sample_passed": official_passed,
        "per_person": per_person,
        "mixed_track_rejected": mixed_rejected,
        "per_person_passed": per_person_passed,
        "note": "Software verification only; not a measure of classroom action accuracy.",
    }
    report_path = ASSET_DIR / "verification.json"
    report_path.write_text(json.dumps(report, indent=2))
    (ROOT / "docs/verification-posec3d.json").write_text(json.dumps(report, indent=2))
    if not (official_passed and per_person_passed):
        raise SystemExit(
            f"Verification failed; report written to {report_path}. PoseC3D stays disabled."
        )
    gated = settings.model_copy(
        update={k.lower(): v for k, v in ENV.items() if k != "POSEC3D_ENABLED"}
    )
    adapter = PoseC3DAdapter(gated, device)
    live_top = adapter.predict(uniform(people[0]), shape)
    print(f"startup gate accepted the report; live adapter top label: {live_top[0]['label']}")

    step("7. Enable")
    update_env(ROOT / ".env")
    print("\nDone. Restart the backend, then check Settings -> PoseC3D shows 'ready'.")


if __name__ == "__main__":
    main()
