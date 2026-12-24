import io
import logging
import os
import warnings
from collections import deque

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.face import FaceRecognizer as FaceRecognizer
from app.posec3d import PoseC3DAdapter as PoseC3DAdapter
from app.schemas import Keypoint, PoseTrackObservation

Image.MAX_IMAGE_PIXELS = 16_000_000


def decode_image(data: bytes, *, frame=False):
    if len(data) > (1_000_000 if frame else 8_000_000):
        raise ValueError("Image exceeds the upload size limit")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in ({"JPEG"} if frame else {"JPEG", "PNG", "WEBP"}):
                    raise ValueError(
                        "Use a valid JPEG" if frame else "Use JPEG, PNG or WebP images"
                    )
                width, height = image.size
                if min(width, height) < 16 or max(width, height) > (1280 if frame else 4096):
                    raise ValueError("Image dimensions are outside the allowed range")
                image.load()
                return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()  # BGR for both models
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError("Image cannot be decoded safely") from exc


def select_device(requested, torch_module=None):
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            if requested.startswith("cuda"):
                raise RuntimeError("CUDA requested but PyTorch is not installed")
            return "cpu", {"cuda_available": False, "torch": None}
    available = torch_module.cuda.is_available()
    if requested.startswith("cuda") and not available:
        raise RuntimeError(
            "CUDA requested but unavailable. Install a CUDA PyTorch build or use MODEL_DEVICE=auto"
        )
    device = (
        "cuda:0"
        if requested == "auto" and available
        else ("cpu" if requested == "auto" else requested)
    )
    info = {
        "cuda_available": available,
        "torch": torch_module.__version__,
        "torch_cuda": torch_module.version.cuda,
    }
    if available:
        prop = torch_module.cuda.get_device_properties(0)
        info.update(gpu=prop.name, vram_bytes=prop.total_memory)
    return device, info


def load_yolo(weights, task, device, tensorrt, warmup):
    """(model, runtime) for Ultralytics weights. With `tensorrt` on CUDA it loads the
    TensorRT engine that scripts/build_tensorrt.py writes next to the weights, and falls
    back to the weights if the engine is missing or does not load: engines are tied to the
    GPU and the TensorRT version they were built with."""
    from ultralytics import YOLO

    reason = None
    if tensorrt and str(device).startswith("cuda"):
        engine = weights.with_suffix(".engine")
        if engine.is_file():
            try:
                model = YOLO(str(engine), task=task)
                warmup(model)
                return model, "TensorRT FP16"
            except Exception as exc:
                reason = f"TensorRT engine {engine.name} did not load ({exc})"
        else:
            reason = f"no TensorRT engine {engine.name}; run backend/scripts/build_tensorrt.py"
        logging.getLogger(__name__).warning("%s; using %s", reason, weights.name)
    model = YOLO(str(weights), task=task)
    warmup(model)
    return model, "PyTorch" + (f" ({reason})" if reason else "")


class PoseTracker:
    def __init__(self, settings, device):
        os.environ.setdefault(
            "YOLO_CONFIG_DIR", str(settings.resolved(settings.data_dir) / "model-settings")
        )
        from ultralytics import settings as yolo_settings

        yolo_settings.update({"sync": False})

        weights = settings.resolved(settings.yolo_pose_weights)
        if not weights.is_file():
            raise RuntimeError(
                f"Pose weights missing: {weights.name}. Run scripts/verify_models.py --download-pose"
            )
        self.settings, self.device = settings, device
        # Warming up forces device initialization during startup, not on the first user frame.
        self.model, self.runtime = load_yolo(
            weights,
            "pose",
            device,
            settings.tensorrt_enabled,
            lambda model: model.predict(
                np.zeros((320, 320, 3), dtype=np.uint8),
                device=device,
                imgsz=settings.pose_input_size,
                verbose=False,
            ),
        )

    def reset(self):
        if self.model.predictor is not None:
            for tracker in getattr(self.model.predictor, "trackers", []):
                tracker.reset()

    def observe(self, image):
        result = self.model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            imgsz=self.settings.pose_input_size,
            max_det=self.settings.max_active_tracks,
            verbose=False,
        )[0]
        if result.boxes is None or result.boxes.id is None or result.keypoints is None:
            return []
        xy, scores = result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy()
        if xy.shape[1:] != (17, 2):
            raise RuntimeError("Expected COCO17 pose checkpoint")
        return [
            PoseTrackObservation(
                track_id=int(track),
                bbox_xyxy=tuple(box),
                bbox_score=float(conf),
                keypoints=[
                    Keypoint(x=float(x), y=float(y), score=float(s))
                    for (x, y), s in zip(points, ks)
                ],
            )
            for track, box, conf, points, ks in zip(
                result.boxes.id.cpu().numpy(),
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                xy,
                scores,
            )
        ]


def associate_faces(poses, faces):
    """Reject all many-to-one/one-to-many head-region assignments."""
    candidates = {}
    for i, face in enumerate(faces):
        fx1, fy1, fx2, fy2 = face.bbox
        cx, cy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
        tracks, confirmed = [], []
        for pose in poses:
            x1, y1, x2, y2 = pose.bbox_xyxy
            nose = pose.keypoints[0]
            if x1 <= fx1 < fx2 <= x2 and y1 <= cy <= y1 + (y2 - y1) * 0.45:
                if nose.score >= 0.5:
                    if np.hypot(nose.x - cx, nose.y - cy) > max(fx2 - fx1, fy2 - fy1):
                        continue
                    confirmed.append(pose.track_id)
                tracks.append(pose.track_id)
        # A track whose own nose is on this face outranks a box (e.g. someone sitting
        # behind) that merely contains it with its own face hidden.
        candidates[i] = confirmed if len(confirmed) == 1 else tracks
    result = {}
    for i, tracks in candidates.items():
        if len(tracks) == 1 and sum(tracks[0] in v for v in candidates.values()) == 1:
            result[tracks[0]] = faces[i]
    return result


def match_face(vector, gallery, threshold):
    return best_face_match(vector, gallery, threshold)[0]


def best_face_match(vector, gallery, threshold):
    """((person_id, name), similarity) of the enrolled person this face clearly matches,
    or (None, best similarity) when it matches nobody well and clearly enough."""
    if threshold is None or not gallery or vector is None or not np.isfinite(vector).all():
        return None, 0.0
    scores = {}
    names = {}
    for person_id, name, reference in gallery:
        if reference.shape != vector.shape:
            continue
        similarity = float(np.dot(vector, reference))
        scores[person_id] = max(scores.get(person_id, -1), similarity)
        names[person_id] = name
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return None, 0.0
    best = ranked[0][1]
    if best < threshold or (len(ranked) > 1 and best - ranked[1][1] < 0.08):
        return None, best
    return (ranked[0][0], names[ranked[0][0]]), best


# How long a tracked person keeps a verified name while no usable face is seen,
# e.g. head down. Matches the longest head-down alert delay.
IDENTITY_UNSEEN_HOLD_SECONDS = 120


class IdentityConsensus:
    def __init__(self):
        self.votes = deque(maxlen=3)
        self.identity = None
        self.verified_at = 0.0
        self.misses = 0
        self.source = None  # "face" or "body"
        self.score = 0.0  # Face similarity behind the name; 0 for a body-given name.

    def observe(self, match, now, score=0.0):
        """Record one usable face: a gallery match, or None when it matched nobody.

        Rechecks without a usable face (hidden, bowed, unaligned) are not observed at all,
        so the track keeps its name until a face contradicts it or the hold runs out.
        """
        if match is None:
            self.votes.clear()
            self.misses += 1
            # One poor angle mid-movement shouldn't hide a verified name; a second should.
            if self.misses >= 2:
                self.identity = None
            return self.current(now)
        self.misses = 0
        if match != self.identity:
            # A different enrolled person hides the cached name immediately.
            self.identity = None
        self.votes.append(match)
        if len(self.votes) == 3 and all(v == match for v in self.votes):
            self.identity, self.verified_at, self.source = match, now, "face"
            self.score = score
        return self.current(now)

    def assign(self, match, now):
        """Name a track from body appearance; any later face recheck still overrides it."""
        self.identity, self.verified_at, self.source = match, now, "body"
        self.score = 0.0
        self.votes.clear()
        self.misses = 0

    def refresh(self, now):
        """Keep a held name current while other evidence (the body) still confirms it."""
        if self.identity:
            self.verified_at = now

    def drop(self):
        self.identity, self.source, self.score = None, None, 0.0
        self.votes.clear()

    def current(self, now):
        fresh = now - self.verified_at < IDENTITY_UNSEEN_HOLD_SECONDS
        return self.identity if fresh else None
