"""Experimental PoseC3D action classification: SlowOnly R50 trained on NTU60 (cross-subject).

The worker decides whether a prediction meets the configured notification rules.
Startup is gated on a verification report written by scripts/setup_posec3d.py.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

CLIP_LEN = 48
WINDOW_SECONDS = 4.0
MIN_OBSERVATIONS = 12
MIN_SPAN_SECONDS = 3.5
MIN_JOINT_SCORE = 0.3  # Lower-confidence joints are masked out of the heatmaps.
MIN_VISIBLE_JOINTS = 6
MIN_VISIBLE_POSES = 24  # Of the 48 sampled poses.
TOP_K = 3
RESULT_TTL_SECONDS = 10.0
# A notifying label must also lead the runner-up by this much.
ACTION_ALERT_MARGIN = 0.1

# Official MMAction2 v1.1.0 checkpoint; OpenMMLab names it with this hash's first 8 digits.
CHECKPOINT_SHA256 = "38db104be0139bc2d57d662031de2e59eaa5302b6d33548628de1bf4af2a0f9d"
LABELS_SHA256 = "4b6fc7042fd3a58e15eb70b8d021e2b6c9b2ca2ca996df2b7e98434189b7f0b5"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_history(history, now):
    """48 poses nearest uniform timestamps over the latest ~4 s of one track's history.

    history holds (monotonic time, pose) pairs. Returns None until there are at least
    12 observations spanning 3.5 s; the camera need not deliver 48 distinct frames.
    """
    recent = [(t, pose) for t, pose in history if t >= now - WINDOW_SECONDS]
    if len(recent) < MIN_OBSERVATIONS or recent[-1][0] - recent[0][0] < MIN_SPAN_SECONDS:
        return None
    times = np.array([t for t, _ in recent])
    targets = np.linspace(times[0], times[-1], CLIP_LEN)
    return [recent[int(np.abs(times - target).argmin())][1] for target in targets]


def visible_poses(poses):
    """How many poses show enough confident joints to count toward classification."""
    return sum(
        sum(k.score >= MIN_JOINT_SCORE for k in pose.keypoints) >= MIN_VISIBLE_JOINTS
        for pose in poses
    )


def arm_visible_poses(poses):
    """Diagnostic only: frames with both shoulders, elbows and wrists observable.

    This is not a clapping detector or an extra gate for other NTU60 actions.
    """
    return sum(
        all(pose.keypoints[j].score >= MIN_JOINT_SCORE for j in range(5, 11)) for pose in poses
    )


def build_annotation(poses, shape):
    """MMAction2 pose annotation for one person, or None when too little is visible."""
    if len(poses) != CLIP_LEN:
        raise ValueError(f"PoseC3D expects {CLIP_LEN} sampled poses")
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("PoseC3D expects positive image height and width")
    if len({pose.track_id for pose in poses}) != 1:
        raise ValueError("PoseC3D input must come from a single track")
    keypoint = np.array([[[k.x, k.y] for k in pose.keypoints] for pose in poses], np.float32)
    score = np.array([[k.score for k in pose.keypoints] for pose in poses], np.float32)
    if keypoint.shape != (len(poses), 17, 2):
        raise ValueError("PoseC3D expects COCO17 keypoints")
    if not (np.isfinite(keypoint).all() and np.isfinite(score).all()):
        raise ValueError("PoseC3D input has nonfinite keypoints")
    missing = score < MIN_JOINT_SCORE
    # PoseCompact computes its crop from nonzero x/y, without consulting scores.
    # Masking just scores lets unreliable joints distort the entire heatmap crop.
    keypoint[missing] = 0
    score[missing] = 0
    if ((score > 0).sum(axis=1) >= MIN_VISIBLE_JOINTS).sum() < MIN_VISIBLE_POSES:
        return None
    height, width = shape
    return dict(
        frame_dir="",
        total_frames=len(poses),
        img_shape=(height, width),
        original_shape=(height, width),
        keypoint=keypoint[None],  # [person, time, joint, x/y]
        keypoint_score=score[None],  # [person, time, joint]
        label=-1,
        start_index=0,
        modality="Pose",
    )


def scores_of(result):
    """Class scores from an MMAction2 1.1.0 (pred_scores.item) or 1.2+ (pred_score) sample."""
    values = result.pred_scores.item if hasattr(result, "pred_scores") else result.pred_score
    return values.detach().cpu().numpy() if hasattr(values, "detach") else np.asarray(values)


def top_labels(values, labels, k=TOP_K, exclude=()):
    values = np.asarray(values)
    if values.shape != (len(labels),) or not np.isfinite(values).all():
        raise RuntimeError("PoseC3D returned invalid classification scores")
    hidden = set(exclude)
    # Hidden labels are removed before ranking; scores stay the model's own (not renormalized).
    ranked = [i for i in np.argsort(values)[::-1] if labels[i] not in hidden]
    return [{"label": labels[i], "score": round(float(values[i]), 4)} for i in ranked[:k]]


def verified_paths(settings):
    """Asset paths after checking them against the setup report; raises when gated."""
    names = ("config", "checkpoint", "labels", "verification")
    raw = [
        settings.posec3d_config_path,
        settings.posec3d_checkpoint_path,
        settings.posec3d_label_map_path,
        settings.posec3d_verification_path,
    ]
    if not all(raw):
        raise RuntimeError("PoseC3D gated: run backend/scripts/setup_posec3d.py first")
    paths = dict(zip(names, (settings.resolved(Path(p)) for p in raw)))
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"PoseC3D gated: missing {', '.join(missing)}")
    report = json.loads(paths["verification"].read_text())
    for name in ("config", "checkpoint", "labels"):
        if file_sha256(paths[name]) != report.get(f"{name}_sha256"):
            raise RuntimeError(f"PoseC3D verification hash mismatch: {name}")
    if report["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise RuntimeError("PoseC3D checkpoint is not the official NTU60 keypoint model")
    if report["labels_sha256"] != LABELS_SHA256:
        raise RuntimeError("PoseC3D label map is not the official NTU60 order")
    if not (report.get("official_sample_passed") and report.get("per_person_passed")):
        raise RuntimeError("PoseC3D gated: official sample and per-person checks must pass")
    return paths, report


def load_recognizer(config, checkpoint, device):
    """Build from config and load weights strictly, refusing pickled code in the checkpoint."""
    import torch
    from mmaction.apis import init_recognizer

    model = init_recognizer(str(config), None, device=device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state), strict=True)
    return model


class PoseC3DAdapter:
    """Raw experimental scores; the worker applies the notification rules."""

    def __init__(self, settings, device):
        paths, self.report = verified_paths(settings)
        self.device = device
        self.model = load_recognizer(paths["config"], paths["checkpoint"], device)
        self.labels = paths["labels"].read_text().splitlines()
        if len(self.labels) != self.model.cfg.model.cls_head.num_classes:
            raise RuntimeError("PoseC3D label map does not match checkpoint class count")

    def predict(self, poses, shape, k=TOP_K):
        """Top-k NTU60 labels (all with k=None) for one track's sampled poses; [] when too
        little is visible."""
        from mmaction.apis import inference_recognizer

        annotation = build_annotation(poses, shape)
        if annotation is None:
            return []
        return top_labels(scores_of(inference_recognizer(self.model, annotation)), self.labels, k=k)
