import json
from types import SimpleNamespace

import numpy as np
import pytest

import app.posec3d as posec3d
from app.posec3d import (
    PoseC3DAdapter,
    build_annotation,
    file_sha256,
    sample_history,
    top_labels,
    verified_paths,
)
from app.schemas import Keypoint, PoseTrackObservation
from app.settings import ROOT, Settings


def pose(track=1, x=100.0, score=0.9, t=0.0):
    joints = [Keypoint(x=x + i, y=50.0 + i + t, score=score) for i in range(17)]
    return PoseTrackObservation(
        track_id=track, bbox_xyxy=(0, 0, 200, 300), keypoints=joints, bbox_score=0.9
    )


def test_history_waits_for_twelve_observations_spanning_three_and_a_half_seconds():
    short = [(t / 10, pose()) for t in range(30)]  # 30 poses but only 2.9 s.
    assert sample_history(short, now=2.9) is None
    sparse = [(t, pose()) for t in (0, 1, 2, 3, 3.6)]  # Spans 3.6 s with only 5 poses.
    assert sample_history(sparse, now=3.6) is None
    history = [(i * 0.3, pose(t=i)) for i in range(20)]  # 0 to 5.7 s, every 0.3 s.
    sampled = sample_history(history, now=5.7)
    assert len(sampled) == 48
    # Only the latest ~4 s are used; samples are the observations nearest uniform times.
    assert sampled[0].keypoints[0].y == pytest.approx(50 + 6)  # t=1.8, first within 4 s.
    assert sampled[-1].keypoints[0].y == pytest.approx(50 + 19)


def test_annotation_geometry_preserves_frame_size_and_masks_weak_joints():
    poses = [pose(score=0.9) for _ in range(48)]
    for p in poses:
        p.keypoints[0].score = 0.2
    annotation = build_annotation(poses, (360, 640))
    assert annotation["keypoint"].shape == (1, 48, 17, 2)
    assert annotation["keypoint_score"].shape == (1, 48, 17)
    assert annotation["img_shape"] == annotation["original_shape"] == (360, 640)
    assert annotation["total_frames"] == 48 and annotation["modality"] == "Pose"
    assert (annotation["keypoint_score"][0, :, 0] == 0).all()  # Below 0.3: masked.
    assert annotation["keypoint"][0, 0, 3].tolist() == [103, 53]  # Pixels, not normalized.


def test_one_track_per_annotation_and_finite_input_only():
    with pytest.raises(ValueError, match="single track"):
        build_annotation([pose(track=1)] * 24 + [pose(track=2)] * 24, (360, 640))
    bad = [pose() for _ in range(48)]
    bad[5].keypoints[2].x = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        build_annotation(bad, (360, 640))


def test_too_little_visible_body_skips_classification():
    poses = [pose() for _ in range(48)]
    for p in poses[:25]:  # 25 of 48 poses with only five confident joints.
        for k in p.keypoints[5:]:
            k.score = 0.1
    assert build_annotation(poses, (360, 640)) is None
    assert build_annotation(poses[1:] + poses[:1], (360, 640)) is None
    for k in poses[0].keypoints:
        k.score = 0.9  # Now exactly 24 poses have six or more visible joints.
    assert build_annotation(poses, (360, 640)) is not None


def gated_settings(tmp_path, report, **files):
    paths = {}
    for name in ("config", "checkpoint", "labels"):
        paths[name] = tmp_path / name
        paths[name].write_bytes(files.get(name, name.encode()))
    verification = tmp_path / "verification.json"
    verification.write_text(json.dumps(report(paths)))
    return Settings(
        _env_file=None,
        posec3d_config_path=str(paths["config"]),
        posec3d_checkpoint_path=str(paths["checkpoint"]),
        posec3d_label_map_path=str(paths["labels"]),
        posec3d_verification_path=str(verification),
    )


def passing(paths):
    return {f"{n}_sha256": file_sha256(p) for n, p in paths.items()} | {
        "official_sample_passed": True,
        "per_person_passed": True,
    }


def test_startup_gate(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="gated"):
        verified_paths(Settings(_env_file=None))
    settings = gated_settings(tmp_path, passing)
    # A self-consistent report still cannot bless an unofficial checkpoint.
    with pytest.raises(RuntimeError, match="not the official"):
        verified_paths(settings)
    monkeypatch.setattr(posec3d, "CHECKPOINT_SHA256", file_sha256(tmp_path / "checkpoint"))
    monkeypatch.setattr(posec3d, "LABELS_SHA256", file_sha256(tmp_path / "labels"))
    paths, report = verified_paths(settings)
    assert paths["config"] == tmp_path / "config" and report["per_person_passed"]
    (tmp_path / "config").write_text("edited")
    with pytest.raises(RuntimeError, match="hash mismatch: config"):
        verified_paths(settings)
    failing = gated_settings(tmp_path, lambda p: passing(p) | {"per_person_passed": False})
    with pytest.raises(RuntimeError, match="must pass"):
        verified_paths(failing)


def test_predict_returns_top_three_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    apis = pytest.importorskip("mmaction.apis")
    scores = torch.tensor([0.1, 0.5, 0.05, 0.3, 0.05])
    calls = []

    def fake_inference(model, annotation):
        calls.append(annotation)
        return SimpleNamespace(pred_scores=SimpleNamespace(item=scores))

    monkeypatch.setattr(apis, "inference_recognizer", fake_inference)
    adapter = PoseC3DAdapter.__new__(PoseC3DAdapter)
    adapter.model, adapter.labels = object(), ["a", "b", "c", "d", "e"]
    top = adapter.predict([pose() for _ in range(48)], (360, 640))
    assert [t["label"] for t in top] == ["b", "d", "a"]
    assert top[0]["score"] == pytest.approx(0.5)
    hidden = [pose(score=0.1) for _ in range(48)]
    assert adapter.predict(hidden, (360, 640)) == [] and len(calls) == 1


def test_top_labels_handles_mmaction_1_2_scores():
    assert top_labels(np.array([0.2, 0.7, 0.1]), ["x", "y", "z"], k=2) == [
        {"label": "y", "score": 0.7},
        {"label": "x", "score": 0.2},
    ]
    sample = SimpleNamespace(pred_score=np.array([0.3, 0.7]))
    assert posec3d.scores_of(sample).tolist() == [0.3, 0.7]


def test_verified_official_model_runs_end_to_end():
    pytest.importorskip("mmaction")
    assets = ROOT / "backend/models/posec3d"
    if not (assets / "verification.json").is_file():
        pytest.skip("Run scripts/setup_posec3d.py to install and verify PoseC3D")
    settings = Settings(
        _env_file=None,
        posec3d_config_path=str(assets / "live_ntu60.py"),
        posec3d_checkpoint_path=str(assets / "ntu60.pth"),
        posec3d_label_map_path=str(assets / "label_map_ntu60.txt"),
        posec3d_verification_path=str(assets / "verification.json"),
    )
    adapter = PoseC3DAdapter(settings, "cpu")
    assert len(adapter.labels) == 60
    walking = [pose(x=100 + 3 * i, t=i % 4) for i in range(48)]
    top = adapter.predict(walking, (360, 640))
    assert len(top) == 3 and all(t["label"] in adapter.labels for t in top)
    assert sum(t["score"] for t in top) <= 1.0001


def test_hidden_labels_are_removed_before_ranking():
    values = np.array([0.5, 0.3, 0.15, 0.05])
    labels = ["taking a selfie", "pointing to something with finger", "clapping", "salute"]
    top = top_labels(values, labels, exclude=["taking a selfie"])
    assert [t["label"] for t in top] == ["pointing to something with finger", "clapping", "salute"]
    assert top[0]["score"] == 0.3  # The model's own score, not renormalized.
