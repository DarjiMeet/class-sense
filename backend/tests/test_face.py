import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app.face import (
    ARCFACE_TEMPLATE,
    FaceRecognizer,
    SCRFDDetector,
    alignment_matrix,
    create_recognition_session,
    normalize_embedding,
)
from app.models import match_face
from app.settings import Settings


def test_alignment_recovers_rotation_scale_and_translation():
    angle = 0.3
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    landmarks = (ARCFACE_TEMPLATE @ rotation.T) * 2.3 + [80, 20]
    matrix = alignment_matrix(landmarks)
    aligned = np.column_stack([landmarks, np.ones(5)]) @ matrix.T
    np.testing.assert_allclose(aligned, ARCFACE_TEMPLATE, atol=1e-6)
    assert np.linalg.det(matrix[:, :2]) > 0


@pytest.mark.parametrize("landmarks", [np.zeros((5, 2)), np.full((5, 2), np.nan), np.zeros((4, 2))])
def test_invalid_landmarks_are_rejected(landmarks):
    with pytest.raises(ValueError):
        alignment_matrix(landmarks)


@pytest.mark.parametrize("vector", [np.zeros(512), np.ones(128), np.full(512, np.nan)])
def test_invalid_embeddings_cannot_match(vector):
    with pytest.raises(ValueError):
        normalize_embedding(vector)
    assert match_face(None, [("a", "A", np.ones(512))], 0.5) is None


def test_auraface_receives_rgb_normalized_nchw_and_returns_unit_vector():
    pytest.importorskip("cv2")
    adapter = FaceRecognizer.__new__(FaceRecognizer)
    adapter.input_name, adapter.output_name = "data", "embedding"
    adapter.session = Mock()
    adapter.session.run.return_value = [np.ones((1, 512), dtype=np.float32)]
    crop = np.empty((112, 112, 3), dtype=np.uint8)
    crop[:] = [0, 127, 255]  # BGR
    vector = adapter.embedding(crop)
    blob = adapter.session.run.call_args.args[1]["data"]
    assert blob.shape == (1, 3, 112, 112) and blob.dtype == np.float32
    np.testing.assert_allclose(blob[0, :, 0, 0], [1, -0.5 / 127.5, -1], atol=1e-7)
    assert vector.shape == (512,) and np.linalg.norm(vector) == pytest.approx(1)


def test_yunet_rescales_boxes_and_landmarks_before_alignment():
    pytest.importorskip("cv2")
    adapter = FaceRecognizer.__new__(FaceRecognizer)
    adapter.input_limit, adapter.score_threshold = 640, 0.8
    row = np.concatenate([[10, 20, 100, 120], ARCFACE_TEMPLATE.flatten(), [0.95]])
    adapter.detector = Mock()
    adapter.detector.detect.return_value = (None, np.array([row]))
    adapter.embedding = Mock(return_value=normalize_embedding(np.ones(512)))
    faces = adapter.faces(np.zeros((720, 1280, 3), dtype=np.uint8))
    adapter.detector.setInputSize.assert_called_once_with((640, 360))
    assert len(faces) == 1
    np.testing.assert_allclose(faces[0].bbox, [20, 40, 220, 280])
    np.testing.assert_allclose(faces[0].kps, ARCFACE_TEMPLATE * 2)
    assert adapter.embedding.call_args.args[0].shape == (112, 112, 3)

    row[4:14] = 0
    adapter.detector.detect.return_value = (None, np.array([row]))
    adapter.embedding.reset_mock()
    faces = adapter.faces(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert len(faces) == 1 and faces[0].normed_embedding is None
    adapter.embedding.assert_not_called()

    row[4:14] = ARCFACE_TEMPLATE.flatten()
    adapter.detector.detect.return_value = (None, np.array([row]))
    faces = adapter.faces(np.zeros((720, 1280, 3), dtype=np.uint8), embed=False)
    np.testing.assert_allclose(faces[0].bbox, [20, 40, 220, 280])
    assert faces[0].normed_embedding is None
    adapter.embedding.assert_not_called()


def fake_ort(available, loaded=None, fail_cuda=False):
    def session(path, sess_options, providers):
        if fail_cuda and providers[0] == "CUDAExecutionProvider":
            raise RuntimeError("missing CUDA library")
        return SimpleNamespace(get_providers=lambda: loaded or providers, disable_fallback=Mock())

    return SimpleNamespace(
        get_available_providers=lambda: available,
        SessionOptions=SimpleNamespace,
        InferenceSession=Mock(side_effect=session),
    )


def test_auto_gpu_and_explicit_cpu_provider_selection():
    ort = fake_ort(["CUDAExecutionProvider", "CPUExecutionProvider"])
    session, provider, fallback = create_recognition_session(ort, "model.onnx", "cuda:0", True)
    assert provider == "CUDAExecutionProvider" and fallback is None
    session.disable_fallback.assert_called_once()
    assert create_recognition_session(ort, "model.onnx", "cpu", False)[1] == "CPUExecutionProvider"


@pytest.mark.parametrize("failure", ["unavailable", "load_error", "silent_fallback"])
def test_cuda_failures_fall_back_only_in_auto_mode(failure):
    available = ["CPUExecutionProvider"] if failure == "unavailable" else ["CUDAExecutionProvider"]
    loaded = ["CPUExecutionProvider"] if failure == "silent_fallback" else None
    ort = fake_ort(available, loaded, failure == "load_error")
    _, provider, reason = create_recognition_session(ort, "model.onnx", "cuda:0", True)
    assert provider == "CPUExecutionProvider" and reason
    with pytest.raises(RuntimeError):
        create_recognition_session(ort, "model.onnx", "cuda:0", False)


def test_missing_weights_fail_with_actionable_message(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    with pytest.raises(RuntimeError, match="YuNet model missing"):
        FaceRecognizer(Settings(_env_file=None, yunet_model_path=tmp_path / "missing.onnx"), "cpu")


@pytest.mark.parametrize("mode", ["auto", "cuda"])
def test_cuda_warmup_failure_is_reported_and_auto_retries_cpu(tmp_path, monkeypatch, mode):
    import sys

    cv2 = pytest.importorskip("cv2")
    detector = Mock(detect=Mock(return_value=(None, None)))  # YuNet: no faces
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *args: detector))
    ort = fake_ort(["CUDAExecutionProvider", "CPUExecutionProvider"])
    construct = ort.InferenceSession.side_effect

    def session(*args, **kwargs):
        result = construct(*args, **kwargs)
        result.get_inputs = lambda: [
            SimpleNamespace(name="data", type="tensor(float)", shape=[1, 3, 112, 112])
        ]
        result.get_outputs = lambda: [SimpleNamespace(name="embedding", shape=[1, 512])]
        return result

    ort.InferenceSession.side_effect = session
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    def embedding(self, image):
        if self.session.get_providers()[0] == "CUDAExecutionProvider":
            raise RuntimeError("CUDA warmup failed")
        return normalize_embedding(np.ones(512))

    monkeypatch.setattr(FaceRecognizer, "embedding", embedding)
    weights = tmp_path / "weights.onnx"
    weights.write_bytes(b"test weights")
    settings = Settings(
        _env_file=None, model_device=mode, yunet_model_path=weights, auraface_model_path=weights
    )
    if mode == "cuda":
        with pytest.raises(RuntimeError, match="CUDA warmup failed"):
            FaceRecognizer(settings, "cuda:0")
    else:
        adapter = FaceRecognizer(settings, "cuda:0")
        assert adapter.runtime_status["recognizer_device"] == "cpu"
        assert adapter.runtime_status["fallback_reason"] == "CUDA inference warmup failed"
        assert adapter.model_id.startswith("auraface:")
        assert adapter.legacy_model_ids[0].startswith("yunet-auraface:")


def test_weights_hash_is_cached_until_the_file_changes(tmp_path):
    import hashlib
    import os

    from app.face import weights_sha256

    weights, cache = tmp_path / "model.onnx", tmp_path / "data" / "model-hashes.json"
    weights.write_bytes(b"first")
    assert weights_sha256(weights, cache) == hashlib.sha256(b"first").hexdigest()
    # A cache hit never re-reads the file.
    entry = json.loads(cache.read_text())
    entry[str(weights.resolve())]["sha256"] = "cached"
    cache.write_text(json.dumps(entry))
    assert weights_sha256(weights, cache) == "cached"
    weights.write_bytes(b"second!")
    os.utime(weights, ns=(1, 1))
    assert weights_sha256(weights, cache) == hashlib.sha256(b"second!").hexdigest()
    cache.write_text("not json")
    assert weights_sha256(weights, cache) == hashlib.sha256(b"second!").hexdigest()


def scrfd_session(size, hits):
    """Fake SCRFD outputs: hits maps (stride, flat anchor index) to (score, box distances)."""
    outputs = []
    for channels in (1, 4, 10):
        for stride in (8, 16, 32):
            out = np.zeros(((size // stride) ** 2 * 2, channels), dtype=np.float32)
            for (hit_stride, index), (score, distances) in hits.items():
                if hit_stride == stride:
                    out[index] = score if channels == 1 else distances if channels == 4 else 0
            outputs.append(out)
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input.1", shape=[1, 3, "?", "?"])]
    session.get_outputs.return_value = [SimpleNamespace()] * 9
    session.run.return_value = outputs[::-1]  # Decoding must not depend on output order.
    return session


def test_scrfd_decodes_anchor_distances_into_image_pixels():
    pytest.importorskip("cv2")
    # Stride 8, cell x=2 y=3, first anchor: centre (16, 24), box 8px each way.
    session = scrfd_session(64, {(8, (3 * 8 + 2) * 2): (0.9, [1, 1, 1, 1])})
    detector = SCRFDDetector(session, 64, threshold=0.5)
    [(box, points, score)] = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    np.testing.assert_allclose(box, [8, 16, 24, 32])
    np.testing.assert_allclose(points, [[16, 24]] * 5)  # Zero landmark offsets sit at the centre.
    assert score == pytest.approx(0.9)
    # A 128x64 frame is letterboxed at half scale, so coordinates double.
    [(box, _, _)] = detector.detect(np.zeros((128, 64, 3), dtype=np.uint8))
    np.testing.assert_allclose(box, [16, 32, 48, 64])
    blob = session.run.call_args.args[1]["input.1"]
    assert blob.shape == (1, 3, 64, 64)
    np.testing.assert_allclose(blob[0, :, 0, 0], -127.5 / 128)


def test_scrfd_threshold_and_overlap_suppression():
    pytest.importorskip("cv2")
    hits = {
        (8, (3 * 8 + 2) * 2): (0.9, [1, 1, 1, 1]),
        (8, (3 * 8 + 2) * 2 + 1): (0.8, [1, 1, 1, 1]),  # Same place, second anchor: suppressed.
        (16, (1 * 4 + 1) * 2): (0.3, [1, 1, 1, 1]),  # Below threshold.
    }
    detector = SCRFDDetector(scrfd_session(64, hits), 64, threshold=0.5)
    assert [
        round(score, 2) for _, _, score in detector.detect(np.zeros((64, 64, 3), np.uint8))
    ] == [0.9]


def test_scrfd_detects_at_a_smaller_size_when_asked():
    pytest.importorskip("cv2")
    # The model was configured for 64 px; a 32 px call must decode with 32 px geometry.
    session = scrfd_session(32, {(8, (1 * 4 + 1) * 2): (0.9, [1, 1, 1, 1])})
    detector = SCRFDDetector(session, 64, threshold=0.5)
    [(box, _, _)] = detector.detect(np.zeros((64, 64, 3), dtype=np.uint8), size=32)
    # Cell (1, 1) at stride 8 is centred at (8, 8) in the 32 px input: twice that in the image.
    np.testing.assert_allclose(box, [0, 0, 32, 32])
    assert session.run.call_args.args[1]["input.1"].shape == (1, 3, 32, 32)
