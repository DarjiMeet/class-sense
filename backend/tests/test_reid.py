from unittest.mock import Mock

import numpy as np
import pytest

from app.reid import AppearanceMemory, BodyEmbedder
from app.settings import Settings


def unit(*values):
    vector = np.array(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def test_yolo26_reid_model_contract():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    settings = Settings(_env_file=None)
    if not settings.reid_model_path.is_file():
        pytest.skip("yolo26n-reid.onnx not present")
    embedder = BodyEmbedder(settings, "cpu")
    assert embedder.size == (448, 448)  # Dynamic export: the trained input size.
    image = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    vectors = embedder.embed(image, [(10, 10, 210, 350), (500, 100, 510, 110), (-50, -5, 90, 200)])
    assert vectors[0].shape == (512,) and np.linalg.norm(vectors[0]) == pytest.approx(1, abs=1e-5)
    assert vectors[1] is None  # Too small to describe a body.
    assert vectors[2] is not None  # Boxes past the frame edge are clipped, not rejected.


def test_embedder_preprocesses_like_ultralytics_tracker():
    pytest.importorskip("cv2")
    embedder = BodyEmbedder.__new__(BodyEmbedder)
    embedder.size, embedder.input_name = (64, 32), "images"
    embedder.session = Mock()
    embedder.session.run.return_value = [np.array([[3.0, 4.0]], dtype=np.float32)]
    image = np.empty((100, 60, 3), dtype=np.uint8)
    image[:] = [0, 128, 255]  # BGR
    [vector] = embedder.embed(image, [(0, 0, 60, 100)])
    blob = embedder.session.run.call_args.args[1]["images"]
    assert blob.shape == (1, 3, 64, 32) and blob.dtype == np.float32
    # RGB order, scaled to 0-1, no mean/std normalization.
    np.testing.assert_allclose(blob[0, :, 0, 0], [1, 128 / 255, 0], atol=1e-6)
    np.testing.assert_allclose(vector, [0.6, 0.8])


def test_appearance_memory_needs_threshold_and_margin():
    memory = AppearanceMemory()
    me, other = ("p1", "Dishan"), ("p2", "Asha")
    memory.learn(me, unit(1, 0, 0))
    memory.learn(other, unit(0, 1, 0))
    assert memory.match(unit(1, 0.1, 0), 0.6) == (me, pytest.approx(0.995, abs=1e-3))
    identity, score = memory.match(unit(1, 1, 0), 0.6)
    assert identity is None and score == pytest.approx(0.707, abs=1e-3)  # Too close to call.
    assert memory.match(unit(0, 0, 1), 0.6)[0] is None
    assert memory.similarity("p1", unit(1, 0, 0)) == pytest.approx(1)
    assert memory.similarity("missing", unit(1, 0, 0)) is None
    memory.clear()
    assert memory.match(unit(1, 0, 0), 0.6) == (None, None)
