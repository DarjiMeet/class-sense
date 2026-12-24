from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.models import (
    IDENTITY_UNSEEN_HOLD_SECONDS,
    IdentityConsensus,
    PoseC3DAdapter,
    associate_faces,
    decode_image,
    match_face,
    select_device,
)
from app.settings import Settings
from tests.test_activity import skeleton


def fake_torch(available):
    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: available,
            get_device_properties=lambda _: SimpleNamespace(
                name="Test GPU", total_memory=8 * 1024**3
            ),
        ),
        version=SimpleNamespace(cuda="12.4"),
        __version__="test",
    )


def test_auto_uses_gpu_and_cpu_fallback():
    assert select_device("auto", fake_torch(True))[0] == "cuda:0"
    assert select_device("auto", fake_torch(False))[0] == "cpu"
    assert select_device("cpu", fake_torch(True))[0] == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        select_device("cuda", fake_torch(False))


def test_real_image_signatures_and_dimensions():
    with pytest.raises(ValueError):
        decode_image(b"not an image")
    out = BytesIO()
    Image.new("RGB", (640, 360)).save(out, format="JPEG")
    assert decode_image(out.getvalue(), frame=True).shape == (360, 640, 3)
    out = BytesIO()
    Image.new("RGB", (640, 360)).save(out, format="PNG")
    with pytest.raises(ValueError, match="JPEG"):
        decode_image(out.getvalue(), frame=True)
    with pytest.raises(ValueError, match="size"):
        decode_image(b"a" * 1_000_001, frame=True)


def test_ambiguous_body_association_is_rejected():
    pose = skeleton()
    pose.keypoints[0].score = 0
    face = SimpleNamespace(bbox=[60, 20, 120, 65])
    assert associate_faces([pose], [face]) == {1: face}
    second = pose.model_copy(update={"track_id": 2})
    assert associate_faces([pose, second], [face]) == {}
    assert associate_faces([pose], [face, face]) == {}


def test_face_goes_to_its_own_nose_not_a_background_box_containing_it():
    me = skeleton()
    me.keypoints[0].x, me.keypoints[0].y, me.keypoints[0].score = 90, 40, 0.9
    face = SimpleNamespace(bbox=[60, 20, 120, 65])
    behind = skeleton().model_copy(update={"track_id": 2})
    behind.keypoints = [k.model_copy() for k in me.keypoints]
    behind.keypoints[0].score = 0  # Facing away: no nose to vouch for this face.
    assert associate_faces([me, behind], [face]) == {1: face}


def test_matching_requires_threshold_and_ambiguity_margin():
    v = np.array([1.0, 0.0])
    gallery = [("a", "A", v), ("b", "B", np.array([0.0, 1.0]))]
    assert match_face(v, gallery, None) is None
    assert match_face(v, gallery, 0.7) == ("a", "A")
    assert match_face(v, [("a", "A", v), ("b", "B", v)], 0.7) is None


def test_identity_consensus_unknown_and_expiry():
    consensus = IdentityConsensus()
    assert consensus.observe(("a", "A"), 1) is None
    assert consensus.observe(("a", "A"), 2) is None
    assert consensus.observe(("a", "A"), 3) == ("a", "A")
    # No usable face (e.g. head down) keeps the verified name, but not forever.
    assert consensus.current(60) == ("a", "A")
    assert consensus.current(3 + IDENTITY_UNSEEN_HOLD_SECONDS) is None
    # A different enrolled person hides it immediately.
    assert consensus.observe(("b", "B"), 3.5) is None
    assert consensus.observe(None, 4) is None


def test_identity_survives_one_unmatched_face_but_not_two():
    consensus = IdentityConsensus()
    for t in (1, 2, 3):
        consensus.observe(("a", "A"), t)
    assert consensus.observe(None, 4.5) == ("a", "A")
    assert consensus.observe(("a", "A"), 6) == ("a", "A")
    assert consensus.observe(None, 7.5) == ("a", "A")
    assert consensus.observe(None, 9) is None


def test_posec3d_refuses_unverified_checkpoint():
    with pytest.raises(RuntimeError, match="gated"):
        PoseC3DAdapter(Settings(_env_file=None), "cpu")


def test_face_enrollment_rejects_no_multiple_small_and_blurry_faces():
    from app.models import FaceRecognizer

    adapter = FaceRecognizer.__new__(FaceRecognizer)
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    adapter.faces = lambda _: []
    with pytest.raises(ValueError, match="exactly one"):
        adapter.enrollment(image)
    face = SimpleNamespace(bbox=[20, 20, 40, 40], det_score=0.95)
    adapter.faces = lambda _: [face, face]
    with pytest.raises(ValueError, match="exactly one"):
        adapter.enrollment(image)
    adapter.faces = lambda _: [face]
    with pytest.raises(ValueError, match="too small"):
        adapter.enrollment(image)
    face.bbox = [20, 20, 160, 160]
    with pytest.raises(ValueError, match="blurry"):
        adapter.enrollment(image)
    # A small face in the background does not block the main one, which is then judged.
    background = SimpleNamespace(bbox=[170, 10, 195, 35], det_score=0.9)
    adapter.faces = lambda _: [background, face]
    with pytest.raises(ValueError, match="blurry"):
        adapter.enrollment(image)
    # Two faces of similar size: unclear who is being enrolled.
    rival = SimpleNamespace(bbox=[60, 30, 160, 130], det_score=0.9)
    adapter.faces = lambda _: [face, rival]
    with pytest.raises(ValueError, match="exactly one main face"):
        adapter.enrollment(image)


def test_best_face_match_reports_its_similarity():
    from app.models import best_face_match

    gallery = [("m", "Meet", np.array([1.0, 0.0])), ("r", "Rohan", np.array([0.0, 1.0]))]
    assert best_face_match(np.array([0.6, 0.8]), gallery, 0.45) == (("r", "Rohan"), 0.8)
    # An unenrolled face that scored Meet 0.35, Rohan 0.25 on real footage: no one.
    assert best_face_match(np.array([0.35, 0.25]), gallery, 0.45) == (None, 0.35)


def test_one_enrolled_person_is_one_track():
    import asyncio

    from app.models import IdentityConsensus
    from app.worker import CameraSession, one_name_per_person

    session = CameraSession("ids", "camera", "live", 8, asyncio.Queue(2))
    meet = ("m", "Meet")

    def named(track, score=None):
        state = session.identities[track] = IdentityConsensus()
        if score is None:
            state.assign(meet, 10)  # Named by body appearance.
        else:
            for t in (8, 9, 10):
                state.observe(meet, t, score)
        return SimpleNamespace(track_id=track)

    # A stranger at 0.35 next to the real Meet at 0.69, and a body-only match.
    poses = [named(1, 0.35), named(2, 0.69), named(3)]
    one_name_per_person(session, poses, 10)
    assert session.identities[2].current(10) == meet
    assert session.identities[1].current(10) is None
    assert session.identities[3].current(10) is None
