import time
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from app.activity import Phase
from app.db import Embedding
from app.main import create_app
from app.schemas import AlertConfig
from app.settings import Settings
from app.worker import CameraSession
from tests.test_activity import skeleton

ORIGIN = {"origin": "http://localhost:5173"}


@pytest.fixture
def client(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        assert client.post("/api/v1/auth/local", headers=ORIGIN).status_code == 200
        yield client


def create_session(client, mode="demo"):
    result = client.post("/api/v1/cameras/sessions", json={"mode": mode}, headers=ORIGIN)
    assert result.status_code == 201
    return result.json()["session_id"]


def test_auth_and_status(client):
    assert client.get("/health").json() == {"status": "ok"}
    status = client.get("/api/v1/system/status").json()
    assert status["device"] == "cpu"
    assert status["models"]["pose"]["state"] == "disabled"
    assert (
        client.get("/api/v1/people", headers={"origin": "https://evil.invalid"}).status_code == 401
    )
    client.cookies.clear()
    assert client.get("/api/v1/events").status_code == 401
    assert (
        client.post("/api/v1/auth/local", headers={"origin": "https://evil.invalid"}).status_code
        == 403
    )


def test_demo_events_delivered_and_persisted(client):
    session_id = create_session(client)
    with client.websocket_connect(f"/ws/events?session_id={session_id}", headers=ORIGIN) as ws:
        assert ws.receive_json()["type"] == "stream.status"
        result = client.post(f"/api/v1/cameras/sessions/{session_id}/demo", headers=ORIGIN)
        assert result.status_code == 200
        event = ws.receive_json()
        assert event["source"] == "demo" and event["demo"] is True
        assert event["event_id"] == result.json()["event_id"]
        assert client.get("/api/v1/events").json()[0]["event_id"] == event["event_id"]
    assert client.delete(f"/api/v1/cameras/sessions/{session_id}", headers=ORIGIN).status_code in {
        200,
        404,
    }
    assert client.delete("/api/v1/events", headers=ORIGIN).status_code == 200
    assert client.get("/api/v1/events").json() == []


def test_frame_transport_and_disconnect_cleanup(client):
    session_id = create_session(client, "live")
    out = BytesIO()
    Image.new("RGB", (320, 180)).save(out, format="JPEG")
    with client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as ws:
        ws.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        assert ws.receive_json()["type"] == "stream.ready"
        ws.send_bytes(out.getvalue())
        for _ in range(40):
            result = client.get("/api/v1/system/status").json()["sessions"][0]
            if result["processed"]:
                break
            time.sleep(0.025)
        assert result["processed"] == 1
        assert result["tracked"] == 0
    for _ in range(40):
        if not client.get("/api/v1/system/status").json()["sessions"]:
            break
        time.sleep(0.025)
    assert not client.get("/api/v1/system/status").json()["sessions"]


def test_oversized_frame_and_session_limits(client):
    session_id = create_session(client, "live")
    with client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as ws:
        ws.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        ws.receive_json()
        ws.send_bytes(b"a" * 1_000_001)
        with pytest.raises(Exception) as exc:
            ws.receive_json()
        assert exc.value.code == 1009


def test_invalid_frame_reported_without_inference(client):
    session_id = create_session(client, "live")
    with client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as ws:
        ws.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        ws.receive_json()
        ws.send_bytes(b"this is not jpeg")
        for _ in range(40):
            result = client.get("/api/v1/system/status").json()["sessions"][0]
            if result["invalid"]:
                break
            time.sleep(0.025)
        assert result["invalid"] == 1 and result["processed"] == 0
        assert result["error"]


def test_enrollment_rename_deletion_and_encryption(client):
    client.app.state.pipeline.face = SimpleNamespace(
        model_id="test-model", enrollment=lambda _: np.array([1, 0], dtype=np.float32)
    )
    out = BytesIO()
    Image.new("RGB", (200, 200)).save(out, format="PNG")
    upload = [("images", ("reference.png", out.getvalue(), "image/png"))]
    assert (
        client.post(
            "/api/v1/people", data={"name": "A", "consent": "false"}, files=upload, headers=ORIGIN
        ).status_code
        == 422
    )
    response = client.post(
        "/api/v1/people", data={"name": "A", "consent": "true"}, files=upload, headers=ORIGIN
    )
    assert response.status_code == 201
    person_id = response.json()["id"]
    assert "vector" not in response.text
    store = client.app.state.store
    # A different recognition model must not reuse old biometric embeddings.
    assert store.gallery("yunet-auraface:new-weights") == []
    assert len(store.gallery("test-model")) == 1
    with store.session() as db:
        assert db.scalar(select(Embedding)).vector != np.array([1, 0], dtype=np.float32).tobytes()
    assert (
        client.patch(
            f"/api/v1/people/{person_id}", json={"display_name": "B"}, headers=ORIGIN
        ).status_code
        == 200
    )
    assert client.get("/api/v1/people").json()[0]["display_name"] == "B"
    assert client.delete(f"/api/v1/people/{person_id}", headers=ORIGIN).status_code == 200
    assert client.get("/api/v1/people").json() == []
    with store.session() as db:
        assert db.scalar(select(Embedding)) is None


def test_more_reference_photos_can_be_added_later(client):
    pipeline = client.app.state.pipeline
    pipeline.face = SimpleNamespace(
        model_id="test-model", enrollment=lambda _: np.array([1, 0], dtype=np.float32)
    )
    out = BytesIO()
    Image.new("RGB", (200, 200)).save(out, format="PNG")

    def photos(count):
        return [("images", (f"r{i}.png", out.getvalue(), "image/png")) for i in range(count)]

    person_id = client.post(
        "/api/v1/people", data={"name": "A", "consent": "true"}, files=photos(5), headers=ORIGIN
    ).json()["id"]
    add = f"/api/v1/people/{person_id}/images"
    revision = pipeline.gallery_revision
    assert (
        client.post(add, data={"consent": "false"}, files=photos(1), headers=ORIGIN).status_code
        == 422
    )
    response = client.post(add, data={"consent": "true"}, files=photos(5), headers=ORIGIN)
    assert response.status_code == 200
    assert response.json()["reference_count"] == 10
    assert len(client.app.state.store.gallery("test-model")) == 10
    assert pipeline.gallery_revision == revision + 1  # Live recognition reloads the gallery.
    for _ in range(2):
        client.post(add, data={"consent": "true"}, files=photos(5), headers=ORIGIN)
    full = client.post(add, data={"consent": "true"}, files=photos(1), headers=ORIGIN)
    assert full.status_code == 422 and "at most 0 more" in full.json()["detail"]
    assert client.get("/api/v1/people").json()[0]["reference_count"] == 20
    missing = client.post(
        "/api/v1/people/nobody/images", data={"consent": "true"}, files=photos(1), headers=ORIGIN
    )
    assert missing.status_code == 404
    # Embeddings from another recognition model would never match theirs.
    other = client.post(
        "/api/v1/people", data={"name": "B", "consent": "true"}, files=photos(1), headers=ORIGIN
    ).json()["id"]
    pipeline.face.model_id = "other-model"
    changed = client.post(
        f"/api/v1/people/{other}/images", data={"consent": "true"}, files=photos(1), headers=ORIGIN
    )
    assert changed.status_code == 409


def test_unavailable_enrollment_is_explicit(client):
    result = client.post(
        "/api/v1/people",
        data={"name": "A", "consent": "true"},
        files={"images": ("a.jpg", b"bad", "image/jpeg")},
        headers=ORIGIN,
    )
    assert result.status_code == 503


def test_alert_settings_validate_and_persist(client):
    assert (
        client.put(
            "/api/v1/alerts/config", json={"confirm_seconds": -1}, headers=ORIGIN
        ).status_code
        == 422
    )
    assert (
        client.put(
            "/api/v1/alerts/config", json={"confirm_seconds": 1.5}, headers=ORIGIN
        ).status_code
        == 200
    )
    assert client.get("/api/v1/alerts/config").json()["confirm_seconds"] == 1.5


def test_worker_rules_use_real_pose_contract(client):
    import asyncio

    pipeline = client.app.state.pipeline
    pose = skeleton()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    session = CameraSession("test", "camera", "live", 8, asyncio.Queue(2))
    out = BytesIO()
    Image.new("RGB", (320, 180)).save(out, format="JPEG")
    packet = (out.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    session.states.states["1:1"].since -= 1
    events = pipeline.process(session, packet)
    assert len(events) == 1 and events[0]["person_name"] == "Unknown person"
    assert not events[0]["demo"]
    assert pipeline.process(session, packet) == []
    assert len(client.get("/api/v1/events").json()) == 1


def test_track_id_reuse_has_new_dedupe_generation(client):
    import asyncio

    pipeline = client.app.state.pipeline
    pose = skeleton()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    session = CameraSession("reused", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    pipeline.process(session, packet)
    session.states.states["1:1"].since -= 1
    assert len(pipeline.process(session, packet)) == 1
    session.last_seen[1] -= 6
    pipeline.process(session, packet)
    assert session.generations[1] == 2
    session.states.states["1:2"].since -= 1
    assert len(pipeline.process(session, packet)) == 1
    assert len(client.get("/api/v1/events").json()) == 2


def test_worker_reports_face_boxes_every_frame_with_verified_names(client):
    import asyncio

    from app.face import FaceObservation
    from app.models import IdentityConsensus

    pipeline = client.app.state.pipeline
    pose = skeleton()
    calls = []

    def faces(image, embed=True, **_):
        calls.append(embed)
        return [FaceObservation(bbox=np.array([60, 90, 140, 170]), kps=None, det_score=0.93)]

    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.face = SimpleNamespace(faces=faces, model_id="test-model")
    session = CameraSession("boxes", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 7, 320, 180)
    pipeline.process(session, packet)
    people = session.detections.pop("people")
    assert session.detections.pop("objects") == []  # No phone detector in this test.
    assert session.detections == {
        "type": "stream.detections",
        "seq": 7,
        "width": 320,
        "height": 180,
        "faces": [{"bbox": [60, 90, 140, 170], "score": 0.93, "track_id": 1, "person_name": None}],
    }
    # The skeleton carries the rule's raw verdict and the alert phase it drove.
    assert len(people) == 1
    assert people[0]["track_id"] == 1 and people[0]["bbox"] == [0, 0, 200, 300]
    assert people[0]["keypoints"][9] == [100, 45, 0.95]
    assert people[0]["raised"] is True and people[0]["phase"] == "pending"
    identity = IdentityConsensus()
    identity.identity, identity.verified_at = ("p1", "Dishan"), time.monotonic()
    session.identities[1] = identity
    pipeline.process(session, packet)
    # Between recognition rechecks, boxes come from detection only.
    assert calls == [True, False]
    assert session.detections["faces"][0]["person_name"] == "Dishan"
    assert session.detections["people"][0]["person_name"] == "Dishan"

    pipeline.pose = None
    pipeline.face = SimpleNamespace(
        faces=lambda image, embed=True, **_: [
            FaceObservation(bbox=np.array([-5, 10, 330, 50]), kps=None, det_score=0.9)
        ]
    )
    pipeline.process(session, packet)
    assert session.detections["faces"][0]["bbox"] == [0, 10, 320, 50]
    assert session.detections["faces"][0]["track_id"] is None
    assert session.detections["people"] == []
    session.mode = "demo"
    pipeline.process(session, packet)
    assert session.detections is None


def test_worker_alerts_when_head_stays_down(client):
    import asyncio

    from tests.test_activity import seated

    pipeline = client.app.state.pipeline
    current = {"pose": seated()}
    pipeline.pose = SimpleNamespace(observe=lambda image: [current["pose"]], reset=lambda: None)
    session = CameraSession("head", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    for _ in range(16):
        assert pipeline.process(session, packet) == []
    assert session.detections["people"][0]["head"]["learning"] is False
    current["pose"] = seated(top=170, face_score=0.1)
    assert pipeline.process(session, packet) == []
    head = session.detections["people"][0]["head"]
    assert head["phase"] == "pending" and head["variant"] == "head_down"
    assert head["drop"] == 0.81
    session.states.states["1:1:head"].since -= 8
    events = pipeline.process(session, packet)
    assert [e["activity"] for e in events] == ["head_down"]
    assert events[0]["display_text"] == "Unknown person put their head down"
    assert not pipeline.process(session, packet)


def test_verified_name_survives_head_down_without_a_visible_face(client):
    import asyncio

    from app.models import IdentityConsensus
    from tests.test_activity import seated

    pipeline = client.app.state.pipeline
    current = {"pose": seated()}
    pipeline.pose = SimpleNamespace(observe=lambda image: [current["pose"]], reset=lambda: None)
    session = CameraSession("named", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    for _ in range(16):
        pipeline.process(session, packet)
    identity = IdentityConsensus()
    identity.identity, identity.verified_at = ("p1", "Dishan"), time.monotonic()
    session.identities[1] = identity
    # Face rechecks now run, but the bowed head yields no usable face.
    pipeline.face = SimpleNamespace(faces=lambda image, embed=True, **_: [], model_id="test-model")
    current["pose"] = seated(top=170, face_score=0.1)
    pipeline.process(session, packet)
    session.states.states["1:1:head"].since -= 8
    session.last_face = -10
    events = pipeline.process(session, packet)
    assert [e["display_text"] for e in events] == ["Dishan put their head down"]


def body_scene(client, poses):
    """Pipeline fed fixed poses; returns (pipeline, session, run)."""
    import asyncio

    from app.schemas import Keypoint, PoseTrackObservation

    pipeline = client.app.state.pipeline
    scene = {"poses": []}

    def person(track, box):
        joints = [Keypoint(x=0, y=0, score=0) for _ in range(17)]
        return PoseTrackObservation(track_id=track, bbox_xyxy=box, keypoints=joints, bbox_score=0.9)

    def show(*people):
        scene["poses"] = [person(track, box) for track, box in people]

    pipeline.pose = SimpleNamespace(observe=lambda image: scene["poses"], reset=lambda: None)
    session = CameraSession("bodies", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)

    def run(*people):
        show(*people)
        session.last_body = -10  # Re-ID update on every call.
        pipeline.process(session, packet)
        return {p["track_id"]: p for p in session.detections["people"]}

    show(*poses)
    pipeline.process(session, packet)  # Loads the (empty) gallery before names are set.
    return pipeline, session, run


def verified(name="Dishan"):
    from app.models import IdentityConsensus

    state = IdentityConsensus()
    state.identity, state.verified_at, state.source = ("p1", name), time.monotonic(), "face"
    return state


ME = (0, 0, 300, 180)


def test_background_person_never_clears_my_name(client):
    behind = (200, 20, 260, 100)  # Small box, mostly inside mine: someone further back.
    pipeline, session, run = body_scene(client, [(1, ME), (2, behind)])
    session.identities[1] = verified()
    assert run((1, ME), (2, behind))[1]["person_name"] == "Dishan"
    # Without re-ID, a similar-sized crossing still drops the name, as before.
    assert run((1, ME), (2, (100, 0, 400, 180)))[1]["person_name"] is None


def test_crossing_keeps_names_while_bodies_still_match(client):
    me_body, other_body = np.eye(512, dtype=np.float32)[:2]
    crossing = (100, 0, 400, 180)
    bodies = {ME: me_body, crossing: other_body}
    pipeline, session, run = body_scene(client, [(1, ME)])
    pipeline.reid = SimpleNamespace(embed=lambda image, boxes: [bodies[tuple(b)] for b in boxes])
    session.identities[1] = verified()
    session.appearances.learn(("p1", "Dishan"), me_body)
    people = run((1, ME), (2, crossing))
    assert people[1]["person_name"] == "Dishan" and people[1]["body_score"] == 1.0
    assert people[2]["person_name"] is None
    # A tracker swap: track 1 now shows the other body, so its name goes.
    bodies[ME] = other_body
    for _ in range(3):
        people = run((1, ME), (2, crossing))
    assert people[1]["person_name"] is None


def test_new_track_is_named_by_body_when_face_is_unavailable(client):
    me_body = np.eye(512, dtype=np.float32)[0]
    pipeline, session, run = body_scene(client, [])
    pipeline.reid = SimpleNamespace(embed=lambda image, boxes: [me_body for _ in boxes])
    session.appearances.learn(("p1", "Dishan"), me_body)
    assert run((5, ME))[5]["person_name"] is None
    assert run((5, ME))[5]["person_name"] is None
    people = run((5, ME))  # Third consistent body match.
    assert people[5]["person_name"] == "Dishan" and people[5]["identity_source"] == "body"


def test_face_verified_views_teach_body_appearance(client):
    from app.face import FaceObservation
    from tests.test_activity import seated

    me_body = np.eye(512, dtype=np.float32)[0]
    pipeline, session, run = body_scene(client, [])
    pose = seated()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.reid = SimpleNamespace(embed=lambda image, boxes: [me_body for _ in boxes])
    face = FaceObservation(
        bbox=np.array([170, 60, 230, 130]), kps=None, det_score=0.95, normed_embedding=me_body
    )
    pipeline.face = SimpleNamespace(faces=lambda image, embed=True, **_: [face], model_id="m")
    pipeline.gallery = [("p1", "Dishan", me_body)]
    pipeline.settings.face_match_threshold = 0.5
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    for _ in range(3):
        session.last_face = -10
        pipeline.process(session, packet)
    assert session.appearances.similarity("p1", me_body) == pytest.approx(1)


def test_websocket_auth_denies_foreign_origin_and_missing_cookie(client):
    from starlette.websockets import WebSocketDisconnect

    session_id = create_session(client, "live")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"/ws/frames?session_id={session_id}", headers={"origin": "https://evil.invalid"}
        ):
            pass
    client.cookies.clear()
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/events?session_id={session_id}", headers=ORIGIN):
            pass


def test_queue_drops_stale_frames_without_blocking_api(client):
    original = client.app.state.pipeline.process

    def slow_process(session, packet):
        time.sleep(0.5)
        return original(session, packet)

    client.app.state.pipeline.process = slow_process
    session_id = create_session(client, "live")
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    with client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as ws:
        ws.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        ws.receive_json()
        for _ in range(7):
            ws.send_bytes(image.getvalue())
            time.sleep(0.13)
        status = client.get("/api/v1/system/status").json()["sessions"][0]
        assert status["queue_depth"] <= 2
        assert status["dropped"] >= 2
        assert client.get("/health").json()["status"] == "ok"


def test_request_body_limit_precedes_form_parsing(client):
    response = client.post(
        "/api/v1/people", content=b"x", headers={**ORIGIN, "content-length": "41000001"}
    )
    assert response.status_code == 413


def test_relabel_moves_enrollments_to_the_new_model_id(client):
    store = client.app.state.store
    store.enroll("Dishan", [np.array([1, 0], dtype=np.float32)], "yunet-auraface:old")
    assert store.gallery("auraface:new") == []
    assert store.relabel_people("yunet-auraface:old", "auraface:new") == 1
    assert [name for _, name, _ in store.gallery("auraface:new")] == ["Dishan"]
    assert store.relabel_people("yunet-auraface:old", "auraface:new") == 0


def action_session(client, tracks):
    """Session whose tracks already hold 4 s of pose history."""
    import asyncio
    from collections import deque

    from tests.test_activity import skeleton

    session = CameraSession("actions", "camera", "live", 8, asyncio.Queue(2))
    now = time.monotonic()
    poses = []
    for track in tracks:
        pose = skeleton().model_copy(update={"track_id": track})
        poses.append(pose)
        session.buffers[track] = deque((now - 4 + i * 0.25, pose) for i in range(17))
        session.last_seen[track] = now
    return session, poses, now


def test_action_classification_rotates_between_tracks_and_expires(client):
    pipeline = client.app.state.pipeline
    classified = []
    pipeline.action = SimpleNamespace(
        predict=lambda poses, shape, **_: classified.append(poses[0].track_id)
        or [{"label": "clapping", "score": 0.6}]
    )
    session, poses, now = action_session(client, [4, 9])

    def run(at, visible=poses):
        # Live frames keep appending to each track's history; mimic that up to `at`.
        for pose in visible:
            session.buffers[pose.track_id].extend((at - 4 + i * 0.25, pose) for i in range(17))
        pipeline.classify_actions(session, visible, (180, 320), at)

    for step in range(3):
        run(now + step * 3)
    assert classified == [4, 9, 4]  # One person per interval, rotating.
    run(now + 7)  # Inside the interval: nothing new.
    assert classified == [4, 9, 4]
    assert [a["track_id"] for a in session.experimental] == [4, 9]
    # Track 9's result (from now+3) expires after 10 s; track 4 was refreshed at now+6.
    run(now + 13.5, visible=[])
    assert [a["track_id"] for a in session.experimental] == [4]
    session.last_seen.pop(4)  # A stale, pruned track loses its prediction at once.
    run(now + 14, visible=[])
    assert session.experimental == []


def test_classifier_error_never_suppresses_hand_raise_alerts(client):
    pipeline = client.app.state.pipeline

    def broken(poses, shape, **_):
        raise RuntimeError("CUDA out of memory")

    from tests.test_activity import skeleton

    pose = skeleton()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.action = SimpleNamespace(predict=broken)
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    session, _, now = action_session(client, [1])
    session.last_seen.clear()  # Let process() register the track normally.
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    session.states.states["1:1"].since -= 1
    session.last_action = -100  # Classification runs in the same frame as the alert.
    events = pipeline.process(session, packet)
    assert [e["activity"] for e in events] == ["hand_raised"]
    assert (
        session.metrics()["experimental_error"]
        == "Action classification failed: CUDA out of memory"
    )


def test_clapping_settings_are_saved(client):
    # Clapping is the only PoseC3D action, so there is no label catalog to choose from.
    assert client.get("/api/v1/actions/labels").status_code == 404
    saved = client.put(
        "/api/v1/alerts/config",
        json={"clapping_enabled": False, "action_min_score": 0.7, "action_confirmations": 3},
        headers=ORIGIN,
    )
    assert saved.status_code == 200
    stored = client.get("/api/v1/alerts/config").json()
    assert stored["clapping_enabled"] is False and stored["action_confirmations"] == 3
    assert "action_labels" not in stored and "waving_enabled" not in stored


def test_clapping_notifies_once_per_occurrence(client):
    import asyncio

    pipeline = client.app.state.pipeline
    pipeline.config = AlertConfig(action_min_score=0.6, action_confirmations=2, cooldown_seconds=0)
    session = CameraSession("acts", "camera", "live", 8, asyncio.Queue(2))

    def predict(top, score, runner_up=0.1):
        return [{"label": top, "score": score}, {"label": "other", "score": runner_up}]

    def alert(top, score, at, runner_up=0.1):
        return pipeline.action_alert(session, 3, predict(top, score, runner_up), at, time.time())

    assert alert("clapping", 0.7, 0) == []  # First agreeing prediction.
    [event] = alert("clapping", 0.72, 3)  # Second: confirmed.
    assert event["activity"] == "clapping" and event["source"] == "posec3d"
    assert event["action_label"] == "clapping" and event["model_score"] == 0.72
    assert event["display_text"] == "Unknown person is clapping"
    assert alert("clapping", 0.9, 6) == []  # Same occurrence: no repeat.
    assert alert("clapping", 0.5, 9) == []  # Below the confidence bar: occurrence ends.
    assert alert("clapping", 0.8, 12) == []
    assert len(alert("clapping", 0.8, 15)) == 1  # A new occurrence notifies again.
    assert alert("hand waving", 0.95, 18) == []  # Other PoseC3D labels never notify.
    assert alert("clapping", 0.65, 21, runner_up=0.6) == []  # Too close to the runner-up.
    assert alert("clapping", 0.65, 24, runner_up=0.6) == []
    pipeline.config = pipeline.config.model_copy(update={"unknown_alerts": False})
    assert alert("clapping", 0.8, 27) == [] and alert("clapping", 0.8, 30) == []
    assert len(client.get("/api/v1/events").json()) == 2


def test_action_cooldown_spans_occurrences(client):
    import asyncio

    pipeline = client.app.state.pipeline
    pipeline.config = AlertConfig(action_confirmations=1, cooldown_seconds=10)
    session = CameraSession("cool", "camera", "live", 8, asyncio.Queue(2))
    clap = [{"label": "clapping", "score": 0.9}, {"label": "other", "score": 0.05}]
    calm = [{"label": "other", "score": 0.9}, {"label": "clapping", "score": 0.05}]
    assert len(pipeline.action_alert(session, 1, clap, 0, None)) == 1
    pipeline.action_alert(session, 1, calm, 3, None)
    assert pipeline.action_alert(session, 1, clap, 6, None) == []  # Within the cooldown.
    pipeline.action_alert(session, 1, calm, 9, None)
    assert len(pipeline.action_alert(session, 1, clap, 12, None)) == 1


def test_remote_sign_in_requires_an_explicit_remote_origin(tmp_path):
    tunnel = "https://example.ngrok-free.dev"
    remote = ("203.0.113.7", 40000)  # A browser on another machine.
    locked = create_app(Settings(data_dir=tmp_path / "a", _env_file=None))
    with TestClient(locked, client=remote) as client:
        # Even an origin listed for local use is refused from a remote address.
        assert client.post("/api/v1/auth/local", headers=ORIGIN).status_code == 403
        assert client.post("/api/v1/auth/local", headers={"origin": tunnel}).status_code == 403
    opened = create_app(
        Settings(data_dir=tmp_path / "b", remote_dashboard_origins=tunnel, _env_file=None)
    )
    with TestClient(opened, client=remote) as client:
        assert client.post("/api/v1/auth/local", headers=ORIGIN).status_code == 403
        assert client.post("/api/v1/auth/local", headers={"origin": tunnel}).status_code == 200
        assert client.get("/api/v1/people", headers={"origin": tunnel}).status_code == 200
        foreign = client.get("/api/v1/people", headers={"origin": "https://evil.invalid"})
        assert foreign.status_code == 401


def test_newest_camera_session_takes_over_and_tells_the_previous_tab(client):
    from starlette.websockets import WebSocketDisconnect

    first = create_session(client, "live")
    init = {"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"}
    with client.websocket_connect(f"/ws/frames?session_id={first}", headers=ORIGIN) as frames:
        frames.send_json(init)
        assert frames.receive_json()["type"] == "stream.ready"
        with client.websocket_connect(f"/ws/events?session_id={first}", headers=ORIGIN) as events:
            assert events.receive_json()["type"] == "stream.status"
            # Another tab or device starts monitoring: it gets the camera, not a 409.
            second = create_session(client, "live")
            for socket in (frames, events):
                with pytest.raises(WebSocketDisconnect) as closed:
                    while True:
                        socket.receive_json()
                assert closed.value.code == 4001
                assert "another tab or device" in closed.value.reason
    sessions = client.get("/api/v1/system/status").json()["sessions"]
    assert [s["session_id"] for s in sessions] == [second]
    # The replaced session is gone for good; its sockets cannot reattach.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/frames?session_id={first}", headers=ORIGIN) as ws:
            ws.receive_json()


def action_scene(client, body):
    """Seated person with a visible face, body re-ID and a two-person gallery."""
    from app.face import FaceObservation
    from tests.test_activity import seated

    me_face, asha_face, blurred = np.eye(512, dtype=np.float32)[:3]
    pipeline, session, _ = body_scene(client, [])
    pose = seated()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    bodies = {"current": body}
    pipeline.reid = SimpleNamespace(embed=lambda image, boxes: [bodies["current"] for _ in boxes])
    seen = {"face": blurred}
    pipeline.face = SimpleNamespace(
        faces=lambda image, embed=True, **_: [
            FaceObservation(
                bbox=np.array([170, 60, 230, 130]),
                kps=None,
                det_score=0.95,
                normed_embedding=seen["face"],
            )
        ],
        model_id="m",
    )
    pipeline.gallery = [("p1", "Dishan", me_face), ("p2", "Asha", asha_face)]
    pipeline.settings.face_match_threshold = 0.5
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)

    def recheck():
        session.last_face = session.last_body = -10  # Face recheck and re-ID update now.
        pipeline.process(session, packet)
        state = session.identities.get(1)
        return state.current(time.monotonic()) if state else None

    session.identities[1] = verified()
    return pipeline, session, recheck, seen, bodies, asha_face


def test_unmatched_face_mid_action_keeps_the_name_while_the_body_matches(client):
    my_body = np.eye(512, dtype=np.float32)[10]
    pipeline, session, recheck, seen, bodies, asha_face = action_scene(client, my_body)
    session.appearances.learn(("p1", "Dishan"), my_body)
    # A cup or hand over the face: visible, but matches nobody, again and again.
    for _ in range(4):
        assert recheck() == ("p1", "Dishan")
    # A different enrolled person's face still overrides the body at once.
    seen["face"] = asha_face
    assert recheck() is None


def test_unmatched_face_still_clears_the_name_without_body_support(client):
    stranger_body = np.eye(512, dtype=np.float32)[11]
    pipeline, session, recheck, seen, bodies, _ = action_scene(client, stranger_body)
    session.appearances.learn(("p1", "Dishan"), np.eye(512, dtype=np.float32)[10])
    assert recheck() == ("p1", "Dishan")  # One miss is tolerated...
    assert recheck() is None  # ...a second, with no body support, is not.


def test_matching_body_keeps_a_name_alive_past_the_unseen_hold(client):
    from app.models import IDENTITY_UNSEEN_HOLD_SECONDS

    my_body = np.eye(512, dtype=np.float32)[10]
    pipeline, session, recheck, seen, bodies, _ = action_scene(client, my_body)
    pipeline.face = None  # Face never usable: only the body vouches.
    session.appearances.learn(("p1", "Dishan"), my_body)
    state = session.identities[1]
    state.verified_at = time.monotonic() - IDENTITY_UNSEEN_HOLD_SECONDS + 1
    recheck()
    assert time.monotonic() - state.verified_at < 1


def test_lost_track_does_not_block_renaming_its_person(client):
    me_body = np.eye(512, dtype=np.float32)[0]
    pipeline, session, run = body_scene(client, [])
    pipeline.reid = SimpleNamespace(embed=lambda image, boxes: [me_body for _ in boxes])
    session.appearances.learn(("p1", "Dishan"), me_body)
    session.identities[1] = verified()  # Track 1 just lost; still within its grace period.
    session.last_seen[1] = time.monotonic()
    for _ in range(3):
        people = run((5, ME))
    assert people[5]["person_name"] == "Dishan"


def blended(similarity):
    """A body vector with the given cosine similarity to axis 10."""
    vector = np.zeros(512, dtype=np.float32)
    vector[10], vector[11] = similarity, (1 - similarity**2) ** 0.5
    return vector


def test_moving_body_just_below_the_naming_bar_still_keeps_the_name(client):
    # 0.55: too weak to name a stranger (0.6), enough to keep a face-verified name (0.5).
    pipeline, session, recheck, seen, bodies, _ = action_scene(client, blended(0.55))
    session.appearances.learn(("p1", "Dishan"), np.eye(512, dtype=np.float32)[10])
    for _ in range(4):
        assert recheck() == ("p1", "Dishan")
    bodies["current"] = blended(0.4)  # Clearly someone else's body now.
    assert recheck() == ("p1", "Dishan")  # One unmatched face is tolerated...
    assert recheck() is None


def test_distant_face_too_small_to_match_is_not_evidence(client):
    from app.face import FaceObservation

    pipeline, session, recheck, seen, bodies, _ = action_scene(client, blended(0.1))
    blurred = np.eye(512, dtype=np.float32)[2]
    small = FaceObservation(
        bbox=np.array([185, 85, 215, 115]), kps=None, det_score=0.9, normed_embedding=blurred
    )
    pipeline.face = SimpleNamespace(faces=lambda image, embed=True, **_: [small], model_id="m")
    for _ in range(4):  # 30 px wide: never matches, never counts against the name.
        assert recheck() == ("p1", "Dishan")


def test_hand_raise_starts_only_with_a_visible_palm(client):
    import asyncio

    from tests.test_activity import skeleton

    pipeline = client.app.state.pipeline
    pose = skeleton()
    palm = {"open": False, "calls": 0}

    def check(image, pose):
        palm["calls"] += 1
        return (palm["open"], None if palm["open"] else "fingers not open")

    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.palm = SimpleNamespace(check=check, hands_in_box=lambda image, box: [])
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    session = CameraSession("palm", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    # Arm raised, but no open palm in view: nothing starts.
    assert pipeline.process(session, packet) == []
    person = session.detections["people"][0]
    assert person["rejected"] == "palm_not_visible" and person["phase"] == "inactive"
    palm["open"] = True
    assert pipeline.process(session, packet) == []
    assert session.states.states["1:1"].phase == Phase.PENDING
    session.states.states["1:1"].since -= 1
    session.palm_seen["1:1"] -= 1  # Outside the grace window: checked again, still open.
    assert [e["activity"] for e in pipeline.process(session, packet)] == ["hand_raised"]
    # Once confirmed, turning the hand does not cancel the raise, and is not re-checked.
    palm["open"], calls = False, palm["calls"]
    pipeline.process(session, packet)
    assert session.states.states["1:1"].phase == Phase.ACTIVE and palm["calls"] == calls


def test_frame_gate_absorbs_jitter_but_caps_the_sustained_rate():
    from app.worker import FrameRateGate

    gate, now, allowed = FrameRateGate(8), 0.0, 0
    for i in range(80):  # 8 FPS on average, arriving 70 ms then 180 ms apart.
        now += 0.07 if i % 2 else 0.18
        allowed += gate.allow(now)
    assert allowed == 80  # The old 100 ms minimum gap dropped every 70 ms arrival.
    gate, now, allowed = FrameRateGate(8), 0.0, 0
    for _ in range(160):  # A client sending 16 FPS for 10 s.
        now += 1 / 16
        allowed += gate.allow(now)
    assert 80 <= allowed <= 83  # Held to ~8 FPS plus the small burst allowance.


def test_reported_fps_reflects_the_last_few_seconds():
    import asyncio

    session = CameraSession("rate", "camera", "live", 8, asyncio.Queue(2))
    now = time.monotonic()
    session.started = now - 60  # A long session whose first minute was slow.
    session.processed_times.extend(now - 4.9 + i * 0.125 for i in range(40))
    assert session.metrics()["processed_fps"] == pytest.approx(8, abs=0.3)


def test_every_frame_is_acknowledged_exactly_once(client):
    session_id = create_session(client, "live")
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    with client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as ws:
        ws.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        assert ws.receive_json()["type"] == "stream.ready"
        for _ in range(6):  # A burst: some are analysed, the rest skipped by the rate cap.
            ws.send_bytes(image.getvalue())
        acks = [ws.receive_json() for _ in range(6)]
    assert {a["type"] for a in acks} <= {"frame.done", "stream.detections"}
    assert sorted(a["seq"] for a in acks) == [1, 2, 3, 4, 5, 6]


def test_session_tells_the_browser_the_frame_size(tmp_path):
    app = create_app(Settings(data_dir=tmp_path, stream_max_size=960, _env_file=None))
    with TestClient(app) as client:
        client.post("/api/v1/auth/local", headers=ORIGIN)
        session = client.post("/api/v1/cameras/sessions", json={"mode": "live"}, headers=ORIGIN)
        assert session.json()["max_size"] == 960


def test_posec3d_results_show_only_the_clapping_score(client):
    seen = {}
    pipeline = client.app.state.pipeline

    def predict(poses, shape, k=3):
        seen["k"] = k
        return [{"label": "hand waving", "score": 0.8}, {"label": "clapping", "score": 0.1}]

    pipeline.action = SimpleNamespace(predict=predict)
    session, poses, now = action_session(client, [3])
    assert pipeline.classify_actions(session, poses, (180, 320), now) == []
    assert seen["k"] is None  # Every label, so clapping is scored even when it ranks low.
    [result] = session.experimental
    assert result["labels"] == [{"label": "clapping", "score": 0.1}]
    assert result["top_label"] == "hand waving"


class ImmediateExecutor:
    """Runs submitted work at once, so background hand searches finish within the frame."""

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        future.set_result(fn(*args))
        return future

    def shutdown(self, **_):
        pass


def test_rule_based_pointing_alerts_after_the_hold_time(client):
    import asyncio

    from tests.test_activity import arm_pose
    from tests.test_palm import pointing_hand

    pipeline = client.app.state.pipeline
    pose = arm_pose(elbow=(320, 150), wrist=(300, 100))  # Bent elbow, e.g. pointing up.
    calls = []

    def hands_in_box(image, box):
        calls.append(box)
        return [(pointing_hand(wrist=(300.0, 100.0)), None)]

    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.palm = SimpleNamespace(hands_in_box=hands_in_box, check=lambda image, p: (True, None))
    pipeline.hand_pool = ImmediateExecutor()  # The background search, run in line here.
    pipeline.config = AlertConfig(pointing_seconds=0.5)
    session = CameraSession("point", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    person = session.detections["people"][0]
    assert person["pointing"] == "pending"
    # The hand landmarks behind the decision go to the live preview.
    assert len(person["hands"]) == 1 and person["hands"][0]["pointing"] is True
    assert len(person["hands"][0]["points"]) == 21
    session.states.states["1:1:point"].since -= 1
    session.point_seen.clear()
    events = pipeline.process(session, packet)
    assert [e["activity"] for e in events] == ["pointing"]
    assert events[0]["display_text"] == "Unknown person is pointing at something"
    count = len(calls)
    pipeline.process(session, packet)  # Within the recheck interval: no new hand search.
    assert len(calls) == count and session.states.states["1:1:point"].phase == Phase.ACTIVE
    pipeline.config = AlertConfig(pointing_enabled=False)
    session2 = CameraSession("point2", "camera", "live", 8, asyncio.Queue(2))
    pipeline.process(session2, packet)
    assert session2.detections["people"][0]["pointing"] in (None, "inactive")


def test_phone_use_alerts_after_the_hold_and_survives_a_missed_detection(client):
    import asyncio

    from tests.test_activity import seated

    pipeline = client.app.state.pipeline
    pose = seated(wrists=((240, 120), (70, 430)))
    at_ear = [(np.array([225.0, 80, 255, 140]), 0.8)]
    seen = {"phones": at_ear}
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.phone = SimpleNamespace(phones=lambda image, regions: seen["phones"])
    pipeline.config = AlertConfig(phone_seconds=1.0)
    session = CameraSession("phone", "camera", "live", 8, asyncio.Queue(2))
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    person = session.detections["people"][0]
    assert person["phone"] == {"activity": "phone_use", "phase": "pending"}
    assert session.detections["objects"][0]["label"] == "phone"
    seen["phones"] = []  # One missed detection inside the grace window.
    session.last_phone = -10
    pipeline.process(session, packet)
    assert session.states.states["1:1:phone_use"].phase == Phase.PENDING
    seen["phones"] = at_ear
    session.last_phone = -10
    session.states.states["1:1:phone_use"].since -= 2
    events = pipeline.process(session, packet)
    assert [e["display_text"] for e in events] == ["Unknown person is using a phone"]
    # Switched off: no alert for a new occurrence.
    pipeline.config = AlertConfig(phone_use_enabled=False, phone_seconds=0.5)
    session2 = CameraSession("phone2", "camera", "live", 8, asyncio.Queue(2))
    pipeline.process(session2, packet)
    session2.states.states["1:1:phone_use"].since -= 1
    assert pipeline.process(session2, packet) == []


def test_walking_alerts_after_the_hold_time(client):
    import asyncio
    from collections import deque

    from tests.test_activity import walker

    pipeline = client.app.state.pipeline
    current = {"t": 1.6}
    pipeline.pose = SimpleNamespace(
        observe=lambda image: [walker(current["t"])], reset=lambda: None
    )
    pipeline.config = AlertConfig(walking_seconds=1.0)
    session = CameraSession("walk", "camera", "live", 8, asyncio.Queue(2))
    start = time.monotonic() - 1.6
    session.buffers[1] = deque(((start + i / 10, walker(i / 10)) for i in range(16)), maxlen=160)
    session.last_seen[1] = time.monotonic()
    session.generations[1] = 1
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    assert session.detections["people"][0]["walking"] == "pending"
    session.states.states["1:1:walk"].since -= 2
    events = pipeline.process(session, packet)
    assert [e["display_text"] for e in events] == ["Unknown person is walking"]


def test_waving_never_notifies_and_never_starts_a_hand_raise(client):
    import asyncio
    from collections import deque

    from tests.test_activity import waver

    pipeline = client.app.state.pipeline
    pipeline.pose = SimpleNamespace(observe=lambda image: [waver(2.1)], reset=lambda: None)
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    session = CameraSession("wave", "camera", "live", 8, asyncio.Queue(2))
    start = time.monotonic() - 2.1
    session.buffers[1] = deque(((start + i / 10, waver(i / 10)) for i in range(21)), maxlen=160)
    session.last_seen[1] = time.monotonic()
    session.generations[1] = 1
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)
    assert pipeline.process(session, packet) == []
    person = session.detections["people"][0]
    assert "waving" not in person
    assert person["rejected"] == "waving" and person["phase"] == "inactive"  # Not a raise.
    session.states.states["1:1:wave"].since -= 2
    session.states.states["1:1"].since -= 2
    assert pipeline.process(session, packet) == []  # Waves no longer notify.


def test_posture_alerts(client):
    import asyncio
    from collections import deque

    from tests.test_activity import sitter

    pipeline = client.app.state.pipeline
    image = BytesIO()
    Image.new("RGB", (320, 180)).save(image, format="JPEG")
    packet = (image.getvalue(), time.time(), 1, 320, 180)

    def session_for(name, make, seconds, fps):
        session = CameraSession(name, "camera", "live", 8, asyncio.Queue(2))
        start = time.monotonic() - seconds
        count = int(seconds * fps) + 1
        session.buffers[1] = deque(
            ((start + i / fps, make(i / fps)) for i in range(count)), maxlen=160
        )
        session.last_seen[1] = time.monotonic()
        session.generations[1] = 1
        return session

    pipeline.pose = SimpleNamespace(observe=lambda image: [sitter(3.1)], reset=lambda: None)
    pipeline.config = AlertConfig()
    session = session_for("stand", sitter, 3.1, 10)
    assert pipeline.process(session, packet) == []
    assert session.detections["people"][0]["posture"] == {
        "activity": "standing_up",
        "phase": "pending",
    }
    session.states.states["1:1:standing_up"].since -= 1
    events = pipeline.process(session, packet)
    assert [e["display_text"] for e in events] == ["Unknown person stood up"]

    # Switched off: the move is still tracked but never notifies.
    pipeline.config = AlertConfig(standing_up_enabled=False)
    session = session_for("stand2", sitter, 3.1, 10)
    pipeline.process(session, packet)
    session.states.states["1:1:standing_up"].since -= 1
    assert pipeline.process(session, packet) == []


def saved_event(client, event_id, activity="hand_raised", source="pose_rule", models=None):
    event = dict(
        event_id=event_id,
        activity=activity,
        source=source,
        camera_id="camera",
        detected_at=f"2026-10-21T10:00:0{event_id[-1]}+00:00",
        demo=False,
        models=models or {"pose": "yolo26s-pose.pt", "objects": "yolo26m.pt"},
    )
    assert client.app.state.store.save_event(event, f"dedupe-{event_id}")
    return event


def test_reviews_mark_alerts_and_compare_model_accuracy(client):
    saved_event(client, "e1")
    saved_event(client, "e2")
    saved_event(client, "e3", models={"pose": "yolo26x-pose.pt", "objects": "yolo26m.pt"})
    saved_event(client, "e4", activity="phone_use")
    saved_event(client, "e5", activity="clapping", source="posec3d")
    review = lambda event_id, **body: client.put(  # noqa: E731
        f"/api/v1/events/{event_id}/review", json=body, headers=ORIGIN
    )
    # A wrong result must say what actually happened.
    assert review("e1", verdict="wrong").status_code == 422
    assert (
        review("e1", verdict="wrong", true_activity="none", note="scratching head").status_code
        == 200
    )
    assert review("e2", verdict="correct").status_code == 200
    assert review("e3", verdict="correct").status_code == 200
    assert review("e4", verdict="wrong", true_activity="none").status_code == 200
    assert review("e5", verdict="correct").status_code == 200
    assert review("missing", verdict="correct").status_code == 404
    events = {e["event_id"]: e for e in client.get("/api/v1/events").json()}
    assert events["e1"]["review"]["true_activity"] == "none"
    assert events["e1"]["review"]["note"] == "scratching head"
    summary = {row["model"]: row for row in client.get("/api/v1/reviews/summary").json()}
    # Each alert counts for the model that decided it.
    small = summary["Pose · yolo26s-pose.pt"]
    assert (small["reviewed"], small["correct"], small["accuracy"]) == (2, 1, 0.5)
    assert small["corrections"] == [{"detected": "hand_raised", "actual": "none", "count": 1}]
    assert summary["Pose · yolo26x-pose.pt"]["accuracy"] == 1.0
    assert summary["Object detector · yolo26m.pt"]["accuracy"] == 0.0
    assert summary["PoseC3D (NTU60)"]["reviewed"] == 1
    assert client.delete("/api/v1/events/e2/review", headers=ORIGIN).json() == {"deleted": True}
    summary = {row["model"]: row for row in client.get("/api/v1/reviews/summary").json()}
    assert summary["Pose · yolo26s-pose.pt"]["reviewed"] == 1
    # Clearing alerts takes their reviews with them.
    client.delete("/api/v1/events", headers=ORIGIN)
    assert client.get("/api/v1/reviews/summary").json() == []


def test_models_can_be_listed_switched_and_remembered(tmp_path, monkeypatch):
    import app.worker as worker

    models = tmp_path / "models"
    models.mkdir()
    for name in (
        "yolo26s-pose.pt",
        "yolo26x-pose.pt",
        "yolo26x-pose.engine",
        "yolo26s.pt",
        "yolo26m.pt",
        "yolo26n-reid.onnx",
        "yolo26n-reid.pt",
    ):
        (models / name).write_bytes(b"weights")

    class FakeTracker:
        def __init__(self, settings, device):
            self.runtime = "PyTorch"
            self.weights = settings.yolo_pose_weights.name

        def reset(self):
            pass

    monkeypatch.setattr(worker, "PoseTracker", FakeTracker)
    settings = Settings(
        data_dir=tmp_path / "data",
        _env_file=None,
        pose_enabled=True,
        yolo_pose_weights=models / "yolo26s-pose.pt",
        object_model_path=models / "yolo26s.pt",
    )
    with TestClient(create_app(settings)) as client:
        client.post("/api/v1/auth/local", headers=ORIGIN)
        choices = client.get("/api/v1/models").json()
        assert choices["pose"]["current"] == "yolo26s-pose.pt" and choices["pose"]["loaded"]
        assert [o["name"] for o in choices["pose"]["options"]] == [
            "yolo26s-pose.pt",
            "yolo26x-pose.pt",
        ]
        assert [o["tensorrt"] for o in choices["pose"]["options"]] == [False, True]
        # Plain COCO detectors only: re-ID and pose weights are not object detectors.
        assert [o["name"] for o in choices["objects"]["options"]] == ["yolo26m.pt", "yolo26s.pt"]
        bad = client.put("/api/v1/models", json={"pose": "yolo26q-pose.pt"}, headers=ORIGIN)
        assert bad.status_code == 422
        # The object detector is not enabled here, so it cannot be switched.
        off = client.put("/api/v1/models", json={"objects": "yolo26m.pt"}, headers=ORIGIN)
        assert off.status_code == 409
        pipeline = client.app.state.pipeline
        generation = pipeline.model_generation
        switched = client.put("/api/v1/models", json={"pose": "yolo26x-pose.pt"}, headers=ORIGIN)
        assert (
            switched.status_code == 200 and switched.json()["pose"]["current"] == "yolo26x-pose.pt"
        )
        assert pipeline.pose.weights == "yolo26x-pose.pt"
        assert pipeline.model_generation == generation + 1  # Sessions restart tracking.
        assert pipeline.model_names()["pose"] == "yolo26x-pose.pt"
    # The choice survives a restart.
    with TestClient(create_app(settings)) as client:
        assert client.app.state.pipeline.pose.weights == "yolo26x-pose.pt"


def test_session_recordings_are_saved_listed_and_downloaded(client):
    pytest.importorskip("imageio_ffmpeg")
    demo = create_session(client)  # Only live camera sessions are recorded.
    assert (
        client.post(f"/api/v1/cameras/sessions/{demo}/recording", headers=ORIGIN).status_code == 409
    )
    session_id = client.post(
        "/api/v1/cameras/sessions", json={"mode": "live"}, headers=ORIGIN
    ).json()["session_id"]
    started = client.post(f"/api/v1/cameras/sessions/{session_id}/recording", headers=ORIGIN)
    assert started.status_code == 200 and started.json()["file"].startswith("poselytics-")
    session = client.app.state.sessions[session_id]
    image = BytesIO()
    Image.new("RGB", (320, 180), (40, 80, 120)).save(image, format="JPEG")
    for i in range(10):
        session.recorder.add_frame(image.getvalue(), session.recorder.started + i / 25, None)
    session.recorder.add_alert({"display_text": "Unknown person raised a hand"})
    stopped = client.delete(f"/api/v1/cameras/sessions/{session_id}/recording", headers=ORIGIN)
    assert stopped.status_code == 200 and stopped.json()["duration_seconds"] == 0.4
    assert session.recorder is None
    [saved] = client.get("/api/v1/recordings").json()
    assert saved["name"] == started.json()["file"] and saved["size_bytes"] > 0
    video = client.get(f"/api/v1/recordings/{saved['name']}")
    assert video.status_code == 200 and video.headers["content-type"] == "video/mp4"
    assert client.get("/api/v1/recordings/..%2F.env").status_code == 404  # Only our files.
    assert client.delete(f"/api/v1/recordings/{saved['name']}", headers=ORIGIN).json() == {
        "deleted": True
    }
    assert client.get("/api/v1/recordings").json() == []
    # Ending the session finishes a recording that is still running.
    client.post(f"/api/v1/cameras/sessions/{session_id}/recording", headers=ORIGIN)
    session.recorder.add_frame(image.getvalue(), session.recorder.started, None)
    client.delete(f"/api/v1/cameras/sessions/{session_id}", headers=ORIGIN)
    assert len(client.get("/api/v1/recordings").json()) == 1


def test_recordings_hold_the_overlay_between_analysed_frames(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    from app.recording import SessionRecorder

    recorder = SessionRecorder(tmp_path)
    overlay = {"people": [], "faces": [], "objects": []}
    assert recorder.steady_overlay(overlay, 10.0) is overlay
    # Frames arriving while the next one is analysed carry no overlay: keep the last.
    assert recorder.steady_overlay(None, 10.6) is overlay
    assert recorder.steady_overlay(None, 11.5) is None  # Too old: nothing is drawn.
    recorder.stop()
