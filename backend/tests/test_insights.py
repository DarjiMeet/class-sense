import asyncio
import json
import time
from datetime import timedelta
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.chat import InsightTools
from app.main import create_app
from app.schemas import AlertConfig, utcnow
from app.settings import Settings
from app.worker import CameraSession, settle_intervals
from tests.test_activity import skeleton

ORIGIN = {"origin": "http://localhost:5173"}


def make_client(tmp_path, **settings):
    app = create_app(Settings(data_dir=tmp_path, _env_file=None, **settings))
    client = TestClient(app)
    client.__enter__()
    assert client.post("/api/v1/auth/local", headers=ORIGIN).status_code == 200
    return client


@pytest.fixture
def client(tmp_path):
    client = make_client(tmp_path)
    yield client
    client.__exit__(None, None, None)


def frame():
    out = BytesIO()
    Image.new("RGB", (320, 180)).save(out, format="JPEG")
    return (out.getvalue(), time.time(), 1, 320, 180)


def raising(client):
    """A pipeline that sees one person raising a hand, and a fresh session."""
    pipeline = client.app.state.pipeline
    scene = {"pose": skeleton()}
    pipeline.pose = SimpleNamespace(observe=lambda image: [scene["pose"]], reset=lambda: None)
    pipeline.config = AlertConfig(confirm_seconds=0.3, release_seconds=0.2)
    session = CameraSession("s1", "camera", "live", 8, asyncio.Queue(2))
    pipeline.process(session, frame())
    session.states.states["1:1"].since -= 1
    assert len(pipeline.process(session, frame())) == 1
    return pipeline, session, scene


def intervals(client):
    store = client.app.state.store
    start = (utcnow() - timedelta(days=1)).isoformat()
    return store.intervals(start, (utcnow() + timedelta(days=1)).isoformat())


def event(person_id, name, activity, started, **fields):
    return {
        "event_id": f"e-{activity}-{started.timestamp()}",
        **dict(
            person_id=person_id,
            person_name=name,
            identity_status="recognized" if person_id else "unknown",
            activity=activity,
            source="pose_rule",
            camera_id="camera",
            camera_session_id="s",
            track_id=1,
            occurred_at=started.isoformat(),
        ),
        **fields,
    }


def test_alert_opens_an_interval_that_closes_on_release(client):
    pipeline, session, scene = raising(client)
    (interval,) = intervals(client)
    assert interval["activity"] == "hand_raised" and interval["ended_at"] is None
    assert session.live[0]["activities"][0]["activity"] == "hand_raised"
    scene["pose"] = skeleton(left=False)
    pipeline.process(session, frame())
    session.states.states["1:1"].release_since -= 1
    pipeline.process(session, frame())
    (interval,) = intervals(client)
    assert interval["end_reason"] == "released" and interval["duration_seconds"] >= 0
    assert session.open_intervals == {} and session.live[0]["activities"] == []


def test_interval_closes_when_the_person_leaves_or_the_session_ends(client):
    pipeline, session, _ = raising(client)
    session.last_seen[1] -= 6
    pipeline.process(session, frame())
    assert intervals(client)[0]["end_reason"] == "lost"
    session.states.states["1:2"].since -= 1
    pipeline.process(session, frame())
    settle_intervals(client.app.state.store, session, None, "session_end")
    assert [i["end_reason"] for i in intervals(client)] == ["lost", "session_end"]


def test_intervals_left_open_by_a_restart_are_marked_interrupted(client):
    store = client.app.state.store
    store.open_interval(event(None, "Unknown person", "head_down", utcnow()))
    assert store.close_dangling() == 1
    (interval,) = intervals(client)
    assert interval["end_reason"] == "interrupted" and interval["duration_seconds"] is None


def test_insights_summarise_counts_and_durations_per_person(client):
    store = client.app.state.store
    asha = store.enroll("Asha", [], "m")["id"]
    ravi = store.enroll("Ravi", [], "m")["id"]
    now = utcnow() - timedelta(minutes=30)
    for offset, (person, name, activity, seconds) in enumerate(
        [
            (asha, "Asha", "hand_raised", 4),
            (asha, "Asha", "hand_raised", 6),
            (asha, "Asha", "head_down", 60),
            (ravi, "Ravi", "head_down", 30),
            (None, "Unknown person", "walking", 5),
        ]
    ):
        started = now + timedelta(seconds=offset * 100)
        store.open_interval(
            event(person, name, activity, started),
            ended_at=(started + timedelta(seconds=seconds)).isoformat(),
            reason="released",
        )
    store.rename(asha, "Asha K")
    summary = client.get("/api/v1/insights/summary").json()
    assert summary["total_activities"] == 5 and summary["people_seen"] == 2
    assert summary["most_frequent_activity"] in {"hand_raised", "head_down"}
    assert summary["most_active_person"]["person_name"] == "Asha K"
    head = next(a for a in summary["activities"] if a["activity"] == "head_down")
    assert head == dict(
        activity="head_down", count=2, duration_seconds=90, average_seconds=45, people=2
    )
    people = client.get("/api/v1/insights/people").json()["people"]
    assert [p["person_name"] for p in people] == ["Asha K", "Ravi", "Unknown people"]
    assert people[0]["activities"]["hand_raised"] == dict(count=2, duration_seconds=10)
    only = client.get("/api/v1/insights/summary", params={"person_id": ravi}).json()
    assert only["total_activities"] == 1
    unknown = client.get("/api/v1/insights/timeline", params={"person_id": "unknown"}).json()
    assert [i["activity"] for i in unknown["intervals"]] == ["walking"]
    hours = client.get("/api/v1/insights/hourly").json()["hours"]
    assert len(hours) == 24 and sum(h["total"] for h in hours) == 5
    yesterday = (utcnow() - timedelta(days=3)).isoformat()
    before = (utcnow() - timedelta(days=2)).isoformat()
    empty = client.get("/api/v1/insights/summary", params={"start": yesterday, "end": before})
    assert empty.json()["total_activities"] == 0
    assert client.get("/api/v1/insights/live").json()["people"] == []
    client.delete(f"/api/v1/people/{ravi}", headers=ORIGIN)
    assert client.get("/api/v1/insights/summary").json()["total_activities"] == 4


def test_chat_tools_resolve_names_and_reject_bad_input(client):
    store = client.app.state.store
    store.enroll("Asha Kumar", [], "m")
    store.enroll("Asha Patel", [], "m")
    tools = InsightTools(store, {})
    assert "several people" in tools.call("get_summary", {"person": "asha"})["error"]
    assert tools.call("get_summary", {"person": "patel"})["total_activities"] == 0
    assert "No enrolled person" in tools.call("get_summary", {"person": "Zed"})["error"]
    assert "YYYY-MM-DD" in tools.call("get_hourly", {"start_date": "yesterday"})["error"]
    assert "Unknown activity" in tools.call("get_summary", {"activity": "sleeping"})["error"]
    assert "Unknown tool" in tools.call("delete_everything", {})["error"]
    assert tools.call("list_people", {}) == {"people": ["Asha Kumar", "Asha Patel"]}


def test_chat_is_off_until_enabled_with_a_key(client):
    assert client.get("/api/v1/chat/status").json() == {"enabled": False, "model": None}
    question = {"messages": [{"role": "user", "content": "Who raised a hand most?"}]}
    assert client.post("/api/v1/chat", json=question, headers=ORIGIN).status_code == 503


def completion(content=None, calls=()):
    message = SimpleNamespace(
        content=content,
        tool_calls=[
            SimpleNamespace(
                id=f"call{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args))
            )
            for i, (name, args) in enumerate(calls)
        ]
        or None,
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_chat_answers_from_insight_tools(tmp_path):
    client = make_client(tmp_path, chat_enabled=True, groq_api_key="test-key")
    try:
        store = client.app.state.store
        asha = store.enroll("Asha", [], "m")["id"]
        started = utcnow() - timedelta(minutes=5)
        store.open_interval(
            event(asha, "Asha", "hand_raised", started),
            ended_at=(started + timedelta(seconds=3)).isoformat(),
            reason="released",
        )
        requests = []
        replies = [
            completion(calls=[("get_summary", {"person": "asha"})]),
            completion("Asha raised a hand once today, for 3 seconds."),
        ]

        async def create(**request):
            requests.append(json.loads(json.dumps(request["messages"], default=str)))
            return replies.pop(0)

        client.app.state.chat_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        question = {"messages": [{"role": "user", "content": "How often did Asha raise a hand?"}]}
        result = client.post("/api/v1/chat", json=question, headers=ORIGIN)
        assert result.status_code == 200
        assert result.json() == {
            "reply": "Asha raised a hand once today, for 3 seconds.",
            "tool_calls_used": ["get_summary"],
        }
        assert requests[0][0]["role"] == "system" and "only" in requests[0][0]["content"]
        tool_result = json.loads(requests[1][-1]["content"])
        assert tool_result["total_activities"] == 1
        assert tool_result["activities"][0]["duration_seconds"] == 3
        bad = {"messages": [{"role": "assistant", "content": "Hi"}]}
        assert client.post("/api/v1/chat", json=bad, headers=ORIGIN).status_code == 422
    finally:
        client.__exit__(None, None, None)


def test_stopping_a_session_closes_its_open_intervals(client):
    pipeline = client.app.state.pipeline
    pose = skeleton()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    pipeline.config = AlertConfig(confirm_seconds=0.3)
    created = client.post("/api/v1/cameras/sessions", json={"mode": "live"}, headers=ORIGIN)
    session = client.app.state.sessions[created.json()["session_id"]]
    pipeline.process(session, frame())
    session.states.states["1:1"].since -= 1
    assert len(pipeline.process(session, frame())) == 1
    assert client.get("/api/v1/insights/live").json()["people"] == []  # Not from the worker.
    session.last_processed = time.monotonic()
    assert client.get("/api/v1/insights/live").json()["people"][0]["track_id"] == 1
    client.delete(f"/api/v1/cameras/sessions/{session.id}", headers=ORIGIN)
    (interval,) = intervals(client)
    assert interval["end_reason"] == "session_end" and session.open_intervals == {}


def test_live_board_is_pushed_on_the_events_socket(client):
    pipeline = client.app.state.pipeline
    pose = skeleton()
    pipeline.pose = SimpleNamespace(observe=lambda image: [pose], reset=lambda: None)
    created = client.post("/api/v1/cameras/sessions", json={"mode": "live"}, headers=ORIGIN)
    session_id = created.json()["session_id"]
    with (
        client.websocket_connect(f"/ws/events?session_id={session_id}", headers=ORIGIN) as events,
        client.websocket_connect(f"/ws/frames?session_id={session_id}", headers=ORIGIN) as frames,
    ):
        frames.send_json({"type": "stream.init", "width": 320, "height": 180, "encoding": "jpeg"})
        assert frames.receive_json()["type"] == "stream.ready"
        frames.send_bytes(frame()[0])
        for _ in range(20):
            message = events.receive_json()
            if message["type"] == "people.live":
                break
        assert message["session_id"] == session_id
        assert message["people"][0]["track_id"] == 1


def test_alerts_from_before_durations_are_backfilled_once(client):
    store = client.app.state.store
    asha = store.enroll("Asha", [], "m")["id"]
    started = utcnow() - timedelta(hours=2)
    alert = event(
        asha, "Asha", "head_down", started, event_id="old", detected_at=started.isoformat()
    )
    store.save_event(alert, "old")
    demo = {**alert, "event_id": "demo", "source": "demo", "demo": True}
    store.save_event(demo, "demo")
    # Shown straight away, without a restart.
    assert client.get("/api/v1/insights/summary").json()["total_activities"] == 1
    assert store.backfill_intervals() == 0
    (interval,) = intervals(client)
    assert interval["event_id"] == "old" and interval["end_reason"] == "unknown"
    assert interval["duration_seconds"] is None
    summary = client.get("/api/v1/insights/summary").json()
    assert summary["total_activities"] == 1 and summary["total_duration_seconds"] == 0


def test_an_alert_backfilled_before_its_interval_opens_counts_once(client):
    store = client.app.state.store
    started = utcnow() - timedelta(seconds=5)
    alert = event(None, "Unknown person", "hand_raised", started, detected_at=utcnow().isoformat())
    store.save_event(alert, "race")
    assert store.backfill_intervals() == 1  # An insights query got in first.
    interval_id = store.open_interval(alert)
    (interval,) = intervals(client)
    assert interval["id"] == interval_id and interval["ended_at"] is None
    store.close_interval(interval_id, utcnow().isoformat(), "released")
    assert intervals(client)[0]["duration_seconds"] >= 5
