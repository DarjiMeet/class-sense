import asyncio
import contextlib
import functools
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import yaml
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse

from app import insights
from app.chat import InsightTools
from app.chat import answer as chat_answer
from app.db import Store
from app.models import decode_image
from app.recording import SessionRecorder, delete_recording, list_recordings, recording_path
from app.review import summarize
from app.schemas import (
    AlertConfig,
    CameraRequest,
    ChatRequest,
    ModelChoice,
    PersonRename,
    ReviewIn,
    StreamInit,
)
from app.settings import Settings
from app.worker import (
    CameraSession,
    EventBus,
    FrameRateGate,
    Pipeline,
    make_event,
    settle_intervals,
)

# WebSocket close code telling a dashboard its camera session was taken over elsewhere.
SESSION_REPLACED = 4001

MAX_FRAME_BYTES = 1_000_000
# How often the live insights board is refreshed while nobody's activities change.
LIVE_INTERVAL_SECONDS = 1.0
# Reference photos per upload, and in total per person (added later in edit mode).
MAX_UPLOAD_PHOTOS = 5
MAX_REFERENCES = 20


def create_app(settings: Settings | None = None, pipeline_factory=Pipeline):
    settings = settings or Settings()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
    bus, sessions = EventBus(), {}
    session_lock = asyncio.Lock()
    browser_token = secrets.token_urlsafe(32)
    pipeline = store = None
    shutting_down = False

    async def run_sync(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(
            executor, functools.partial(fn, *args)
        )

    def recordings_folder():
        return settings.resolved(settings.data_dir) / "recordings"

    async def stop_session(session, code=1000, reason=""):
        session.closed = True
        sessions.pop(session.id, None)
        # Ending a session finishes its recording, so the file is always playable.
        if session.recorder:
            recorder, session.recorder = session.recorder, None
            await asyncio.to_thread(recorder.stop)
        for ws in ([session.frame_socket] if session.frame_socket else []) + list(
            session.event_sockets
        ):
            with contextlib.suppress(Exception):
                await ws.close(code=code, reason=reason)
        if session.task:
            session.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await session.task
        # After any in-flight frame on the inference thread, so no interval opens behind it.
        if session.open_intervals:
            await run_sync(settle_intervals, store, session, None, "session_end")
        # The next session resets tracking on the same executor, after any in-flight inference.
        # Remove the reservation before awaits so a cancelled socket handler cannot leak it.

    async def maintenance():
        while True:
            await asyncio.sleep(15)
            await asyncio.to_thread(store.purge, settings.retention_days)
            for session in list(sessions.values()):
                if time.monotonic() - session.last_received > 60:
                    await stop_session(session)

    @asynccontextmanager
    async def lifespan(app):
        nonlocal pipeline, store, shutting_down
        store = Store(settings.resolved(settings.data_dir))
        defaults = yaml.safe_load(
            (Path(__file__).parents[1] / "config/alert_rules.yaml").read_text()
        )
        if store.config("alerts") is None:
            store.set_config("alerts", defaults)
        store.purge(settings.retention_days)
        store.close_dangling()
        pipeline = pipeline_factory(settings, store)
        app.state.store, app.state.pipeline, app.state.sessions = store, pipeline, sessions
        await run_sync(pipeline.initialize)
        janitor = asyncio.create_task(maintenance())
        yield
        shutting_down = True
        janitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await janitor
        for session in list(sessions.values()):
            await stop_session(session)
        executor.shutdown(wait=True, cancel_futures=True)
        pipeline.close()
        store.engine.dispose()

    app = FastAPI(title="Poselytics Activity Monitor", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )

    def authorized(connection):
        origin = connection.headers.get("origin")
        if origin is not None and origin not in settings.origins:
            return False
        bearer = connection.headers.get("authorization", "")
        if settings.dev_api_token and secrets.compare_digest(
            bearer, f"Bearer {settings.dev_api_token}"
        ):
            return True
        token = connection.cookies.get("monitor_auth", "")
        return bool(token and secrets.compare_digest(token, browser_token))

    def require_auth(request: Request):
        if not authorized(request):
            raise HTTPException(401, "Local authentication required. Refresh the dashboard")

    @app.middleware("http")
    async def guard_http_body(request: Request, call_next):
        if request.url.path.startswith("/api/v1/") and request.method != "OPTIONS":
            if request.url.path != "/api/v1/auth/local" and not authorized(request):
                return JSONResponse({"detail": "Local authentication required"}, status_code=401)
            # Reject before multipart parsing/spooling. Browser uploads have Content-Length.
            if request.headers.get("transfer-encoding"):
                return JSONResponse(
                    {"detail": "Chunked REST uploads are not supported"}, status_code=411
                )
            try:
                size = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
            if size < 0 or size > 41_000_000:
                return JSONResponse({"detail": "Request body exceeds 41 MB"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/v1/auth/local")
    def local_auth(request: Request, response: Response):
        host = request.client.host if request.client else ""
        origin = request.headers.get("origin")
        local = host in {"127.0.0.1", "::1", "testclient"} and origin in settings.origins
        # Remote browsers only via an explicitly configured (and externally protected) origin.
        remote = origin in settings.remote_origins
        if settings.app_env != "development" or not (local or remote):
            raise HTTPException(
                403,
                "Local cookie authentication is available only to the configured local dashboard",
            )
        response.set_cookie(
            "monitor_auth", browser_token, httponly=True, samesite="strict", max_age=43200
        )
        return {"authenticated": True}

    auth = [Depends(require_auth)]

    @app.get("/api/v1/system/status", dependencies=auth)
    def system_status():
        return {
            "device": pipeline.device,
            "hardware": pipeline.hardware,
            "models": pipeline.status,
            "sessions": [s.metrics() for s in sessions.values()],
            "target_fps": settings.inference_target_fps,
            "face_threshold_calibrated": settings.face_match_threshold is not None,
        }

    @app.get("/api/v1/people", dependencies=auth)
    def people():
        return store.people()

    @app.post("/api/v1/people", dependencies=auth, status_code=201)
    async def enroll(
        name: str = Form(..., min_length=1, max_length=80),
        consent: bool = Form(...),
        images: list[UploadFile] = File(...),
    ):
        if not consent:
            raise HTTPException(422, "Explicit permission is required for enrollment")
        if not name.strip():
            raise HTTPException(422, "Enter a name")
        vectors = await reference_vectors(images)
        person = await run_sync(store.enroll, name.strip(), vectors, pipeline.face.model_id)
        pipeline.gallery_revision += 1
        return person

    @app.post("/api/v1/people/{person_id}/images", dependencies=auth)
    async def add_images(
        person_id: str,
        consent: bool = Form(...),
        images: list[UploadFile] = File(...),
    ):
        """More reference photos for an enrolled person, e.g. other angles or lighting."""
        if not consent:
            raise HTTPException(422, "Explicit permission is required for new reference photos")
        person = next((p for p in await run_sync(store.people) if p["id"] == person_id), None)
        if person is None:
            raise HTTPException(404, "Person not found")
        if person["reference_count"] + len(images) > MAX_REFERENCES:
            room = max(MAX_REFERENCES - person["reference_count"], 0)
            raise HTTPException(
                422, f"Up to {MAX_REFERENCES} reference photos per person; add at most {room} more"
            )
        vectors = await reference_vectors(images)
        try:
            person = await run_sync(
                store.add_references, person_id, vectors, pipeline.face.model_id, MAX_REFERENCES
            )
        except LookupError as exc:
            raise HTTPException(404, "Person not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        pipeline.gallery_revision += 1
        return person

    async def reference_vectors(images):
        """Face embeddings for uploaded reference photos; the images are not kept."""
        if not 1 <= len(images) <= MAX_UPLOAD_PHOTOS:
            raise HTTPException(422, "Upload between one and five reference photos")
        if not pipeline.face:
            raise HTTPException(
                503, "Face enrollment is unavailable. Install and enable the local face model first"
            )
        vectors = []
        for number, upload in enumerate(images, 1):
            # Name the photo, so a rejected one can be removed from a batch.
            which = f"Photo {number}: " if len(images) > 1 else ""
            if upload.content_type not in {"image/jpeg", "image/png", "image/webp"}:
                raise HTTPException(422, f"{which}Use JPEG, PNG or WebP images")
            data = await upload.read(8_000_001)
            try:
                image = await run_sync(decode_image, data)
                vectors.append(await run_sync(pipeline.face.enrollment, image))
            except ValueError as exc:
                raise HTTPException(422, f"{which}{exc}") from exc
        return vectors

    @app.patch("/api/v1/people/{person_id}", dependencies=auth)
    async def rename(person_id: str, body: PersonRename):
        name = body.display_name.strip()
        if not name:
            raise HTTPException(422, "Enter a name")
        if not await run_sync(store.rename, person_id, name):
            raise HTTPException(404, "Person not found")
        pipeline.gallery_revision += 1
        return {"updated": True}

    @app.delete("/api/v1/people/{person_id}", dependencies=auth)
    async def remove(person_id: str):
        # Serialize deletion with inference so no in-flight event can reintroduce this identity.
        if not await run_sync(store.remove, person_id):
            raise HTTPException(404, "Person not found")
        pipeline.gallery_revision += 1
        bus.publish({"type": "people.changed"})
        return {"deleted": True}

    @app.get("/api/v1/events", dependencies=auth)
    def events(limit: int = Query(100, ge=1, le=500), camera_id: str | None = None):
        return store.events(limit, camera_id)

    @app.delete("/api/v1/events", dependencies=auth)
    async def purge_events():
        await run_sync(store.purge)
        bus.publish({"type": "events.cleared"})
        return {"deleted": True}

    @app.put("/api/v1/events/{event_id}/review", dependencies=auth)
    async def review_event(event_id: str, body: ReviewIn):
        review = await run_sync(
            store.set_review, event_id, body.verdict, body.true_activity, body.note
        )
        if review is None:
            raise HTTPException(404, "Alert not found")
        return review

    @app.delete("/api/v1/events/{event_id}/review", dependencies=auth)
    async def clear_review(event_id: str):
        return {"deleted": await run_sync(store.clear_review, event_id)}

    @app.get("/api/v1/reviews/summary", dependencies=auth)
    def review_summary():
        return summarize(store.events(limit=1_000_000))

    @app.get("/api/v1/models", dependencies=auth)
    def models():
        return pipeline.model_choices()

    @app.put("/api/v1/models", dependencies=auth)
    async def choose_models(body: ModelChoice):
        for kind in ("pose", "objects"):
            name = getattr(body, kind)
            if name is None:
                continue
            if not pipeline.model_choices()[kind]["loaded"]:
                raise HTTPException(409, f"The {kind} model is not enabled in .env")
            try:
                # On the inference thread, between frames; tracking restarts afterwards.
                await run_sync(pipeline.use_model, kind, name)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                raise HTTPException(500, f"Could not load {name}: {exc}") from exc
        choices = pipeline.model_choices()
        await run_sync(
            store.set_config,
            "models",
            {kind: choices[kind]["current"] for kind in ("pose", "objects")},
        )
        return choices

    @app.get("/api/v1/alerts/config", dependencies=auth)
    def alerts():
        return pipeline.config

    @app.put("/api/v1/alerts/config", dependencies=auth)
    async def update_alerts(config: AlertConfig):
        await run_sync(store.set_config, "alerts", config.model_dump())
        pipeline.config = config
        return config

    async def reply(session, payload):
        """Message the tab streaming this camera; the intake loop and worker both send."""
        socket = session.frame_socket
        if socket is None:
            return
        async with session.send_lock:
            with contextlib.suppress(Exception):
                await socket.send_json(payload)

    def frame_done(seq):
        # Every received frame is acknowledged exactly once, analysed or skipped, so the
        # browser can send the next one as soon as there is capacity (ack-based pacing).
        return {"type": "frame.done", "seq": seq}

    async def worker(session):
        while not shutting_down and not session.closed:
            packet = await session.queue.get()
            start = time.monotonic()
            answer = frame_done(packet[2])
            try:
                new_events = await run_sync(pipeline.process, session, packet)
                if session.closed:
                    continue
                session.processed += 1
                session.processed_times.append(time.monotonic())
                session.last_processed = time.monotonic()
                session.processing_ms = round((time.monotonic() - start) * 1000, 2)
                session.error = None
                for event in new_events:
                    bus.publish(event)
                    if session.recorder:
                        session.recorder.add_alert(event)
                publish_live(session)
                # Boxes go only to the tab streaming this camera, never onto the shared bus;
                # they double as this frame's acknowledgement.
                if session.detections:
                    answer = session.detections
            except ValueError as exc:
                session.invalid += 1
                session.error = str(exc)
            except Exception:
                session.error = "Inference failed. Check model setup and restart monitoring"
            finally:
                session.queue.task_done()
                await reply(session, answer)
                bus.publish({"type": "stream.status", **session.metrics()})

    def publish_live(session):
        """Who is doing what, on every change and at least once a second while in view."""
        if session.live is None:
            return
        signature = tuple(
            (p["track_id"], p["person_id"], tuple(a["activity"] for a in p["activities"]))
            for p in session.live
        )
        now = time.monotonic()
        if signature != session.live_signature or now - session.live_sent >= LIVE_INTERVAL_SECONDS:
            session.live_signature, session.live_sent = signature, now
            bus.publish(insights.live_message(session))

    @app.post("/api/v1/cameras/sessions", dependencies=auth, status_code=201)
    async def create_session(body: CameraRequest):
        async with session_lock:
            return await start_session(body)

    async def start_session(body):
        # One camera at a time: the newest start takes over, so a forgotten tab can never
        # lock other devices out. The previous tab is told why and stops retrying.
        for previous in list(sessions.values()):
            await stop_session(
                previous, SESSION_REPLACED, "Monitoring moved to another tab or device"
            )
        session = CameraSession(
            id=str(uuid4()),
            camera_id=body.camera_id,
            mode=body.mode,
            fps=min(body.fps, settings.inference_target_fps),
            queue=asyncio.Queue(settings.frame_queue_max),
        )
        sessions[session.id] = session  # Reserve before awaiting tracker reset.
        await run_sync(pipeline.reset)
        session.task = asyncio.create_task(worker(session))
        return {
            "session_id": session.id,
            "camera_id": session.camera_id,
            "fps": session.fps,
            "max_size": settings.stream_max_size,
            "mode": session.mode,
        }

    @app.delete("/api/v1/cameras/sessions/{session_id}", dependencies=auth)
    async def end_session(session_id: str):
        session = sessions.get(session_id)
        if not session:
            raise HTTPException(404, "Session not found")
        await stop_session(session)
        return {"stopped": True}

    @app.post("/api/v1/cameras/sessions/{session_id}/demo", dependencies=auth)
    async def demo_event(session_id: str):
        session = sessions.get(session_id)
        if not session or session.mode != "demo":
            raise HTTPException(409, "Start an explicitly labeled demo session first")
        session.last_received = time.monotonic()
        event = make_event(session, 1, None, "demo")
        event["display_text"] = "Demo person raised a hand"
        event["person_name"] = "Demo person"
        await run_sync(store.save_event, event, event["event_id"])
        bus.publish(event)
        return event

    def insight_rows(start, end, person_id, activity):
        start, end = insights.time_range(start, end)
        rows = store.intervals(start, end, person_id or None, activity, person_id == "unknown")
        names = {p["id"]: p["display_name"] for p in store.people()}
        return dict(start=start, end=end), rows, names

    # Insights filters: start/end are ISO date-times (default: today, local time); a
    # person_id of "unknown" selects people the camera did not recognize.
    @app.get("/api/v1/insights/summary", dependencies=auth)
    async def insights_summary(
        start: datetime | None = None,
        end: datetime | None = None,
        person_id: str | None = None,
        activity: str | None = None,
    ):
        period, rows, names = await asyncio.to_thread(insight_rows, start, end, person_id, activity)
        return {"period": period, **insights.summary(rows, names)}

    @app.get("/api/v1/insights/people", dependencies=auth)
    async def insights_people(
        start: datetime | None = None,
        end: datetime | None = None,
        activity: str | None = None,
    ):
        period, rows, names = await asyncio.to_thread(insight_rows, start, end, None, activity)
        return {"period": period, "people": insights.per_person(rows, names)}

    @app.get("/api/v1/insights/timeline", dependencies=auth)
    async def insights_timeline(
        start: datetime | None = None,
        end: datetime | None = None,
        person_id: str | None = None,
        activity: str | None = None,
        limit: int = Query(500, ge=1, le=2000),
    ):
        period, rows, names = await asyncio.to_thread(insight_rows, start, end, person_id, activity)
        return {
            "period": period,
            "total": len(rows),
            "intervals": insights.timeline(rows, names, limit=limit),
        }

    @app.get("/api/v1/insights/hourly", dependencies=auth)
    async def insights_hourly(
        start: datetime | None = None,
        end: datetime | None = None,
        person_id: str | None = None,
        activity: str | None = None,
    ):
        period, rows, _ = await asyncio.to_thread(insight_rows, start, end, person_id, activity)
        return {"period": period, "hours": insights.hourly(rows)}

    @app.get("/api/v1/insights/live", dependencies=auth)
    async def insights_live():
        return insights.live(list(sessions.values()))

    def chat_client():
        if not settings.chat_enabled or settings.groq_api_key is None:
            raise HTTPException(
                503, "The insights chatbot is off. Set CHAT_ENABLED=true and GROQ_API_KEY"
            )
        if getattr(app.state, "chat_client", None) is None:
            from groq import AsyncGroq

            app.state.chat_client = AsyncGroq(api_key=settings.groq_api_key.get_secret_value())
        return app.state.chat_client

    @app.get("/api/v1/chat/status", dependencies=auth)
    async def chat_status():
        enabled = settings.chat_enabled and settings.groq_api_key is not None
        return {"enabled": enabled, "model": settings.groq_model if enabled else None}

    @app.post("/api/v1/chat", dependencies=auth)
    async def chat(body: ChatRequest):
        client = chat_client()
        import groq

        try:
            return await chat_answer(
                client,
                settings.groq_model,
                [m.model_dump() for m in body.messages],
                InsightTools(store, sessions),
                settings.chat_max_tool_rounds,
            )
        except groq.RateLimitError:
            raise HTTPException(429, "Groq rate limit reached. Try again shortly") from None
        except groq.AuthenticationError:
            raise HTTPException(502, "Groq rejected the API key. Check GROQ_API_KEY") from None
        except groq.APIError as exc:
            raise HTTPException(502, f"The chatbot could not reach Groq: {exc}") from None

    @app.post("/api/v1/cameras/sessions/{session_id}/recording", dependencies=auth)
    async def start_recording(session_id: str):
        session = sessions.get(session_id)
        if not session or session.mode != "live":
            raise HTTPException(409, "Start live monitoring before recording")
        if not session.recorder:
            try:
                session.recorder = await asyncio.to_thread(SessionRecorder, recordings_folder())
            except RuntimeError as exc:
                raise HTTPException(503, str(exc)) from exc
        return session.recorder.status()

    @app.delete("/api/v1/cameras/sessions/{session_id}/recording", dependencies=auth)
    async def stop_recording(session_id: str):
        session = sessions.get(session_id)
        if not session or not session.recorder:
            raise HTTPException(409, "This session is not being recorded")
        recorder, session.recorder = session.recorder, None
        return await asyncio.to_thread(recorder.stop)

    @app.get("/api/v1/recordings", dependencies=auth)
    def recordings():
        return list_recordings(recordings_folder())

    @app.get("/api/v1/recordings/{name}", dependencies=auth)
    def download_recording(name: str):
        path = recording_path(recordings_folder(), name)
        if path is None:
            raise HTTPException(404, "Recording not found")
        return FileResponse(path, media_type="video/mp4", filename=name)

    @app.delete("/api/v1/recordings/{name}", dependencies=auth)
    def remove_recording(name: str):
        if not delete_recording(recordings_folder(), name):
            raise HTTPException(404, "Recording not found")
        return {"deleted": True}

    def get_ws_session(ws):
        if not authorized(ws) or ws.headers.get("origin") not in settings.origins:
            return None
        return sessions.get(ws.query_params.get("session_id", ""))

    @app.websocket("/ws/frames")
    async def frames(ws: WebSocket):
        session = get_ws_session(ws)
        if session is None or session.closed or session.frame_socket:
            await ws.close(code=1008)
            return
        session.frame_socket = ws
        await ws.accept()
        try:
            init = StreamInit.model_validate(await asyncio.wait_for(ws.receive_json(), timeout=10))
            await ws.send_json({"type": "stream.ready", "fps": session.fps})
            gate = FrameRateGate(session.fps)
            while not session.closed:
                raw = await ws.receive_bytes()
                now = time.monotonic()
                session.last_received = now
                if len(raw) > MAX_FRAME_BYTES:
                    await ws.close(code=1009, reason="Frame exceeds 1 MB")
                    break
                session.received += 1
                session.received_times.append(now)
                # Every frame goes to the recording, analysed or not, with the latest
                # overlay; the recorder drops frames rather than wait.
                if session.recorder:
                    session.recorder.add_frame(raw, now, session.detections)
                if not gate.allow(now):
                    session.dropped += 1
                    await reply(session, frame_done(session.received))
                    continue
                packet = (raw, time.time(), session.received, init.width, init.height)
                if session.queue.full():
                    stale = session.queue.get_nowait()
                    session.queue.task_done()
                    session.dropped += 1
                    await reply(session, frame_done(stale[2]))
                session.queue.put_nowait(packet)
        except WebSocketDisconnect:
            pass
        except (ValidationError, ValueError, KeyError, RuntimeError, asyncio.TimeoutError):
            with contextlib.suppress(RuntimeError):
                await ws.close(code=1008, reason="Send stream.init then binary JPEG frames")
        finally:
            session.frame_socket = None
            # Reconnect requires a fresh session, never reused tracker identities.
            if not session.closed:
                await stop_session(session)

    @app.websocket("/ws/events")
    async def event_socket(ws: WebSocket):
        session = get_ws_session(ws)
        if session is None or session.closed or len(session.event_sockets) >= 4:
            await ws.close(code=1008)
            return
        session.event_sockets.add(ws)
        await ws.accept()
        queue = bus.subscribe()

        async def receive_until_closed():
            while True:
                await ws.receive_text()

        disconnected = asyncio.create_task(receive_until_closed())
        message_task = None
        try:
            await ws.send_json({"type": "stream.status", **session.metrics()})
            while not session.closed:
                message_task = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {message_task, disconnected}, timeout=10, return_when=asyncio.FIRST_COMPLETED
                )
                if disconnected in done:
                    await disconnected
                    break
                if message_task in done:
                    message = message_task.result()
                else:
                    message_task.cancel()
                    message = {"type": "heartbeat"}
                if message.get("camera_session_id", session.id) != session.id:
                    continue
                if message.get("session_id", session.id) != session.id:
                    continue
                await ws.send_json(message)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for task in [disconnected, message_task]:
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(
                        asyncio.CancelledError, WebSocketDisconnect, RuntimeError
                    ):
                        await task
            bus.subscribers.discard(queue)
            session.event_sockets.discard(ws)
            if session.mode == "demo" and not session.event_sockets and not session.closed:
                await stop_session(session)

    return app


app = create_app()
