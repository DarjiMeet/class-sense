import asyncio
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np

from app.activity import (
    HEAD_RELEASE_SECONDS,
    MIN_KEYPOINT_SCORE,
    EventEngine,
    HeadBaseline,
    Phase,
    Timing,
    arm_reaching,
    head_check,
    head_shake_check,
    phone_activity,
    phone_near_wrists,
    posture_check,
    raise_check,
    walk_check,
    wave_check,
)
from app.models import (
    FaceRecognizer,
    IdentityConsensus,
    PoseC3DAdapter,
    PoseTracker,
    associate_faces,
    best_face_match,
    decode_image,
    select_device,
)
from app.objects import PhoneDetector, hand_region
from app.palm import PalmChecker, index_pointing, own_hands
from app.posec3d import (
    ACTION_ALERT_MARGIN,
    CLIP_LEN,
    MIN_VISIBLE_JOINTS,
    MIN_VISIBLE_POSES,
    RESULT_TTL_SECONDS,
    arm_visible_poses,
    sample_history,
    visible_poses,
)
from app.reid import AppearanceMemory, BodyEmbedder
from app.schemas import AlertConfig, utcnow

# Overlapping boxes of similar size can swap tracker IDs. A much smaller box is someone
# further back, which ByteTrack's IoU matching keeps apart, so it leaves names alone.
CROSSING_OVERLAP = 0.25
CROSSING_AREA_RATIO = 0.4
# While crossing, a name survives if the body still resembles its learned appearance.
BODY_KEEP_SLACK = 0.1
BODY_VOTES = 3  # Consecutive body matches (one per re-ID update) before naming a track.
# A palm seen this recently still counts while a raise is being confirmed, so one missed
# hand detection does not restart the confirmation.
PALM_GRACE_SECONDS = 0.6
# Face boxes on frames between recognition rechecks are only drawn, so they are
# detected at this smaller size; rechecks use FACE_DETECTION_SIZE for recognition.
OVERLAY_FACE_SIZE = 640
# A finger-shape result is reused this long, so the hand model is not run every frame.
POINT_RECHECK_SECONDS = 0.25
# Hand landmarks stay on the live preview this long after the hand search that found them.
HAND_MARKS_SECONDS = 0.6
# Phones are detected every PHONE_INTERVAL_SECONDS; a phone seen this recently still
# counts, so one missed detection does not restart a hold. Older boxes are dropped.
PHONE_GRACE_SECONDS = 0.75
PHONE_STALE_SECONDS = 2.0
# Without a visible elbow, the hand search around a phone spans this many phone sizes.
PHONE_HAND_REACH = 1.2
PHONE_RELEASE_SECONDS = 1.5
# A walk ends once the person has stood still this long.
WALK_RELEASE_SECONDS = 1.5
# A wave ends after this long without swinging.
# Waves no longer notify, but a wave held this long is still never a hand raise.
WAVE_CONFIRM_SECONDS = 1.0
WAVE_RELEASE_SECONDS = 1.0
# The one PoseC3D (NTU60) action used.
POSEC3D_ACTION = "clapping"
# Ultralytics models that can be switched at runtime: kind -> settings field.
MODEL_FIELDS = {"pose": "yolo_pose_weights", "objects": "object_model_path"}
# Head shaking ends after this long without another turn.
SHAKE_RELEASE_SECONDS = 0.8
# Sitting down and standing up are moments: the rule reports one for a few seconds
# after the move, so a short confirmation is enough to ride out a single frame.
POSTURE_CONFIRM_SECONDS = 0.3
POSTURE_RELEASE_SECONDS = 0.5
POSTURES = ("sitting_down", "standing_up")
# Below this width (frame pixels) a face is too small to match reliably, so failing to
# match is no evidence against a name. A small face that does match still counts.
MIN_FACE_EVIDENCE_PX = 48


FPS_WINDOW_SECONDS = 5.0


class FrameRateGate:
    """Caps a camera's sustained frame rate while tolerating uneven arrival times.

    Browsers send frames on a timer, but encoding and the network deliver them unevenly
    (70 ms apart, then 180 ms). A fixed minimum gap drops every early frame even when the
    pipeline is idle; this token bucket allows short bursts and still never exceeds the
    target rate over time. Overload is handled separately by the bounded frame queue.
    """

    def __init__(self, fps, burst=2.0):
        self.fps, self.burst = fps, burst
        self.tokens, self.updated = burst, None

    def allow(self, now):
        if self.updated is not None:
            self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.fps)
        self.updated = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True


class EventBus:
    def __init__(self):
        self.subscribers = set()

    def subscribe(self):
        queue = asyncio.Queue(maxsize=100)
        self.subscribers.add(queue)
        return queue

    def publish(self, payload):
        for queue in tuple(self.subscribers):
            if queue.full():
                queue.get_nowait()  # REST history fills missed activity events on reconnect.
            queue.put_nowait(payload)


@dataclass
class CameraSession:
    id: str
    camera_id: str
    mode: str
    fps: int
    queue: asyncio.Queue
    started: float = field(default_factory=time.monotonic)
    last_received: float = field(default_factory=time.monotonic)
    received: int = 0
    processed: int = 0
    dropped: int = 0
    invalid: int = 0
    tracked: int = 0
    recognized: int = 0
    processing_ms: float | None = None
    error: str | None = None
    frame_socket: object = None
    event_sockets: set = field(default_factory=set)
    task: asyncio.Task | None = None
    closed: bool = False
    states: EventEngine = field(default_factory=EventEngine)
    identities: dict = field(default_factory=dict)
    buffers: dict = field(default_factory=dict)
    last_seen: dict = field(default_factory=dict)
    generations: dict = field(default_factory=dict)
    head_baselines: dict = field(default_factory=dict)
    palm_seen: dict = field(default_factory=dict)  # raise key -> last open-palm time
    point_seen: dict = field(default_factory=dict)  # point key -> (time, result)
    hand_marks: dict = field(default_factory=dict)  # track -> (time, hands for the overlay)
    hand_jobs: dict = field(default_factory=dict)  # point key -> running hand search
    phones: list = field(default_factory=list)  # Latest phone boxes: [(xyxy, score)].
    last_phone: float = -10
    model_generation: int = 0  # Pipeline models this session's tracking state came from.
    phone_seen: dict = field(default_factory=dict)  # raise key -> (time, activity)
    # Track -> phone activity, judged on the frame the phones were detected in.
    phone_holders: dict = field(default_factory=dict)
    bodies: dict = field(default_factory=dict)
    body_votes: dict = field(default_factory=dict)
    appearances: AppearanceMemory = field(default_factory=AppearanceMemory)
    last_body: float = -10
    last_face: float = -10
    last_action: float = -10
    last_processed: float = 0
    experimental: list = field(default_factory=list)
    actions: dict = field(default_factory=dict)
    action_track: int = -1
    action_error: str | None = None
    action_status: str | None = None
    action_votes: dict = field(default_factory=dict)  # track -> (label, count, since)
    action_alerted: dict = field(default_factory=dict)  # track -> label already sent
    action_last_alert: dict = field(default_factory=dict)
    action_alert_count: int = 0
    detections: dict | None = None
    # State key -> [interval ID, wall time the activity was last seen], until released.
    open_intervals: dict = field(default_factory=dict)
    # Who is in view and what they are doing right now, for the live insights board.
    live: list | None = None
    live_sent: float = 0
    live_signature: tuple = ()
    recorder: object = None  # SessionRecorder while this session is being recorded.
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    received_times: deque = field(default_factory=lambda: deque(maxlen=256))
    processed_times: deque = field(default_factory=lambda: deque(maxlen=256))

    def metrics(self):
        now = time.monotonic()
        elapsed = max(0.001, now - self.started)

        def recent_rate(times):
            # Rate over the last few seconds, so a slow start does not drag the figure for
            # the rest of the session.
            window = min(FPS_WINDOW_SECONDS, elapsed)
            return round(sum(t >= now - window for t in times) / max(window, 0.001), 2)

        stale = time.monotonic() - self.last_processed > 2.5
        return dict(
            session_id=self.id,
            camera_id=self.camera_id,
            mode=self.mode,
            received=self.received,
            processed=self.processed,
            dropped=self.dropped,
            invalid=self.invalid,
            ingress_fps=recent_rate(self.received_times),
            processed_fps=recent_rate(self.processed_times),
            processing_ms=self.processing_ms,
            tracked=0 if stale else self.tracked,
            recognized=0 if stale else self.recognized,
            queue_depth=self.queue.qsize(),
            error=self.error,
            experimental_actions=self.experimental,
            experimental_error=self.action_error,
            experimental_status=self.action_status,
            stale=stale,
            recording=self.recorder.status() if self.recorder else None,
        )


class Pipeline:
    def __init__(self, settings, store):
        self.settings, self.store = settings, store
        self.pose = self.face = self.action = self.reid = self.palm = self.phone = None
        self.status = {}
        self.device = "cpu"
        self.hardware = {}
        self.gallery_revision = 0
        self.loaded_revision = -1
        self.gallery = []
        self.config = AlertConfig(**store.config("alerts", AlertConfig().model_dump()))
        # Models chosen on the Settings page outrank .env, while their files still exist.
        chosen = {
            setting: path
            for kind, setting in MODEL_FIELDS.items()
            if (name := store.config("models", {}).get(kind))
            and (path := settings.resolved(getattr(settings, setting)).parent / name).is_file()
        }
        if chosen:
            self.settings = settings.model_copy(update=chosen)
        self.model_generation = 0  # Bumped on every model switch.
        # MediaPipe runs on the CPU and releases the GIL, so hand searches run here while the
        # inference thread keeps the GPU busy (33 ms together instead of 54 ms in turn).
        self.hand_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hands")

    def close(self):
        self.hand_pool.shutdown(wait=False, cancel_futures=True)

    def model_names(self):
        """The models deciding alerts right now, recorded on each alert for reviews."""
        return {
            kind: self.settings.resolved(getattr(self.settings, setting)).name
            if (self.pose if kind == "pose" else self.phone)
            else None
            for kind, setting in MODEL_FIELDS.items()
        }

    def model_choices(self):
        """Per kind: the model in use, how it runs, and the weights it can switch to."""
        choices = {}
        for kind, setting in MODEL_FIELDS.items():
            current = self.settings.resolved(getattr(self.settings, setting))
            component = self.pose if kind == "pose" else self.phone
            choices[kind] = dict(
                current=current.name,
                loaded=component is not None,
                runtime=getattr(component, "runtime", None),
                options=[
                    dict(name=path.name, tensorrt=path.with_suffix(".engine").is_file())
                    for path in yolo_weights(current.parent, kind)
                ],
            )
        choices["tensorrt_enabled"] = self.settings.tensorrt_enabled
        return choices

    def use_model(self, kind, name):
        """Load another pose model or object detector in place of the current one.

        Runs on the inference thread, between frames. Tracking restarts with the new model.
        """
        field = MODEL_FIELDS[kind]
        folder = self.settings.resolved(getattr(self.settings, field)).parent
        if name not in {path.name for path in yolo_weights(folder, kind)}:
            raise ValueError(f"No {kind} model named {name} in {folder}")
        settings = self.settings.model_copy(update={field: folder / name})
        component = (PoseTracker if kind == "pose" else PhoneDetector)(settings, self.device)
        if kind == "pose":
            self.pose = component
        else:
            self.phone = component
        self.settings = settings
        status = "objects" if kind == "objects" else "pose"
        self.status[status] = {"state": "ready", "detail": self.model_detail(status, component)}
        self.model_generation += 1

    def model_detail(self, name, component):
        if name == "pose":
            return f"{self.settings.yolo_pose_weights.stem} on {self.device}, {component.runtime}"
        return (
            f"{self.settings.object_model_path.stem} COCO detector on {self.device}, "
            f"{component.runtime}; phones for the phone-use rule"
        )

    def initialize(self):
        try:
            self.device, self.hardware = select_device(self.settings.model_device)
        except Exception as exc:
            self.status["device_error"] = str(exc)
            for name in ["pose", "face", "hand", "objects", "reid", "posec3d"]:
                self.status[name] = {"state": "unavailable", "detail": str(exc)}
            return
        for name, enabled, adapter in [
            ("pose", self.settings.pose_enabled, PoseTracker),
            ("face", self.settings.face_recognition_enabled, FaceRecognizer),
            ("hand", self.settings.palm_check_enabled, PalmChecker),
            ("objects", self.settings.phone_detection_enabled, PhoneDetector),
            ("reid", self.settings.reid_enabled, BodyEmbedder),
            ("posec3d", self.settings.posec3d_enabled, PoseC3DAdapter),
        ]:
            if not enabled:
                self.status[name] = {
                    "state": "disabled",
                    "detail": "Enable in .env after setup",
                }
                continue
            try:
                component = adapter(self.settings, self.device)
                setattr(
                    self,
                    {"posec3d": "action", "hand": "palm", "objects": "phone"}.get(name, name),
                    component,
                )
                self.status[name] = {
                    "state": "ready",
                    "detail": f"SlowOnly R50, NTU60 cross-subject, on {self.device}; "
                    "experimental; used only for clapping"
                    if name == "posec3d"
                    else "Model loaded",
                }
                if name in ("pose", "objects"):
                    self.status[name]["detail"] = self.model_detail(name, component)
                if name == "hand":
                    self.status[name]["detail"] = (
                        "MediaPipe hand landmarks (CPU); hand raises start only with an "
                        "open palm fully in view"
                    )
                if name == "reid":
                    self.status[name]["detail"] = (
                        f"YOLO26n-ReID on {component.device}; learns appearance from "
                        "face-verified people"
                    )
                if name == "face":
                    self.status[name]["runtime"] = component.runtime_status
                    self.status[name]["detail"] = (
                        f"{component.runtime_status['detector']}: "
                        f"{component.runtime_status['detector_device']}; "
                        f"AuraFace: {component.runtime_status['recognizer_device']}"
                    )
                    if component.runtime_status["fallback_reason"]:
                        self.status[name]["detail"] += (
                            f" ({component.runtime_status['fallback_reason']})"
                        )
            except Exception as exc:
                self.status[name] = {"state": "unavailable", "detail": str(exc)}
        if self.face:
            for legacy in self.face.legacy_model_ids:
                self.store.relabel_people(legacy, self.face.model_id)
        if self.face and self.settings.face_match_threshold is None:
            self.status["face"]["detail"] += (
                "; enrollment ready; matching gated until FACE_MATCH_THRESHOLD is calibrated"
            )

    def reset(self):
        if self.pose:
            self.pose.reset()

    def process(self, session, packet):
        raw, received_at, seq, width, height = packet
        image = decode_image(raw, frame=True)
        if image.shape[:2] != (height, width):
            raise ValueError("Frame dimensions differ from stream.init")
        now = time.monotonic()
        session.detections = None
        if session.mode == "demo":
            return []
        if not self.pose:
            if self.face:
                faces = self.face.faces(image, embed=False, detect_size=OVERLAY_FACE_SIZE)
                session.detections = frame_overlay(image, seq, faces, {}, {}, now)
            return []
        # A long interruption, or a switched model, invalidates tracker continuity and
        # cached identities.
        if (
            session.last_processed and now - session.last_processed > 2.5
        ) or session.model_generation != self.model_generation:
            session.model_generation = self.model_generation
            self.reset()
            session.identities.clear()
            session.buffers.clear()
            session.last_seen.clear()
            session.head_baselines.clear()
            session.palm_seen.clear()
            session.point_seen.clear()
            session.hand_marks.clear()
            session.hand_jobs.clear()
            session.phone_seen.clear()
            session.phone_holders.clear()
            session.phones = []
            session.bodies.clear()
            session.action_votes.clear()
            session.action_alerted.clear()
            session.action_last_alert.clear()
            session.actions.clear()
            session.experimental.clear()
            session.action_error = None
            session.action_status = "Collecting about 4 seconds of steady tracking."
            session.action_track = -1
            session.last_action = -10
            session.body_votes.clear()
            session.states = EventEngine()
        poses = self.pose.observe(image)
        session.tracked = len(poses)
        for track in list(session.last_seen):
            if now - session.last_seen[track] > 2.5:
                session.identities.pop(track, None)
                session.buffers.pop(track, None)
                session.last_seen.pop(track)
                session.head_baselines.pop(track, None)
                session.palm_seen.pop(f"{track}:{session.generations.get(track, 0)}", None)
                session.bodies.pop(track, None)
                session.body_votes.pop(track, None)
                session.actions.pop(track, None)
                session.action_votes.pop(track, None)
                session.action_alerted.pop(track, None)
                session.action_last_alert.pop(track, None)
                key = f"{track}:{session.generations.get(track, 0)}"
                session.states.states.pop(key, None)
                session.states.states.pop(f"{key}:head", None)
                session.states.states.pop(f"{key}:point", None)
                session.point_seen.pop(f"{key}:point", None)
                session.hand_marks.pop(track, None)
                session.hand_jobs.pop(f"{key}:point", None)
                session.phone_seen.pop(key, None)
                session.phone_holders.pop(track, None)
                for activity in (
                    "phone_use",
                    "walk",
                    "wave",
                    "shake",
                    *POSTURES,
                ):
                    session.states.states.pop(f"{key}:{activity}", None)
        if self.loaded_revision != self.gallery_revision:
            self.gallery = self.store.gallery(self.face.model_id) if self.face else []
            session.identities.clear()
            session.appearances.clear()
            self.loaded_revision = self.gallery_revision
        for pose in poses:
            if pose.track_id not in session.last_seen:
                session.generations[pose.track_id] = session.generations.get(pose.track_id, 0) + 1
            session.last_seen[pose.track_id] = now
            session.buffers.setdefault(pose.track_id, deque(maxlen=160)).append((now, pose))
        body_updated = False
        if self.reid and now - session.last_body >= self.settings.reid_interval_seconds:
            vectors = self.reid.embed(image, [pose.bbox_xyxy for pose in poses])
            for pose, vector in zip(poses, vectors):
                previous = session.bodies.get(pose.track_id)
                if vector is not None and previous is not None:
                    # Smoothing rides out a single blurred or awkward crop.
                    vector = previous * 0.6 + vector * 0.4
                    vector = vector / np.linalg.norm(vector)
                if vector is not None:
                    session.bodies[pose.track_id] = vector
            session.last_body = now
            body_updated = True
        crowded = crowded_tracks(poses)
        faces = None
        if self.face and now - session.last_face >= self.settings.face_recheck_seconds:
            faces = self.face.faces(image)
            assignments = associate_faces(poses, faces)
            for pose in poses:
                identity = session.identities.setdefault(pose.track_id, IdentityConsensus())
                face = assignments.get(pose.track_id)
                key = f"{pose.track_id}:{session.generations[pose.track_id]}"
                head = session.states.states.get(f"{key}:head")
                # A hidden, unaligned or bowed face is no evidence either way.
                if (
                    face is None
                    or face.normed_embedding is None
                    or (head and head.phase in (Phase.PENDING, Phase.ACTIVE))
                ):
                    continue
                match, score = best_face_match(
                    face.normed_embedding,
                    self.gallery,
                    self.settings.face_match_threshold,
                )
                body = session.bodies.get(pose.track_id)
                held = identity.current(now)
                # Mid-action faces are often visible but unmatchable (a hand or cup in front,
                # motion blur, a turned head). That is no evidence against someone whose body
                # still matches; only a different enrolled face contradicts the name.
                if match is None and held and self.body_supports(session, held, body):
                    continue
                # Distant faces are too small to match; that says nothing about who it is.
                if match is None and face.bbox[2] - face.bbox[0] < MIN_FACE_EVIDENCE_PX:
                    continue
                # Learn appearance only from face-verified views nobody else overlaps.
                if (
                    identity.observe(match, now, score) == match
                    and match is not None
                    and body is not None
                    and pose.track_id not in crowded
                ):
                    session.appearances.learn(match, body)
            session.last_face = now
        elif self.face:
            faces = self.face.faces(image, embed=False, detect_size=OVERLAY_FACE_SIZE)
        threshold = self.settings.reid_match_threshold
        # Crossing people keep names only while their bodies still match; without re-ID
        # every crossing name is dropped until faces are reverified.
        for track in crowded:
            state = session.identities.get(track)
            identity = state.current(now) if state else None
            if identity is None:
                continue
            score = session.appearances.similarity(identity[0], session.bodies.get(track))
            if score is None or score < threshold - BODY_KEEP_SLACK:
                state.drop()
        if body_updated:
            self.name_by_body(session, poses, crowded, now)
        one_name_per_person(session, poses, now)
        events = []
        people = []
        live = []
        recognized = 0
        head_timing = Timing(
            confirm_seconds=self.config.head_down_seconds,
            release_seconds=HEAD_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        point_timing = Timing(
            confirm_seconds=self.config.pointing_seconds,
            release_seconds=self.config.release_seconds,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        phone_timing = Timing(
            confirm_seconds=self.config.phone_seconds,
            release_seconds=PHONE_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        walk_timing = Timing(
            confirm_seconds=self.config.walking_seconds,
            release_seconds=WALK_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        wave_timing = Timing(
            confirm_seconds=WAVE_CONFIRM_SECONDS,
            release_seconds=WAVE_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        shake_timing = Timing(
            confirm_seconds=self.config.head_shake_seconds,
            release_seconds=SHAKE_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        posture_timing = Timing(
            confirm_seconds=POSTURE_CONFIRM_SECONDS,
            release_seconds=POSTURE_RELEASE_SECONDS,
            cooldown_seconds=self.config.cooldown_seconds,
        )
        self.detect_phones(session, image, poses, now)
        for pose in poses:
            identity_state = session.identities.get(pose.track_id)
            identity = identity_state.current(now) if identity_state else None
            recognized += bool(identity)
            key = f"{pose.track_id}:{session.generations[pose.track_id]}"
            # Key stays session+track even if a face becomes recognized halfway through a hold.
            state = session.states.states.get(key)
            active = bool(state and state.phase == Phase.ACTIVE)
            history = session.buffers.get(pose.track_id, ())
            wave_key = f"{key}:wave"
            wave_state = session.states.states.get(wave_key)
            waving, _ = wave_check(
                history, now, active=bool(wave_state and wave_state.phase == Phase.ACTIVE)
            )
            session.states.update(wave_key, waving, now, wave_timing)
            wave_phase = session.states.states[wave_key].phase
            raised, reason = raise_check(pose, active)
            # A wave is a raised hand that moves: it never also starts a hand raise.
            if raised and not active and (waving or wave_phase in (Phase.PENDING, Phase.ACTIVE)):
                raised, reason = False, "waving"
            # Starting a raise also needs an open palm fully in view; holding one does not,
            # so turning the hand mid-raise does not cancel it.
            if raised and not active and self.palm:
                if now - session.palm_seen.get(key, float("-inf")) > PALM_GRACE_SECONDS:
                    palm, _ = self.palm.check(image, pose)
                    if palm:
                        session.palm_seen[key] = now
                    else:
                        raised, reason = False, "palm_not_visible"
            if session.states.update(key, raised, now, self.config):
                if self.config.hand_raised_enabled:
                    events += self.alert(session, key, pose.track_id, identity, received_at, now)
            head_key = f"{key}:head"
            head_state = session.states.states.get(head_key)
            baseline = session.head_baselines.setdefault(pose.track_id, HeadBaseline())
            down, variant, reading = head_check(
                pose, baseline, bool(head_state and head_state.phase == Phase.ACTIVE)
            )
            if session.states.update(head_key, down, now, head_timing):
                if self.config.head_down_enabled:
                    events += self.alert(
                        session,
                        head_key,
                        pose.track_id,
                        identity,
                        received_at,
                        now,
                        activity="head_down",
                        action=variant,
                    )
            head_phase = session.states.states[head_key].phase
            # Learn the upright position only while the head is clearly up.
            if down is False and head_phase == Phase.INACTIVE:
                baseline.observe(reading)
            shake_key = f"{key}:shake"
            shaking = None
            if self.config.head_shake_enabled:
                shake_state = session.states.states.get(shake_key)
                shaking, _ = head_shake_check(
                    history, now, active=bool(shake_state and shake_state.phase == Phase.ACTIVE)
                )
            if session.states.update(shake_key, shaking, now, shake_timing):
                if self.config.head_shake_enabled:
                    events += self.alert(
                        session,
                        shake_key,
                        pose.track_id,
                        identity,
                        received_at,
                        now,
                        activity="head_shake",
                    )
            shake_phase = session.states.states[shake_key].phase
            point_key = f"{key}:point"
            pointing = self.pointing_check(session, image, pose, poses, point_key, now)
            # An index finger stretched along a phone is using it, not pointing.
            phone_state = session.states.states.get(f"{key}:phone_use")
            if pointing and phone_state and phone_state.phase in (Phase.PENDING, Phase.ACTIVE):
                pointing = False
            if session.states.update(point_key, pointing, now, point_timing):
                if self.config.pointing_enabled:
                    events += self.alert(
                        session,
                        point_key,
                        pose.track_id,
                        identity,
                        received_at,
                        now,
                        activity="pointing",
                    )
            point_phase = session.states.states[point_key].phase
            phone = self.phone_check(session, pose, key, now)
            phone_state = None
            phone_key = f"{key}:phone_use"
            value = None if phone is False else phone == "phone_use"
            if session.states.update(phone_key, value, now, phone_timing):
                if self.config.phone_use_enabled:
                    events += self.alert(
                        session,
                        phone_key,
                        pose.track_id,
                        identity,
                        received_at,
                        now,
                        activity="phone_use",
                    )
            phase = session.states.states[phone_key].phase
            if phase in (Phase.PENDING, Phase.ACTIVE):
                phone_state = dict(activity="phone_use", phase=phase.value)
            walk_key = f"{key}:walk"
            walking = None
            if self.config.walking_enabled:
                walk_state = session.states.states.get(walk_key)
                walking, _ = walk_check(
                    session.buffers.get(pose.track_id, ()),
                    now,
                    active=bool(walk_state and walk_state.phase == Phase.ACTIVE),
                )
            if session.states.update(walk_key, walking, now, walk_timing):
                if self.config.walking_enabled:
                    events += self.alert(
                        session,
                        walk_key,
                        pose.track_id,
                        identity,
                        received_at,
                        now,
                        activity="walking",
                    )
            walk_phase = session.states.states[walk_key].phase
            move = None
            if self.config.sitting_down_enabled or self.config.standing_up_enabled:
                move, _ = posture_check(history, now)
            # Someone walking toward or away from a high camera also drops or rises in view.
            if walk_phase in (Phase.PENDING, Phase.ACTIVE) and move:
                move = ""
            posture = None
            for activity in POSTURES:
                posture_key = f"{key}:{activity}"
                value = None if move is None else move == activity
                if session.states.update(posture_key, value, now, posture_timing):
                    if getattr(self.config, f"{activity}_enabled"):
                        events += self.alert(
                            session,
                            posture_key,
                            pose.track_id,
                            identity,
                            received_at,
                            now,
                            activity=activity,
                        )
                phase = session.states.states[posture_key].phase
                if phase in (Phase.PENDING, Phase.ACTIVE):
                    posture = dict(activity=activity, phase=phase.value)
            people.append(
                pose_overlay(
                    pose,
                    raised,
                    reason,
                    session.states.states[key].phase,
                    identity,
                    head_overlay(down, variant, head_phase, reading, baseline),
                    identity_state.source if identity_state else None,
                    self.body_score(session, pose.track_id, identity),
                    point_phase,
                    phone_state,
                    walk_phase,
                    shake_phase,
                    posture,
                    self.hand_overlay(session, pose.track_id, now),
                )
            )
            live.append(
                dict(
                    track_id=pose.track_id,
                    person_id=identity[0] if identity else None,
                    person_name=identity[1] if identity else None,
                    activities=self.live_activities(session, key, now, received_at),
                )
            )
        faces = faces or []
        session.detections = frame_overlay(
            image,
            seq,
            faces,
            associate_faces(poses, faces),
            session.identities,
            now,
            people,
            session.phones if now - session.last_phone <= PHONE_STALE_SECONDS else (),
        )
        session.recognized = recognized
        session.live = live
        settle_intervals(self.store, session, received_at)
        session.states.expire(now)
        if self.action and self.config.clapping_enabled:
            try:
                events += self.classify_actions(session, poses, image.shape[:2], now, received_at)
            except Exception as exc:
                # Pose-rule events above are already saved; never lose them to this path.
                session.action_error = f"Action notifications failed: {exc}"
        return events

    def classify_actions(self, session, poses, shape, now, received_at=None):
        """Experimental PoseC3D: one eligible track per interval, rotating between people.

        Runs after this frame's alerts are decided, and its errors are contained, so a
        classifier failure can never suppress a hand-raise or head-down notification.
        """
        events = []
        if now - session.last_action >= self.settings.posec3d_interval_seconds:
            session.last_action = now
            eligible = {}
            for pose in poses:
                sampled = sample_history(session.buffers.get(pose.track_id, ()), now)
                if sampled:
                    eligible[pose.track_id] = sampled
            # Say why nothing is classified; a silent dashboard is indistinguishable from a fault.
            if not poses:
                session.action_status = "No one in view."
            elif not eligible:
                session.action_status = "Collecting about 4 seconds of steady tracking."
            if eligible:
                order = sorted(eligible)
                track = next((t for t in order if t > session.action_track), order[0])
                session.action_track = track
                # A failed/skipped prediction cannot leave the previous vote alive.
                session.actions.pop(track, None)
                try:
                    # All labels, so the clapping score is known even when it ranks low.
                    labels = self.action.predict(eligible[track], shape, k=None)
                    session.action_error = None
                except Exception as exc:
                    labels = []
                    session.action_error = f"Action classification failed: {exc}"
                if labels:
                    warnings = []
                    arm_frames = arm_visible_poses(eligible[track])
                    if arm_frames < MIN_VISIBLE_POSES:
                        warnings.append(
                            f"Person {track}: both shoulders, elbows and wrists clear in "
                            f"{arm_frames}/{CLIP_LEN} sampled poses; "
                            "clapping assessment is unreliable with missing arm motion."
                        )
                    session.action_status = " ".join(warnings) or None
                    session.actions[track] = dict(labels=labels, at=now)
                    events += self.action_alert(session, track, labels, now, received_at)
                else:
                    session.action_votes.pop(track, None)
                    session.action_alerted.pop(track, None)
                if not labels and session.action_error is None:
                    clear = visible_poses(eligible[track])
                    session.action_status = (
                        f"Person {track} skipped: {clear} of {CLIP_LEN} recent poses show "
                        f"{MIN_VISIBLE_JOINTS}+ clear joints, {MIN_VISIBLE_POSES} needed. "
                        "Show more of the body, including elbows and wrists for clapping."
                    )
        # Results expire, and disappear with their track.
        session.actions = {
            track: result
            for track, result in session.actions.items()
            if track in session.last_seen and now - result["at"] < RESULT_TTL_SECONDS
        }
        session.experimental = []
        for track, result in sorted(session.actions.items()):
            state = session.identities.get(track)
            identity = state.current(now) if state else None
            session.experimental.append(
                dict(
                    track_id=track,
                    person_name=identity[1] if identity else None,
                    # Only clapping is used; the other NTU60 labels are not shown.
                    labels=[x for x in result["labels"] if x["label"] == POSEC3D_ACTION],
                    top_label=result["labels"][0]["label"],
                    age_seconds=round(now - result["at"], 1),
                )
            )
        return events

    def action_alert(self, session, track, labels, now, received_at):
        """Notify for clapping once PoseC3D ranks it top, confident, clear and repeated.

        One notification per occurrence: the label must drop out (or another take over)
        before it can notify again for that track, and the shared cooldown applies.
        """
        config = self.config
        top = labels[0]
        runner_up = labels[1]["score"] if len(labels) > 1 else 0.0
        qualifies = (
            top["label"] == POSEC3D_ACTION
            and top["score"] >= config.action_min_score
            and top["score"] - runner_up >= ACTION_ALERT_MARGIN
        )
        if not qualifies:
            session.action_votes.pop(track, None)
            session.action_alerted.pop(track, None)
            return []
        label, count, since = session.action_votes.get(track, (None, 0, now))
        if label != top["label"]:
            count, since = 0, now
        session.action_votes[track] = (top["label"], count + 1, since)
        if count + 1 < config.action_confirmations:
            return []
        if session.action_alerted.get(track) == top["label"]:
            return []
        if now - session.action_last_alert.get(track, float("-inf")) < config.cooldown_seconds:
            return []
        session.action_alerted[track] = top["label"]
        session.action_last_alert[track] = now
        state = session.identities.get(track)
        identity = state.current(now) if state else None
        if not (identity or config.unknown_alerts):
            return []
        occurred = received_at - max(0, now - since) if received_at else None
        event = make_event(
            session, track, identity, "posec3d", occurred, activity=POSEC3D_ACTION, label=top
        )
        event["models"] = self.model_names()
        session.action_alert_count += 1
        dedupe = f"{session.id}:{track}:action:{top['label']}:{session.action_alert_count}"
        if not self.store.save_event(event, dedupe):
            return []
        # Classified from a clip, not held in a rule state: its interval ends where it starts.
        self.store.open_interval(event, ended_at=event["detected_at"], reason="instant")
        return [event]

    def body_score(self, session, track, identity):
        """Similarity to the track's own name, or to its best candidate when unnamed."""
        body = session.bodies.get(track)
        if identity:
            return session.appearances.similarity(identity[0], body)
        return session.appearances.match(body, self.settings.reid_match_threshold)[1]

    def detect_phones(self, session, image, poses, now):
        """Refresh phone boxes on their interval, zooming in on each person's hands."""
        if not (self.phone and self.config.phone_use_enabled):
            return
        if now - session.last_phone < self.settings.phone_interval_seconds:
            return
        height, width = image.shape[:2]
        regions = [r for r in (hand_region(p, width, height) for p in poses) if r]
        session.phones = self.phone.phones(image, regions)
        # Judged now, while the boxes and the hands come from the same frame.
        session.phone_holders = {
            pose.track_id: phone_activity(
                pose, session.phones, self.phone_hands(image, pose, session.phones)
            )
            for pose in poses
        }
        session.last_phone = now

    def phone_hands(self, image, pose, phones):
        """Hand landmarks for each wrist near a phone, for the finger-touch check;
        None without the hand model (PALM_CHECK_ENABLED), so the wrist alone decides."""
        if not self.palm:
            return None
        k = pose.keypoints
        hands = {}
        for wrist, (x1, y1, x2, y2) in phone_near_wrists(pose, phones):
            if hands.get(wrist) is not None:
                continue
            at = (k[wrist].x, k[wrist].y)
            elbow = wrist - 2  # COCO: elbows 7, 8 sit two before wrists 9, 10.
            if k[elbow].score >= MIN_KEYPOINT_SCORE:
                behind = (k[elbow].x, k[elbow].y)
            else:
                # Elbow out of view (e.g. a phone at the ear): aim the hand search from
                # the wrist toward the phone, sized to cover hand and phone.
                toward = np.subtract(((x1 + x2) / 2, (y1 + y2) / 2), at)
                if not np.hypot(*toward):
                    toward = np.array([0.0, -1.0])
                reach = PHONE_HAND_REACH * float(np.hypot(x2 - x1, y2 - y1))
                behind = tuple(np.subtract(at, toward / np.hypot(*toward) * reach))
            hands[wrist], _ = self.palm.hand_at(image, at, behind)
        return hands

    def phone_check(self, session, pose, key, now):
        """ "phone_use" or None for this person; False when undetectable."""
        if not self.phone:
            return False
        fresh = now - session.last_phone <= PHONE_STALE_SECONDS
        current = session.phone_holders.get(pose.track_id) if fresh else None
        if current:
            session.phone_seen[key] = (now, current)
            return current
        seen = session.phone_seen.get(key)
        return seen[1] if seen and now - seen[0] <= PHONE_GRACE_SECONDS else None

    def pointing_check(self, session, image, pose, poses, key, now):
        """True while one of this person's hands shows an index-finger point; None when no
        hand is found or there is no hand model (PALM_CHECK_ENABLED).

        COCO keypoints stop at the wrist, so the finger shape comes from the hand model,
        run on the person's whole box: an arm pointing at the camera or with a bent elbow
        often hides its elbow or wrist from the pose model. The hands found are also kept
        for the live preview.
        """
        if not (self.palm and self.config.pointing_enabled):
            return None
        # The search runs in the background; its answer is used from the next frame on.
        seen = session.point_seen.get(key, (float("-inf"), None))
        job = session.hand_jobs.get(key)
        if job is None and now - seen[0] >= POINT_RECHECK_SECONDS:
            job = session.hand_jobs[key] = self.hand_pool.submit(
                self.find_hands, image, pose, poses
            )
            seen = session.point_seen[key] = (now, seen[1])
        if job is None or not job.done():
            return seen[1]
        del session.hand_jobs[key]
        try:
            hands = job.result()
        except Exception:
            logging.getLogger(__name__).exception("Hand search failed")
            return seen[1]
        shapes = [shape for _, shape in hands]
        session.hand_marks[pose.track_id] = (
            now,
            [
                dict(
                    points=[[round(float(x), 1), round(float(y), 1)] for x, y in points],
                    pointing=shape,
                )
                for (points, _), shape in zip(hands, shapes)
            ],
        )
        result = any(shapes) if hands else None
        session.point_seen[key] = (seen[0], result)
        return result

    def find_hands(self, image, pose, poses):
        """[(landmarks, pointing)] for this person's hands, on the hand-search thread. A hand
        points with the index finger out and its arm reaching, not resting at the face."""
        return [
            (points, index_pointing(points, world) and arm_reaching(pose, points))
            for points, world in own_hands(
                self.palm.hands_in_box(image, pose.bbox_xyxy), pose, poses
            )
        ]

    @staticmethod
    def hand_overlay(session, track, now):
        """Hand landmarks from this track's latest hand search, while still current."""
        marks = session.hand_marks.get(track)
        return marks[1] if marks and now - marks[0] <= HAND_MARKS_SECONDS else []

    def body_supports(self, session, identity, body):
        """Whether this body still matches a name it already holds.

        Keeping a name needs less than giving one: the bar sits BODY_KEEP_SLACK below
        REID_MATCH_THRESHOLD, like the crossing check, so movement or distance that lowers
        the body score a little does not drop a face-verified name.
        """
        score = session.appearances.similarity(identity[0], body)
        keep = self.settings.reid_match_threshold - BODY_KEEP_SLACK
        return score is not None and score >= keep

    def name_by_body(self, session, poses, crowded, now):
        """Name unnamed tracks whose body consistently matches someone's learned appearance."""
        # Names held by tracks in this frame; a just-lost track must not block its own
        # person from being re-named on the new track they reappear as.
        held = set()
        for pose in poses:
            state = session.identities.get(pose.track_id)
            identity = state.current(now) if state else None
            if identity:
                held.add(identity[0])
        for pose in poses:
            track = pose.track_id
            state = session.identities.setdefault(track, IdentityConsensus())
            current = state.current(now)
            if current and track not in crowded:
                if self.body_supports(session, current, session.bodies.get(track)):
                    state.refresh(now)
            match = None
            if not current and track not in crowded:
                match, _ = session.appearances.match(
                    session.bodies.get(track), self.settings.reid_match_threshold
                )
            # One person, one track: a name another track holds is never duplicated.
            if match is None or match[0] in held:
                session.body_votes.pop(track, None)
                continue
            previous, count = session.body_votes.get(track, (None, 0))
            count = count + 1 if previous == match else 1
            session.body_votes[track] = (match, count)
            if count >= BODY_VOTES:
                state.assign(match, now)
                held.add(match[0])
                session.body_votes.pop(track)

    def alert(
        self,
        session,
        key,
        track,
        identity,
        received_at,
        now,
        activity="hand_raised",
        action=None,
    ):
        if not (identity or self.config.unknown_alerts):
            return []
        state = session.states.states[key]
        event = make_event(
            session,
            track,
            identity,
            "pose_rule",
            received_at - max(0, now - state.since),
            activity=activity,
            action=action,
        )
        event["models"] = self.model_names()
        dedupe = f"{session.id}:{key}:{activity}:{state.transition}"
        if not self.store.save_event(event, dedupe):
            return []
        session.open_intervals[key] = [self.store.open_interval(event), received_at]
        return [event]

    def live_activities(self, session, key, now, received_at):
        """A track's confirmed, enabled activities and the wall time each one started."""
        activities = []
        for suffix, activity in LIVE_STATES.items():
            state = session.states.states.get(f"{key}{suffix}")
            if (
                state
                and state.phase == Phase.ACTIVE
                and getattr(self.config, f"{activity}_enabled")
            ):
                since = received_at - max(0, now - state.since)
                activities.append(dict(activity=activity, since=iso(since)))
        return activities


def crowded_tracks(poses):
    """Tracks overlapping a similar-sized box, where tracker IDs can swap."""
    crowded = set()
    for i, a in enumerate(poses):
        for b in poses[i + 1 :]:
            ax1, ay1, ax2, ay2 = a.bbox_xyxy
            bx1, by1, bx2, by2 = b.bbox_xyxy
            intersection = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(
                0, min(ay2, by2) - max(ay1, by1)
            )
            small, large = sorted(
                (max(1, (ax2 - ax1) * (ay2 - ay1)), max(1, (bx2 - bx1) * (by2 - by1)))
            )
            if intersection / small > CROSSING_OVERLAP and small / large >= CROSSING_AREA_RATIO:
                crowded.update((a.track_id, b.track_id))
    return crowded


def head_overlay(down, variant, phase, reading, baseline):
    """Head-down state plus the measurements behind it, for tuning the thresholds."""
    drop = tilt = None
    # After the person moves, the old baseline is set aside while a new one is learned.
    applies = baseline.applies(reading)
    if applies and reading.height is not None and baseline.height is not None:
        drop = round(baseline.height - reading.height, 2)
    if applies and reading.tilt is not None and baseline.tilt is not None:
        tilt = round(reading.tilt - baseline.tilt, 2)
    return dict(
        down=down,
        variant=variant,
        phase=phase.value,
        drop=drop,
        tilt=tilt,
        learning=not applies or (baseline.height is None and baseline.tilt is None),
    )


def pose_overlay(
    pose,
    raised,
    reason,
    phase,
    identity,
    head=None,
    identity_source=None,
    body_score=None,
    pointing=None,
    phone=None,
    walking=None,
    head_shake=None,
    posture=None,
    hands=(),
):
    """What the hand-raise rule saw for one track, for the live preview."""
    return dict(
        track_id=pose.track_id,
        bbox=[round(float(v), 1) for v in pose.bbox_xyxy],
        keypoints=[[round(k.x, 1), round(k.y, 1), round(k.score, 2)] for k in pose.keypoints],
        raised=raised,
        rejected=reason,
        phase=phase.value,
        person_name=identity[1] if identity else None,
        identity_source=identity_source if identity else None,
        body_score=None if body_score is None else round(body_score, 2),
        head=head,
        pointing=pointing.value if pointing else None,
        phone=phone,
        walking=walking.value if walking else None,
        head_shake=head_shake.value if head_shake else None,
        posture=posture,
        hands=list(hands),
    )


def frame_overlay(image, seq, faces, assignments, identities, now, people=(), phones=()):
    """Per-frame preview data in frame pixels; names only when the consensus verified them."""
    height, width = image.shape[:2]
    tracks = {id(face): track for track, face in assignments.items()}
    boxes = []
    for face in faces:
        track = tracks.get(id(face))
        state = identities.get(track)
        identity = state.current(now) if state else None
        x1, y1, x2, y2 = (float(v) for v in face.bbox)
        boxes.append(
            dict(
                bbox=[
                    round(min(max(x1, 0), width), 1),
                    round(min(max(y1, 0), height), 1),
                    round(min(max(x2, 0), width), 1),
                    round(min(max(y2, 0), height), 1),
                ],
                score=round(face.det_score, 3),
                track_id=track,
                person_name=identity[1] if identity else None,
            )
        )
    return dict(
        type="stream.detections",
        seq=seq,
        width=width,
        height=height,
        faces=boxes,
        people=list(people),
        objects=[
            dict(label="phone", bbox=[round(float(v), 1) for v in box], score=round(score, 2))
            for box, score in phones
        ],
    )


# Rule state key suffix -> the activity it confirms (waves never notify, so are left out).
LIVE_STATES = {
    "": "hand_raised",
    ":head": "head_down",
    ":shake": "head_shake",
    ":point": "pointing",
    ":phone_use": "phone_use",
    ":walk": "walking",
    ":sitting_down": "sitting_down",
    ":standing_up": "standing_up",
}


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def settle_intervals(store, session, received_at=None, reason=None):
    """Close the intervals of activities that are no longer active; all of them with reason.

    Rule states end in many ways (released, out of view, expired, a tracker reset), so
    instead of hooking each one this checks every open interval once per frame. An
    interval ends when its activity was last actually seen, not when the rule let go.
    """
    for key, (interval_id, last_seen) in list(session.open_intervals.items()):
        state = session.states.states.get(key)
        if reason is None and state is not None and state.phase == Phase.ACTIVE:
            if state.release_since is None and state.hidden_since is None:
                session.open_intervals[key][1] = received_at
            continue
        del session.open_intervals[key]
        store.close_interval(
            interval_id, iso(last_seen), reason or ("released" if state else "lost")
        )


ACTIONS = {
    "hand_raised": "raised a hand",
    "head_down": "put their head down",
    "head_in_hands": "is resting their head in their hands",
    "pointing": "is pointing at something",
    "phone_use": "is using a phone",
    "walking": "is walking",
    "clapping": "is clapping",
    "head_shake": "is shaking their head",
    "sitting_down": "sat down",
    "standing_up": "stood up",
}


def one_name_per_person(session, poses, now):
    """An enrolled person is one track: when tracks in view hold the same name, it stays on
    the strongest evidence (a face match over body appearance, then the higher face
    similarity) and the others become Unknown. A stranger whose face scored just over
    the match threshold then cannot share the name of the person standing next to them.
    """
    holders = {}
    for pose in poses:
        state = session.identities.get(pose.track_id)
        identity = state.current(now) if state else None
        if identity:
            holders.setdefault(identity[0], []).append(state)
    for states in holders.values():
        keep = max(states, key=lambda state: (state.source == "face", state.score))
        for state in states:
            if state is not keep:
                state.drop()


def yolo_weights(folder, kind):
    """Ultralytics weights in a models folder: pose models, or plain COCO detectors."""
    paths = sorted(folder.glob("yolo*.pt"))
    if kind == "pose":
        return [path for path in paths if path.stem.endswith("-pose")]
    # Detectors have no task suffix (-pose, -reid, -seg ...): yolo26s.pt, yolo26m.pt.
    return [path for path in paths if "-" not in path.stem]


def make_event(
    session,
    track,
    identity,
    source,
    occurred_at=None,
    activity="hand_raised",
    action=None,
    label=None,
):
    """label: the PoseC3D {"label", "score"} prediction behind a PoseC3D activity."""
    name = identity[1] if identity else "Unknown person"
    text = f"{name} {ACTIONS[action or activity]}"
    return dict(
        event_id=str(uuid4()),
        event_type="activity.started",
        person_id=identity[0] if identity else None,
        person_name=name,
        identity_status="recognized" if identity else "unknown",
        camera_id=session.camera_id,
        camera_session_id=session.id,
        track_id=track,
        activity=activity,
        source=source,
        model_score=label["score"] if label else None,
        action_label=label["label"] if label else None,
        display_text=text,
        detected_at=utcnow().isoformat(),
        occurred_at=datetime.fromtimestamp(occurred_at, timezone.utc).isoformat()
        if occurred_at
        else utcnow().isoformat(),
        severity="info",
        demo=source == "demo",
    )
