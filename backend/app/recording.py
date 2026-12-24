"""Session recordings: the live view, as the dashboard shows it, saved to MP4 on the server.

Every frame the browser sends is drawn with the latest tracking overlay (names, poses,
activities) and a panel of recent alerts, then encoded by a separate ffmpeg process -
on the GPU's video encoder (NVENC) when the driver allows, otherwise x264 at below-normal
priority. Drawing runs on its own thread with its own queue, and frames are dropped from
the recording rather than waited for, so recording never slows tracking.
"""

import contextlib
import json
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

RECORDING_FPS = 25
QUEUE_FRAMES = 50  # About 2 s of frames; beyond that the recording skips frames.
PANEL_WIDTH = 380
PANEL_ALERTS = 8
NEW_ALERT_SECONDS = 4.0  # Alerts this recent are highlighted in the panel.
# The overlay is cleared while each frame is analysed, so most recorded frames (80% in a
# test) arrive without one and it blinked. The last overlay is kept this long instead: a
# second covered even the slowest analysed frames, so it no longer blinks off.
OVERLAY_HOLD_SECONDS = 1.0
NAME_PATTERN = re.compile(r"^poselytics-[0-9]{8}-[0-9]{6}\.mp4$")

# BGR versions of the dashboard colours.
LIGHT, AMBER, CORAL = (228, 233, 223), (109, 196, 242), (102, 122, 255)
GREEN, BLUE, TEAL = (154, 211, 111), (255, 196, 124), (208, 224, 126)
PANEL, MUTED = (32, 36, 34), (150, 160, 155)
MIN_KEYPOINT_SCORE = 0.5
BODY_BONES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)  # fmt: skip
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
    (18, 19), (19, 20), (0, 17),
)  # fmt: skip

# Windows: no console window, and below-normal CPU priority so inference always comes first.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_LOW_PRIORITY = _NO_WINDOW | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
_encoder = None


def ffmpeg_encoder():
    """(ffmpeg executable, encoder arguments), probed once: NVENC if it opens, else x264."""
    global _encoder
    if _encoder is None:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("Recording needs ffmpeg: pip install imageio-ffmpeg")
        probe = subprocess.run(
            [exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "color=size=256x256:rate=1", "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, creationflags=_NO_WINDOW,
        )  # fmt: skip
        args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"]
            if probe.returncode == 0
            else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-threads", "2"]
        )
        _encoder = (exe, args)
    return _encoder


def person_label(person):
    """Name (or Person N) and the activities currently active, as the dashboard shows them."""
    tags = []
    if person.get("phase") == "active":
        tags.append("Hand raised")
    head = person.get("head") or {}
    if head.get("phase") == "active":
        tags.append("Head in hands" if head.get("variant") == "head_in_hands" else "Head down")
    for key, label in (
        ("pointing", "Pointing"),
        ("walking", "Walking"),
        ("head_shake", "Shaking head"),
    ):
        if person.get(key) == "active":
            tags.append(label)
    if (person.get("phone") or {}).get("phase") == "active":
        tags.append("Using phone")
    posture = person.get("posture") or {}
    if posture.get("phase") == "active":
        tags.append("Sitting down" if posture.get("activity") == "sitting_down" else "Standing up")
    name = person.get("person_name") or f"Person {person.get('track_id')}"
    return " | ".join([name, *tags]), bool(tags)


def text(image, value, origin, color, scale=0.5, weight=1):
    """Outlined text that stays readable on any background."""
    cv2.putText(
        image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), weight + 3, cv2.LINE_AA
    )
    cv2.putText(image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def draw_overlay(frame, detections):
    """The tracking overlay on a mirrored frame, like the live preview."""
    if not detections:
        return
    width = frame.shape[1]

    def mx(x):
        return int(width - x)

    for item in detections.get("objects") or []:
        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(frame, (mx(x2), int(y1)), (mx(x1), int(y2)), BLUE, 2)
        text(frame, f"phone {round(item['score'] * 100)}%", (mx(x2), int(y1) - 6), BLUE, 0.45)
    for person in detections.get("people") or []:
        points = person["keypoints"]
        color = (
            CORAL
            if person.get("phase") == "active"
            else AMBER
            if person.get("phase") == "pending"
            else LIGHT
        )
        for a, b in BODY_BONES:
            if points[a][2] >= MIN_KEYPOINT_SCORE and points[b][2] >= MIN_KEYPOINT_SCORE:
                cv2.line(frame, (mx(points[a][0]), int(points[a][1])),
                         (mx(points[b][0]), int(points[b][1])), color, 2, cv2.LINE_AA)  # fmt: skip
        for hand in person.get("hands") or []:
            hand_color = CORAL if hand.get("pointing") else TEAL
            pts = hand["points"]
            for a, b in HAND_BONES:
                cv2.line(frame, (mx(pts[a][0]), int(pts[a][1])), (mx(pts[b][0]), int(pts[b][1])),
                         hand_color, 1, cv2.LINE_AA)  # fmt: skip
        label, active = person_label(person)
        x1, _, x2, y2 = person["bbox"]
        y = int(min(y2, frame.shape[0]) - 10)
        text(frame, label, (mx(x2) + 4, y), CORAL if active else LIGHT, 0.55, 1)
    for face in detections.get("faces") or []:
        x1, y1, x2, y2 = face["bbox"]
        known = bool(face.get("person_name"))
        cv2.rectangle(frame, (mx(x2), int(y1)), (mx(x1), int(y2)), GREEN if known else AMBER, 2)
        text(frame, face.get("person_name") or "Unknown", (mx(x2), max(14, int(y1) - 6)),
             GREEN if known else AMBER, 0.6, 2)  # fmt: skip


def draw_panel(panel, alerts, now, clock):
    panel[:] = PANEL
    cv2.putText(panel, "poselytics", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, LIGHT, 2, cv2.LINE_AA)
    cv2.putText(panel, clock, (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA)
    cv2.putText(panel, "Alerts", (18, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, LIGHT, 1, cv2.LINE_AA)
    y = 118
    for at, stamp, message in list(alerts)[:PANEL_ALERTS]:
        if y > panel.shape[0] - 40:
            break
        fresh = now - at < NEW_ALERT_SECONDS
        if fresh:
            cv2.rectangle(panel, (10, y - 16), (14, y + 26), CORAL, -1)
        cv2.putText(panel, stamp, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
        lines = wrap(message, 34)[:2]
        for i, line in enumerate(lines):
            cv2.putText(panel, line, (22, y + 20 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        CORAL if fresh else LIGHT, 1, cv2.LINE_AA)  # fmt: skip
        y += 30 + 18 * len(lines)
    if not alerts:
        cv2.putText(
            panel, "No alerts yet", (18, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.45, MUTED, 1, cv2.LINE_AA
        )


def wrap(message, width):
    words, lines, line = message.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + ([line] if line else [])


class SessionRecorder:
    """Records one camera session. add_frame/add_alert never block; stop() finalizes."""

    def __init__(self, folder: Path, fps=RECORDING_FPS):
        self.exe, self.encoder = ffmpeg_encoder()
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"poselytics-{datetime.now():%Y%m%d-%H%M%S}.mp4"
        self.fps = fps
        self.frames = queue.Queue(QUEUE_FRAMES)
        self.alerts = deque(maxlen=PANEL_ALERTS)  # Newest first: (time, clock, text).
        self.started = time.monotonic()
        self.dropped = self.written = 0
        self.process = None
        self.error = None
        self.overlay, self.overlay_at = None, float("-inf")
        self.thread = threading.Thread(target=self.run, name="recording", daemon=True)
        self.thread.start()

    def add_frame(self, jpeg: bytes, at: float, detections):
        try:
            self.frames.put_nowait((jpeg, at, detections))
        except queue.Full:
            self.dropped += 1  # The recording skips a frame; tracking never waits.

    def add_alert(self, event):
        self.alerts.appendleft(
            (time.monotonic(), f"{datetime.now():%H:%M:%S}", event["display_text"])
        )

    def status(self):
        return dict(
            file=self.path.name,
            seconds=round(time.monotonic() - self.started, 1),
            dropped=self.dropped,
            encoder="NVENC" if "h264_nvenc" in self.encoder else "x264",
            error=self.error,
        )

    def stop(self):
        """Finish the file and return its details; waits for the encoder to flush."""
        self.frames.put(None)
        self.thread.join(timeout=30)
        info = dict(self.status(), duration_seconds=round(self.written / self.fps, 1))
        info.pop("seconds")
        if self.written:
            self.path.with_suffix(".json").write_text(json.dumps(info))
        return info

    def steady_overlay(self, detections, at):
        """The newest overlay, held through the gaps while frames are being analysed."""
        if detections is not None:
            self.overlay, self.overlay_at = detections, at
        return self.overlay if at - self.overlay_at <= OVERLAY_HOLD_SECONDS else None

    def open(self, width, height):
        width, height = width + PANEL_WIDTH, height
        width, height = width + width % 2, height + height % 2  # yuv420p needs even sizes.
        command = [
            self.exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(self.fps), "-i", "-",
            *self.encoder, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path),
        ]  # fmt: skip
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=_LOW_PRIORITY,
        )  # fmt: skip
        return np.zeros((height, width, 3), dtype=np.uint8)

    def run(self):
        canvas = None
        try:
            while (item := self.frames.get()) is not None:
                jpeg, at, detections = item
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                if canvas is None:
                    canvas = self.open(frame.shape[1], frame.shape[0])
                    size = (canvas.shape[1] - PANEL_WIDTH, canvas.shape[0])
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size)
                view = canvas[:, : size[0]]
                view[:] = cv2.flip(frame, 1)  # Mirrored, like the live preview.
                draw_overlay(view, self.steady_overlay(detections, at))
                draw_panel(canvas[:, size[0] :], self.alerts, time.monotonic(),
                           f"{datetime.now():%d %b %Y  %H:%M:%S}")  # fmt: skip
                # Constant frame rate in real time: repeat the frame to fill gaps, skip
                # frames that arrive faster than the recording rate.
                due = int((at - self.started) * self.fps) + 1
                data = canvas.tobytes()
                while self.written < due:
                    self.process.stdin.write(data)
                    self.written += 1
        except (BrokenPipeError, OSError) as exc:
            self.error = f"Encoder stopped: {exc}"
        finally:
            if self.process:
                with contextlib.suppress(OSError):
                    self.process.stdin.close()
                self.process.wait(timeout=30)


def list_recordings(folder: Path):
    """Saved recordings, newest first, with their details."""
    if not folder.is_dir():
        return []
    items = []
    for path in sorted(folder.glob("poselytics-*.mp4"), reverse=True):
        meta = path.with_suffix(".json")
        details = json.loads(meta.read_text()) if meta.is_file() else {}
        items.append(
            dict(
                name=path.name,
                size_bytes=path.stat().st_size,
                created_at=datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(),
                duration_seconds=details.get("duration_seconds"),
                encoder=details.get("encoder"),
            )
        )
    return items


def recording_path(folder: Path, name: str):
    """The file for a recording name, or None for anything that is not one of ours."""
    if not NAME_PATTERN.match(name):
        return None
    path = folder / name
    return path if path.is_file() else None


def delete_recording(folder: Path, name: str):
    path = recording_path(folder, name)
    if path is None:
        return False
    path.unlink()
    path.with_suffix(".json").unlink(missing_ok=True)
    return True
