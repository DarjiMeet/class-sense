# ClassSense

**Real-time classroom activity monitor built on pose estimation, multi-person tracking and consented face recognition.**

ClassSense watches a live webcam feed and raises an alert when someone raises a hand or keeps their head down. It names enrolled people, keeps their identity through occlusion and track swaps, and turns alerts into per-person activity insights. Everything runs locally: camera frames and face data never leave the machine.

> Formerly **Poselytics**.


---

## Features

- **Multi-person pose tracking:** YOLO pose estimation with ByteTrack follows each person separately, with up to ten people per frame.
- **Activity alerts:** confidence-filtered rules detect a sustained **hand raise** and **head-down posture**. Temporal confirmation, hysteresis and cooldowns stop one gesture from firing repeated alerts.
- **Consented face recognition:** YuNet detects faces and AuraFace produces 512-dimensional embeddings. Embeddings are encrypted on disk. Temporal voting and an "Unknown" fallback avoid confident wrong names.
- **Body re-identification (optional):** an appearance encoder learns each person's look from face-verified views, so names survive when heads turn away, people stand up or tracks restart.
- **Palm check (optional):** MediaPipe hand landmarks confirm an open palm before a hand raise starts.
- **TensorRT acceleration (optional):** FP16 engines for the YOLO models, with automatic fallback to PyTorch weights.
- **Insights dashboard:** who did what, how often and for how long, with a heatmap by hour, a per-person timeline and a people table.
- **Insights assistant (optional):** an LLM that answers questions such as *"Who raised their hand most today?"* using read-only tool calls over the insights data.
- **Session recording:** saves the annotated live view as MP4, encoded on a separate process (NVENC when available) so tracking never slows down.
- **Alert review:** mark each alert correct or wrong, and compare accuracy by model.
- **PoseC3D clapping (experimental):** skeleton-based action recognition behind a hash-verified setup gate.

## How it works

```
Browser webcam ──JPEG frames──▶ FastAPI WebSocket ──▶ bounded frame queue (stale frames dropped)
                                                            │
                                                            ▼
                                             single inference worker thread
                                                            │
             ┌──────────────────────┬───────────────────────┼───────────────────────┐
             ▼                      ▼                       ▼                       ▼
   YOLO pose + ByteTrack    YuNet + AuraFace        Body re-ID (optional)   PoseC3D (experimental)
   (COCO-17 keypoints)      (face → identity)       (appearance → identity)
             │                      │                       │
             └──────────────┬───────┴───────────────────────┘
                            ▼
          activity rules + state machine (INACTIVE → PENDING → ACTIVE → COOLDOWN)
                            │
                            ▼
              SQLite (events, encrypted embeddings) ──▶ WebSocket alerts ──▶ React dashboard
```

- The browser renders the webcam preview directly, so backend speed never affects preview smoothness.
- A dedicated worker thread runs all model inference off the asyncio event loop. The frame queue holds at most two frames and drops the oldest when full.
- Each rule returns *true*, *false* or *insufficient evidence*, so missing joints never trigger false alerts.
- Events are saved before they are broadcast, with deduplication keys tied to the person's track lifetime.

See [docs/architecture.md](docs/architecture.md) for details.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Computer vision | YOLO11 / YOLO26 pose, ByteTrack, YuNet / SCRFD, AuraFace, YOLO26n-ReID, MediaPipe Hands, PoseC3D (MMAction2) |
| Inference | PyTorch, ONNX Runtime, TensorRT (FP16), OpenCV |
| Backend | Python 3.10, FastAPI, WebSockets, SQLite, Alembic |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| LLM assistant | Groq API with tool calling (optional) |
| Testing | pytest, Vitest, Playwright, Ruff |

## Measured performance

| Setup | Result |
| --- | --- |
| RTX 2070, 960 px, two people | ~13 FPS with PyTorch weights → **~20 FPS with TensorRT FP16**, same detections, keypoints within a pixel |
| RTX 2070, larger pose model (YOLO26x) | ~24 ms per frame (vs ~13 ms for YOLO26s), finds more small, distant people |
| RTX 2070, body re-ID | ~4 ms for two people |
| CPU only, YOLO11n pose + ByteTrack, 640 px | P50 91.8 ms, ~10.5 processed FPS (static image) |

Activity accuracy has **not** been formally measured yet. The built-in review screen exists to collect that data.

## Getting started

### Requirements

- Python 3.10
- Node.js 18+
- Optional: an NVIDIA GPU with a driver compatible with CUDA 12.4

### Install

```bash
python3.10 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -e './backend[dev]'
cp .env.example .env
cd frontend && npm ci && cd ..
```

### Enable pose tracking

Install PyTorch **before** the pose extra.

```bash
# CPU
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e './backend[pose]' opencv-python==4.11.0.86
python backend/scripts/verify_models.py --download-pose --smoke-pose

# NVIDIA GPU
python -m pip install -r backend/requirements.txt
python backend/scripts/verify_models.py --download-pose --smoke-pose --smoke-face
```

Then set `POSE_ENABLED=true` in `.env`.

### Run

Use two terminals, both from the repository root:

```bash
make backend    # FastAPI on http://127.0.0.1:8000
make frontend   # dashboard on http://localhost:5173
```

On Windows:

```bat
backend\.venv\Scripts\uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --ws-max-size 1000000
```

Open **http://localhost:5173**, start monitoring and raise a hand.

### Optional features

| Feature | Setting in `.env` |
| --- | --- |
| Face recognition | `FACE_RECOGNITION_ENABLED=true` (set `FACE_MATCH_THRESHOLD` only after calibrating on your own camera) |
| Body re-ID | `REID_ENABLED=true` |
| Palm check | `PALM_CHECK_ENABLED=true` |
| TensorRT | `TENSORRT_ENABLED=true`, then run `backend/scripts/build_tensorrt.py` |
| Insights assistant | `CHAT_ENABLED=true` and `GROQ_API_KEY=...` |
| PoseC3D clapping | run `backend/scripts/setup_posec3d.py` |

`MODEL_DEVICE=auto` uses the GPU when available and falls back to the CPU.

## Tests

```bash
make test    # backend pytest + frontend Vitest
make check   # Ruff lint/format + frontend production build
```

Backend tests use synthetic skeletons, fake embeddings and fake model outputs, never real photos.

## Privacy

- Faces are enrolled only with explicit consent. Raw photos are discarded after enrollment.
- Embeddings are encrypted with a local key and tied to the exact model version.
- Video is saved only when you press **Record**. Event history and enrolled people can be deleted from the dashboard.
- With the insights assistant on, only text questions and insight data (names, activities, times) are sent to the LLM provider. Camera frames and face data never are.
- Never commit `.env` or the `data/` folder.

## Limitations

- Activity rules are geometric and tuned on a small number of people. Check them with your own volunteers.
- ByteTrack can swap tracks in crowds. Face association and re-ID reduce identity errors but cannot remove them.
- PoseC3D clapping is experimental and unreliable in testing.
- ClassSense makes no claims about attention, intent or sleep, and is not an access-control system.

## Model licences

YOLO pose weights and YOLO26n-ReID are **AGPL-3.0**; the ReID model was trained on MSMT17, which is for non-commercial research. YuNet is MIT, AuraFace is Apache-2.0, and SCRFD weights are non-commercial. Check each licence before any commercial use. See [backend/models/README.md](backend/models/README.md).

## Author

**Meet Darji** · [GitHub](https://github.com/DarjiMeet) · [LinkedIn](https://www.linkedin.com/in/meet-darji-6a41252a7/)
