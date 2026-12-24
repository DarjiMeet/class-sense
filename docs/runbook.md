# Runbook

- **No camera preview:** open localhost or HTTPS, grant browser camera permission, close other apps using the device, or select another camera while stopped. The app requests video only.
- **Backend offline:** run `make backend` and `make frontend` in separate terminals. The UI uses port 5173, backend 8000. Preview stays visible during backend reconnects.
- **Model disabled/unavailable:** check Settings for the actual load error. Install the optional dependencies, explicitly download weights, set the relevant `.env` flag, and restart. Startup never downloads a model implicitly. A green stream status confirms transport, not model readiness.
- **Slow CPU:** lower `INFERENCE_TARGET_FPS` (e.g. 3), or `POSE_INPUT_SIZE` (e.g. 416), restart. Frames are dropped under load. `processed_fps` is measured over the full session; no universal target is promised.
- **No CUDA on GPU host:** check `nvidia-smi`, `torch.cuda.is_available()`, the PyTorch wheel, GPU architecture and driver. Use `verify_models.py` and save the report. `MODEL_DEVICE=cuda` makes missing CUDA an explicit error. Auto selects CPU when CUDA is unavailable.
- **Face GPU unavailable:** use the `face-gpu` extra and compatible CUDA/cuDNN libraries; do not install both ONNX Runtime distributions. Check the face model detail in Settings: YuNet stays on CPU, while AuraFace reports its actual provider/device. Auto mode permits CPU fallback; explicit CUDA requires a working provider.
- **Face models missing:** check `YUNET_MODEL_PATH` and `AURAFACE_MODEL_PATH`. Defaults point to the two ONNX files in `backend/models/`; copy both when transferring to another PC. Run `verify_models.py --smoke-face` after installing the face extra.
- **Enrollment rejected:** use 1–5 clear single-face photos, JPEG/PNG/WebP, max 8 MB and 4096px, with a face at least 70px. Multiple faces, low detection score and blur are rejected.
- **Names remain Unknown:** set a calibrated face threshold; make faces clear and visible; allow three agreeing checks. Occlusion, overlap, competing matches and stale evidence deliberately suppress identity. Re-enroll and recalibrate after switching from InsightFace to AuraFace or changing model weights. Old people remain listed for history but their incompatible embeddings cannot match.
- **Hand held up produces no second event:** expected. Lower both visible wrists, wait for the configured release and cooldown, then raise again. Missing joints do not prove release.
- **A tab was closed:** frame disconnect expires that session; if the connection was never opened, idle cleanup runs after 60 seconds. One active camera is supported. Stop the other session before starting another.
- **Cookie expires or backend restarts:** reconnect bootstraps a fresh local cookie and camera session. Only configured local Origins are permitted.
- **Reset local test data:** stop the backend and remove its *test* DATA_DIR. Do not remove the enrollment key independently of a database you need; existing vectors become unreadable.
- **Backup:** stop the server and copy `data/` to encrypted private storage. Copying source to the GPU machine does not require copying biometric data.

Run browser tests against `DATA_DIR=/tmp/activity-e2e-data` to keep test deletion separate from your real enrollment/history. A real acceptance walkthrough still requires a local webcam, three consenting volunteers and calibrated matching; synthetic browser camera tests do not replace that evaluation.

Schema maintenance: new local databases bootstrap the initial tables. `backend/.venv/bin/alembic -c backend/alembic.ini upgrade head` adopts/creates the initial schema; future structural changes should add explicit migration revisions before app startup. Initial migration `0001` was exercised in an isolated test directory.
