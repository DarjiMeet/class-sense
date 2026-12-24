# Implementation and validation status

| Phase | Delivered | Remaining validation |
| --- | --- | --- |
| 0: foundation | React/TypeScript/Vite/Tailwind; FastAPI; pinned extras; env; commands; model reports | Target NVIDIA driver/CUDA stack |
| 1: dashboard | Responsive webcam/sidebar, camera selection, permission errors, explicit demo, typed client | Real hardware permission/disconnect behavior on your camera |
| 2: transport | Authorized sessions, JPEG protocol, bounded queues, measured counters, WebSocket notifications | Target-system load |
| 3: pose/tracking | Real YOLO11n pose + ByteTrack adapter; CPU smoke; four detections in official sample; session/lifetime buffers | Moving 3-person crossing/occlusion trial |
| 4: enrollment | YuNet + AuraFace adapter; real CPU inference of both networks; encrypted vectors; consent; validation; list/rename/delete; voting/association | Consented positive/negative calibration and real named-person evaluation |
| 5: activity rules | Confidence-filtered hand raise, spatial hysteresis, unknowns, temporal confirmation | Real webcam accuracy and gesture latency |
| 6: PoseC3D | Per-person adapter and hash/evidence gate; experimental, disabled | Compatible MMAction2 stack, official-sample reproduction and per-person temporal evaluation |
| 7: events | Per-track transition state machine; persistent UUID/dedupe keys; live stream, recovery, history, UI dismissal/acknowledgment | Physical-world duplicate rate measurement |
| 8: hardening/docs | Local cookie/token auth, host/origin restrictions, size limits, retention, encrypted enrollment, deletion, tests, runbook | Production authentication/TLS if remote deployment is later requested; GPU benchmarks |

For the 19 October 2026 face-model replacement: **41 backend tests**, **5 frontend component/unit tests**, frontend production build, Ruff lint/format, and installed dependency-closure compatibility checks passed. Earlier validation also included **4 Chrome end-to-end tests**, Prettier format, and the initial Alembic migration; those checks were not rerun for this replacement. End-to-end tests used synthetic webcam frames and isolated temporary database state. They verify transport, persistence, lifecycle, reconnect and responsive UI, not recognition accuracy.

A Starlette TestClient/AnyIO deprecation warning remains; it did not fail tests. In this managed environment, loopback/event-loop tests needed execution outside the network sandbox. Run `make test` normally on your own workstation.

The local development `.env` enables pose plus YuNet/AuraFace and uses automatic device selection. YuNet runs on CPU; AuraFace uses CUDA when available with auto-mode CPU fallback. PoseC3D stays disabled. Both face networks were executed on CPU with synthetic inputs; no real face enrollment or GPU execution was performed. Named matching still requires calibration. Old InsightFace enrollments must be recreated for the new model.

The repository was built from an empty workspace. Its `.git` path is a read-only workspace placeholder rather than a functioning Git checkout, so milestone commits could not be created. No source-history claim is made.
