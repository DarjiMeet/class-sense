# Model validation

This session used a CPU-only Linux host with Python 3.10.12, Node 22.17.0. `nvidia-smi` was unavailable and PyTorch reported `cuda_available: false`. No GPU capacity, CUDA runtime, 8GB VRAM fit, or GPU FPS was verified. The application uses device-auto selection and tests both CPU and CUDA branches with injected hardware fixtures.

## Verified components

| Component | Version / artifact | Evidence |
| --- | --- | --- |
| PyTorch / torchvision CPU | 2.6.0+cpu / 0.21.0+cpu | Actual CPU model execution |
| Ultralytics / ByteTrack | 8.3.111 / explicit `bytetrack.yaml`, lap 0.5.12 | Blank image execution and four tracks on the official public bus sample |
| YOLO pose weights | `yolo11n-pose.pt` from [official assets release v8.3.0](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | SHA256 `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0` |
| YuNet / OpenCV | `face_detection_yunet_2023mar.onnx` / 4.11.0.86 | Real CPU detection execution; blank frame yields zero faces |
| AuraFace / CPU ONNX Runtime | `glintr100.onnx` / 1.21.1 | Real CPU recognition execution on a synthetic aligned crop; finite 512-value unit-norm embedding |
| MMAction2 / MMCV / MMEngine | Not installed | Experimental adapter remains disabled; no inference result claimed |

The current face report is [verification-yunet-auraface-cpu.json](verification-yunet-auraface-cpu.json), recorded on 19 October 2026. It includes actual provider, device, model hashes, and a fingerprint covering weights and preprocessing. [Model provenance](../backend/models/README.md) identifies the supplied files. The app's local `.env` enables the new face stack, but identity matching stays gated by an unset calibration threshold. The portable `.env.example` keeps optional models disabled until setup.

`verification-cpu.json`, `verification-pose-sample.json`, and `benchmark-cpu.json` are earlier pose results. `verification-face-cpu.json` is a **historical InsightFace report**, not evidence for AuraFace. `backend/requirements-tested-cpu.txt` records the installed dependency closure for the current CPU app/dev/pose/face stack, excluding unused legacy dependencies. It is not a GPU installation recipe or a fresh-environment reproduction claim; install CUDA PyTorch first on the other PC, then `face-gpu` instead of `face`. The frontend has a committed npm lockfile.

Tests cover five-point alignment, RGB/NCHW normalization, box/landmark rescaling, invalid embeddings, CPU/CUDA selection, provider-load and warmup failure behavior, and exclusion of incompatible gallery vectors. Real CPU smoke inference exercises both supplied networks. Blank/synthetic inputs do not test real-face detection recall, enrollment quality, identity accuracy, or liveness. The 4 earlier browser end-to-end checks were not rerun for this backend model replacement; frontend unit tests and the production build were rerun.

Pose sample source: [Ultralytics public bus image](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg). It was downloaded into `/tmp` and is not committed or enrolled. Four detections on one static image do not validate moving-person tracking or crossing accuracy. No private photos or custom training dataset were used.

## PoseC3D acceptance gate

The experimental `PoseC3DAdapter` supports a per-track COCO17 annotation object: `keypoint` shape `[1,T,17,2]`, `keypoint_score` `[1,T,17]`, real image geometry and config-driven transforms. The pipeline samples uniformly by monotonic observation time, keeps independent track histories, and exposes top-k raw labels only in diagnostic status. This interface has **not** been validated against a real MMAction2 checkpoint here.

Before enabling, use a separate Python 3.10 environment to resolve the official [MMAction2 PoseC3D instructions](https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/posec3d). Record the exact MMAction2/MMCV/MMEngine/PyTorch versions that actually work. This repository deliberately supplies no invented verified pins for that stack. Do not install it into the working pose environment until compatibility is confirmed.

1. Choose an official COCO17-compatible PoseC3D config, matching checkpoint, and the exact dataset label file from the same pinned release. Do not substitute NTU and Kinetics label lists.
2. Run official inference on its published sample and record output, package versions and commands.
3. Check config input geometry, clip sampling, heatmap transforms, joint order, score masks and class count against this adapter.
4. Evaluate a two-person clip with separate moving/still subjects, exit/re-entry and different actions. Verify attribution, not merely a clip label.
5. Measure memory/latency on the GPU, whitelist only actual supported labels, and retain unknown for unmapped outputs.
6. Create an evidence report with `official_sample_passed`, `per_person_passed`, and `config_sha256`, `checkpoint_sha256`, `labels_sha256`. Keep the commands, expected/actual outputs, package versions, sample provenance and timing evidence alongside the report. The JSON flags are an operator verification gate, not an independent accuracy certificate.
7. Set the four `POSEC3D_*_PATH` settings and `POSEC3D_ENABLED=true` only after those checks. The adapter verifies hashes and class count and refuses loading on a mismatch. Output is still experimental diagnostics, not an alert source.

The unresolved blocker is the unverified MMAction2/MMCV dependency stack plus absence of consented multi-person temporal evaluation footage. Hand-raise notifications use confidence-filtered deterministic pose rules independently of PoseC3D. Unsupported walking, falling, sleeping and attention labels are never invented.

## Evaluation still required

Use the walkthrough in the supplied plan with your volunteers on the target workstation. Calibrate face threshold with positives and negatives, measure false matches/unknowns, check three-person crossing/re-entry, then measure 1/3/5-person end-to-end latency, GPU VRAM and duplicate rate. No current report substitutes synthetic tests for those measurements.
