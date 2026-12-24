# Measured results

Measured on this CPU-only host, 2026-10-16. Python 3.10.12, PyTorch 2.6.0+cpu, Ultralytics 8.3.111, YOLO11n pose at 640px with ByteTrack. JSON reports retain the underlying values.

| Check | Result | Scope |
| --- | --- | --- |
| Blank-image pose smoke | Passed, 0 people; 465.07 ms single measured call | Loading/tracker execution, not accuracy |
| Public static sample smoke | Passed, 4 pose tracks; 287.68 ms single measured call | Official Ultralytics bus image |
| 10 warmed static-image iterations | P50 91.80 ms; P95 122.90 ms; 10.51 processed FPS | Pose + tracking only, same image repeated |
| Person-count range in timed iterations | 4–4 | Detection count, not ground-truth accuracy |
| Face blank-image smoke | Passed, 0 faces | CPU model load/detection execution only |

The benchmark input was 1080×810, internally resized by the model to configured inference size. It was not a webcam, did not include face recognition, PoseC3D, browser capture, network delay or notification delivery. First-call and warmed timings differ; neither is an end-to-end latency promise.

Repeat on your target host:

```bash
python backend/scripts/benchmark_models.py /path/to/consented-image.jpg --iterations 30
python backend/scripts/verify_models.py --smoke-pose --output /tmp/gpu-verification.json
```

The dashboard also reports session-average ingress/processed FPS, dropped/invalid frames, queue depth and latest processing duration from actual counters. With pose disabled, processed FPS describes frame validation, not inference.

**Not measured:** GPU FPS/VRAM, live 1/3/5-person workload, physical gesture-to-notification latency, face accuracy, activity precision/recall, real-world duplicate rate, or PoseC3D performance. These require the GPU system, webcam and consented evaluation trials. Synthetic state-machine and browser tests validate logic and transport only.
