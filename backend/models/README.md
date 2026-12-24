# Local face models

Supplied by the project owner and integrated on 19 October 2026. Both weights are loaded from disk, without an InsightFace runtime dependency or implicit downloads.

| File | Role | SHA256 |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | YuNet face boxes and five landmarks, OpenCV CPU | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `det_2.5g.onnx` | SCRFD-2.5GF face boxes and five landmarks, ONNX Runtime CPU/CUDA (optional, `FACE_DETECTOR=scrfd`) | `041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9` |
| `glintr100.onnx` | AuraFace-v1 ResNet100 identity embeddings, ONNX Runtime CPU/CUDA | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` |

YuNet provenance: [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MIT license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE). AuraFace provenance: [fal/AuraFace-v1 model card, Apache-2.0](https://huggingface.co/fal/AuraFace-v1). The supplied `glintr100.onnx` checksum matches the [official model's Git LFS pointer](https://huggingface.co/fal/AuraFace-v1/raw/main/glintr100.onnx). License texts accompany this directory in `licenses/`. SCRFD provenance: extracted from InsightFace's [`buffalo_m` pack, release v0.7](https://github.com/deepinsight/insightface/releases/tag/v0.7). InsightFace's code is MIT, but its [pretrained models are for non-commercial research only](https://github.com/deepinsight/insightface/tree/master/python-package#license); use YuNet for anything else.

The adapter aligns five landmarks to a 112×112 ArcFace template, converts BGR to RGB, normalizes `(pixel - 127.5) / 127.5`, runs AuraFace and L2-normalizes the 512-value output. The face model ID fingerprints AuraFace and this preprocessing, not the detector: both detectors feed the same alignment, so switching keeps enrollments (enrollments keyed by the earlier YuNet-and-AuraFace ID are relabelled at startup). On sample photos, the same face aligned by YuNet and by SCRFD gave AuraFace similarities of 0.89-0.96, so re-enroll once after settling on a detector for the closest matches. Old InsightFace embeddings cannot be reused; enroll fresh photos and recalibrate matching.

From the project root, after installing `backend[face]` or `backend[face-gpu]`:

```bash
backend/.venv/bin/python backend/scripts/verify_models.py --smoke-face
```

GPU instructions and model flags: [README](../../README.md). The current [CPU smoke report](../../docs/verification-yunet-auraface-cpu.json) demonstrates network execution on synthetic inputs, not real-world identification accuracy.
