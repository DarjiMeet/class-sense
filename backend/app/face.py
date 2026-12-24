"""Local YuNet detection and AuraFace recognition, without the InsightFace runtime.

YuNet's five landmarks are ordered: subject-right eye, subject-left eye, nose,
subject-right mouth, subject-left mouth. This is ArcFace's image-left-first order.
"""

import contextlib
import hashlib
import json
from dataclasses import dataclass

import numpy as np

# ArcFace's canonical five-point template for a 112x112 aligned crop.
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
PREPROCESSING_VERSION = "yunet-auraface-v1:similarity112:rgb-minus127.5-div127.5"


@dataclass
class FaceObservation:
    bbox: np.ndarray
    kps: np.ndarray
    det_score: float
    normed_embedding: np.ndarray | None = None


def alignment_matrix(landmarks):
    """Least-squares similarity transform, using all five points and no reflection."""
    source = np.asarray(landmarks, dtype=np.float64)
    if source.shape != (5, 2) or not np.isfinite(source).all():
        raise ValueError("Face alignment requires five finite landmarks")
    centered = source - source.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        raise ValueError("Face landmarks are degenerate")
    # x' = a*x - b*y + tx; y' = b*x + a*y + ty.
    design = np.zeros((10, 4), dtype=np.float64)
    design[0::2, 0] = source[:, 0]
    design[0::2, 1] = -source[:, 1]
    design[0::2, 2] = 1
    design[1::2, 0] = source[:, 1]
    design[1::2, 1] = source[:, 0]
    design[1::2, 3] = 1
    a, b, tx, ty = np.linalg.lstsq(design, ARCFACE_TEMPLATE.reshape(-1), rcond=None)[0]
    if not np.isfinite([a, b, tx, ty]).all() or np.hypot(a, b) < 1e-6:
        raise ValueError("Could not align face landmarks")
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def normalize_embedding(output):
    vector = np.asarray(output, dtype=np.float32).reshape(-1)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("AuraFace must return a finite 512-element embedding")
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("AuraFace returned an empty embedding")
    return vector / length


def weights_sha256(path, cache_path):
    """SHA-256 of a weights file, cached by size and mtime so restarts skip re-reading it."""
    stat = path.stat()
    key = str(path.resolve())
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        cache = {}
    entry = cache.get(key)
    if entry and (entry["size"], entry["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns):
        return entry["sha256"]
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    cache[key] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest.hexdigest())
    # An unwritable cache only costs the next start a re-hash.
    with contextlib.suppress(OSError):
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    return digest.hexdigest()


def create_recognition_session(ort, path, device, allow_cpu_fallback):
    """Auto can fall back visibly; explicit CUDA must actually load the provider."""
    wants_gpu = device.startswith("cuda")
    available = "CUDAExecutionProvider" in ort.get_available_providers()
    if wants_gpu and not available and not allow_cpu_fallback:
        raise RuntimeError(
            "AuraFace CUDA provider unavailable. Install onnxruntime-gpu or use MODEL_DEVICE=auto"
        )
    use_gpu = wants_gpu and available
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu else ["CPUExecutionProvider"]
    )
    fallback = "CUDA provider unavailable" if wants_gpu and not available else None
    try:
        session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    except Exception:
        if not use_gpu or not allow_cpu_fallback:
            raise
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        fallback = "CUDA provider could not load"
    provider = session.get_providers()[0]
    if wants_gpu and provider != "CUDAExecutionProvider":
        if not allow_cpu_fallback:
            raise RuntimeError("AuraFace fell back to CPU. Check ONNX Runtime CUDA/cuDNN libraries")
        fallback = fallback or "CUDA provider could not load"
    # Prevent an inference-time provider change from making our device report stale.
    session.disable_fallback()
    return session, provider, fallback


class SCRFDDetector:
    """InsightFace SCRFD with five landmarks (e.g. SCRFD-2.5GF, det_2.5g.onnx) on ONNX Runtime.

    Decoding follows InsightFace's reference: anchor-free distances from two anchors per
    cell on strides 8/16/32, on a letterboxed square input normalized to (x - 127.5) / 128.
    """

    STRIDES = (8, 16, 32)

    def __init__(self, session, input_size, threshold, nms_threshold=0.4):
        if len(session.get_outputs()) != 9:
            raise RuntimeError("Expected SCRFD with landmarks: score, box and keypoint outputs")
        self.session = session
        self.input_name = session.get_inputs()[0].name
        static = session.get_inputs()[0].shape[2]
        self.dynamic = not isinstance(static, int)
        self.size = input_size // 32 * 32 if self.dynamic else static
        self.threshold, self.nms_threshold = threshold, nms_threshold

    def detect(self, image, size=None):
        """(bbox xyxy, 5x2 landmarks, score) per face, in image pixels.

        size overrides the input size for dynamic-shape models, e.g. smaller for boxes
        that are only displayed.
        """
        import cv2

        size = size // 32 * 32 if size and self.dynamic else self.size
        height, width = image.shape[:2]
        scale = min(size / height, size / width)
        resized = (max(1, round(width * scale)), max(1, round(height * scale)))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[: resized[1], : resized[0]] = cv2.resize(image, resized)
        blob = cv2.dnn.blobFromImage(
            canvas, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True
        )
        outputs = self.session.run(None, {self.input_name: blob})
        outputs = [o[0] if o.ndim == 3 else o for o in outputs]
        # Group by width (score 1, box 4, landmarks 10); larger maps belong to finer strides.
        groups = {
            channels: sorted((o for o in outputs if o.shape[-1] == channels), key=len, reverse=True)
            for channels in (1, 4, 10)
        }
        boxes, points, scores = [], [], []
        for stride, score, box, kps in zip(self.STRIDES, groups[1], groups[4], groups[10]):
            side = size // stride
            centers = np.stack(np.mgrid[:side, :side][::-1], axis=-1).reshape(-1, 2) * stride
            centers = np.repeat(centers.astype(np.float32), len(score) // len(centers), axis=0)
            keep = score[:, 0] >= self.threshold
            center, distance = centers[keep], box[keep] * stride
            boxes.append(np.concatenate([center - distance[:, :2], center + distance[:, 2:]], 1))
            points.append((np.tile(center, 5) + kps[keep] * stride).reshape(-1, 5, 2))
            scores.append(score[keep, 0])
        scores = np.concatenate(scores)
        if not len(scores):
            return []
        boxes, points = np.concatenate(boxes) / scale, np.concatenate(points) / scale
        xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes.tolist()]
        keep = cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.threshold, self.nms_threshold)
        return [(boxes[i], points[i], float(scores[i])) for i in np.array(keep).reshape(-1)]


def model_id_for(*hashes):
    fingerprint = PREPROCESSING_VERSION + ":" + ":".join(hashes)
    return hashlib.sha256(fingerprint.encode()).hexdigest()


# SCRFD scores clear faces lower than YuNet (about 0.75-0.9 against 0.9), so each
# detector gets its own bar for an enrollment-quality face.
ENROLLMENT_MIN_SCORE = {"YuNet": 0.8, "SCRFD-2.5GF": 0.6}
# A reference photo enrolls its main (largest) face. Another face blocks it only when it
# is nearly as large, so it is unclear who is being enrolled; smaller faces are people
# in the background, e.g. colleagues behind a webcam capture.
ENROLLMENT_RIVAL_FACE = 0.6


class FaceRecognizer:
    scrfd = None
    enrollment_min_score = ENROLLMENT_MIN_SCORE["YuNet"]

    def __init__(self, settings, device):
        import cv2
        import onnxruntime as ort

        scrfd = settings.face_detector == "scrfd"
        detector_name = "SCRFD-2.5GF" if scrfd else "YuNet"
        detector_path = settings.resolved(
            settings.scrfd_model_path if scrfd else settings.yunet_model_path
        )
        recognition_path = settings.resolved(settings.auraface_model_path)
        for name, path in [(detector_name, detector_path), ("AuraFace", recognition_path)]:
            if not path.is_file():
                raise RuntimeError(
                    f"{name} model missing: {path}. Place the ONNX weights in backend/models"
                )
        self.input_limit = settings.face_detection_size
        self.score_threshold = (
            settings.scrfd_detection_threshold if scrfd else settings.face_detection_threshold
        )
        self.enrollment_min_score = ENROLLMENT_MIN_SCORE[detector_name]
        detector_device = "cpu"
        if scrfd:
            session, detector_provider, _ = create_recognition_session(
                ort, detector_path, device, settings.model_device == "auto"
            )
            self.scrfd = SCRFDDetector(session, self.input_limit, self.score_threshold)
            if detector_provider == "CUDAExecutionProvider":
                detector_device = "cuda:0"
        else:
            # Standard OpenCV wheels implement YuNet on CPU.
            self.detector = cv2.FaceDetectorYN.create(
                str(detector_path),
                "",
                (320, 320),
                self.score_threshold,
                0.3,
                5000,
                cv2.dnn.DNN_BACKEND_OPENCV,
                cv2.dnn.DNN_TARGET_CPU,
            )
        self.session, provider, fallback = create_recognition_session(
            ort, recognition_path, device, settings.model_device == "auto"
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (
            len(inputs) != 1
            or inputs[0].type != "tensor(float)"
            or list(inputs[0].shape[1:]) != [3, 112, 112]
        ):
            raise RuntimeError("Expected AuraFace float32 NCHW input [batch, 3, 112, 112]")
        if len(outputs) != 1 or list(outputs[0].shape[1:]) != [512]:
            raise RuntimeError("Expected AuraFace output [batch, 512]")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        # Exercise BOTH networks; a blank detector frame alone never executes the recognizer.
        self.detect(np.zeros((320, 320, 3), dtype=np.uint8))
        try:
            self.embedding(np.zeros((112, 112, 3), dtype=np.uint8))
        except Exception:
            if provider != "CUDAExecutionProvider" or settings.model_device != "auto":
                raise
            self.session, provider, _ = create_recognition_session(
                ort, recognition_path, "cpu", False
            )
            fallback = "CUDA inference warmup failed"
            self.embedding(np.zeros((112, 112, 3), dtype=np.uint8))
        hash_cache = settings.resolved(settings.data_dir) / "model-hashes.json"
        auraface = weights_sha256(recognition_path, hash_cache)
        detector_key = "scrfd_sha256" if scrfd else "yunet_sha256"
        self.model_hashes = {
            detector_key: weights_sha256(detector_path, hash_cache),
            "auraface_sha256": auraface,
        }
        # Embeddings depend on AuraFace and the shared five-point alignment, not on which
        # detector found the landmarks, so detectors can be switched without re-enrolling.
        self.model_id = "auraface:" + model_id_for(auraface)
        # Enrollments from before that change were also keyed by YuNet; they stay valid.
        yunet_path = settings.resolved(settings.yunet_model_path)
        self.legacy_model_ids = (
            ["yunet-auraface:" + model_id_for(weights_sha256(yunet_path, hash_cache), auraface)]
            if yunet_path.is_file()
            else []
        )
        self.runtime_status = {
            "detector": detector_name,
            "detector_device": detector_device,
            "recognizer": "AuraFace",
            "recognizer_device": "cuda:0" if provider == "CUDAExecutionProvider" else "cpu",
            "recognizer_provider": provider,
            "fallback_reason": fallback,
        }

    def embedding(self, aligned_bgr):
        import cv2

        if aligned_bgr.shape != (112, 112, 3) or aligned_bgr.dtype != np.uint8:
            raise ValueError("AuraFace requires an aligned 112x112 uint8 BGR crop")
        blob = cv2.dnn.blobFromImage(
            aligned_bgr,
            scalefactor=1 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )
        output = self.session.run([self.output_name], {self.input_name: blob})[0]
        return normalize_embedding(output)

    def detect(self, image, size=None):
        """(bbox xyxy, 5x2 landmarks in ArcFace order, score) per face, in image pixels."""
        import cv2

        if self.scrfd is not None:
            return self.scrfd.detect(image, size)
        height, width = image.shape[:2]
        scale = min(1.0, (size or self.input_limit) / max(width, height))
        resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
        detection_image = cv2.resize(image, (resized_width, resized_height)) if scale < 1 else image
        self.detector.setInputSize((resized_width, resized_height))
        _, detections = self.detector.detect(detection_image)
        if detections is None:
            return []
        result = []
        # Actual x/y resize ratios avoid rounding-related landmark displacement.
        ratio = np.array([width / resized_width, height / resized_height])
        for row in detections:
            if len(row) != 15 or not np.isfinite(row).all() or row[14] < self.score_threshold:
                continue
            x, y, w, h = row[:4]
            if w <= 0 or h <= 0:
                continue
            bbox = np.array([x, y, x + w, y + h]) * np.tile(ratio, 2)
            result.append((bbox, row[4:14].reshape(5, 2) * ratio, float(row[14])))
        return result

    def faces(self, image, embed=True, detect_size=None):
        """Detect faces; embed=False skips AuraFace for cheap per-frame display boxes."""
        import cv2

        result = []
        for bbox, landmarks, score in self.detect(image, detect_size):
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1] or not np.isfinite(landmarks).all():
                continue
            face = FaceObservation(bbox=bbox, kps=landmarks, det_score=score)
            if not embed:
                result.append(face)
                continue
            try:
                matrix = alignment_matrix(landmarks)
            except ValueError:
                # Preserve detection count for enrollment; invalid alignment cannot become a match.
                result.append(face)
                continue
            crop = cv2.warpAffine(image, matrix, (112, 112), borderValue=0)
            face.normed_embedding = self.embedding(crop)
            result.append(face)
        return result

    def enrollment(self, image):
        import cv2

        def size(face):
            x1, y1, x2, y2 = face.bbox
            return min(x2 - x1, y2 - y1)

        faces = sorted(self.faces(image), key=size, reverse=True)
        if not faces:
            raise ValueError(
                "No face found. Each reference photo must contain exactly one visible face"
            )
        face = faces[0]
        if len(faces) > 1 and size(faces[1]) >= ENROLLMENT_RIVAL_FACE * size(face):
            raise ValueError(
                "Two faces are about the same size. Each reference photo must contain exactly "
                "one main face; make sure only this person is close to the camera"
            )
        x1, y1, x2, y2 = map(int, face.bbox)
        if min(x2 - x1, y2 - y1) < 70 or face.det_score < self.enrollment_min_score:
            raise ValueError("Face is too small or unclear. Use a closer, well-lit photo")
        crop = image[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
        if (
            not crop.size
            or cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 35
        ):
            raise ValueError("Face is blurry. Use a sharper reference photo")
        if face.normed_embedding is None:
            raise ValueError("Face landmarks could not be aligned. Use a clear frontal photo")
        return normalize_embedding(face.normed_embedding)
