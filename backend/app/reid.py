"""YOLO26n-ReID body re-identification through ONNX Runtime.

Preprocessing follows Ultralytics' tracker ReID encoder: RGB crops scaled to 0-1 and
bilinearly resized to a square input, with no mean/std normalization. The model emits
L2-normalized 512-value embeddings; they are normalized again defensively.
"""

from collections import deque

import numpy as np

MIN_CROP = (48, 24)  # Smaller person boxes carry too little appearance to compare.


class BodyEmbedder:
    def __init__(self, settings, device):
        import onnxruntime as ort

        from app.face import create_recognition_session

        path = settings.resolved(settings.reid_model_path)
        if not path.is_file():
            raise RuntimeError(f"Re-ID model missing: {path}. Place yolo26n-reid.onnx in models/")
        self.session, provider, self.fallback = create_recognition_session(
            ort, path, device, settings.model_device == "auto"
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3:
            raise RuntimeError("Expected a re-ID model with one [batch, 3, height, width] input")
        if len(outputs) != 1 or len(outputs[0].shape) != 2:
            raise RuntimeError("Expected a re-ID model with one [batch, features] output")
        height, width = inputs[0].shape[2:]
        # A dynamic export takes the configured size; Ultralytics trains these at 448.
        self.size = (
            height if isinstance(height, int) else settings.reid_input_size,
            width if isinstance(width, int) else settings.reid_input_size,
        )
        self.input_name = inputs[0].name
        self.device = "cuda:0" if provider == "CUDAExecutionProvider" else "cpu"
        self.embed(np.zeros((*self.size, 3), dtype=np.uint8), [(0, 0, self.size[1], self.size[0])])

    def embed(self, image, boxes):
        """L2-normalized vectors for each xyxy box; None for boxes too small."""
        import cv2

        height, width = image.shape[:2]
        crops, slots = [], []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            if y2 - y1 < MIN_CROP[0] or x2 - x1 < MIN_CROP[1]:
                continue
            crop = cv2.resize(image[y1:y2, x1:x2], self.size[::-1], interpolation=cv2.INTER_LINEAR)
            crops.append(crop[:, :, ::-1])  # BGR frames, RGB-trained network.
            slots.append(i)
        vectors = [None] * len(boxes)
        if not crops:
            return vectors
        batch = np.ascontiguousarray(np.stack(crops).transpose(0, 3, 1, 2), dtype=np.float32) / 255
        features = self.session.run(None, {self.input_name: batch})[0]
        features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        for slot, feature in zip(slots, features):
            vectors[slot] = feature.astype(np.float32)
        return vectors


class AppearanceMemory:
    """Body appearance per enrolled person, learned this session from face-verified tracks.

    Clothing changes between days, so appearance is never persisted or enrolled.
    """

    def __init__(self, samples=40):
        self.samples = samples
        self.people = {}  # person_id -> (identity, deque of vectors)

    def learn(self, identity, vector):
        self.people.setdefault(identity[0], (identity, deque(maxlen=self.samples)))[1].append(
            vector
        )

    def similarity(self, person_id, vector):
        entry = self.people.get(person_id)
        if entry is None or vector is None:
            return None
        scores = sorted((float(np.dot(vector, sample)) for sample in entry[1]), reverse=True)
        # Mean of the closest few samples tolerates pose changes without trusting one outlier.
        return float(np.mean(scores[:3]))

    def match(self, vector, threshold, margin=0.05):
        """Best identity and its score; identity is None unless clearly above the rest."""
        ranked = sorted(
            (
                (self.similarity(pid, vector), identity)
                for pid, (identity, _) in self.people.items()
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        if not ranked or vector is None:
            return None, None
        best, identity = ranked[0]
        if best < threshold or (len(ranked) > 1 and best - ranked[1][0] < margin):
            return None, best
        return identity, best

    def clear(self):
        self.people.clear()
