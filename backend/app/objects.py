"""Phone detection for the phone-use rule: YOLO26 COCO detector, class 67 "cell phone".

Body keypoints alone make "using a phone" look like any hands in front of the chest.
Seeing the phone itself is what separates it from touching hair, eating or typing.
"""

import numpy as np

PHONE_CLASS = 67  # COCO "cell phone".
MAX_HAND_REGIONS = 3  # Zoomed searches per detection run.
CROP_PX = 640


class PhoneDetector:
    def __init__(self, settings, device):
        from app.models import load_yolo

        path = settings.resolved(settings.object_model_path)
        if not path.is_file():
            raise RuntimeError(f"Object model missing: {path}. See README (phone detection)")
        self.device = device
        self.size = settings.pose_input_size
        self.min_score = settings.phone_min_score
        # Warming up initializes the device now, not on the first user frame.
        self.model, self.runtime = load_yolo(
            path,
            "detect",
            device,
            settings.tensorrt_enabled,
            lambda model: model.predict(
                np.zeros((320, 320, 3), dtype=np.uint8), device=device, verbose=False
            ),
        )
        if self.model.names.get(PHONE_CLASS) != "cell phone":
            raise RuntimeError("Expected a COCO-trained detector (class 67 = cell phone)")

    def detect(self, images, size):
        """Phone boxes per image; a list of images runs as one batch."""
        results = self.model.predict(
            images,
            classes=[PHONE_CLASS],
            conf=self.min_score,
            imgsz=size,
            device=self.device,
            verbose=False,
        )
        return [list(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())) for r in results]

    def phones(self, image, hand_regions=()):
        """[(xyxy box, score)] of phones in a BGR frame, in frame pixels.

        Besides the whole frame, hand regions (x1, y1, x2, y2) without a phone yet are
        searched zoomed in, in one batch: a phone held over a laptop or against clothing
        is often missed in the full view.
        """
        import cv2

        found = [(box, float(score)) for box, score in self.detect(image, self.size)[0]]
        height, width = image.shape[:2]
        crops, offsets = [], []
        for x1, y1, x2, y2 in hand_regions:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(width, int(x2)), min(height, int(y2))
            if x2 - x1 < 32 or y2 - y1 < 32:
                continue
            if any(
                x1 <= (b[0] + b[2]) / 2 <= x2 and y1 <= (b[1] + b[3]) / 2 <= y2 for b, _ in found
            ):
                continue  # Already found in the full view.
            crops.append(image[y1:y2, x1:x2])
            offsets.append((x1, y1, x1, y1))
            if len(crops) == MAX_HAND_REGIONS:
                break
        if crops:
            for offset, boxes in zip(offsets, self.detect(crops, CROP_PX)):
                found += [(box + offset, float(score)) for box, score in boxes]
        if len(found) < 2:
            return found
        xywh = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b, _ in found
        ]
        keep = cv2.dnn.NMSBoxes(xywh, [s for _, s in found], self.min_score, 0.5)
        return [found[i] for i in np.array(keep).reshape(-1)]


def hand_region(pose, width, height, min_score=0.5):
    """A box around a person's visible wrists, padded by about a forearm, or None."""
    k = pose.keypoints
    wrists = [(k[i].x, k[i].y) for i in (9, 10) if k[i].score >= min_score]
    if not wrists:
        return None
    forearms = [
        np.hypot(k[w].x - k[e].x, k[w].y - k[e].y)
        for w, e in ((9, 7), (10, 8))
        if min(k[w].score, k[e].score) >= min_score
    ]
    reach = max(forearms) if forearms else 0.15 * max(width, height)
    xs, ys = [x for x, _ in wrists], [y for _, y in wrists]
    pad = 1.2 * reach
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
