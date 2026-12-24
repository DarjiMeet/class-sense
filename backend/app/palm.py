"""Hand checks with MediaPipe hand landmarks: open palms for hand raises, finger
contact for phone use, and the index-finger shape for pointing.

COCO17 body keypoints stop at the wrist, so finger shapes need a hand model. MediaPipe's
hand landmarker (Apache-2.0) runs on a crop around a wrist, or for pointing on each
person's whole box. It cannot tell palm from back of hand.
"""

import math
import threading

import numpy as np

from app.activity import MIN_KEYPOINT_SCORE

# MediaPipe hand landmarks: 0 wrist; per finger (MCP, PIP, tip) for index..pinky.
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
MIN_OPEN_FINGERS = 3  # Of index, middle, ring and pinky; the thumb varies too much.
EXTENDED_RATIO = 1.15  # Fingertip this much farther from the wrist than its PIP joint.
# A curled finger's tip is no farther from the wrist than its PIP joint. On real photos
# curled fingers of pointing hands measured 0.46-0.95; relaxed, half-open hands 1.02+.
CURLED_RATIO = 1.0
# In 3D the index tip must reach this much farther than any other finger, which rules
# out an open hand whose fingers all point at the camera (all short in the image).
# Real pointing hands led by 0.32-0.70.
INDEX_LEAD = 0.2
BOX_PAD = 0.15  # Person box padding for the hand search, as a share of its longer side.
BOX_PX = 512  # Person crops are scaled to this longer side for the hand detector.
EDGE_MARGIN = 0.01  # Share of the frame: landmarks this close to an edge may be cut off.
CROP_SCALE = 2.2  # Crop side, in forearm lengths, around the expected hand position.
MIN_CROP_PX = 96
DETECT_PX = 256  # Small crops are upscaled so the palm detector sees a usable hand.
MAX_WRIST_GAP = 0.6  # Hand-model wrist within this many forearm lengths of the pose wrist.
MIN_SCORE = 0.5


def open_fingers(points):
    """How many of index..pinky are extended in 21 (x, y) hand landmarks."""
    wrist = points[0]

    def reach(i):
        return math.dist(points[i], wrist)

    return sum(reach(tip) > reach(pip) * EXTENDED_RATIO for _, pip, tip in FINGERS)


def finger_ratios(points):
    """Tip-to-wrist over PIP-to-wrist distance for index..pinky; above 1 is extended."""
    wrist = points[0]
    return [
        math.dist(points[tip], wrist) / max(math.dist(points[pip], wrist), 1e-6)
        for _, pip, tip in FINGERS
    ]


def index_pointing(points, world=None):
    """Index finger extended with middle, ring and pinky all curled.

    All three must be curled: allowing one more finger would accept a peace sign. With
    MediaPipe's 3D world landmarks (`world`) both views count: a finger pointing at the
    camera is short in the image but not in 3D, and curled fingers seen edge-on can look
    long in one view. The index is extended if either view says so, a finger curled if
    either view says so, and in 3D the index must clearly lead the others.
    """
    views = [finger_ratios(points)] + ([finger_ratios(world)] if world is not None else [])
    index = max(view[0] for view in views)
    others = [min(view[i] for view in views) for i in (1, 2, 3)]
    if world is not None:
        ratios = views[1]
        if ratios[0] - max(ratios[1:]) < INDEX_LEAD:
            return False
    return index > EXTENDED_RATIO and all(r < CURLED_RATIO for r in others)


def own_hands(hands, pose, poses):
    """Hands from a person's box that are this person's: a hand belongs to whoever has a
    visible wrist nearest its landmark wrist, so a neighbour's hand reaching into the
    box is not counted. With no visible wrist anywhere the box decides."""

    def reach(points, other):
        k = other.keypoints
        return min(
            (
                math.dist(points[0], (k[w].x, k[w].y))
                for w in (9, 10)
                if k[w].score >= MIN_KEYPOINT_SCORE
            ),
            default=math.inf,
        )

    others = [p for p in poses if p.track_id != pose.track_id]
    return [
        hand
        for hand in hands
        if reach(hand[0], pose) <= min((reach(hand[0], o) for o in others), default=math.inf)
    ]


def assess_hand(points, width, height):
    """None if the hand counts as an open, fully visible palm; otherwise the reason."""
    margin_x, margin_y = width * EDGE_MARGIN, height * EDGE_MARGIN
    if not all(
        margin_x <= x <= width - margin_x and margin_y <= y <= height - margin_y for x, y in points
    ):
        return "hand partly out of frame"
    if open_fingers(points) < MIN_OPEN_FINGERS:
        return "fingers not open"
    return None


def hand_crop(wrist, elbow, width, height):
    """Square crop (x1, y1, x2, y2) around where a hand extends beyond its wrist."""
    forearm = np.subtract(wrist, elbow)
    length = max(float(np.hypot(*forearm)), 1.0)
    cx, cy = np.add(wrist, forearm * 0.45)
    half = max(length * CROP_SCALE, MIN_CROP_PX) / 2
    x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
    x2, y2 = min(width, int(cx + half)), min(height, int(cy + half))
    return (x1, y1, x2, y2), length


class PalmChecker:
    def __init__(self, settings, device):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        path = settings.resolved(settings.hand_landmarker_path)
        if not path.is_file():
            raise RuntimeError(f"Hand landmark model missing: {path}. See README (palm check)")
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            # A buffer avoids MediaPipe path handling issues with spaces in Windows paths.
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=MIN_SCORE,
            min_hand_presence_confidence=MIN_SCORE,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        # The landmarker is shared by the inference thread (palm, phone) and the
        # background hand search (pointing); it must not run in both at once.
        self.lock = threading.Lock()
        self.hands(np.zeros((DETECT_PX, DETECT_PX, 3), dtype=np.uint8))

    def detect(self, bgr):
        """(21 x 2 crop-pixel landmarks, 21 x 3 world landmarks in metres) per hand found."""
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        height, width = bgr.shape[:2]
        with self.lock:
            result = self.landmarker.detect(image)
        return [
            (
                np.array([[p.x * width, p.y * height] for p in hand]),
                np.array([[p.x, p.y, p.z] for p in world]),
            )
            for hand, world in zip(result.hand_landmarks, result.hand_world_landmarks)
        ]

    def hands(self, bgr):
        """Landmarks (21 x 2, crop pixels) of each hand found in a BGR image."""
        return [points for points, _ in self.detect(bgr)]

    def hands_in_box(self, image, box):
        """(21 x 2 frame-pixel landmarks, 21 x 3 world landmarks) of each hand in a person's
        box, padded so an outstretched hand at its edge is still inside."""
        import cv2

        height, width = image.shape[:2]
        x1, y1, x2, y2 = box
        pad = BOX_PAD * max(x2 - x1, y2 - y1)
        x1, y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        x2, y2 = min(width, int(x2 + pad)), min(height, int(y2 + pad))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return []
        crop = image[y1:y2, x1:x2]
        scale = BOX_PX / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        return [(points / scale + (x1, y1), world) for points, world in self.detect(crop)]

    def hand_at(self, image, wrist, elbow):
        """(21 x 2 frame-pixel landmarks, None) of the hand at this wrist, or (None, why)."""
        import cv2

        height, width = image.shape[:2]
        (x1, y1, x2, y2), forearm = hand_crop(wrist, elbow, width, height)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None, "hand out of frame"
        crop = image[y1:y2, x1:x2]
        scale = max(1.0, DETECT_PX / max(crop.shape[:2]))
        if scale > 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        candidates = [points / scale + (x1, y1) for points in self.hands(crop)]
        near = [p for p in candidates if math.dist(p[0], wrist) <= MAX_WRIST_GAP * forearm]
        return (near[0], None) if near else (None, "no hand found at the raised wrist")

    def check(self, image, pose):
        """(True, None) if a raised wrist shows an open, fully visible palm, else (False, why)."""
        height, width = image.shape[:2]
        k = pose.keypoints
        reasons = []
        for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
            if min(k[shoulder].score, k[elbow].score, k[wrist].score) < MIN_SCORE:
                continue
            if k[wrist].y >= k[shoulder].y:
                continue
            points, why = self.hand_at(image, (k[wrist].x, k[wrist].y), (k[elbow].x, k[elbow].y))
            if points is None:
                reasons.append(why)
                continue
            why = assess_hand(points, width, height)
            if why is None:
                return True, None
            reasons.append(why)
        return False, reasons[0] if reasons else "no raised wrist"
