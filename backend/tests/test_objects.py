import numpy as np
import pytest

from app.objects import PhoneDetector, hand_region
from app.schemas import Keypoint, PoseTrackObservation


def detector_returning(full, per_crop):
    """A PhoneDetector whose model returns fixed boxes: full-frame, then per crop."""
    detector = PhoneDetector.__new__(PhoneDetector)
    detector.size, detector.min_score = 960, 0.3
    calls = []

    def detect(images, size):
        calls.append((len(images) if isinstance(images, list) else 1, size))
        return [full] if not isinstance(images, list) else [per_crop for _ in images]

    detector.detect = detect
    return detector, calls


def test_hands_without_a_phone_are_searched_zoomed_in_one_batch():
    pytest.importorskip("cv2")
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    crop_phone = [(np.array([10.0, 20, 50, 80]), 0.6)]
    detector, calls = detector_returning([], crop_phone)
    phones = detector.phones(image, [(100, 100, 300, 300), (500, 100, 700, 300)])
    assert calls == [(1, 960), (2, 640)]  # Full frame, then both hands as one batch.
    # Crop boxes come back in frame pixels; NMS keeps both (they are far apart).
    assert sorted(tuple(b.tolist()) for b, _ in phones) == [
        (110, 120, 150, 180),
        (510, 120, 550, 180),
    ]


def test_hands_already_holding_a_found_phone_are_not_searched_again():
    pytest.importorskip("cv2")
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    full = [(np.array([150.0, 150, 200, 230]), 0.8)]
    detector, calls = detector_returning(full, [])
    assert detector.phones(image, [(100, 100, 300, 300)]) == full
    assert calls == [(1, 960)]


def test_hand_region_pads_the_wrists_by_about_a_forearm():
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    joints[7], joints[9] = Keypoint(x=300, y=300, score=0.9), Keypoint(x=300, y=200, score=0.9)
    pose = PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 400), keypoints=joints, bbox_score=1
    )
    assert hand_region(pose, 960, 540) == (180, 80, 420, 320)
    joints[9].score = 0.1
    assert hand_region(pose, 960, 540) is None
