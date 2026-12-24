from pathlib import Path

import numpy as np
import pytest

from app.palm import PalmChecker, assess_hand, hand_crop, open_fingers
from app.schemas import Keypoint, PoseTrackObservation
from app.settings import Settings


def hand(wrist=(100.0, 200.0), open_=True, size=1.0):
    """21 MediaPipe-ordered landmarks for an upright hand; fingers open or curled."""
    wx, wy = wrist
    points = [(wx, wy)] + [(wx - 30 * size, wy - 20 * size - 10 * i * size) for i in range(4)]
    for column in range(4):  # index, middle, ring, pinky
        x = wx - 15 * size + column * 10 * size
        mcp, pip = wy - 50 * size, wy - 80 * size
        dip, tip = (wy - 100 * size, wy - 120 * size) if open_ else (wy - 70 * size, wy - 55 * size)
        points += [(x, mcp), (x, pip), (x, dip), (x, tip)]
    return np.array(points)


def test_open_fingers_counts_extended_index_to_pinky():
    assert open_fingers(hand(open_=True)) == 4
    assert open_fingers(hand(open_=False)) == 0


def test_palm_must_be_open_and_fully_inside_the_frame():
    assert assess_hand(hand(), 640, 360) is None
    assert assess_hand(hand(open_=False), 640, 360) == "fingers not open"
    # Raised so high the fingertips leave the top of the frame.
    assert assess_hand(hand(wrist=(100, 110)), 640, 360) == "hand partly out of frame"


def test_hand_crop_extends_beyond_the_wrist_along_the_forearm():
    (x1, y1, x2, y2), forearm = hand_crop((300, 150), (300, 250), 640, 360)
    assert forearm == 100
    # Centred 45 px above the wrist, 220 px across, clipped at the top edge.
    assert (x1, y1, x2, y2) == (190, 0, 410, 215)


def raiser(wrist=(300.0, 200.0), elbow=(300.0, 300.0)):
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    joints[5] = Keypoint(x=340, y=320, score=0.95)  # Left shoulder, below the wrist.
    joints[6] = Keypoint(x=200, y=320, score=0.95)
    joints[7] = Keypoint(x=elbow[0], y=elbow[1], score=0.95)
    joints[9] = Keypoint(x=wrist[0], y=wrist[1], score=0.95)
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(150, 100, 400, 360), keypoints=joints, bbox_score=0.9
    )


def checker_seeing(points_in_frame):
    """A PalmChecker whose hand model reports the given frame-space hands."""
    checker = PalmChecker.__new__(PalmChecker)
    seen = {}

    def hands(crop):
        seen["crop"] = crop.shape
        (x1, y1, x2, y2), _ = hand_crop((300, 200), (300, 300), 640, 360)
        scale = crop.shape[1] / (x2 - x1)
        return [(points - (x1, y1)) * scale for points in points_in_frame]

    checker.hands = hands
    return checker, seen


def test_check_matches_the_hand_at_the_raised_wrist():
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    open_palm = hand(wrist=(300, 200))
    checker, seen = checker_seeing([open_palm])
    assert checker.check(image, raiser()) == (True, None)
    assert max(seen["crop"][:2]) >= 256  # Small crops are upscaled for the detector.
    checker, _ = checker_seeing([hand(wrist=(300, 200), open_=False)])
    assert checker.check(image, raiser()) == (False, "fingers not open")
    # Someone else's open hand elsewhere in the crop is not this person's palm.
    checker, _ = checker_seeing([hand(wrist=(380, 140))])
    assert checker.check(image, raiser()) == (False, "no hand found at the raised wrist")
    lowered = raiser(wrist=(300, 340), elbow=(300, 300))
    assert checker.check(image, lowered) == (False, "no raised wrist")


def test_hand_landmark_model_loads_and_finds_no_hand_in_a_blank_frame():
    pytest.importorskip("mediapipe")
    settings = Settings(_env_file=None)
    if not Path(settings.hand_landmarker_path).is_file():
        pytest.skip("hand_landmarker.task not present")
    checker = PalmChecker(settings, "cpu")
    assert checker.hands(np.zeros((256, 256, 3), dtype=np.uint8)) == []


def pointing_hand(wrist=(300.0, 200.0), middle_open=False):
    points = hand(wrist=wrist, open_=False)
    wx, wy = wrist
    points[7], points[8] = (wx - 15, wy - 100), (wx - 15, wy - 120)  # Index straight.
    if middle_open:
        points[11], points[12] = (wx - 5, wy - 100), (wx - 5, wy - 120)
    return points


def test_index_pointing_needs_only_the_index_finger_out():
    from app.palm import index_pointing

    assert index_pointing(pointing_hand())
    assert not index_pointing(pointing_hand(middle_open=True))  # A peace sign.
    assert not index_pointing(hand(open_=True))
    assert not index_pointing(hand(open_=False))


def world(ratios):
    """3D landmarks whose index..pinky tip/PIP reach ratios are as given."""
    points = np.zeros((21, 3))
    for (mcp, pip, tip), ratio in zip(((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)), ratios):
        points[mcp], points[pip], points[tip] = (0, -0.05, 0), (0, -0.08, 0), (0, -0.08 * ratio, 0)
    return points


def test_index_pointing_in_3d_sees_a_finger_pointed_at_the_camera():
    from app.palm import index_pointing

    # At the camera the index looks short in the image (all fingers ~1.36 there),
    # but the 3D landmarks show the index long and the others curled.
    foreshortened = hand(open_=True)
    assert index_pointing(foreshortened, world([1.59, 0.81, 0.81, 0.89]))
    # A relaxed, half-open hand: no finger clearly curled in either view.
    assert not index_pointing(foreshortened, world([1.25, 1.2, 1.24, 1.27]))
    # Fingers all at the camera: in 3D the index does not lead the others.
    assert not index_pointing(hand(open_=False), world([1.3, 1.2, 1.2, 1.2]))


def test_own_hands_skips_a_neighbours_hand_in_the_box():
    from app.palm import own_hands

    me, neighbour = raiser(wrist=(300.0, 200.0)), raiser(wrist=(380.0, 140.0))
    neighbour.track_id = 2
    mine, theirs = (pointing_hand(wrist=(302, 198)), None), (hand(wrist=(378, 142)), None)
    assert own_hands([mine, theirs], me, [me, neighbour]) == [mine]
    # Nobody's wrist visible: the hand found in the box counts.
    me.keypoints[9].score = 0.1
    assert own_hands([theirs], me, [me]) == [theirs]


def test_hands_in_box_returns_frame_coordinates():
    checker = PalmChecker.__new__(PalmChecker)
    seen = {}

    def detect(crop):
        seen["shape"] = crop.shape
        return [(np.array([[10.0, 20.0]] * 21), np.zeros((21, 3)))]

    checker.detect = detect
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    ((points, _),) = checker.hands_in_box(image, (100, 50, 300, 250))
    assert max(seen["shape"][:2]) == 512  # Person crops are scaled for the detector.
    # The box padded by 15% of its side (30 px), then 260 px scaled to 512.
    assert points[0] == pytest.approx((70 + 10 * 260 / 512, 20 + 20 * 260 / 512))
