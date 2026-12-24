import math
import statistics
from collections import deque
from dataclasses import dataclass
from enum import Enum

from app.schemas import AlertConfig, PoseTrackObservation

# Lowered hands usually leave a webcam's frame, so an active hold can't wait for
# visible evidence forever. Shorter occlusions still keep the hold active.
HIDDEN_RELEASE_SECONDS = 1.5
MIN_KEYPOINT_SCORE = 0.5
# Raised forearms point up (elbow to wrist within ~40 degrees of vertical); fixing
# hair or touching the face points the forearm in toward the head instead.
UPRIGHT_FOREARM = 0.75
# A wrist this close to the head centre, as a share of shoulder width, is touching the head.
HEAD_TOUCH_RADIUS = 0.5


def raise_check(pose: PoseTrackObservation, active: bool = False) -> tuple[bool | None, str | None]:
    """COCO17 pixel coordinates. None means insufficient evidence, never lowered.

    The reason names the posture check that rejected a wrist above its shoulder.
    """
    k = pose.keypoints

    def seen(i):
        return k[i].score >= MIN_KEYPOINT_SCORE

    scale = max(1, pose.bbox_xyxy[3] - pose.bbox_xyxy[1])
    head = [k[i] for i in range(5) if seen(i)]
    shoulder_width = abs(k[5].x - k[6].x) if seen(5) and seen(6) else None
    states, reasons = [], []
    for shoulder, elbow, wrist in [(5, 7, 9), (6, 8, 10)]:
        if not (seen(shoulder) and seen(wrist)):
            states.append(None)
            continue
        # Smaller release margin gives spatial hysteresis.
        margin = 0.01 if active else 0.06
        if k[wrist].y >= k[shoulder].y - margin * scale:
            states.append(False)
            continue
        # Holding a confirmed raise needs only the wrist above the shoulder.
        if active:
            states.append(True)
            continue
        if not seen(elbow):
            states.append(None)
            continue
        dx, dy = k[wrist].x - k[elbow].x, k[elbow].y - k[wrist].y
        if dy < UPRIGHT_FOREARM * math.hypot(dx, dy):
            states.append(False)
            reasons.append("forearm_not_upright")
            continue
        if head and shoulder_width:
            cx = sum(p.x for p in head) / len(head)
            cy = sum(p.y for p in head) / len(head)
            if math.hypot(k[wrist].x - cx, k[wrist].y - cy) < HEAD_TOUCH_RADIUS * shoulder_width:
                states.append(False)
                reasons.append("hand_at_head")
                continue
        states.append(True)
    if True in states:
        return True, None
    reason = reasons[0] if reasons else None
    # A hidden arm might still be raised; don't infer a release from it.
    return (False if all(s is False for s in states) else None), reason


# Pointing is an index-finger hand shape on an arm reaching out. Resting a cheek or chin on
# an index finger makes the same hand shape, but with the elbow sharply bent and the hand
# at the face. Elbow angle in degrees, shoulder-elbow-wrist (180 is straight); a real
# sideways point measured 105.
POINT_ARM_ANGLE = 100
POINT_FROM_FACE = 0.6  # Index fingertip at least this many shoulder widths from the face.


def arm_reaching(pose: PoseTrackObservation, hand) -> bool:
    """Whether the arm holding `hand` (21 MediaPipe landmarks, frame pixels) is stretched
    out with the fingertip away from the face. Needs that arm's shoulder, elbow and wrist."""
    k = pose.keypoints
    arms = [
        arm for arm in ((5, 7, 9), (6, 8, 10)) if min(k[j].score for j in arm) >= MIN_KEYPOINT_SCORE
    ]
    if not arms:
        return False
    shoulder, elbow, wrist = min(
        arms, key=lambda arm: math.dist((k[arm[2]].x, k[arm[2]].y), hand[0])
    )
    ux, uy = k[shoulder].x - k[elbow].x, k[shoulder].y - k[elbow].y
    fx, fy = k[wrist].x - k[elbow].x, k[wrist].y - k[elbow].y
    if min(math.hypot(ux, uy), math.hypot(fx, fy)) < 1:
        return False
    cosine = (ux * fx + uy * fy) / (math.hypot(ux, uy) * math.hypot(fx, fy))
    if math.degrees(math.acos(max(-1.0, min(1.0, cosine)))) < POINT_ARM_ANGLE:
        return False
    face = [k[i] for i in range(5) if k[i].score >= MIN_KEYPOINT_SCORE]
    if face and min(k[5].score, k[6].score) >= MIN_KEYPOINT_SCORE:
        cx, cy = sum(p.x for p in face) / len(face), sum(p.y for p in face) / len(face)
        if math.dist(hand[8], (cx, cy)) < POINT_FROM_FACE * abs(k[5].x - k[6].x):
            return False
    return True


# Phone rule, in phone sizes (the box diagonal) so it holds at any distance. On real
# photos the phone sat 0.9-1.1 phone sizes from the wrist holding it.
PHONE_NEAR_HAND = 1.5
# With the hand model, a finger must touch the phone: some thumb or finger landmark on
# the phone box or within this share of the phone size of its edge (fingers wrap
# the edges, and the box is not pixel-exact). A phone that only overlaps the hand's
# area, e.g. one behind the person, has no finger on it.
PHONE_TOUCH_MARGIN = 0.1


def holding_wrists(pose: PoseTrackObservation):
    """Wrists low enough to be holding a phone: below the eyes, where phones are held
    (texting, scrolling, at the ear). A wrist above the face is a raised hand, and a
    phone near it is one behind the person, e.g. on a shelf or wall."""
    k = pose.keypoints

    def seen(i):
        return k[i].score >= MIN_KEYPOINT_SCORE

    face = [k[i].y for i in (0, 1, 2) if seen(i)]
    if face:
        top = min(face)
    elif seen(5) and seen(6):
        # Face hidden: eyes sit about HAND_UP shoulder widths above the shoulders.
        top = (k[5].y + k[6].y) / 2 - HAND_UP * abs(k[5].x - k[6].x)
    else:
        top = None
    return [w for w in (9, 10) if seen(w) and (top is None or k[w].y >= top)]


def phone_near_wrists(pose: PoseTrackObservation, phones):
    """(wrist, phone box) pairs where a holding wrist is near a detected phone."""
    k = pose.keypoints
    pairs = []
    for box, _ in phones:
        x1, y1, x2, y2 = (float(v) for v in box)
        cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(math.hypot(x2 - x1, y2 - y1), 1.0)
        pairs += [
            (w, (x1, y1, x2, y2))
            for w in holding_wrists(pose)
            if math.dist((cx, cy), (k[w].x, k[w].y)) / size <= PHONE_NEAR_HAND
        ]
    return pairs


def finger_touches(points, box) -> bool:
    """Whether any thumb or finger landmark (1-20; 0 is the wrist) touches the phone box."""
    if points is None:
        return False
    x1, y1, x2, y2 = box
    margin = PHONE_TOUCH_MARGIN * math.hypot(x2 - x1, y2 - y1)
    return any(
        x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin for x, y in points[1:]
    )


def phone_activity(pose: PoseTrackObservation, phones, hands=None) -> str | None:
    """ "phone_use" or None for this person, from detected phone boxes.

    A phone counts only when one of this person's wrists holds it. `hands` maps a wrist
    keypoint (9, 10) to its hand landmarks in frame pixels; when given, a finger must
    also touch the phone. None means no hand model, so the wrist alone decides.
    """
    for wrist, box in phone_near_wrists(pose, phones):
        if hands is None or finger_touches(hands.get(wrist), box):
            return "phone_use"
    return None


# Walking: sustained travel of the body, in torso lengths so it holds near or far: across
# the frame, or toward or away from the camera (the body growing or shrinking). Travel
# straight up or down is standing up, sitting down or bending, never walking. With the
# hips in view the torso (shoulder-hip midpoint) is followed, and when the ankles show
# they must alternate, which rejects someone rolling past on a chair. In a classroom,
# desks and other people often hide the hips; then the shoulder line is followed instead.
WALK_WINDOW_SECONDS = 1.5
WALK_MIN_SAMPLES = 8
WALK_SPEED = 0.6  # Torso lengths per second across the frame (a slow walk is ~1.2).
WALK_APPROACH = 0.25  # Relative torso-size change per second, toward or away.
WALK_HOLD = 0.6  # Once walking, thresholds drop to this share (hysteresis).
WALK_LEGS_VISIBLE = 0.5  # Share of samples with both ankles seen before steps are required.
WALK_STEP_DEADBAND = 0.05  # Ankle offsets smaller than this (torso lengths) are no crossing.
WALK_MAX_SHARE = 0.6  # No single quarter of the window may carry more of the travel.
WALK_HIPS_SEEN = 0.8  # Share of the window with the hips in view to follow the torso.
# Without hips the body scale must survive turning: shoulder width shrinks as someone turns
# side-on (a side-on walker's shoulders spanned 34 px for a 166 px torso), the
# nose-to-shoulders height and the box height do not. Twice the first, or half the second
# (head to the desk edge is about 1.3-1.5 torso lengths), stands in for a torso length.
WALK_NECK_TO_TORSO = 2.0
WALK_BOX_TO_TORSO = 0.5
# Walking toward or away from the camera grows or shrinks the whole body; standing up or
# slumping changes the torso length alone. The shoulder width must change the same way by
# at least this share of the torso-length change.
WALK_BREADTH_SHARE = 0.5


def torso(pose: PoseTrackObservation):
    """(centre x, centre y, torso length) from visible shoulders and hips, or None."""
    k = pose.keypoints
    shoulders = [k[i] for i in (5, 6) if k[i].score >= MIN_KEYPOINT_SCORE]
    hips = [k[i] for i in (11, 12) if k[i].score >= MIN_KEYPOINT_SCORE]
    if not shoulders or not hips:
        return None
    sx, sy = (
        sum(p.x for p in shoulders) / len(shoulders),
        sum(p.y for p in shoulders) / len(shoulders),
    )
    hx, hy = sum(p.x for p in hips) / len(hips), sum(p.y for p in hips) / len(hips)
    length = math.hypot(sx - hx, sy - hy)
    return ((sx + hx) / 2, (sy + hy) / 2, length) if length >= 1 else None


def shoulders_seen(pose: PoseTrackObservation) -> bool:
    k = pose.keypoints
    return min(k[5].score, k[6].score) >= MIN_KEYPOINT_SCORE


def upper_body(pose: PoseTrackObservation):
    """(shoulder midpoint x, y, body scale of about a torso length), or None."""
    k = pose.keypoints
    if not shoulders_seen(pose):
        return None
    x, y = (k[5].x + k[6].x) / 2, (k[5].y + k[6].y) / 2
    face = [k[i].y for i in range(5) if k[i].score >= MIN_KEYPOINT_SCORE]
    neck = y - min(face) if face else 0.0
    box = pose.bbox_xyxy[3] - pose.bbox_xyxy[1]
    scale = max(abs(k[5].x - k[6].x), WALK_NECK_TO_TORSO * neck, WALK_BOX_TO_TORSO * box)
    return (x, y, scale) if scale >= 1 else None


def walk_check(history, now, active=False) -> tuple[bool | None, dict | None]:
    """(walking, measurements) from one track's (time, pose) history.

    None means it cannot be judged: shoulders not visible or too little recent history.
    """
    recent = [(t, p) for t, p in history if t >= now - WALK_WINDOW_SECONDS]
    samples = [(t, body, p) for t, p in recent if (body := torso(p))]
    hips = bool(recent) and len(samples) >= WALK_HIPS_SEEN * len(recent)
    if not hips:
        samples = [(t, body, p) for t, p in recent if (body := upper_body(p))]
    if (
        len(samples) < WALK_MIN_SAMPLES
        or samples[-1][0] - samples[0][0] < WALK_WINDOW_SECONDS * 0.6
    ):
        return None, None
    # Four consecutive segments, averaged to ride out keypoint jitter.
    n = len(samples)
    groups = [samples[i * n // 4 : (i + 1) * n // 4] for i in range(4)]

    def centre(group):
        k = len(group)
        return (
            sum(t for t, _, _ in group) / k,
            sum(b[0] for _, b, _ in group) / k,
            sum(b[1] for _, b, _ in group) / k,
            math.log(sum(b[2] for _, b, _ in group) / k),
        )

    centres = [centre(g) for g in groups]
    duration = max(centres[-1][0] - centres[0][0], 1e-3)
    size = sorted(b[2] for _, b, _ in samples)[n // 2]
    across = centres[-1][1] - centres[0][1]  # Sideways only: vertical travel is no walk.
    growth = centres[-1][3] - centres[0][3]
    speed = abs(across) / size / duration
    approach = abs(growth) / duration

    def steady(parts, total):
        # Every segment advances the same way and none carries most of the distance:
        # walking spreads evenly, a tracker ID jump lands in one or two segments.
        return all(p * total > 0 for p in parts) and max(map(abs, parts)) <= WALK_MAX_SHARE * sum(
            map(abs, parts)
        )

    hold = WALK_HOLD if active else 1.0
    moving = steady([b[1] - a[1] for a, b in zip(centres, centres[1:])], across) and (
        speed >= WALK_SPEED * hold
    )
    # Growing or shrinking is only trusted from the torso: a turning shoulder line changes
    # size without anyone moving.
    if hips and not moving:
        widths = [
            [abs(p.keypoints[5].x - p.keypoints[6].x) for _, _, p in g if shoulders_seen(p)]
            for g in (groups[0], groups[-1])
        ]
        widened = (
            math.log(max(sum(widths[1]) / len(widths[1]), 1.0))
            - math.log(max(sum(widths[0]) / len(widths[0]), 1.0))
            if all(widths)
            else 0.0
        )
        whole_body = widened * growth > 0 and abs(widened) >= WALK_BREADTH_SHARE * abs(growth)
        moving = (
            whole_body
            and steady([b[3] - a[3] for a, b in zip(centres, centres[1:])], growth)
            and approach >= WALK_APPROACH * hold
        )
    legs = [
        p
        for _, _, p in samples
        if min(p.keypoints[15].score, p.keypoints[16].score) >= MIN_KEYPOINT_SCORE
    ]
    steps = None
    if hips and len(legs) >= WALK_LEGS_VISIBLE * len(samples):
        deadband = WALK_STEP_DEADBAND * size

        def crossings(axis):
            signs = [
                1 if d > 0 else -1
                for d in (
                    getattr(p.keypoints[15], axis) - getattr(p.keypoints[16], axis) for p in legs
                )
                if abs(d) > deadband
            ]
            return sum(a != b for a, b in zip(signs, signs[1:]))

        steps = max(crossings("x"), crossings("y"))
    measures = dict(
        speed=round(speed, 2),
        approach=round(approach, 2),
        steps=steps,
        follows="torso" if hips else "shoulders",
    )
    return moving and (steps is None or steps >= 1), measures


# Waving: a raised hand swinging side to side, repeatedly. Swings are measured relative
# to the elbow (a forearm wave) and the shoulder (a whole-arm wave), in forearm lengths.
WAVE_WINDOW_SECONDS = 2.0  # Natural waves run about one back-and-forth per second.
WAVE_MIN_SAMPLES = 8
# Share of samples with the forearm pointing up (wrist above elbow). Waves are often made
# with the hand beside the face, wrist near shoulder height; walking arms point down.
WAVE_HAND_UP = 0.6
WAVE_SWINGS = 2  # Direction changes needed in the window...
# ...each at least this far, so small hand movements (gesturing, adjusting) never count.
# Real waves swung 0.6-1.2 forearm lengths peak to peak; 0.4 kept every clear waver.
WAVE_AMPLITUDE = 0.4
WAVE_HOLD_SWINGS, WAVE_HOLD_AMPLITUDE = 1, 0.3  # Once waving (hysteresis).
# Each wrist of a clap also swings side to side, so hands that meet are no wave. On real
# footage clappers had the hands together 10-50% of the window, or met at least once;
# wavers never brought them together (the other hand hangs down or waves alongside).
WAVE_HANDS_TOGETHER = 0.1


def swings(values, amplitude):
    """Direction changes in a series, each confirmed by moving `amplitude` back."""
    count, direction = 0, 0
    high = low = values[0]
    for value in values[1:]:
        high, low = max(high, value), min(low, value)
        if direction >= 0 and value <= high - amplitude:  # Turned down from a peak.
            count += direction > 0
            direction, low = -1, value
        elif direction <= 0 and value >= low + amplitude:  # Turned up from a trough.
            count += direction < 0
            direction, high = 1, value
    return count


def wrist_at_head(k, wrist):
    """Whether a wrist is within HEAD_TOUCH_RADIUS shoulder widths of the face centre."""
    head = [k[i] for i in range(5) if k[i].score >= MIN_KEYPOINT_SCORE]
    if not head or min(k[5].score, k[6].score) < MIN_KEYPOINT_SCORE:
        return False
    width = abs(k[5].x - k[6].x)
    cx, cy = sum(p.x for p in head) / len(head), sum(p.y for p in head) / len(head)
    return width >= 1 and math.hypot(k[wrist].x - cx, k[wrist].y - cy) < HEAD_TOUCH_RADIUS * width


def wave_check(history, now, active=False) -> tuple[bool | None, dict | None]:
    """(waving, measurements) from one track's (time, pose) history; None if no arm shows."""
    recent = [p for t, p in history if t >= now - WAVE_WINDOW_SECONDS]
    # Hands that touch are clapping or rubbing, not waving.
    if hands_meet([p.keypoints for p in recent]):
        return False, dict(hands_meet=True)
    need_swings = WAVE_HOLD_SWINGS if active else WAVE_SWINGS
    need_amplitude = WAVE_HOLD_AMPLITUDE if active else WAVE_AMPLITUDE
    best, judged = None, False
    for shoulder, elbow, wrist in ((5, 7, 9), (6, 8, 10)):
        arm = [
            p.keypoints
            for p in recent
            if min(p.keypoints[j].score for j in (shoulder, elbow, wrist)) >= MIN_KEYPOINT_SCORE
        ]
        if len(arm) < WAVE_MIN_SAMPLES:
            continue
        judged = True
        forearm = sorted(math.hypot(k[wrist].x - k[elbow].x, k[wrist].y - k[elbow].y) for k in arm)
        length = max(forearm[len(forearm) // 2], 1.0)
        up = sum(k[wrist].y < k[elbow].y for k in arm) / len(arm)
        at_head = sum(wrist_at_head(k, wrist) for k in arm) / len(arm)
        count = max(
            swings([(k[wrist].x - k[pivot].x) / length for k in arm], need_amplitude)
            for pivot in (elbow, shoulder)
        )
        measures = dict(swings=count, up=round(up, 2), at_head=round(at_head, 2))
        if best is None or count > best["swings"]:
            best = measures
        # A hand moving at the head is fixing hair or scratching, not waving: real wavers
        # kept the wrist 0.64+ shoulder widths from the face, beyond HEAD_TOUCH_RADIUS.
        if up >= WAVE_HAND_UP and count >= need_swings and at_head < 0.5:
            return True, measures
    if not judged:
        return None, None
    return False, best


# Hands touching: wrists meeting in front of the body, as in clapping. A wave never has
# the hands touch, so this tells the two apart. Gaps are in shoulder widths.
HANDS_MIN_SAMPLES = 8
HANDS_TOUCH = 0.25  # Wrists this close count as the hands touching (real claps: 0.03-0.17).
HANDS_OPEN = 0.4  # Between two touches the hands part at least this much further.
# Palms pressed together hide one wrist, often exactly as they touch. With the other wrist
# clearly seen, the hidden one's low-confidence position still counts (it stays by the
# other hand), otherwise the touches themselves drop out of the window. On real claps
# the hidden wrist scored 0.33 (median) and 0.15+ in 90% of frames.
OVERLAP_WRIST_SCORE = 0.15


def hand_frames(frames):
    """Frames with the shoulders, one wrist clearly and the other at least faintly seen."""
    return [
        k
        for k in frames
        if min(k[5].score, k[6].score) >= MIN_KEYPOINT_SCORE
        and max(k[9].score, k[10].score) >= MIN_KEYPOINT_SCORE
        and min(k[9].score, k[10].score) >= OVERLAP_WRIST_SCORE
    ]


def wrist_gaps(frames):
    """Wrist-to-wrist distance in each frame, in the window's median shoulder width."""
    width = max(sorted(abs(k[5].x - k[6].x) for k in frames)[len(frames) // 2], 1.0)
    return [math.hypot(k[9].x - k[10].x, k[9].y - k[10].y) / width for k in frames]


def hand_meetings(gaps):
    """Times the hands come together, each after opening by HANDS_OPEN."""
    count, closed = 0, gaps[0] <= HANDS_TOUCH
    for gap in gaps:
        if closed and gap >= HANDS_TOUCH + HANDS_OPEN:
            closed = False
        elif not closed and gap <= HANDS_TOUCH:
            closed, count = True, count + 1
    return count


def hands_meet(frames) -> bool:
    """Whether both hands touch in these frames: together for WAVE_HANDS_TOGETHER of
    them, or meeting at least once."""
    both = hand_frames(frames)
    if len(both) < HANDS_MIN_SAMPLES:
        return False
    gaps = wrist_gaps(both)
    together = sum(gap <= HANDS_TOUCH for gap in gaps) / len(gaps)
    return together >= WAVE_HANDS_TOGETHER or hand_meetings(gaps) >= 1


# Head shake: the face turning left and right repeatedly while the body stays put. Yaw is
# the nose's offset from the eye midpoint along the eye line, in eye distances, so a
# head roll or a near/far face reads the same.
SHAKE_WINDOW_SECONDS = 1.5  # A "no" is two or three turns in about a second.
SHAKE_MIN_SAMPLES = 8
SHAKE_FACE_SEEN = 0.7  # Share of the window the face must be visible.
SHAKE_MIN_EYE_PX = 8  # Smaller faces have too much keypoint jitter to read yaw.
SHAKE_SWINGS = 2
SHAKE_AMPLITUDE = 0.12  # A gentle shake swings ~0.28; a still face jitters below 0.1.
SHAKE_HOLD_SWINGS, SHAKE_HOLD_AMPLITUDE = 1, 0.1
# The body must stay put: turning or swaying the whole body also swings the nose.
SHAKE_BODY_DRIFT = 0.3  # Shoulder midpoint travel, in shoulder widths.
SHAKE_BODY_TURN = 1.3  # Widest over narrowest shoulder width in the window.
# The face itself stays in place: real shakes moved the eye midpoint 0.5-0.9 eye
# distances, while a track that jumped between faces in a crowd moved it 1.8+.
SHAKE_FACE_TRAVEL = 1.2


def head_yaw(k):
    """Nose offset from the eye midpoint along the eye line, in eye distances, or None."""
    if min(k[i].score for i in (0, 1, 2)) < MIN_KEYPOINT_SCORE:
        return None
    ex, ey = k[2].x - k[1].x, k[2].y - k[1].y
    eye = math.hypot(ex, ey)
    if eye < SHAKE_MIN_EYE_PX:
        return None
    nx, ny = k[0].x - (k[1].x + k[2].x) / 2, k[0].y - (k[1].y + k[2].y) / 2
    return (nx * ex + ny * ey) / eye**2


def head_shake_check(history, now, active=False) -> tuple[bool | None, dict | None]:
    """(shaking, measurements) from one track's (time, pose) history; None if no face shows."""
    recent = [p.keypoints for t, p in history if t >= now - SHAKE_WINDOW_SECONDS]
    faces = [(k, yaw) for k in recent if (yaw := head_yaw(k)) is not None]
    if len(faces) < SHAKE_MIN_SAMPLES or len(faces) < SHAKE_FACE_SEEN * len(recent):
        return None, None
    count = swings([yaw for _, yaw in faces], SHAKE_HOLD_AMPLITUDE if active else SHAKE_AMPLITUDE)
    eye = sorted(math.hypot(k[2].x - k[1].x, k[2].y - k[1].y) for k, _ in faces)[len(faces) // 2]
    xs = [(k[1].x + k[2].x) / 2 for k, _ in faces]
    ys = [(k[1].y + k[2].y) / 2 for k, _ in faces]
    travel = max(max(xs) - min(xs), max(ys) - min(ys)) / eye
    measures = dict(swings=count, face_travel=round(travel, 2))
    if travel > SHAKE_FACE_TRAVEL:
        return False, measures
    body = [
        k
        for k, _ in faces
        if min(k[5].score, k[6].score) >= MIN_KEYPOINT_SCORE and abs(k[5].x - k[6].x) >= 1
    ]
    if len(body) >= len(faces) // 2:
        widths = [abs(k[5].x - k[6].x) for k in body]
        mids = [(k[5].x + k[6].x) / 2 for k in body]
        drift = (max(mids) - min(mids)) / sorted(widths)[len(widths) // 2]
        turn = max(widths) / min(widths)
        measures.update(drift=round(drift, 2), turn=round(turn, 2))
        if drift > SHAKE_BODY_DRIFT or turn > SHAKE_BODY_TURN:
            return False, measures
    return count >= (SHAKE_HOLD_SWINGS if active else SHAKE_SWINGS), measures


# Sitting down and standing up: the hips and shoulders together dropping or rising by
# a good share of a torso length, without travelling across or toward the camera. These
# are moments, not states: the signal stays on while the move is inside the window.
POSTURE_WINDOW_SECONDS = 3.0
POSTURE_MIN_SAMPLES = 8
# Travel is in standing torso lengths: a seated torso looks ~1.4x shorter (slumped, hips
# hidden by the thighs), and rising from a chair moved the hips ~0.5 of the standing one.
POSTURE_TRAVEL = 0.35
POSTURE_DRIFT = 1.2  # Most sideways travel allowed (walking moves further).
# Most torso-size change allowed: sitting or standing changed it up to 1.45x; walking
# toward or away from the camera for the whole window changes it ~2x.
POSTURE_SCALE = 1.6
# Knee below hip, in torso lengths, when the knees show: about 0.9 standing, much less
# seated (the thigh runs toward the camera or across the frame).
SEATED_THIGH = 0.5
STANDING_THIGH = 0.55


def thigh_drop(k, scale):
    """Knee height below the hips, in torso lengths, averaged over visible legs; or None."""
    drops = [
        (k[knee].y - k[hip].y) / scale
        for hip, knee in ((11, 13), (12, 14))
        if min(k[hip].score, k[knee].score) >= MIN_KEYPOINT_SCORE
    ]
    return sum(drops) / len(drops) if drops else None


def posture_check(history, now) -> tuple[str | None, dict | None]:
    """("sitting_down" | "standing_up" | "", measurements) or (None, None) if unjudged.

    Needs the hips in view at both ends of the move.
    """
    samples = [
        (t, p.keypoints, body)
        for t, p in history
        if t >= now - POSTURE_WINDOW_SECONDS and (body := torso(p))
    ]
    if (
        len(samples) < POSTURE_MIN_SAMPLES
        or samples[-1][0] - samples[0][0] < POSTURE_WINDOW_SECONDS * 0.6
    ):
        return None, None
    n = len(samples)
    start, end = samples[: max(2, n // 4)], samples[-max(2, n // 4) :]

    def mean(values):
        values = list(values)
        return sum(values) / len(values)

    def level(group, joints):
        return mean(
            mean(k[j].y for j in joints if k[j].score >= MIN_KEYPOINT_SCORE) for _, k, _ in group
        )

    sizes = [mean(b[2] for _, _, b in group) for group in (start, end)]
    scale = max(sizes)
    shoulders = (level(start, (5, 6)) - level(end, (5, 6))) / scale  # Positive: rose.
    hips = (level(start, (11, 12)) - level(end, (11, 12))) / scale
    drift = abs(mean(b[0] for _, _, b in end) - mean(b[0] for _, _, b in start)) / scale
    growth = max(sizes) / max(min(sizes), 1.0)
    measures = dict(
        shoulders=round(shoulders, 2),
        hips=round(hips, 2),
        drift=round(drift, 2),
        growth=round(growth, 2),
    )
    if drift > POSTURE_DRIFT or growth > POSTURE_SCALE:
        return "", measures
    if min(shoulders, hips) >= POSTURE_TRAVEL:
        move, before, after = "standing_up", start, end
    elif max(shoulders, hips) <= -POSTURE_TRAVEL:
        move, before, after = "sitting_down", start, end
    else:
        return "", measures
    # Where the legs show, the end posture must match: no knees straightening on a sit.
    seated, standing = (before, after) if move == "standing_up" else (after, before)
    for group, ok in (
        (seated, lambda d: d <= SEATED_THIGH),
        (standing, lambda d: d >= STANDING_THIGH),
    ):
        drops = [d for _, k, _ in group if (d := thigh_drop(k, scale)) is not None]
        if len(drops) >= len(group) / 2:
            measures[f"thigh_{'seated' if group is seated else 'standing'}"] = round(mean(drops), 2)
            if not ok(mean(drops)):
                return "", measures
    return move, measures


def hand_raised(pose: PoseTrackObservation, active: bool = False) -> bool | None:
    return raise_check(pose, active)[0]


# Head-down detection compares each track with its own upright baseline, because
# camera height and seating change head position more than these thresholds do.
# All distances are shares of shoulder width.
HEAD_DROP = 0.25  # Head top this far below the baseline counts as down.
HEAD_TILT = 0.15  # Nose this far further below the ears than the baseline counts as down.
HEAD_LOW = 0.45  # Head top this close above the shoulders is down even without a baseline.
HAND_UP = 0.6  # A wrist this far above the shoulders may form the box top instead of the head.
HANDS_NEAR_HEAD = 0.8
HEAD_RELEASE_SECONDS = 2.0
HEAD_BASELINE_SAMPLES = 16  # About 2 s at 8 FPS before relative checks start.
# The baseline holds only while the body stays where it was learned. Moving sideways,
# turning, or coming nearer or farther changes how the camera sees the head, so the old
# baseline would read a head drop that is really a body move. Then only the absolute
# HEAD_LOW check applies until the person settles and a new baseline is learned there.
HEAD_BODY_SHIFT = 0.5  # Shoulder midpoint moved this many shoulder widths sideways...
HEAD_BODY_SCALE = 1.25  # ...or shoulder width grew or shrank by this factor.
# Side-on bodies have shoulders a few pixels apart, which inflates every measure that is
# a share of shoulder width; such views give no head-down evidence. Facing the camera,
# shoulder width is 0.25+ of the box height standing and 0.5+ in a webcam close-up.
HEAD_MIN_FRONTAL = 0.12


@dataclass
class HeadReading:
    height: float | None  # Head top above the shoulder line.
    tilt: float | None  # Nose below the ear line; grows as the face tips down.
    center: tuple[float, float]
    shoulder_width: float
    shoulder_x: float = 0.0  # Shoulder midpoint, where the body is.


def head_reading(pose: PoseTrackObservation) -> HeadReading | None:
    k = pose.keypoints

    def seen(i):
        return k[i].score >= MIN_KEYPOINT_SCORE

    if not (seen(5) and seen(6)) or abs(k[5].x - k[6].x) < 1:
        return None
    width = abs(k[5].x - k[6].x)
    if width < HEAD_MIN_FRONTAL * max(pose.bbox_xyxy[3] - pose.bbox_xyxy[1], 1):
        return None
    shoulder_y = (k[5].y + k[6].y) / 2
    top = pose.bbox_xyxy[1]
    hand_up = any(seen(w) and k[w].y < shoulder_y - HAND_UP * width for w in (9, 10))
    # The box top is the head top, unless a raised hand or the frame edge forms it.
    height = None if hand_up or top <= 2 else (shoulder_y - top) / width
    ears = [k[i].y for i in (3, 4) if seen(i)]
    tilt = (k[0].y - sum(ears) / len(ears)) / width if seen(0) and ears else None
    face = [k[i] for i in range(5) if seen(i)]
    if face:
        center = (sum(p.x for p in face) / len(face), sum(p.y for p in face) / len(face))
    else:
        # Face hidden, e.g. resting on the desk: the head sits just below the box top.
        center = ((k[5].x + k[6].x) / 2, top + 0.3 * width)
    return HeadReading(height, tilt, center, width, (k[5].x + k[6].x) / 2)


class HeadBaseline:
    """One track's own upright head position, learned while the head is up, and where
    the body was (shoulder midpoint and width, in pixels) while it was learned."""

    def __init__(self):
        self.heights = deque(maxlen=240)
        self.tilts = deque(maxlen=240)
        self.bodies = deque(maxlen=240)
        self.elsewhere = deque(maxlen=HEAD_BASELINE_SAMPLES)  # Upright readings after a move.

    @staticmethod
    def moved(reading: HeadReading, bodies) -> bool:
        if not bodies:
            return False
        x = statistics.median(b[0] for b in bodies)
        width = statistics.median(b[1] for b in bodies)
        scale = reading.shoulder_width / width
        return (
            abs(reading.shoulder_x - x) > HEAD_BODY_SHIFT * width
            or not 1 / HEAD_BODY_SCALE <= scale <= HEAD_BODY_SCALE
        )

    def applies(self, reading: HeadReading | None) -> bool:
        """Whether the body is still where the baseline was learned."""
        return reading is not None and not self.moved(reading, self.bodies)

    def observe(self, reading: HeadReading):
        if not self.applies(reading):
            # Relearn once the person has settled in one new place for a full baseline.
            if self.moved(reading, [(r.shoulder_x, r.shoulder_width) for r in self.elsewhere]):
                self.elsewhere.clear()
            self.elsewhere.append(reading)
            if len(self.elsewhere) < HEAD_BASELINE_SAMPLES:
                return
            settled = list(self.elsewhere)
            self.__init__()
            for previous in settled:
                self.learn(previous)
            return
        self.elsewhere.clear()
        self.learn(reading)

    def learn(self, reading: HeadReading):
        self.bodies.append((reading.shoulder_x, reading.shoulder_width))
        if reading.height is not None:
            self.heights.append(reading.height)
        if reading.tilt is not None:
            self.tilts.append(reading.tilt)

    @staticmethod
    def reference(values):
        return statistics.median(values) if len(values) >= HEAD_BASELINE_SAMPLES else None

    @property
    def height(self):
        return self.reference(self.heights)

    @property
    def tilt(self):
        return self.reference(self.tilts)


def head_check(
    pose: PoseTrackObservation, baseline: HeadBaseline, active: bool = False
) -> tuple[bool | None, str | None, HeadReading | None]:
    """Returns (down, variant, reading). None means insufficient evidence."""
    reading = head_reading(pose)
    if reading is None:
        return None, None, None
    # Hysteresis: once down, a smaller drop keeps it down.
    drop, tilt, low = (
        (HEAD_DROP * 0.6, HEAD_TILT * 0.6, HEAD_LOW + 0.1)
        if active
        else (HEAD_DROP, HEAD_TILT, HEAD_LOW)
    )
    # A baseline from where the body used to be says nothing about the head here.
    applies = baseline.applies(reading)
    ref_height = baseline.height if applies else None
    ref_tilt = baseline.tilt if applies else None
    evidence = []
    if reading.height is not None:
        evidence.append(
            reading.height < low or (ref_height is not None and reading.height < ref_height - drop)
        )
    if reading.tilt is not None and ref_tilt is not None:
        evidence.append(reading.tilt > ref_tilt + tilt)
    if not evidence:
        return None, None, reading
    if not any(evidence):
        return False, None, reading
    k = pose.keypoints
    cx, cy = reading.center
    in_hands = any(
        k[w].score >= MIN_KEYPOINT_SCORE
        and math.hypot(k[w].x - cx, k[w].y - cy) < HANDS_NEAR_HEAD * reading.shoulder_width
        for w in (9, 10)
    )
    return True, "head_in_hands" if in_hands else "head_down", reading


@dataclass
class Timing:
    confirm_seconds: float
    release_seconds: float
    cooldown_seconds: float


class Phase(str, Enum):
    INACTIVE = "inactive"
    PENDING = "pending"
    ACTIVE = "active"
    COOLDOWN = "cooldown"


@dataclass
class State:
    phase: Phase = Phase.INACTIVE
    since: float = 0
    release_since: float | None = None
    hidden_since: float | None = None
    last_seen: float = 0
    transition: int = 0


class EventEngine:
    def __init__(self):
        self.states: dict[str, State] = {}

    def update(self, key: str, raised: bool | None, now: float, config: AlertConfig | Timing):
        state = self.states.setdefault(key, State(last_seen=now))
        if now - state.last_seen > 2.5:
            state.phase, state.release_since, state.hidden_since = Phase.INACTIVE, None, None
        state.last_seen = now
        if raised is None:
            if state.phase == Phase.PENDING:
                state.phase = Phase.INACTIVE
            elif state.phase == Phase.ACTIVE:
                if state.hidden_since is None:
                    state.hidden_since = now
                # A release seen before the wrist left the frame still completes.
                lowered = (
                    state.release_since is not None
                    and now - state.release_since >= config.release_seconds
                )
                if lowered or now - state.hidden_since >= HIDDEN_RELEASE_SECONDS:
                    self.release(state, now)
            return False
        state.hidden_since = None
        if state.phase == Phase.COOLDOWN:
            if now - state.since < config.cooldown_seconds:
                return False
            state.phase = Phase.INACTIVE
        if state.phase == Phase.INACTIVE and raised:
            state.phase, state.since = Phase.PENDING, now
        elif state.phase == Phase.PENDING:
            if not raised:
                state.phase = Phase.INACTIVE
            elif now - state.since >= config.confirm_seconds:
                state.phase = Phase.ACTIVE
                state.transition += 1
                return True
        elif state.phase == Phase.ACTIVE:
            if raised:
                state.release_since = None
            elif state.release_since is None:
                state.release_since = now
            elif now - state.release_since >= config.release_seconds:
                self.release(state, now)
        return False

    @staticmethod
    def release(state: State, now: float):
        state.phase, state.since = Phase.COOLDOWN, now
        state.release_since = state.hidden_since = None

    def expire(self, now):
        self.states = {k: s for k, s in self.states.items() if now - s.last_seen < 5}
