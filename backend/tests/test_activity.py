from app.activity import EventEngine, HeadBaseline, Phase, hand_raised, head_check, raise_check
from app.schemas import AlertConfig, Keypoint, PoseTrackObservation


def upper_body(elbow, wrist, elbow_score=0.95):
    """Frontal webcam framing; only the image-right arm (5, 7, 9) moves."""
    points = {
        0: (200, 100),
        1: (185, 90),
        2: (215, 90),
        3: (170, 95),
        4: (230, 95),
        5: (280, 200),
        6: (120, 200),
        7: elbow,
        8: (110, 320),
        9: wrist,
        10: (115, 430),
    }
    joints = [Keypoint(x=x, y=y, score=0.95) for x, y in (points.get(i, (0, 0)) for i in range(17))]
    for i in range(11, 17):
        joints[i].score = 0.1  # Below the webcam frame.
    joints[7].score = elbow_score
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 600), keypoints=joints, bbox_score=0.9
    )


def test_upright_raise_away_from_head_counts():
    assert raise_check(upper_body(elbow=(300, 130), wrist=(305, 40))) == (True, None)


def test_fixing_hair_with_forearm_toward_head_is_rejected():
    pose = upper_body(elbow=(320, 120), wrist=(240, 70))
    assert raise_check(pose) == (False, "forearm_not_upright")


def test_hand_on_top_of_head_is_rejected_even_with_upright_forearm():
    pose = upper_body(elbow=(230, 150), wrist=(215, 40))
    assert raise_check(pose) == (False, "hand_at_head")


def test_raise_needs_a_visible_elbow():
    pose = upper_body(elbow=(300, 130), wrist=(305, 40), elbow_score=0.2)
    assert raise_check(pose) == (None, None)


def test_confirmed_raise_holds_through_posture_changes():
    # Strict to start, lenient to hold: lowering toward the head doesn't end a real raise.
    pose = upper_body(elbow=(320, 120), wrist=(240, 70))
    assert hand_raised(pose, active=True) is True


def skeleton(left=True, right=False, missing=False):
    joints = [Keypoint(x=100, y=150, score=0.95) for _ in range(17)]
    joints[5].y = joints[6].y = 100
    joints[9].y = 45 if left else 130
    joints[10].y = 45 if right else 130
    if missing:
        joints[9].score = 0.1
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 200, 300), keypoints=joints, bbox_score=0.9
    )


def test_geometry_both_sides_and_missing():
    assert hand_raised(skeleton(left=True)) is True
    assert hand_raised(skeleton(left=False, right=True)) is True
    assert hand_raised(skeleton(left=False)) is False
    assert hand_raised(skeleton(missing=True)) is None
    pose = skeleton(left=False)
    pose.keypoints[9].y = 90
    assert hand_raised(pose) is False
    assert hand_raised(pose, active=True) is True


def test_held_hand_fires_once_then_new_transition():
    engine, cfg = EventEngine(), AlertConfig()
    assert not engine.update("1", True, 0, cfg)
    assert engine.update("1", True, 1, cfg)
    for i in range(2, 11):
        assert not engine.update("1", True, i, cfg)
    assert not engine.update("1", False, 11, cfg)
    assert not engine.update("1", False, 11.7, cfg)
    assert engine.states["1"].phase == Phase.COOLDOWN
    assert not engine.update("1", True, 12, cfg)
    assert not engine.update("1", True, 14, cfg)
    assert not engine.update("1", True, 15, cfg)
    assert engine.update("1", True, 16, cfg)


def test_occlusion_does_not_count_as_release_or_confirmation():
    engine, cfg = EventEngine(), AlertConfig()
    engine.update("1", True, 0, cfg)
    engine.update("1", None, 0.8, cfg)
    assert not engine.update("1", True, 1.1, cfg)
    assert engine.update("1", True, 2.2, cfg)
    engine.update("1", None, 3, cfg)
    assert engine.states["1"].phase == Phase.ACTIVE
    assert not engine.update("1", True, 3.5, cfg)


def test_hands_lowered_out_of_frame_release_so_next_raise_alerts():
    engine, cfg = EventEngine(), AlertConfig()
    engine.update("1", True, 0, cfg)
    assert engine.update("1", True, 1, cfg)
    # Webcam framing: lowered wrists leave the frame and are never seen below the shoulder.
    for t in (1.2, 1.6, 2.0, 2.4):
        engine.update("1", None, t, cfg)
        assert engine.states["1"].phase == Phase.ACTIVE
    engine.update("1", None, 2.7, cfg)
    assert engine.states["1"].phase == Phase.COOLDOWN
    engine.update("1", None, 6, cfg)
    assert not engine.update("1", True, 6.2, cfg)
    assert engine.update("1", True, 7.2, cfg)


def test_lowering_seen_before_wrist_leaves_frame_still_releases():
    engine, cfg = EventEngine(), AlertConfig()
    engine.update("1", True, 0, cfg)
    assert engine.update("1", True, 1, cfg)
    engine.update("1", False, 2, cfg)
    engine.update("1", None, 2.3, cfg)
    assert engine.states["1"].phase == Phase.ACTIVE
    engine.update("1", None, 2.7, cfg)
    assert engine.states["1"].phase == Phase.COOLDOWN


def test_flickering_wrist_keeps_a_held_hand_active():
    engine, cfg = EventEngine(), AlertConfig()
    engine.update("1", True, 0, cfg)
    assert engine.update("1", True, 1, cfg)
    for t in range(2, 12):
        engine.update("1", None, t, cfg)
        engine.update("1", True, t + 0.5, cfg)
    assert engine.states["1"].phase == Phase.ACTIVE


def test_tracks_and_sessions_have_independent_state():
    a, b, cfg = EventEngine(), EventEngine(), AlertConfig()
    a.update("1", True, 0, cfg)
    assert not a.update("2", True, 1, cfg)
    assert a.update("1", True, 1, cfg)
    assert not b.update("1", True, 1, cfg)
    a.expire(7)
    assert not a.states


def test_gap_never_inherits_pending_evidence():
    engine, cfg = EventEngine(), AlertConfig()
    engine.update("1", True, 0, cfg)
    assert not engine.update("1", True, 10, cfg)


def seated(top=40, nose=(200, 100), ears_y=95, face_score=0.95, wrists=((330, 430), (70, 430))):
    """Seated at a desk: shoulders 160px apart at y=200, upright head top 1.0 widths above."""
    points = {
        0: nose,
        1: (185, 90),
        2: (215, 90),
        3: (170, ears_y),
        4: (230, ears_y),
        5: (280, 200),
        6: (120, 200),
        7: (300, 320),
        8: (100, 320),
        9: wrists[0],
        10: wrists[1],
    }
    joints = [Keypoint(x=x, y=y, score=0.95) for x, y in (points.get(i, (0, 0)) for i in range(17))]
    for i in range(5):
        joints[i].score = face_score
    for i in range(11, 17):
        joints[i].score = 0.1
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, top, 400, 600), keypoints=joints, bbox_score=0.9
    )


def learned_baseline():
    baseline = HeadBaseline()
    for _ in range(16):
        down, _, reading = head_check(seated(), baseline)
        assert down is False
        baseline.observe(reading)
    return baseline


def test_head_drop_is_measured_against_the_persons_own_baseline():
    dropped = seated(top=90)  # 0.69 shoulder widths, from an upright 1.0
    assert head_check(dropped, learned_baseline())[:2] == (True, "head_down")
    # Without a baseline the same position could just be how this person sits.
    assert head_check(dropped, HeadBaseline())[0] is False


def test_head_tilting_forward_counts_as_down():
    nodding = seated(nose=(200, 140), ears_y=100)
    assert head_check(nodding, learned_baseline())[:2] == (True, "head_down")


def test_head_on_desk_with_face_hidden_counts_without_baseline():
    on_desk = seated(top=170, face_score=0.1)
    assert head_check(on_desk, HeadBaseline())[:2] == (True, "head_down")
    in_hands = seated(top=170, face_score=0.1, wrists=((215, 180), (185, 180)))
    assert head_check(in_hands, HeadBaseline())[:2] == (True, "head_in_hands")


def test_raised_hand_is_not_mistaken_for_head_height():
    raising = seated(wrists=((305, 40), (70, 430)))
    assert head_check(raising, HeadBaseline())[0] is None


def test_head_down_hysteresis_holds_a_partial_recovery():
    baseline = learned_baseline()
    partly_up = seated(top=70)  # 0.81 widths: not enough to start, enough to stay down
    assert head_check(partly_up, baseline)[0] is False
    assert head_check(partly_up, baseline, active=True)[0] is True


def shifted(pose, dx=0.0, shoulder_scale=1.0):
    """The same pose dx px to the side, with the shoulders narrowed as when turning."""
    for k in pose.keypoints:
        k.x += dx
    cx = (pose.keypoints[5].x + pose.keypoints[6].x) / 2
    for i in (5, 6):
        pose.keypoints[i].x = cx + (pose.keypoints[i].x - cx) * shoulder_scale
    x1, y1, x2, y2 = pose.bbox_xyxy
    pose.bbox_xyxy = (x1 + dx, y1, x2 + dx, y2)
    return pose


def test_whole_body_moving_is_not_head_down():
    baseline = learned_baseline()
    lower = seated(top=90)  # Head top 0.69 widths up, from an upright 1.0.
    assert head_check(lower, baseline)[0] is True  # Body in place: the head dropped.
    # The same reading after moving sideways or turning comes from the new camera angle,
    # not the head: the baseline learned at the old spot no longer applies.
    assert head_check(shifted(seated(top=90), dx=200), baseline)[0] is False
    assert head_check(shifted(seated(top=90), shoulder_scale=0.7), baseline)[0] is False
    # A head right down at the shoulders still counts wherever the body is.
    on_desk = shifted(seated(top=170, face_score=0.1), dx=200)
    assert head_check(on_desk, baseline)[:2] == (True, "head_down")


def test_baseline_is_relearned_once_the_person_settles_somewhere_new():
    baseline = learned_baseline()
    for _ in range(16):
        down, _, reading = head_check(shifted(seated(top=70), dx=200), baseline)
        assert down is False
        baseline.observe(reading)
    assert baseline.applies(head_check(shifted(seated(top=70), dx=200), baseline)[2])
    # Measured from the new upright position (0.81), a real drop to 0.5 counts again.
    dropped = shifted(seated(top=120), dx=200)
    assert head_check(dropped, baseline)[:2] == (True, "head_down")


def test_side_on_body_gives_no_head_evidence():
    # Shoulders a few pixels apart inflate every share-of-shoulder-width measure.
    side_on = shifted(seated(top=170, face_score=0.1), shoulder_scale=0.3)
    assert head_check(side_on, HeadBaseline()) == (None, None, None)


def test_head_needs_both_shoulders():
    pose = seated()
    pose.keypoints[6].score = 0.1
    assert head_check(pose, HeadBaseline()) == (None, None, None)


def arm_pose(elbow, wrist):
    """Shoulders at y=200; the image-right arm (5, 7, 9) placed as given."""
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    joints[5], joints[6] = Keypoint(x=280, y=200, score=0.9), Keypoint(x=120, y=200, score=0.9)
    joints[7], joints[9] = (
        Keypoint(x=elbow[0], y=elbow[1], score=0.9),
        Keypoint(x=wrist[0], y=wrist[1], score=0.9),
    )
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 600), keypoints=joints, bbox_score=0.9
    )


def test_pointing_needs_the_arm_reaching_out_not_a_finger_at_the_face():
    from app.activity import arm_reaching
    from tests.test_palm import pointing_hand

    # Arm held out sideways (elbow ~170 degrees): pointing.
    assert arm_reaching(
        arm_pose(elbow=(360, 205), wrist=(440, 210)), pointing_hand(wrist=(440.0, 210.0))
    )
    # Chin resting on an index finger: elbow down, forearm folded up to the face.
    resting = arm_pose(elbow=(290, 330), wrist=(250, 140))
    for i, (x, y) in enumerate([(220, 110), (210, 100), (230, 100), (200, 105), (240, 105)]):
        resting.keypoints[i] = Keypoint(x=x, y=y, score=0.9)
    assert not arm_reaching(resting, pointing_hand(wrist=(250.0, 140.0)))
    # Elbow hidden: the arm cannot be judged, so it does not count.
    hidden = arm_pose(elbow=(360, 205), wrist=(440, 210))
    hidden.keypoints[7].score = 0.1
    assert not arm_reaching(hidden, pointing_hand(wrist=(440.0, 210.0)))


def test_a_phone_held_in_hand_is_phone_use():
    import numpy as np

    from app.activity import phone_activity

    texting = seated(wrists=((200, 260), (190, 265)))
    in_hands = [(np.array([180.0, 230, 220, 290]), 0.7)]
    assert phone_activity(texting, in_hands) == "phone_use"
    # Held at the ear it is still a phone in use.
    at_ear = [(np.array([225.0, 80, 255, 140]), 0.8)]
    assert phone_activity(seated(wrists=((240, 120), (70, 430))), at_ear) == "phone_use"
    # A phone nobody holds (on the desk, or someone else's) never counts.
    assert phone_activity(seated(), in_hands) is None
    assert phone_activity(seated(), at_ear) is None
    assert phone_activity(texting, []) is None


def test_phone_use_needs_a_finger_touching_the_phone_when_hands_are_seen():
    import numpy as np

    from app.activity import phone_activity

    texting = seated(wrists=((200, 260), (190, 265)))
    phone = [(np.array([180.0, 230, 220, 290]), 0.7)]
    wrist = [[200, 262]]
    on_phone = np.array(wrist + [[150, 330]] * 19 + [[221, 250]])  # One fingertip at the edge.
    # Only the wrist landmark is on the phone: the hand is near, no finger touches it.
    away = np.array(wrist + [[150, 330]] * 20)
    assert phone_activity(texting, phone, {9: on_phone}) == "phone_use"
    assert phone_activity(texting, phone, {9: away, 10: None}) is None
    assert phone_activity(texting, phone, {}) is None  # Hand not found: no contact seen.
    assert phone_activity(texting, phone) == "phone_use"  # No hand model: wrist rule.


def test_a_raised_hand_in_front_of_a_phone_behind_is_not_phone_use():
    import numpy as np

    from app.activity import phone_activity

    # Wrist above the head, next to a phone on a shelf or wall behind the person.
    raising = seated(wrists=((300, 30), (70, 430)))
    behind = [(np.array([285.0, 0, 315, 50]), 0.8)]
    assert phone_activity(raising, behind) is None
    hidden_face = seated(wrists=((300, 30), (70, 430)), face_score=0.1)
    assert phone_activity(hidden_face, behind) is None


def walker(t, speed=2.0, steps=True, legs=True, upper_only=False, scale_rate=0.0, x0=100.0):
    """A synthetic person at time t: torso 100 px, walking at `speed` torso lengths/s."""
    import math

    scale = 1 + scale_rate * t
    x = x0 + speed * 100 * t
    stride = 15 * math.sin(2 * math.pi * 2 * t) if steps else 0.0  # Two steps per second.
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    joints[0] = Keypoint(x=x, y=60, score=0.9)
    joints[5], joints[6] = (  # Walking toward the camera widens the shoulders too.
        Keypoint(x=x - 20 * scale, y=100, score=0.9),
        Keypoint(x=x + 20 * scale, y=100, score=0.9),
    )
    if not upper_only:
        hip_y = 100 + 100 * scale
        joints[11] = Keypoint(x=x - 15 * scale, y=hip_y, score=0.9)
        joints[12] = Keypoint(x=x + 15 * scale, y=hip_y, score=0.9)
        ankle_score = 0.9 if legs else 0.1
        joints[15] = Keypoint(x=x + stride, y=hip_y + 160, score=ankle_score)
        joints[16] = Keypoint(x=x - stride, y=hip_y + 160, score=ankle_score)
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(x - 60, 40, x + 60, 460), keypoints=joints, bbox_score=0.9
    )


def history(make, seconds=1.6, fps=10):
    return [(i / fps, make(i / fps)) for i in range(int(seconds * fps) + 1)]


def test_walking_needs_steady_travel_and_steps_when_legs_show():
    from app.activity import walk_check

    def judge(make):
        h = history(make)
        return walk_check(h, h[-1][0])[0]

    assert judge(lambda t: walker(t)) is True
    assert judge(lambda t: walker(t, speed=0)) is False  # Stepping in place.
    assert judge(lambda t: walker(t, steps=False)) is False  # Gliding on a chair.
    assert judge(lambda t: walker(t, legs=False, steps=False)) is True  # Legs behind a desk.
    # Hips hidden by desks: the shoulder line is followed instead.
    assert judge(lambda t: walker(t, upper_only=True)) is True
    assert judge(lambda t: walker(t, upper_only=True, speed=0)) is False  # Seated, still.
    assert judge(lambda t: walker(t, speed=0, scale_rate=0.4)) is True  # Toward the camera.


def test_a_tracker_jump_is_not_a_walk():
    from app.activity import walk_check

    # Standing still, then the track jumps 300 px in one frame (an ID swap).
    h = history(lambda t: walker(t, speed=0, x0=100 if t < 1.0 else 400))
    assert walk_check(h, h[-1][0])[0] is False


def test_standing_up_or_sitting_down_is_not_walking():
    from app.activity import walk_check

    # The torso rises or drops and looks longer or shorter, but the body does not travel
    # across the frame or widen as someone walking toward the camera would.
    for rising in (True, False):
        h = history(lambda t: sitter(t, rising=rising), seconds=3.9)
        assert not any(walk_check(h[: i + 1], h[i][0])[0] for i in range(len(h)))


def test_walking_hysteresis_keeps_a_slowing_walk():
    from app.activity import walk_check

    h = history(lambda t: walker(t, speed=0.45))
    assert walk_check(h, h[-1][0])[0] is False  # Too slow to start...
    assert walk_check(h, h[-1][0], active=True)[0] is True  # ...but enough to keep going.


def test_swings_need_real_back_and_forth():
    from app.activity import swings

    assert swings([0, 0.5, 1, 0.5, 0, 0.5, 1], 0.25) == 2
    assert swings([0, 0.05, -0.04, 0.06, -0.05], 0.25) == 0  # Keypoint jitter.
    assert swings([0, 0.3, 0.6, 0.9], 0.25) == 0  # One sweep is not a wave.


def waver(t, freq=1.0, amplitude=0.5, up=True, at_head=False, arm_visible=True):
    """Shoulders 160 px apart at y=200, face centred near (200, 95), forearm 100 px."""
    import math

    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    for i, (x, y) in enumerate([(200, 100), (185, 90), (215, 90), (170, 95), (230, 95)]):
        joints[i] = Keypoint(x=x, y=y, score=0.9)
    joints[5], joints[6] = Keypoint(x=280, y=200, score=0.9), Keypoint(x=120, y=200, score=0.9)
    elbow_x = 230 if at_head else 330
    swing = amplitude * 100 * math.sin(2 * math.pi * freq * t)
    joints[7] = Keypoint(x=elbow_x, y=200, score=0.9 if arm_visible else 0.1)
    joints[9] = Keypoint(
        x=(215 if at_head else elbow_x) + swing,
        y=100 if up else 300,
        score=0.9 if arm_visible else 0.1,
    )
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 600), keypoints=joints, bbox_score=0.9
    )


def test_waving_is_a_raised_forearm_swinging_away_from_the_head():
    from app.activity import wave_check

    def judge(make):
        h = history(make, seconds=2.1)
        return wave_check(h, h[-1][0])[0]

    assert judge(lambda t: waver(t)) is True  # One back-and-forth per second.
    assert judge(lambda t: waver(t, amplitude=0)) is False  # A still raised hand.
    assert judge(lambda t: waver(t, up=False)) is False  # Arm swinging low, e.g. walking.
    assert judge(lambda t: waver(t, at_head=True)) is False  # Fixing hair.
    assert judge(lambda t: waver(t, amplitude=0.05)) is False  # Jitter.
    # A small to-and-fro (0.3 forearm lengths), e.g. gesturing while talking.
    assert judge(lambda t: waver(t, amplitude=0.15)) is False
    assert judge(lambda t: waver(t, arm_visible=False)) is None


def clapper(t, freq=2.0, closest=0.1, widest=0.7, one_hand=False):
    """Shoulders 160 px apart at y=200; the wrist gap opens and closes `freq` times a second."""
    import math

    gap = 160 * (closest + (widest - closest) * (1 - math.cos(2 * math.pi * freq * t)) / 2)
    wrist_y = 280
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    joints[5], joints[6] = Keypoint(x=280, y=200, score=0.9), Keypoint(x=120, y=200, score=0.9)
    joints[7], joints[8] = Keypoint(x=250, y=300, score=0.9), Keypoint(x=150, y=300, score=0.9)
    joints[9] = Keypoint(x=200 + gap / 2, y=wrist_y, score=0.9)
    joints[10] = Keypoint(x=200 - gap / 2, y=wrist_y, score=0.1 if one_hand else 0.9)
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 600), keypoints=joints, bbox_score=0.9
    )


def test_hands_meet_needs_the_hands_to_touch():
    from app.activity import hands_meet

    def judge(make):
        return hands_meet([p.keypoints for _, p in history(make, seconds=2.1, fps=20)])

    assert judge(lambda t: clapper(t)) is True
    assert judge(lambda t: clapper(t, closest=0.6, widest=1.3)) is False  # Hands never meet.
    assert judge(lambda t: clapper(t, one_hand=True)) is False  # One hand out of view.


def test_clapping_is_never_waving():
    from app.activity import wave_check

    # Each wrist of a clap swings side to side like a wave; the hands meeting tell them apart.
    h = history(lambda t: clapper(t), seconds=2.1, fps=20)
    assert wave_check(h, h[-1][0])[0] is False


def test_a_wrist_hidden_by_the_other_palm_still_counts_as_hands_touching():
    from app.activity import hands_meet, wave_check

    def occluded(t):
        pose = clapper(t)
        k = pose.keypoints
        if abs(k[9].x - k[10].x) < 0.35 * 160:  # Palms together: one wrist goes faint.
            k[10].score = 0.2
        return pose

    h = history(occluded, seconds=2.1, fps=20)
    assert hands_meet([p.keypoints for _, p in h]) is True
    assert wave_check(h, h[-1][0])[0] is False


def shaker(t, freq=2.0, yaw=0.2, body_turn=False, face_jump=False, face_visible=True):
    """Eyes 30 px apart; the nose swings `yaw` eye distances each side of centre."""
    import math

    shift = 120 if face_jump and int(t * 4) % 2 else 0  # The track hops between two faces.
    nose = 200 + shift + 30 * yaw * math.sin(2 * math.pi * freq * t)
    half = 80 * (1 - 0.35 * (1 + math.sin(2 * math.pi * freq * t)) / 2) if body_turn else 80
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    face_score = 0.9 if face_visible else 0.1
    joints[0] = Keypoint(x=nose, y=100, score=face_score)
    joints[1] = Keypoint(x=185 + shift, y=90, score=face_score)
    joints[2] = Keypoint(x=215 + shift, y=90, score=face_score)
    joints[5] = Keypoint(x=200 + half, y=200, score=0.9)
    joints[6] = Keypoint(x=200 - half, y=200, score=0.9)
    return PoseTrackObservation(
        track_id=1, bbox_xyxy=(0, 0, 400, 600), keypoints=joints, bbox_score=0.9
    )


def test_head_shake_is_the_face_turning_back_and_forth_on_a_still_body():
    from app.activity import head_shake_check

    def judge(make):
        h = history(make, seconds=1.6, fps=20)
        return head_shake_check(h, h[-1][0])[0]

    assert judge(lambda t: shaker(t)) is True
    assert judge(lambda t: shaker(t, yaw=0.02)) is False  # Keypoint jitter on a still face.
    assert judge(lambda t: shaker(t, freq=0.3)) is False  # Looking once to the side.
    assert judge(lambda t: shaker(t, body_turn=True)) is False  # Turning the whole body.
    assert judge(lambda t: shaker(t, face_jump=True)) is False  # Track hopping between faces.
    assert judge(lambda t: shaker(t, face_visible=False)) is None


def sitter(t, rising=True, hips_move=True, hips_visible=True, travel=0.0):
    """Seated torso 70 px, standing 100 px; the move happens between t=1 and t=2."""
    progress = min(max(t - 1, 0), 1)
    if not rising:
        progress = 1 - progress
    hip_y = 400 - (60 * progress if hips_move else 0)
    length = 70 + 30 * progress
    thigh = 20 + 70 * progress  # Knee below hip: ~0.2 seated, ~0.9 standing.
    x = 200 + travel * 100 * t
    joints = [Keypoint(x=0, y=0, score=0.0) for _ in range(17)]
    shoulder_y = (400 - 60 * progress) - length  # Shoulders rise whether or not hips do.
    joints[5], joints[6] = (
        Keypoint(x=x - 25, y=shoulder_y, score=0.9),
        Keypoint(x=x + 25, y=shoulder_y, score=0.9),
    )
    hip_score = 0.9 if hips_visible else 0.1
    joints[11], joints[12] = (
        Keypoint(x=x - 15, y=hip_y, score=hip_score),
        Keypoint(x=x + 15, y=hip_y, score=hip_score),
    )
    joints[13], joints[14] = (
        Keypoint(x=x - 15, y=hip_y + thigh, score=0.9),
        Keypoint(x=x + 15, y=hip_y + thigh, score=0.9),
    )
    return PoseTrackObservation(
        track_id=1,
        bbox_xyxy=(x - 60, shoulder_y - 60, x + 60, 560),
        keypoints=joints,
        bbox_score=0.9,
    )


def test_sitting_down_and_standing_up_move_hips_and_shoulders_together():
    from app.activity import posture_check

    def judge(make):
        h = history(make, seconds=3.1)
        return posture_check(h, h[-1][0])[0]

    assert judge(lambda t: sitter(t)) == "standing_up"
    assert judge(lambda t: sitter(t, rising=False)) == "sitting_down"
    # Leaning forward or back in the chair moves the shoulders but not the hips.
    assert judge(lambda t: sitter(t, rising=False, hips_move=False)) == ""
    assert judge(lambda t: sitter(t, travel=1.0)) == ""  # Moving across the room.
    assert judge(lambda t: sitter(t, hips_visible=False)) is None  # Hips behind a desk.
