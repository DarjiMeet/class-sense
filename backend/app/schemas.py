from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, model_validator


def utcnow():
    return datetime.now(timezone.utc)


class CameraRequest(BaseModel):
    camera_id: str = Field(default="webcam_01", min_length=1, max_length=64, pattern=r"^[\w-]+$")
    fps: int = Field(default=8, ge=1, le=30)
    mode: Literal["live", "demo"] = "live"


class StreamInit(BaseModel):
    type: Literal["stream.init"]
    width: int = Field(ge=16, le=1280)
    height: int = Field(ge=16, le=1280)
    encoding: Literal["jpeg"]
    rotation: Literal[0] = 0
    mirrored: bool = False


class PersonRename(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


class AlertConfig(BaseModel):
    hand_raised_enabled: bool = True
    unknown_alerts: bool = True
    confirm_seconds: float = Field(default=1.0, ge=0.3, le=10)
    release_seconds: float = Field(default=0.6, ge=0.2, le=10)
    cooldown_seconds: float = Field(default=3.0, ge=0, le=60)
    head_down_enabled: bool = True
    head_down_seconds: float = Field(default=8.0, ge=2, le=120)
    # Clapping, recognized by PoseC3D (NTU60 "clapping"), the only PoseC3D action used.
    # It notifies once clapping is the top label at action_min_score or more, in
    # action_confirmations predictions in a row.
    clapping_enabled: bool = True
    action_min_score: float = Field(default=0.6, ge=0.05, le=1)
    action_confirmations: int = Field(default=2, ge=1, le=5)
    # Rule-based pointing: a lifted, straight arm with only the index finger out.
    pointing_enabled: bool = True
    pointing_seconds: float = Field(default=1.0, ge=0.3, le=10)
    # Phone use: a detected phone held in a hand (not one behind a raised hand).
    phone_use_enabled: bool = True
    phone_seconds: float = Field(default=2.0, ge=0.5, le=30)
    # Walking: steady travel of the torso with alternating steps when legs are visible.
    walking_enabled: bool = True
    walking_seconds: float = Field(default=2.0, ge=0.5, le=30)
    # Head shake: the face turning left and right repeatedly while the body stays put.
    head_shake_enabled: bool = True
    head_shake_seconds: float = Field(default=0.5, ge=0.2, le=5)
    # Sitting down / standing up: hips and shoulders dropping or rising together. These
    # are moments, so they have no hold time; the hips must be in view.
    sitting_down_enabled: bool = True
    standing_up_enabled: bool = True


class ModelChoice(BaseModel):
    """Weights file names from the models folder; omitted kinds stay as they are."""

    pose: str | None = Field(default=None, max_length=120)
    objects: str | None = Field(default=None, max_length=120)


class ReviewIn(BaseModel):
    verdict: Literal["correct", "wrong"]
    # What actually happened when the alert was wrong: an activity, or "none".
    true_activity: str | None = Field(default=None, max_length=60)
    note: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def wrong_needs_the_truth(self):
        if self.verdict == "wrong" and not self.true_activity:
            raise ValueError("Say what actually happened for a wrong result")
        if self.verdict == "correct":
            self.true_activity = None
        return self


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """The conversation so far; the dashboard keeps it, the server stores nothing."""

    messages: list[ChatMessage] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def ends_with_a_question(self):
        if self.messages[-1].role != "user":
            raise ValueError("The last message must be the user's")
        return self


class Keypoint(BaseModel):
    x: float
    y: float
    score: float = Field(ge=0, le=1)


class PoseTrackObservation(BaseModel):
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    keypoints: list[Keypoint] = Field(min_length=17, max_length=17)
    bbox_score: float
