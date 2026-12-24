from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # Backend settings take priority over the legacy root file; paths stay root-relative.
    model_config = SettingsConfigDict(
        env_file=(ROOT / ".env", ROOT / "backend/.env"), extra="ignore"
    )
    app_env: str = "development"
    frontend_origin: str = "http://localhost:5173,http://127.0.0.1:5173"
    # Dashboards reached from other machines, e.g. through a password-protected tunnel.
    # They may sign in from non-local addresses; leave empty to allow only this PC.
    remote_dashboard_origins: str = ""
    data_dir: Path = ROOT / "data"
    model_device: str = "auto"
    pose_enabled: bool = False
    yolo_pose_weights: Path = ROOT / "models/yolo11n-pose.pt"
    pose_input_size: int = Field(default=640, ge=128, le=1280)
    # Run the YOLO models (pose, phone detector) as TensorRT FP16 engines on CUDA. Build
    # them once per GPU with backend/scripts/build_tensorrt.py; without an engine the
    # PyTorch weights are used.
    tensorrt_enabled: bool = False
    # Upper bound only: the browser paces frames by acknowledgements, so the real rate is
    # whatever this machine sustains, up to this cap.
    inference_target_fps: int = Field(default=8, ge=1, le=30)
    # Longest side, in pixels, of frames the browser sends. Larger frames make distant
    # faces and hands bigger; pair with POSE_INPUT_SIZE and FACE_DETECTION_SIZE.
    stream_max_size: int = Field(default=640, ge=320, le=1280)
    frame_queue_max: int = 2
    max_active_tracks: int = Field(default=10, ge=1, le=32)
    face_recognition_enabled: bool = False
    # YuNet (MIT) or SCRFD-2.5GF (InsightFace weights: non-commercial research only).
    face_detector: Literal["yunet", "scrfd"] = "yunet"
    yunet_model_path: Path = ROOT / "backend/models/face_detection_yunet_2023mar.onnx"
    scrfd_model_path: Path = ROOT / "backend/models/det_2.5g.onnx"
    scrfd_detection_threshold: float = Field(default=0.5, ge=0.2, le=1)
    auraface_model_path: Path = ROOT / "backend/models/glintr100.onnx"
    face_detection_size: int = Field(default=640, ge=320, le=1280)
    face_detection_threshold: float = Field(default=0.8, ge=0.5, le=1)
    face_match_threshold: float | None = Field(default=None, ge=-1, le=1)
    face_recheck_seconds: float = Field(default=1.5, ge=0.2, le=10)
    # Hand raises must start with an open palm fully in view (MediaPipe hand landmarks).
    palm_check_enabled: bool = False
    hand_landmarker_path: Path = ROOT / "models/hand_landmarker.task"
    # Phone detection (YOLO26 COCO, class "cell phone") for phone-call / phone-use rules.
    phone_detection_enabled: bool = False
    object_model_path: Path = ROOT / "models/yolo26m.pt"
    phone_min_score: float = Field(default=0.3, ge=0.1, le=0.9)
    phone_interval_seconds: float = Field(default=0.5, ge=0.1, le=5)
    reid_enabled: bool = False
    reid_model_path: Path = ROOT / "models/yolo26n-reid.onnx"
    # Square crop size for dynamic exports; Ultralytics trains YOLO26 re-ID at 448.
    reid_input_size: int = Field(default=448, ge=64, le=640)
    # Cosine similarity a body must reach against a person's learned appearance.
    reid_match_threshold: float = Field(default=0.6, ge=0, le=1)
    reid_interval_seconds: float = Field(default=0.5, ge=0.1, le=5)
    posec3d_enabled: bool = False
    posec3d_config_path: str = ""
    posec3d_checkpoint_path: str = ""
    posec3d_label_map_path: str = ""
    posec3d_verification_path: str = ""
    # One eligible track is classified per interval, rotating between people.
    posec3d_interval_seconds: float = Field(default=3.0, ge=0.5, le=60)
    retention_days: int = Field(default=30, ge=1, le=365)
    dev_api_token: str = ""
    # Insights chatbot (Groq). Off by default: questions and the insights the bot looks up
    # (names, activities, times) are sent to Groq; frames and face data never are.
    chat_enabled: bool = False
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    chat_max_tool_rounds: int = Field(default=5, ge=1, le=10)

    @field_validator("face_match_threshold", "groq_api_key", mode="before")
    @classmethod
    def blank_threshold(cls, value):
        return None if value == "" else value

    @field_validator("model_device")
    @classmethod
    def valid_device(cls, value):
        if value not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError("MODEL_DEVICE must be auto, cpu, cuda or cuda:0")
        return value

    @field_validator("frame_queue_max")
    @classmethod
    def bounded_queue(cls, value):
        if not 1 <= value <= 3:
            raise ValueError("FRAME_QUEUE_MAX must be 1–3")
        return value

    @property
    def origins(self):
        return [origin.strip() for origin in self.frontend_origin.split(",")] + self.remote_origins

    @property
    def remote_origins(self):
        return [o.strip() for o in self.remote_dashboard_origins.split(",") if o.strip()]

    def resolved(self, path: Path):
        return path if path.is_absolute() else ROOT / path
