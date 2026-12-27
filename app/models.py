"""Pydantic data models for Plinth."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class ModelFamily(str, Enum):
    PONY = "pony"
    SDXL = "sdxl"
    ILLUSTRIOUS = "illustrious"


class TrainingGoal(str, Enum):
    PERSON = "person"
    DETAIL = "detail"
    STYLE = "style"
    POSE = "pose"


class VaeMode(str, Enum):
    BAKED = "baked"
    SDXL_FP16_FIX = "sdxl_fp16_fix"
    CUSTOM = "custom"


class CivitaiKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=1)


class HfTokenRequest(BaseModel):
    token: str = Field(..., min_length=1)


class DownloadCheckpointRequest(BaseModel):
    version_id: str = Field(default="3522815")
    file_id: Optional[str] = Field(default=None)
    filename: Optional[str] = Field(default=None)


class ProjectSetupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    trigger_word: str = Field(default="ohwx woman", min_length=1, max_length=120)
    model_family: ModelFamily = Field(default=ModelFamily.PONY)
    training_goal: TrainingGoal = Field(default=TrainingGoal.PERSON)
    focus_note: str = Field(default="", max_length=300)
    base_model_path: str = Field(default="")
    vae_mode: VaeMode = Field(default=VaeMode.BAKED)
    vae_path: str = Field(default="")
    target_width: int = Field(default=832, ge=256, le=2048)
    target_height: int = Field(default=1152, ge=256, le=2048)
    use_pony_score_tags: bool = Field(default=False)
    keep_full_resolution: bool = Field(default=False)
    training_engine: Literal["kohya", "native"] = Field(default="kohya")


class CropSpec(BaseModel):
    image_id: str
    # Normalized 0..1 coordinates in source image space.
    # Tiny floating-point overshoot from the browser (e.g. x = -1e-7 or
    # x + w = 1.0000001) is clamped instead of rejected with HTTP 422.
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)
    target_width: int = Field(ge=256, le=2048)
    target_height: int = Field(ge=256, le=2048)

    @model_validator(mode="before")
    @classmethod
    def _clamp_box(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for key in ("x", "y", "w", "h"):
            try:
                v = float(data.get(key))
            except (TypeError, ValueError):
                continue
            if v != v:  # NaN
                continue
            if key in ("w", "h"):
                v = min(1.0, max(v, 1e-3))
            else:
                v = min(1.0, max(v, 0.0))
            data[key] = v
        try:
            x, w = float(data["x"]), float(data["w"])
            if x + w > 1.0:
                data["x"] = max(0.0, 1.0 - w)
            y, h = float(data["y"]), float(data["h"])
            if y + h > 1.0:
                data["y"] = max(0.0, 1.0 - h)
        except (KeyError, TypeError, ValueError):
            pass
        return data


class ApplyCropsRequest(BaseModel):
    crops: list[CropSpec]
    output_format: Literal["png", "jpeg"] = "png"
    keep_full_resolution: Optional[bool] = None


class CropOptionsRequest(BaseModel):
    keep_full_resolution: bool = False


class GenerateCaptionsRequest(BaseModel):
    use_pony_score_tags: bool = False
    strip_goal_tags: bool = True
    rating_default: str = "rating_safe"
    overwrite_existing: bool = True
    mock_mode: bool = False
    # None = use the project's saved tags_only_captions setting
    tags_only: Optional[bool] = None


class CaptionModeRequest(BaseModel):
    tags_only: bool = False
    rebuild: bool = True


class CaptionUpdateRequest(BaseModel):
    sentence: Optional[str] = None
    tags: Optional[list[str]] = None
    raw_caption: Optional[str] = None


class BulkCaptionRequest(BaseModel):
    action: Literal["remove_tag", "prepend_tag", "append_tag", "find_replace"]
    value: str = Field(..., min_length=1)
    replace_with: str = ""


class TrainingOverrides(BaseModel):
    repeats: Optional[int] = Field(default=None, ge=1, le=50)
    epochs: Optional[int] = Field(default=None, ge=1, le=40)
    batch_size: Optional[int] = Field(default=None, ge=1, le=8)
    grad_accum_steps: Optional[int] = Field(default=None, ge=1, le=16)
    unet_lr: Optional[float] = Field(default=None, gt=0.0, le=1e-2)
    text_encoder_lr: Optional[float] = Field(default=None, ge=0.0, le=1e-2)
    te_freeze_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    network_dim: Optional[int] = Field(default=None, ge=4, le=256)
    network_alpha: Optional[int] = Field(default=None, ge=1, le=256)
    min_snr_gamma: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    keep_tokens: Optional[int] = Field(default=None, ge=0, le=10)
    use_locon: Optional[bool] = None
    enable_bucket: Optional[bool] = None
    bucket_no_upscale: Optional[bool] = None
    save_every_n_epochs: Optional[int] = Field(default=None, ge=1, le=10)
    sample_every_n_epochs: Optional[int] = Field(default=None, ge=0, le=10)
    noise_offset: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    caption_dropout_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    lr_warmup_percent: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    optimizer: Optional[Literal["adamw_fused", "adamw8bit", "adafactor", "prodigy"]] = None
    lr_scheduler: Optional[Literal["cosine", "cosine_with_restarts", "constant_with_warmup"]] = None
    loss_type: Optional[Literal["mse", "huber"]] = None
    huber_schedule: Optional[Literal["snr", "constant", "exponential"]] = None
    huber_c: Optional[float] = Field(default=None, gt=0.0, le=2.0)
    ip_noise_gamma: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    flip_aug: Optional[bool] = None
    network_dropout: Optional[float] = Field(default=None, ge=0.0, le=0.5)
    enable_face_loss_mask: Optional[bool] = None
    face_loss_weight: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    ema_decay: Optional[float] = Field(default=None, ge=0.0, le=0.9999)
    tag_dropout_rate: Optional[float] = Field(default=None, ge=0.0, le=0.9)
    shuffle_tags: Optional[bool] = None
    gradient_checkpointing: Optional[Literal["auto", "on", "off"]] = None
    training_routine: Optional[Literal["auto", "person", "detail", "pose", "style", "standard"]] = None
    resume_from: Optional[str] = None


class SamplePromptsRequest(BaseModel):
    prompts: list[str] = Field(default_factory=list)


class TrainingEngineRequest(BaseModel):
    training_engine: Literal["kohya", "native"] = "native"


class SavePodDatasetRequest(BaseModel):
    snapshot_name: Optional[str] = Field(default=None, max_length=120)
    overwrite: bool = False


class ClonePodDatasetRequest(BaseModel):
    project_name: Optional[str] = Field(default=None, max_length=80)
    training_engine: Optional[Literal["kohya", "native"]] = None


class StartTrainingRequest(BaseModel):
    overrides: Optional[TrainingOverrides] = None
    sample_prompts: Optional[list[str]] = None
    training_engine: Optional[Literal["kohya", "native"]] = None
    dry_run: bool = False


class ApiMessage(BaseModel):
    ok: bool = True
    message: str = ""
    data: Optional[dict[str, Any]] = None


class ForgeOptionsRequest(BaseModel):
    sd_model_checkpoint: Optional[str] = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ForgePngInfoRequest(BaseModel):
    image: str = Field(..., min_length=1)
