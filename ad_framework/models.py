from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_ROUTER_MODEL = "google/gemini-2.5-flash"
SHOT_DURATION_SECONDS = 3.0
DEFAULT_TTS_VOICE = "Rachel"
TTS_SPEED_RANGE = (0.7, 1.2)  # speeds the TTS endpoint accepts

CameraMovement = Literal[
    "static",
    "zoom_in",
    "zoom_out",
    "pan_left",
    "pan_right",
    "tilt_up",
    "tilt_down",
    "dolly_in",
    "dolly_out",
    "orbit",
    "crane",
    "handheld",
]

Transition = Literal["cut", "fade", "dissolve", "whip_pan", "match_cut", "none"]


class ShotPlanRequest(BaseModel):
    description: str = Field(..., description="Short description of the product")
    image_urls: list[str] = Field(
        default_factory=list, description="URLs of the product images"
    )
    total_duration_seconds: int = Field(
        default=20, gt=0, description="Target length of the final ad"
    )
    aspect_ratio: Literal["9:16", "16:9", "1:1"] = "9:16"
    num_shots: int | None = Field(
        default=None, gt=0, description="Fixed shot count; None lets the LLM decide"
    )
    model: str = Field(
        default=DEFAULT_ROUTER_MODEL,
        description="OpenRouter model id used by the fal router",
    )


class CameraDirective(BaseModel):
    movement: CameraMovement
    speed: Literal["slow", "medium", "fast"]


class Shot(BaseModel):
    index: int
    duration_seconds: float
    start_image_prompt: str = Field(
        ..., description="Prompt to create this shot's start frame"
    )
    end_image_prompt: str = Field(
        ...,
        description="Prompt describing the frame after the shot's motion completes",
    )
    reference_image_index: int | None = Field(
        default=None, description="Index into the user's image_urls this shot is based on"
    )
    motion_description: str = Field(
        ..., description="How subject/scene motion evolves across the shot's frames"
    )
    camera: CameraDirective
    transition_to_next: Transition
    video_prompt: str = Field(
        ..., description="Combined prompt ready for an image-to-video model"
    )


class ShotPlan(BaseModel):
    concept: str = Field(..., description="Overall creative idea of the ad")
    total_duration_seconds: float
    aspect_ratio: str
    shots: list[Shot]


class ShotFramesRequest(BaseModel):
    plan: ShotPlan
    product_image_urls: list[str] = Field(
        default_factory=list, description="URLs of the product images the plan references"
    )
    description: str | None = Field(
        default=None, description="Optional ad brief used as global context for frame prompts"
    )


class ShotFrames(BaseModel):
    shot_index: int
    first_frame_url: str
    last_frame_url: str
    first_frame_path: str | None = None
    last_frame_path: str | None = None


class ShotVideosRequest(BaseModel):
    plan: ShotPlan
    frames: list[ShotFrames] = Field(
        ..., description="Generated first/last frames for the shots to render"
    )


class ShotVideo(BaseModel):
    shot_index: int
    video_url: str = Field(..., description="Final clip, trimmed to the shot's planned duration")
    source_video_url: str = Field(..., description="Raw untrimmed output of the video model")
    duration_seconds: float
    video_path: str | None = None


class AudioTrackRequest(BaseModel):
    dialogue: str = Field(
        ..., min_length=1, description="Full voiceover script for the whole ad"
    )
    voice: str = Field(default=DEFAULT_TTS_VOICE, description="Voice name or voice id")
    speed: float = Field(
        default=1.0,
        ge=TTS_SPEED_RANGE[0],
        le=TTS_SPEED_RANGE[1],
        description="Reading speed; 1.0 is the voice's natural pace",
    )
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    style: float = Field(default=0.0, ge=0.0, le=1.0)
    language_code: str | None = Field(
        default=None, description="ISO 639-1 code; None lets the model detect it"
    )
    target_duration_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Conform the track to exactly this length; usually the ad's total duration",
    )
    num_shots: int | None = Field(
        default=None,
        gt=0,
        description=f"Alternative to target_duration_seconds: the ad has this many "
        f"{SHOT_DURATION_SECONDS:g}s shots",
    )
    condense_dialogue: bool = Field(
        default=True,
        description="Shorten the dialogue with an LLM when it cannot fit the "
        "target duration at a natural speaking pace",
    )
    model: str = Field(
        default=DEFAULT_ROUTER_MODEL,
        description="OpenRouter model id used to condense the dialogue",
    )

    @model_validator(mode="after")
    def _single_duration_source(self) -> "AudioTrackRequest":
        if self.target_duration_seconds is not None and self.num_shots is not None:
            raise ValueError("Set target_duration_seconds or num_shots, not both")
        return self

    def resolved_target_duration(self) -> float | None:
        if self.num_shots is not None:
            return SHOT_DURATION_SECONDS * self.num_shots
        return self.target_duration_seconds


class AudioTrack(BaseModel):
    audio_url: str = Field(..., description="Voiceover track covering the whole ad")
    duration_seconds: float
    voice: str
    speed: float = Field(..., description="Speed actually used, after any fit adjustment")
    dialogue: str
    audio_path: str | None = None
