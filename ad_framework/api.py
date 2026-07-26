import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from ad_framework.audio_generator import AudioGeneratorError, generate_audio_track
from ad_framework.frame_generator import FrameGeneratorError, generate_shot_frames
from ad_framework.models import (
    AudioTrack,
    AudioTrackRequest,
    ShotFrames,
    ShotFramesRequest,
    ShotPlan,
    ShotPlanRequest,
    ShotVideo,
    ShotVideosRequest,
)
from ad_framework.shot_planner import ShotPlannerError, plan_shots
from ad_framework.video_generator import VideoGeneratorError, generate_shot_videos

load_dotenv()  # project root .env, if any
load_dotenv(Path(__file__).with_name(".env"))

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("FAL_KEY"):
        raise RuntimeError(
            "FAL_KEY environment variable is not set - get one at https://fal.ai/dashboard/keys"
        )
    yield


app = FastAPI(title="Ad Creation Framework", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/shot-plan", response_model=ShotPlan)
async def create_shot_plan(request: ShotPlanRequest) -> ShotPlan:
    try:
        return await plan_shots(request)
    except ShotPlannerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/v1/shot-frames", response_model=list[ShotFrames])
async def create_shot_frames(request: ShotFramesRequest) -> list[ShotFrames]:
    try:
        return await generate_shot_frames(
            request.plan,
            product_image_urls=request.product_image_urls,
            description=request.description,
        )
    except FrameGeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/v1/shot-videos", response_model=list[ShotVideo])
async def create_shot_videos(request: ShotVideosRequest) -> list[ShotVideo]:
    try:
        return await generate_shot_videos(request.plan, request.frames)
    except VideoGeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/v1/audio-track", response_model=AudioTrack)
async def create_audio_track(request: AudioTrackRequest) -> AudioTrack:
    try:
        return await generate_audio_track(request)
    except AudioGeneratorError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
