import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from ad_framework.models import ShotPlan, ShotPlanRequest
from ad_framework.shot_planner import ShotPlannerError, plan_shots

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
