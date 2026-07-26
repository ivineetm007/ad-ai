import json
import logging

import fal_client
from pydantic import ValidationError

from ad_framework.models import SHOT_DURATION_SECONDS, ShotPlan, ShotPlanRequest
from ad_framework.prompts import SYSTEM_PROMPT, build_repair_prompt, build_user_prompt

ROUTER_ENDPOINT = "openrouter/router"
MAX_ATTEMPTS = 2

logger = logging.getLogger(__name__)


class ShotPlannerError(Exception):
    """The LLM call failed or returned an unusable shot plan."""


async def plan_shots(request: ShotPlanRequest) -> ShotPlan:
    user_prompt = build_user_prompt(request)
    prompt = user_prompt
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw_output = await _call_router(prompt, request)
        try:
            return _normalize_durations(_parse_shot_plan(raw_output))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            logger.warning(
                "Shot plan parse failed (attempt %d/%d): %s",
                attempt,
                MAX_ATTEMPTS,
                last_error,
            )
            prompt = build_repair_prompt(user_prompt, raw_output, last_error)

    raise ShotPlannerError(
        f"LLM did not return a valid shot plan after {MAX_ATTEMPTS} attempts: {last_error}"
    )


async def _call_router(prompt: str, request: ShotPlanRequest) -> str:
    try:
        result = await fal_client.subscribe_async(
            ROUTER_ENDPOINT,
            arguments={
                "prompt": prompt,
                "system_prompt": SYSTEM_PROMPT,
                "model": request.model,
                "temperature": 0.7,
                "max_tokens": 4096,
            },
        )
    except Exception as exc:
        raise ShotPlannerError(f"fal request failed: {exc}") from exc

    if result.get("error"):
        raise ShotPlannerError(f"fal router returned an error: {result['error']}")

    output = result.get("output")
    if not output:
        raise ShotPlannerError("fal router returned an empty output")
    return output


def _parse_shot_plan(raw_output: str) -> ShotPlan:
    text = raw_output.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[: -len("```")]
    data = json.loads(text)
    return ShotPlan.model_validate(data)


def _normalize_durations(plan: ShotPlan) -> ShotPlan:
    for shot in plan.shots:
        shot.duration_seconds = SHOT_DURATION_SECONDS
    plan.total_duration_seconds = SHOT_DURATION_SECONDS * len(plan.shots)
    return plan
