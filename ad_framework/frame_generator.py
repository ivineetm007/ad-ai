"""Generate the first and last frame image for every shot in a shot plan.

For each shot:
- first frame: text-to-image (fal-ai/nano-banana-2), or an edit of the
  referenced product image (fal-ai/nano-banana-2/edit) when the shot
  references one
- last frame: an edit of the first frame (fal-ai/nano-banana-2/edit), so both
  frames stay visually consistent for first/last-frame video models

Test harness:
    uv run python -m ad_framework.frame_generator ad_data/shot_plan.json \
        --images ad_data/demo_image.jpg --description ad_data/description.md \
        --only 3 5
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

import fal_client
import httpx
from dotenv import load_dotenv

from ad_framework.media import ensure_image_urls
from ad_framework.models import Shot, ShotFrames, ShotPlan

TEXT_TO_IMAGE_ENDPOINT = "fal-ai/nano-banana-2"
IMAGE_EDIT_ENDPOINT = "fal-ai/nano-banana-2/edit"

logger = logging.getLogger(__name__)


class FrameGeneratorError(Exception):
    """Frame generation failed for a shot."""


async def generate_shot_frames(
    plan: ShotPlan,
    product_image_urls: list[str] | None = None,
    out_dir: Path | None = None,
    concurrency: int = 3,
    description: str | None = None,
) -> list[ShotFrames]:
    """Generate first/last frames for every shot; optionally download to out_dir."""
    product_image_urls = product_image_urls or []
    semaphore = asyncio.Semaphore(concurrency)

    async def run_shot(shot: Shot) -> ShotFrames:
        async with semaphore:
            return await _generate_frames_for_shot(
                shot, plan.aspect_ratio, product_image_urls, description
            )

    frames = list(await asyncio.gather(*(run_shot(shot) for shot in plan.shots)))

    if out_dir is not None:
        await _download_frames(frames, out_dir)
    return frames


def _with_context(prompt: str, description: str | None) -> str:
    if not description:
        return prompt
    return (
        f"Ad brief for context (style, brand and casting only):\n{description}\n\n"
        f"Generate this exact frame: {prompt}"
    )


async def _generate_frames_for_shot(
    shot: Shot, aspect_ratio: str, product_image_urls: list[str], description: str | None
) -> ShotFrames:
    reference_url = None
    if shot.reference_image_index is not None and shot.reference_image_index < len(
        product_image_urls
    ):
        reference_url = product_image_urls[shot.reference_image_index]

    if reference_url:
        first_url = await _edit_image(
            image_urls=[reference_url],
            prompt=_with_context(
                "Using the exact product packaging from this image, create this ad "
                f"shot frame: {shot.start_image_prompt}",
                description,
            ),
            aspect_ratio=aspect_ratio,
        )
    else:
        first_url = await _text_to_image(
            _with_context(shot.start_image_prompt, description), aspect_ratio
        )

    last_url = await _edit_image(
        image_urls=[first_url],
        prompt=(
            "This is the first frame of a video shot. Create the final frame of the "
            "same shot, keeping the same subject, style, lighting and setting: "
            f"{shot.end_image_prompt}"
        ),
        aspect_ratio=aspect_ratio,
    )

    logger.info("Shot %d frames done", shot.index)
    return ShotFrames(shot_index=shot.index, first_frame_url=first_url, last_frame_url=last_url)


async def _text_to_image(prompt: str, aspect_ratio: str) -> str:
    result = await _subscribe(
        TEXT_TO_IMAGE_ENDPOINT,
        {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "num_images": 1,
        },
    )
    return _first_image_url(result, TEXT_TO_IMAGE_ENDPOINT)


async def _edit_image(image_urls: list[str], prompt: str, aspect_ratio: str) -> str:
    result = await _subscribe(
        IMAGE_EDIT_ENDPOINT,
        {
            "prompt": prompt,
            "image_urls": image_urls,
            "aspect_ratio": aspect_ratio,
            "num_images": 1,
        },
    )
    return _first_image_url(result, IMAGE_EDIT_ENDPOINT)


async def _subscribe(endpoint: str, arguments: dict) -> dict:
    try:
        return await fal_client.subscribe_async(endpoint, arguments=arguments)
    except Exception as exc:
        raise FrameGeneratorError(f"{endpoint} request failed: {exc}") from exc


def _first_image_url(result: dict, endpoint: str) -> str:
    images = result.get("images") or []
    if not images or not images[0].get("url"):
        raise FrameGeneratorError(f"{endpoint} returned no image")
    return images[0]["url"]


async def _download_frames(frames: list[ShotFrames], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=60) as client:
        for frame in frames:
            for kind, url in (("first", frame.first_frame_url), ("last", frame.last_frame_url)):
                suffix = Path(httpx.URL(url).path).suffix or ".png"
                path = out_dir / f"shot_{frame.shot_index:02d}_{kind}{suffix}"
                response = await client.get(url)
                response.raise_for_status()
                path.write_bytes(response.content)
                if kind == "first":
                    frame.first_frame_path = str(path)
                else:
                    frame.last_frame_path = str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate first/last frames for a shot plan")
    parser.add_argument("shot_plan", help="Path to shot_plan.json from the shot planner")
    parser.add_argument("--images", nargs="*", default=[], help="Product image URLs or local paths")
    parser.add_argument("--description", default=None, help="Ad brief file used as global context")
    parser.add_argument("--out-dir", default=None, help="Directory for downloaded frames (default: <plan dir>/frames)")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N shots")
    parser.add_argument("--only", type=int, nargs="*", default=None, help="Only process these shot indices")
    parser.add_argument("--concurrency", type=int, default=3)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    load_dotenv(Path(__file__).with_name(".env"))

    plan_path = Path(args.shot_plan)
    plan = ShotPlan.model_validate_json(plan_path.read_text())
    if args.only is not None:
        plan.shots = [shot for shot in plan.shots if shot.index in set(args.only)]
    if args.limit is not None:
        plan.shots = plan.shots[: args.limit]

    description = Path(args.description).read_text() if args.description else None

    async def run() -> list[ShotFrames]:
        image_urls = await ensure_image_urls(args.images)
        return await generate_shot_frames(
            plan,
            product_image_urls=image_urls,
            out_dir=out_dir,
            concurrency=args.concurrency,
            description=description,
        )

    out_dir = Path(args.out_dir) if args.out_dir else plan_path.parent / "frames"
    frames = asyncio.run(run())

    manifest = out_dir / "frames.json"
    entries: dict[int, dict] = {}
    if manifest.exists():
        entries = {e["shot_index"]: e for e in json.loads(manifest.read_text())}
    entries.update({f.shot_index: f.model_dump() for f in frames})
    manifest.write_text(json.dumps([entries[i] for i in sorted(entries)], indent=2))
    print(f"{len(frames)} shot(s) done -> frames in {out_dir}, manifest at {manifest}")


if __name__ == "__main__":
    main()
