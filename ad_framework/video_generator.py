"""Generate a video clip for every shot from its first/last frames.

For each shot:
- clip: first/last-frame image-to-video (fal-ai/kling-video/v2.5-turbo/pro),
  driven by the shot plan's video_prompt
- trim: Kling only outputs 5s/10s clips, so each clip is cut down to the
  shot's planned duration with local ffmpeg (must be on PATH), then uploaded
  back to fal's CDN so results stay URL-based

Test harness:
    uv run python -m ad_framework.video_generator ad_data/shot_plan.json \
        --frames ad_data/frames/frames.json --only 3
"""

import argparse
import asyncio
import json
import logging
import tempfile
from pathlib import Path

import fal_client
import httpx
from dotenv import load_dotenv

from ad_framework.models import Shot, ShotFrames, ShotPlan, ShotVideo

VIDEO_ENDPOINT = "fal-ai/kling-video/v2.5-turbo/pro/image-to-video"

logger = logging.getLogger(__name__)


class VideoGeneratorError(Exception):
    """Video generation failed for a shot."""


async def generate_shot_videos(
    plan: ShotPlan,
    frames: list[ShotFrames],
    out_dir: Path | None = None,
    concurrency: int = 2,
) -> list[ShotVideo]:
    """Generate a trimmed clip for every shot in frames; optionally download to out_dir."""
    shots_by_index = {shot.index: shot for shot in plan.shots}
    semaphore = asyncio.Semaphore(concurrency)

    async def run_shot(shot_frames: ShotFrames) -> ShotVideo:
        shot = shots_by_index.get(shot_frames.shot_index)
        if shot is None:
            raise VideoGeneratorError(
                f"Frames reference shot {shot_frames.shot_index}, which is not in the plan"
            )
        async with semaphore:
            return await _generate_video_for_shot(shot, shot_frames)

    videos = list(await asyncio.gather(*(run_shot(f) for f in frames)))

    if out_dir is not None:
        await _download_videos(videos, out_dir)
    return videos


async def _generate_video_for_shot(shot: Shot, shot_frames: ShotFrames) -> ShotVideo:
    generated_seconds = 5.0 if shot.duration_seconds <= 5 else 10.0
    result = await _subscribe(
        VIDEO_ENDPOINT,
        {
            "prompt": shot.video_prompt,
            "image_url": shot_frames.first_frame_url,
            "tail_image_url": shot_frames.last_frame_url,
            "duration": str(int(generated_seconds)),
        },
    )
    source_url = (result.get("video") or {}).get("url")
    if not source_url:
        raise VideoGeneratorError(f"{VIDEO_ENDPOINT} returned no video")

    if shot.duration_seconds < generated_seconds:
        video_url = await _trim_video(source_url, shot.duration_seconds)
        duration = shot.duration_seconds
    else:
        video_url = source_url
        duration = generated_seconds

    logger.info("Shot %d video done", shot.index)
    return ShotVideo(
        shot_index=shot.index,
        video_url=video_url,
        source_video_url=source_url,
        duration_seconds=duration,
    )


async def _trim_video(video_url: str, duration_seconds: float) -> str:
    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.get(video_url)
        response.raise_for_status()

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.mp4"
        trimmed = Path(tmp) / "trimmed.mp4"
        source.write_bytes(response.content)
        process = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", str(source), "-t", str(duration_seconds),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "copy", "-movflags", "+faststart", str(trimmed),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            raise VideoGeneratorError(f"ffmpeg trim failed: {stderr.decode()[-500:]}")
        return await fal_client.upload_file_async(str(trimmed))


async def _subscribe(endpoint: str, arguments: dict) -> dict:
    try:
        return await fal_client.subscribe_async(endpoint, arguments=arguments)
    except Exception as exc:
        raise VideoGeneratorError(f"{endpoint} request failed: {exc}") from exc


async def _download_videos(videos: list[ShotVideo], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=300) as client:
        for video in videos:
            path = out_dir / f"shot_{video.shot_index:02d}.mp4"
            response = await client.get(video.video_url)
            response.raise_for_status()
            path.write_bytes(response.content)
            video.video_path = str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a video clip for each shot")
    parser.add_argument("shot_plan", help="Path to shot_plan.json from the shot planner")
    parser.add_argument("--frames", default=None, help="Path to frames.json from the frame generator (default: <plan dir>/frames/frames.json)")
    parser.add_argument("--out-dir", default=None, help="Directory for downloaded clips (default: <plan dir>/videos)")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N shots")
    parser.add_argument("--only", type=int, nargs="*", default=None, help="Only process these shot indices")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    load_dotenv(Path(__file__).with_name(".env"))

    plan_path = Path(args.shot_plan)
    plan = ShotPlan.model_validate_json(plan_path.read_text())

    frames_path = Path(args.frames) if args.frames else plan_path.parent / "frames" / "frames.json"
    frames = [ShotFrames.model_validate(e) for e in json.loads(frames_path.read_text())]
    if args.only is not None:
        frames = [f for f in frames if f.shot_index in set(args.only)]
    if args.limit is not None:
        frames = frames[: args.limit]

    out_dir = Path(args.out_dir) if args.out_dir else plan_path.parent / "videos"
    videos = asyncio.run(generate_shot_videos(plan, frames, out_dir=out_dir, concurrency=args.concurrency))

    manifest = out_dir / "videos.json"
    entries: dict[int, dict] = {}
    if manifest.exists():
        entries = {e["shot_index"]: e for e in json.loads(manifest.read_text())}
    entries.update({v.shot_index: v.model_dump() for v in videos})
    manifest.write_text(json.dumps([entries[i] for i in sorted(entries)], indent=2))
    print(f"{len(videos)} shot(s) done -> videos in {out_dir}, manifest at {manifest}")


if __name__ == "__main__":
    main()
