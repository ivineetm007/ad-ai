"""Test the shot planner from the command line, without the HTTP server.

Usage:
    uv run python -m ad_framework.cli ad_data/description.md \
        --images https://... https://... \
        --shots 8 --out ad_data/shot_plan.json
"""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from ad_framework.media import ensure_image_urls
from ad_framework.models import DEFAULT_ROUTER_MODEL, ShotPlanRequest
from ad_framework.shot_planner import plan_shots


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a shot plan")
    parser.add_argument("description_file", help="Text/markdown file with the product description or ad brief")
    parser.add_argument("--images", nargs="*", default=[], help="Product image URLs or local paths")
    parser.add_argument("--duration", type=int, default=20, help="Target ad duration in seconds")
    parser.add_argument("--shots", type=int, default=None, help="Fixed shot count (default: LLM decides)")
    parser.add_argument("--aspect-ratio", choices=["9:16", "16:9", "1:1"], default="9:16")
    parser.add_argument("--model", default=DEFAULT_ROUTER_MODEL, help="OpenRouter model id")
    parser.add_argument("--out", default=None, help="JSON output path (default: <description_file dir>/shot_plan.json)")
    args = parser.parse_args()

    load_dotenv()
    load_dotenv(Path(__file__).with_name(".env"))

    async def run():
        request = ShotPlanRequest(
            description=Path(args.description_file).read_text(),
            image_urls=await ensure_image_urls(args.images),
            total_duration_seconds=args.duration,
            num_shots=args.shots,
            aspect_ratio=args.aspect_ratio,
            model=args.model,
        )
        return await plan_shots(request)

    plan = asyncio.run(run())

    out_json = Path(args.out) if args.out else Path(args.description_file).parent / "shot_plan.json"
    out_json.write_text(json.dumps(plan.model_dump(), indent=2))

    print(f"Shot plan written to {out_json}")


if __name__ == "__main__":
    main()
