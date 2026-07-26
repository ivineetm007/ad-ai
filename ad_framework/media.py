"""Helpers for turning user-supplied images into fal-reachable URLs."""

import asyncio
from pathlib import Path

import fal_client


async def ensure_image_urls(images: list[str]) -> list[str]:
    """Resolve a mixed list of URLs and local file paths to URLs.

    http(s) entries pass through unchanged; local paths are uploaded to fal's
    CDN via fal_client and replaced with the resulting URL.
    """

    async def resolve(image: str) -> str:
        if image.startswith(("http://", "https://")):
            return image
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {image}")
        return await fal_client.upload_file_async(str(path))

    return list(await asyncio.gather(*(resolve(image) for image in images)))
