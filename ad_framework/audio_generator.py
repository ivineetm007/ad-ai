"""Turn a dialogue script into one voiceover track covering the whole ad.

The dialogue comes from the user, not from the shot plan: pass it inline, as a
text file, or let --from-brief pull the "### Voiceover" sections out of an ad
brief like ad_data/description.md.

The TTS endpoint does not report how long the read is, so the track is probed
with local ffprobe (same ffmpeg dependency video_generator already needs). Give
--target-duration, --num-shots or --fit-to-plan and the track comes out at
exactly that length (3 s x number of shots for a plan). A read that cannot fit
at a natural pace is first condensed by an LLM to fewer words (disable with
--no-condense), then nudged up to at most 1.1x speed; ffmpeg closes any small
remainder, and a short read is padded with silence.

Test harness:
    uv run python -m ad_framework.audio_generator \
        --from-brief ad_data/description.md \
        --fit-to-plan ad_data/shot_plan.json
"""

import argparse
import asyncio
import json
import logging
import re
import tempfile
from pathlib import Path

import fal_client
import httpx
from dotenv import load_dotenv

from ad_framework.models import (
    DEFAULT_ROUTER_MODEL,
    DEFAULT_TTS_VOICE,
    AudioTrack,
    AudioTrackRequest,
    ShotPlan,
)

TTS_ENDPOINT = "fal-ai/elevenlabs/tts/multilingual-v2"
ROUTER_ENDPOINT = "openrouter/router"
MAX_DIALOGUE_CHARS = 5000
DURATION_TOLERANCE_SECONDS = 0.05
MAX_FIT_SPEED = 1.1  # fastest read that still sounds natural
MAX_CONDENSE_ATTEMPTS = 2

logger = logging.getLogger(__name__)


class AudioGeneratorError(Exception):
    """Voiceover generation failed."""


async def generate_audio_track(
    request: AudioTrackRequest, out_dir: Path | None = None
) -> AudioTrack:
    """Generate the ad's voiceover track; optionally download it to out_dir."""
    if len(request.dialogue) > MAX_DIALOGUE_CHARS:
        raise AudioGeneratorError(
            f"Dialogue is {len(request.dialogue)} characters; "
            f"{TTS_ENDPOINT} takes at most {MAX_DIALOGUE_CHARS} in one call"
        )

    dialogue = request.dialogue
    speed = request.speed
    audio_url, data = await _synthesize(dialogue, request, speed)
    duration = await _probe_duration(data)

    target = request.resolved_target_duration()
    if target is not None and duration > target:
        if request.condense_dialogue:
            for _ in range(MAX_CONDENSE_ATTEMPTS):
                if duration <= target:
                    break
                dialogue = await _condense_dialogue(dialogue, duration, target, request.model)
                audio_url, data = await _synthesize(dialogue, request, speed)
                duration = await _probe_duration(data)
        faster = min(speed * duration / target, max(MAX_FIT_SPEED, speed))
        if faster > speed:
            logger.info(
                "Track is %.1fs but the ad is %.1fs; re-reading at speed %.2f",
                duration,
                target,
                faster,
            )
            speed = faster
            audio_url, data = await _synthesize(dialogue, request, speed)
            duration = await _probe_duration(data)
    if target is not None and abs(duration - target) > DURATION_TOLERANCE_SECONDS:
        if duration > target * 1.1:
            logger.warning(
                "Compressing a %.1fs read into %.1fs; speech will sound rushed - "
                "trim the dialogue or allow condensing",
                duration,
                target,
            )
        audio_url, data, duration = await _conform_duration(data, duration, target)

    logger.info("Voiceover done: %.1fs in voice %s", duration, request.voice)
    track = AudioTrack(
        audio_url=audio_url,
        duration_seconds=duration,
        voice=request.voice,
        speed=speed,
        dialogue=dialogue,
    )

    if out_dir is not None:
        _save_audio(track, data, out_dir)
    return track


async def _synthesize(
    dialogue: str, request: AudioTrackRequest, speed: float
) -> tuple[str, bytes]:
    """Read the dialogue at speed; returns the fal URL and the downloaded bytes."""
    arguments = {
        "text": dialogue,
        "voice": request.voice,
        "speed": speed,
        "stability": request.stability,
        "similarity_boost": request.similarity_boost,
        "style": request.style,
    }
    if request.language_code:
        arguments["language_code"] = request.language_code

    result = await _subscribe(TTS_ENDPOINT, arguments)
    audio_url = (result.get("audio") or {}).get("url")
    if not audio_url:
        raise AudioGeneratorError(f"{TTS_ENDPOINT} returned no audio")

    async with httpx.AsyncClient(timeout=300) as client:
        response = await client.get(audio_url)
        response.raise_for_status()
    return audio_url, response.content


async def _condense_dialogue(
    dialogue: str, duration: float, target: float, model: str
) -> str:
    """Ask the LLM to shorten the script so it fits target seconds at a natural pace."""
    words = len(dialogue.split())
    max_words = max(10, int(words * target / duration * 0.92))
    logger.info(
        "A %.1fs read cannot fit %.1fs at a natural pace; condensing the script "
        "from %d to ~%d words",
        duration,
        target,
        words,
        max_words,
    )
    prompt = (
        f"This ad voiceover script takes {duration:.1f} seconds to read aloud, but the "
        f"ad is only {target:.1f} seconds long.\n"
        f"Rewrite it in at most {max_words} words so it fits at a natural speaking pace.\n"
        "Keep the same message, order and tone, and keep every brand and product name.\n"
        "Respond with ONLY the rewritten script as plain text - no quotes, no commentary.\n\n"
        f"Script:\n{dialogue}"
    )
    result = await _subscribe(
        ROUTER_ENDPOINT,
        {"prompt": prompt, "model": model, "temperature": 0.7, "max_tokens": 2048},
    )
    if result.get("error"):
        raise AudioGeneratorError(f"fal router returned an error: {result['error']}")
    output = (result.get("output") or "").strip()
    if not output:
        raise AudioGeneratorError("fal router returned an empty condensed script")
    return output


async def _conform_duration(
    data: bytes, duration: float, target: float
) -> tuple[str, bytes, float]:
    """Make the track exactly target seconds: time-compress if long, pad if short."""
    audio_filter = f"atempo={duration / target:.6f}" if duration > target else "apad"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.mp3"
        conformed = Path(tmp) / "voiceover.mp3"
        source.write_bytes(data)
        process = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", str(source), "-af", audio_filter,
            "-t", f"{target:.3f}", str(conformed),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await process.communicate()
        if process.returncode != 0:
            raise AudioGeneratorError(f"ffmpeg conform failed: {stderr.decode()[-500:]}")
        conformed_data = conformed.read_bytes()
        audio_url = await fal_client.upload_file_async(str(conformed))
    return audio_url, conformed_data, await _probe_duration(conformed_data)


async def _subscribe(endpoint: str, arguments: dict) -> dict:
    try:
        return await fal_client.subscribe_async(endpoint, arguments=arguments)
    except Exception as exc:
        raise AudioGeneratorError(f"{endpoint} request failed: {exc}") from exc


async def _probe_duration(data: bytes) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "audio"
        source.write_bytes(data)
        process = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nokey=1", str(source),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            raise AudioGeneratorError(f"ffprobe failed: {stderr.decode()[-500:]}")
        try:
            return float(stdout.decode().strip())
        except ValueError as exc:
            raise AudioGeneratorError(
                f"ffprobe reported no duration for the generated audio: {stdout.decode()!r}"
            ) from exc


def _save_audio(track: AudioTrack, data: bytes, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(httpx.URL(track.audio_url).path).suffix or ".mp3"
    path = out_dir / f"voiceover{suffix}"
    path.write_bytes(data)
    track.audio_path = str(path)


def extract_voiceover(markdown: str) -> str:
    """Join the '### Voiceover' sections of an ad brief into one script."""
    sections = re.findall(
        r"^###\s+Voiceover\s*$\n(.*?)(?=^#{1,3}\s|\Z)",
        markdown,
        flags=re.MULTILINE | re.DOTALL,
    )
    lines = [
        " ".join(re.sub(r"[*_]{1,2}|---", " ", section).split())
        for section in sections
    ]
    dialogue = "\n\n".join(line for line in lines if line)
    if not dialogue:
        raise AudioGeneratorError("No '### Voiceover' sections found in the brief")
    return dialogue


def _resolve_dialogue(args: argparse.Namespace) -> str:
    if args.dialogue:
        return args.dialogue
    if args.dialogue_file:
        return Path(args.dialogue_file).read_text().strip()
    return extract_voiceover(Path(args.from_brief).read_text())


def _resolve_target_duration(args: argparse.Namespace) -> float | None:
    if args.fit_to_plan:
        plan = ShotPlan.model_validate_json(Path(args.fit_to_plan).read_text())
        return plan.total_duration_seconds
    return args.target_duration


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the ad's voiceover track")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dialogue", default=None, help="Dialogue script as inline text")
    source.add_argument("--dialogue-file", default=None, help="Text file holding the dialogue script")
    source.add_argument("--from-brief", default=None, help="Ad brief to pull '### Voiceover' sections from")
    parser.add_argument("--voice", default=DEFAULT_TTS_VOICE, help="Voice name or voice id")
    parser.add_argument("--speed", type=float, default=1.0, help="Reading speed (0.7-1.2)")
    parser.add_argument("--stability", type=float, default=0.5)
    parser.add_argument("--similarity-boost", type=float, default=0.75)
    parser.add_argument("--style", type=float, default=0.0)
    parser.add_argument("--language-code", default=None, help="ISO 639-1 code (default: auto-detect)")
    fit = parser.add_mutually_exclusive_group()
    fit.add_argument("--target-duration", type=float, default=None, help="Conform the track to exactly this many seconds")
    fit.add_argument("--num-shots", type=int, default=None, help="Conform the track to num_shots x 3s shots")
    fit.add_argument("--fit-to-plan", default=None, help="Conform the track to a shot_plan.json's total duration")
    parser.add_argument("--no-condense", action="store_true", help="Never shorten the dialogue; fit by speed/compression alone")
    parser.add_argument("--model", default=DEFAULT_ROUTER_MODEL, help="OpenRouter model id used to condense the dialogue")
    parser.add_argument("--out-dir", default=None, help="Directory for the downloaded track (default: <dialogue dir>/audio)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    load_dotenv()
    load_dotenv(Path(__file__).with_name(".env"))

    source_path = Path(args.dialogue_file or args.from_brief or ".")
    out_dir = Path(args.out_dir) if args.out_dir else source_path.parent / "audio"

    request = AudioTrackRequest(
        dialogue=_resolve_dialogue(args),
        voice=args.voice,
        speed=args.speed,
        stability=args.stability,
        similarity_boost=args.similarity_boost,
        style=args.style,
        language_code=args.language_code,
        target_duration_seconds=_resolve_target_duration(args),
        num_shots=args.num_shots,
        condense_dialogue=not args.no_condense,
        model=args.model,
    )
    track = asyncio.run(generate_audio_track(request, out_dir=out_dir))

    manifest = out_dir / "audio.json"
    manifest.write_text(json.dumps(track.model_dump(), indent=2))
    print(
        f"{track.duration_seconds:.1f}s voiceover -> {track.audio_path}, manifest at {manifest}"
    )


if __name__ == "__main__":
    main()
