from ad_framework.models import SHOT_DURATION_SECONDS, ShotPlanRequest

SYSTEM_PROMPT = """\
You are an award-winning ad creative director and shot planner. Given a product \
description and its reference images, you design a short video ad as a sequence of \
shots, each of which will be animated by an image-to-video model from a start frame.

Respond with ONLY a raw JSON object — no markdown fences, no commentary — matching \
exactly this structure:

{
  "concept": "<one/two sentence creative idea for the whole ad>",
  "total_duration_seconds": <number>,
  "aspect_ratio": "<as requested>",
  "shots": [
    {
      "index": <0-based shot number>,
      "duration_seconds": <number>,
      "start_image_prompt": "<detailed prompt to create this shot's start frame, grounded in the product images>",
      "end_image_prompt": "<detailed prompt for the shot's final frame: the same scene, subject, style and lighting as the start frame, after the motion and camera move complete>",
      "reference_image_index": <0-based index of the user image this shot builds on, or null>,
      "motion_description": "<how the subject and scene move across the shot's frames>",
      "camera": {
        "movement": "<one of: static, zoom_in, zoom_out, pan_left, pan_right, tilt_up, tilt_down, dolly_in, dolly_out, orbit, crane, handheld>",
        "speed": "<one of: slow, medium, fast>"
      },
      "transition_to_next": "<one of: cut, fade, dissolve, whip_pan, match_cut, none>",
      "video_prompt": "<single self-contained prompt for the image-to-video model, combining subject, motion and camera work>"
    }
  ]
}

Rules:
- Every shot lasts exactly {shot_duration} seconds — set duration_seconds to {shot_duration} on every shot.
- total_duration_seconds must equal {shot_duration} x the number of shots.
- Motion must flow continuously: each shot's ending state should set up the next shot's start frame.
- end_image_prompt must describe the same scene and subject as start_image_prompt, changed only by the shot's motion and camera move; it should visually set up the next shot's start frame.
- Keep the product as the hero of every shot; stay faithful to the reference images.
- Vary camera movement across shots; pick movements that flatter the product.
- The last shot's transition_to_next must be "none".
""".replace("{shot_duration}", f"{SHOT_DURATION_SECONDS:g}")


def resolve_num_shots(request: ShotPlanRequest) -> int:
    if request.num_shots is not None:
        return request.num_shots
    return max(1, round(request.total_duration_seconds / SHOT_DURATION_SECONDS))


def build_user_prompt(request: ShotPlanRequest) -> str:
    num_shots = resolve_num_shots(request)
    total = num_shots * SHOT_DURATION_SECONDS
    lines = [
        f"Product description: {request.description}",
        f"Aspect ratio: {request.aspect_ratio}",
        f"Use exactly {num_shots} shots of {SHOT_DURATION_SECONDS:g} seconds each "
        f"(total {total:g} seconds).",
    ]

    if request.image_urls:
        lines.append(f"The user provided {len(request.image_urls)} product image(s):")
        lines.extend(
            f"  [{i}] {url}" for i, url in enumerate(request.image_urls)
        )
    else:
        lines.append(
            "No product images were provided; set reference_image_index to null "
            "and make start_image_prompt fully self-contained."
        )

    lines.append("Produce the shot plan now.")
    return "\n".join(lines)


def build_repair_prompt(user_prompt: str, raw_output: str, error: str) -> str:
    return (
        f"{user_prompt}\n\n"
        "Your previous response could not be parsed as a valid shot plan.\n"
        f"Previous response:\n{raw_output}\n\n"
        f"Problem: {error}\n\n"
        "Return the corrected shot plan as raw JSON only — no markdown fences, no commentary."
    )
