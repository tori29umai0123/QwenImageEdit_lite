from __future__ import annotations

from PIL import Image

PRESET_NAME = "CharacterFourView"

VIEW_PROMPTS: list[tuple[str, str]] = [
    (
        "front",
        "Move the camera to a front-facing position so the full body of the character is visible. "
        "The character stands with both arms extended slightly downward and close to the thighs, "
        "keeping the body evenly balanced on both sides. Background is plain white.",
    ),
    (
        "back",
        "Move the camera to a back-facing position so the full body of the character is visible. "
        "The character stands with both arms extended slightly downward and close to the thighs, "
        "keeping the body evenly balanced on both sides. Background is plain white.",
    ),
    (
        "left",
        "Move the camera to a side view (profile) from the left so the full body of the character is visible. "
        "The character stands with both arms extended slightly downward and close to the thighs, "
        "keeping the body evenly balanced. Background is plain white.",
    ),
    (
        "right",
        "Move the camera to a side view (profile) from the right so the full body of the character is visible. "
        "The character stands with both arms extended slightly downward and close to the thighs, "
        "keeping the body evenly balanced. Background is plain white.",
    ),
]

DISPLAY_ORDER: list[str] = ["front", "left", "back", "right"]

DISPLAY_LABELS: dict[str, str] = {
    "front": "Front",
    "left": "Left",
    "back": "Back",
    "right": "Right",
}

COMBINED_LABEL = "Combined"


def is_character_fourview(preset_name: str | None) -> bool:
    return preset_name == PRESET_NAME


def compose_horizontal(images: list[Image.Image]) -> Image.Image:
    if not images:
        raise ValueError("compose_horizontal requires at least one image.")
    height = max(image.height for image in images)
    resized: list[Image.Image] = []
    for image in images:
        if image.height != height:
            scale = height / image.height
            new_width = max(1, int(round(image.width * scale)))
            resized.append(image.resize((new_width, height), Image.LANCZOS))
        else:
            resized.append(image)
    total_width = sum(image.width for image in resized)
    canvas = Image.new("RGB", (total_width, height), (255, 255, 255))
    x = 0
    for image in resized:
        canvas.paste(image.convert("RGB"), (x, 0))
        x += image.width
    return canvas
