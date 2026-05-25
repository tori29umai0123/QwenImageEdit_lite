from __future__ import annotations

import configparser
import contextlib
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from qwen_image_edit_lite.comfy_bridge import run_comfyui_qwen_edit

DEFAULT_VAE_FILE = Path("qwen_image_vae.safetensors")
DEFAULT_CONFIG_PATH = Path("config.ini")
TARGET_MEGAPIXELS = 1024 * 1024


@dataclass
class AppConfig:
    project_root: Path
    diffusion_models_dir: Path
    vae_dir: Path
    text_encoders_dir: Path
    loras_dir: Path
    text_encoder_cpu: bool = False
    device: str | None = None
    attn_mode: str = "torch"
    xformers_qwen_patch: bool = True
    default_steps: int = 30
    default_cfg: float = 4.0
    default_flow_shift: float = 3.0
    presets: dict[str, dict] = field(default_factory=dict)


@dataclass
class InferenceRequest:
    prompt: str
    control_images: Sequence[Path]
    lora_paths: Sequence[Path]
    lora_scales: Sequence[float]
    width: int
    height: int
    steps: int = 30
    cfg: float = 4.0
    seed: int | None = None
    negative_prompt: str | None = None
    flow_shift: float | None = None
    mask: Path | None = None
    output_dir: Path | None = None
    extra_args: list[str] = field(default_factory=list)


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    config_path = Path(config_path).expanduser().resolve()
    project_root = config_path.parent
    parser = configparser.ConfigParser()
    if not parser.read(config_path, encoding="utf-8"):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    paths = parser["paths"]
    runtime = parser["runtime"] if parser.has_section("runtime") else {}
    defaults = parser["defaults"] if parser.has_section("defaults") else {}

    return AppConfig(
        project_root=project_root,
        diffusion_models_dir=resolve_config_path(paths.get("diffusion_models"), project_root, "diffusion_models"),
        vae_dir=resolve_config_path(paths.get("vae"), project_root, "vae"),
        text_encoders_dir=resolve_config_path(paths.get("text_encoders"), project_root, "text_encoders"),
        loras_dir=resolve_config_path(paths.get("loras"), project_root, "loras"),
        text_encoder_cpu=get_bool(runtime, "text_encoder_cpu", False),
        device=get_optional(runtime, "device"),
        attn_mode=get_optional(runtime, "attn_mode") or "torch",
        xformers_qwen_patch=get_bool(runtime, "xformers_qwen_patch", True),
        default_steps=get_int(defaults, "steps", 30),
        default_cfg=get_float(defaults, "cfg", 4.0),
        default_flow_shift=get_float(defaults, "flow_shift", 3.0),
        presets=load_presets(parser),
    )


def resolve_config_path(raw_path: str | None, base_dir: Path, label: str) -> Path:
    if not raw_path:
        raise ValueError(f"Missing '{label}' in config.ini")
    normalized = raw_path.strip().strip('"').strip("'")
    path = Path(normalized).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    else:
        path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} path not found: {path}")
    return path


def get_optional(section, key: str) -> str | None:
    if hasattr(section, "get"):
        value = section.get(key)
        if value is None:
            return None
        value = value.strip().strip('"').strip("'")
        return value or None
    return None


def get_bool(section, key: str, default: bool) -> bool:
    if hasattr(section, "getboolean"):
        try:
            return section.getboolean(key, fallback=default)
        except ValueError:
            return default
    return default


def get_int(section, key: str, default: int) -> int:
    if hasattr(section, "getint"):
        try:
            return section.getint(key, fallback=default)
        except ValueError:
            return default
    return default


def get_float(section, key: str, default: float) -> float:
    if hasattr(section, "getfloat"):
        try:
            return section.getfloat(key, fallback=default)
        except ValueError:
            return default
    return default


def load_default_loras(section) -> list[tuple[str, float]]:
    if not hasattr(section, "get"):
        return []

    defaults: list[tuple[str, float]] = []
    for index in range(1, 6):
        raw_path = get_optional(section, f"lora{index}_path")
        if not raw_path:
            continue
        defaults.append((raw_path.strip().strip('"').strip("'"), get_float(section, f"lora{index}_scale", 1.0)))
    return defaults


def load_presets(parser: configparser.ConfigParser) -> dict[str, dict]:
    presets: dict[str, dict] = {}
    for section_name in parser.sections():
        lowered = section_name.lower()
        if lowered.startswith("preset.") or lowered.startswith("preset:"):
            preset_name = section_name.split(".", 1)[1] if "." in section_name else section_name.split(":", 1)[1]
            section = parser[section_name]
            image_inputs = max(1, min(3, get_int(section, "image_inputs", 1)))
            image_labels = []
            size_mode = get_optional(section, "size_mode") or "image1"
            if size_mode not in {"image1", "image2", "image3", "custom"}:
                size_mode = "image1"
            custom_ratio = get_optional(section, "custom_ratio") or "1:1"
            for index in range(1, 4):
                image_labels.append(get_optional(section, f"image{index}_label") or f"image{index}")
            prompt = get_optional(section, "prompt") or ""
            prompt_front = get_optional(section, "prompt_front")
            prompt_back = get_optional(section, "prompt_back")
            prompt_left = get_optional(section, "prompt_left")
            prompt_right = get_optional(section, "prompt_right")
            japanese_preset = get_optional(section, "japanese_preset") or preset_name
            presets[preset_name] = {
                "prompt": prompt,
                "view_prompts": {
                    "front": prompt_front if prompt_front is not None else prompt,
                    "back": prompt_back if prompt_back is not None else prompt,
                    "left": prompt_left if prompt_left is not None else prompt,
                    "right": prompt_right if prompt_right is not None else prompt,
                },
                "loras": load_default_loras(section),
                "image_inputs": image_inputs,
                "image_labels": image_labels,
                "size_mode": size_mode,
                "custom_ratio": custom_ratio,
                "japanese_preset": japanese_preset,
            }
    if "default" not in presets:
        raise ValueError("config.ini must define [preset.default].")
    return presets


def ensure_valid_resolution(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}.")


def normalize_lora_scales(lora_paths: Sequence[Path], lora_scales: Sequence[float] | None) -> list[float]:
    if not lora_scales:
        return [1.0] * len(lora_paths)
    if len(lora_scales) > len(lora_paths):
        raise ValueError("More LoRA scale values were provided than LoRA files.")
    normalized = list(lora_scales)
    while len(normalized) < len(lora_paths):
        normalized.append(1.0)
    return normalized


def list_lora_files(loras_dir: Path) -> list[str]:
    files = [path for path in loras_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".safetensors"]
    files.sort(key=lambda path: str(path.relative_to(loras_dir)).lower())
    return [str(path.relative_to(loras_dir)) for path in files]


def flatten_extra_args(raw_args: Iterable[str]) -> list[str]:
    flattened: list[str] = []
    for raw_arg in raw_args:
        parts = raw_arg.split()
        flattened.extend(parts if parts else [raw_arg])
    return flattened


def alpha_to_white(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    merged = Image.alpha_composite(white, rgba)
    return merged.convert("RGB")


def scale_size_to_megapixels(width: int, height: int, target_pixels: int = TARGET_MEGAPIXELS) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError("Image size must be positive.")
    scale = (target_pixels / float(width * height)) ** 0.5
    scaled_width = max(16, int(round(width * scale)))
    scaled_height = max(16, int(round(height * scale)))
    return scaled_width, scaled_height


def preprocess_control_image_to_file(input_path: Path, output_dir: Path, prefix: str) -> Path:
    with Image.open(input_path) as image:
        image = alpha_to_white(image)
        output_path = output_dir / f"{prefix}_{uuid.uuid4().hex}.png"
        image.save(output_path)
        return output_path


def derive_output_size(mode: str, image_paths: Sequence[Path | None], custom_ratio: str | None = None) -> tuple[int, int]:
    if mode == "custom":
        if not custom_ratio:
            raise ValueError("Custom aspect ratio is required when size mode is custom.")
        width_ratio, height_ratio = parse_ratio(custom_ratio)
        return scale_size_to_megapixels(width_ratio, height_ratio)

    index_map = {"image1": 0, "image2": 1, "image3": 2}
    if mode not in index_map:
        raise ValueError(f"Unsupported size mode: {mode}")

    index = index_map[mode]
    if index >= len(image_paths) or image_paths[index] is None:
        raise ValueError(f"{mode} is selected, but that input image was not provided.")

    with Image.open(image_paths[index]) as image:
        return scale_size_to_megapixels(*image.size)


def parse_ratio(raw_ratio: str) -> tuple[int, int]:
    cleaned = raw_ratio.strip().lower().replace(" ", "")
    if ":" in cleaned:
        left, right = cleaned.split(":", 1)
    elif "/" in cleaned:
        left, right = cleaned.split("/", 1)
    elif "x" in cleaned:
        left, right = cleaned.split("x", 1)
    else:
        raise ValueError("Aspect ratio must be in a form like 16:9, 4:3, or 1:1.")
    width_ratio = int(left)
    height_ratio = int(right)
    if width_ratio <= 0 or height_ratio <= 0:
        raise ValueError("Aspect ratio must use positive integers.")
    return width_ratio, height_ratio


def resolve_path_from_base(raw_path: str | None, base_dir: Path, label: str) -> Path:
    if not raw_path:
        raise ValueError(f"Missing {label}.")
    normalized = raw_path.strip().strip('"').strip("'")
    path = Path(normalized).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    else:
        path = path.resolve()
    return path


def resolve_lora_selection(selection: str, loras_dir: Path, base_dir: Path) -> Path:
    normalized = selection.strip().strip('"').strip("'")
    path = Path(normalized).expanduser()
    if path.is_absolute():
        return path.resolve()

    candidate = (loras_dir / path).resolve()
    if candidate.exists():
        return candidate

    basename_matches = [match.resolve() for match in loras_dir.rglob(path.name) if match.is_file()]
    if len(basename_matches) == 1:
        return basename_matches[0]
    if len(basename_matches) > 1:
        raise ValueError(
            f"Multiple LoRA files matched '{selection}' under {loras_dir}. "
            "Use a relative path from the loras directory or an absolute path."
        )

    return (base_dir / path).resolve()


def run_inference(config: AppConfig, request: InferenceRequest) -> Path:
    output_dir = (request.output_dir or (config.project_root / "outputs")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = run_inference_image(config, request)
    output_path = output_dir / f"{uuid.uuid4().hex}.png"
    image.save(output_path)
    return output_path


def run_inference_image(config: AppConfig, request: InferenceRequest) -> Image.Image:
    ensure_valid_resolution(request.width, request.height)
    if not request.control_images:
        raise ValueError("At least one control image is required.")
    if not request.prompt.strip():
        raise ValueError("Prompt is required.")

    for image_path in request.control_images:
        if not image_path.exists():
            raise FileNotFoundError(f"Control image not found: {image_path}")

    for lora_path in request.lora_paths:
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA not found: {lora_path}")

    request.lora_scales = normalize_lora_scales(request.lora_paths, request.lora_scales)
    return run_comfyui_qwen_edit(config, request)


@contextlib.contextmanager
def prepared_control_images(image_paths: Sequence[Path]):
    temp_dir = Path(tempfile.mkdtemp(prefix="qwen_edit_controls_"))
    try:
        prepared = [
            preprocess_control_image_to_file(path, temp_dir, f"control_{index + 1}") for index, path in enumerate(image_paths)
        ]
        yield prepared
    finally:
        for path in temp_dir.glob("*"):
            path.unlink(missing_ok=True)
        temp_dir.rmdir()
