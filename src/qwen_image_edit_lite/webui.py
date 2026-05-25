from __future__ import annotations

import argparse
import builtins
import random
import socket
import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image

from qwen_image_edit_lite.backend import (
    DEFAULT_CONFIG_PATH,
    InferenceRequest,
    derive_output_size,
    list_lora_files,
    load_config,
    prepared_control_images,
    resolve_lora_selection,
    run_inference_image,
)
from qwen_image_edit_lite import characterfourview, multiangle_ui

MAX_LORA_SLOTS = 5
_ORIGINAL_PRINT = builtins.print

TRANSLATIONS = {
    "ja": {
        "title": "## Qwen Image Edit Lite",
        "language": "言語",
        "preset": "プリセット",
        "preset_current": "現在の設定",
        "image1": "image1",
        "image2": "image2",
        "image3": "image3",
        "add_image": "+ image",
        "remove_image": "削除",
        "size_mode": "出力画像サイズ",
        "custom_ratio": "カスタムアスペクト比",
        "prompt": "プロンプト",
        "steps": "ステップ数",
        "cfg": "CFG",
        "seed": "Seed",
        "lora_section": "### LoRA",
        "lora_name": "LoRA {index}",
        "lora_strength": "LoRA {index} 強度",
        "add_lora": "+ LoRA",
        "remove_lora": "削除",
        "generate": "生成",
        "output": "出力画像",
        "error_image1": "image1 は必須です。",
        "error_prompt": "プロンプトは必須です。",
        "choice_image1": "image1",
        "choice_image2": "image2",
        "choice_image3": "image3",
        "choice_custom": "custom",
        "multiangle_section": "### MultipleAngles カメラ制御 (上のプロンプト欄は追加プロンプトとして使われます)",
        "multiangle_h_preset": "水平アングル",
        "multiangle_v_preset": "垂直アングル",
        "multiangle_z_preset": "距離",
        "multiangle_preview": "3Dプレビュー",
        "fourview_regenerate_target": "再生成する画像",
        "fourview_regenerate_button": "再生成",
        "error_fourview_regenerate_target": "再生成する画像を選択してください。",
        "error_fourview_regenerate_state": "再生成できる4面図の出力がありません。先に生成してください。",
        "fourview_front": "Front",
        "fourview_left": "Left",
        "fourview_back": "Back",
        "fourview_right": "Right",
        "fourview_combined": "Combined",
        "image_input_placeholder": "D&D / クリックしてファイルを選択 / Ctrl+V で貼り付け",
    },
    "en": {
        "title": "## Qwen Image Edit Lite",
        "language": "Language",
        "preset": "Preset",
        "preset_current": "Current",
        "image1": "image1",
        "image2": "image2",
        "image3": "image3",
        "add_image": "+ image",
        "remove_image": "Remove",
        "size_mode": "Output Size",
        "custom_ratio": "Custom Aspect Ratio",
        "prompt": "Prompt",
        "steps": "Steps",
        "cfg": "CFG",
        "seed": "Seed",
        "lora_section": "### LoRA",
        "lora_name": "LoRA {index}",
        "lora_strength": "LoRA {index} Strength",
        "add_lora": "+ LoRA",
        "remove_lora": "Remove",
        "generate": "Generate",
        "output": "Output",
        "error_image1": "image1 is required.",
        "error_prompt": "Prompt is required.",
        "choice_image1": "image1",
        "choice_image2": "image2",
        "choice_image3": "image3",
        "choice_custom": "custom",
        "multiangle_section": "### CameraRotation Camera Control (the prompt box above is used as extra prompt)",
        "multiangle_h_preset": "Horizontal angle",
        "multiangle_v_preset": "Vertical angle",
        "multiangle_z_preset": "Distance",
        "multiangle_preview": "3D Preview",
        "image_input_placeholder": "Drag & drop, click to choose a file, or press Ctrl+V",
        "fourview_regenerate_target": "Image to regenerate",
        "fourview_regenerate_button": "Regenerate",
        "error_fourview_regenerate_target": "Select an image to regenerate.",
        "error_fourview_regenerate_state": "No four-view output is available to regenerate. Generate first.",
        "fourview_front": "Front",
        "fourview_left": "Left",
        "fourview_back": "Back",
        "fourview_right": "Right",
        "fourview_combined": "Combined",
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gradio WebUI for Qwen Image Edit Lite.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.ini")
    parser.add_argument("--host", default="0.0.0.0", help="Host for Gradio")
    parser.add_argument("--port", type=int, default=7860, help="Port for Gradio")
    parser.add_argument("--share", action="store_true", help="Enable Gradio share link")
    return parser


def resolve_available_port(host: str, requested_port: int, attempts: int = 100) -> int:
    port = requested_port
    for _ in range(attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                sock.listen(1)
                return port
            except OSError:
                port += 1
    raise OSError(
        f"Cannot find empty port in range: {requested_port}-{port - 1}."
    )


def get_local_ipv4_addresses() -> list[str]:
    addresses: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            addresses.append(sock.getsockname()[0])
    except OSError:
        pass
    try:
        host_addresses = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET)
        for item in host_addresses:
            candidate = item[4][0]
            if candidate != "127.0.0.1":
                addresses.append(candidate)
    except OSError:
        pass
    ordered: list[str] = []
    for address in addresses:
        if address not in ordered:
            ordered.append(address)
    return ordered


def print_access_urls(host: str, port: int) -> None:
    if host == "0.0.0.0":
        print("[QwenImageEditLite] WebUI will listen on all network interfaces (0.0.0.0).")
        print(f"[QwenImageEditLite] Local URL: http://127.0.0.1:{port}")
        for address in get_local_ipv4_addresses():
            print(f"[QwenImageEditLite] LAN URL:   http://{address}:{port}")
    else:
        print(f"[QwenImageEditLite] Local URL: http://{host}:{port}")


def t(language: str, key: str, **kwargs) -> str:
    return TRANSLATIONS[language][key].format(**kwargs)


def stop_generation_label(language: str) -> str:
    return "生成停止" if language == "ja" else "Stop"


def generation_button_updates(is_running: bool, language: str):
    return [
        gr.update(visible=not is_running, value=t(language, "generate")),
        gr.update(visible=is_running, value=stop_generation_label(language)),
    ]


def image_input_placeholder(language: str) -> str:
    return t(language, "image_input_placeholder")


def fourview_target_update(target: str):
    return target


def build_head() -> str:
    return """
<script>
(() => {
  const APP = window;
  const IDS = {
    imageEditors: ["image1_editor", "image2_editor", "image3_editor"],
    outputImage: "output_image_view",
    fourviewOutputs: [
      "fourview_output_front_view",
      "fourview_output_left_view",
      "fourview_output_back_view",
      "fourview_output_right_view",
      "fourview_output_combined_view"
    ]
  };

  const state = {
    activeTargetId: null
  };

  const isEditable = (element) => {
    if (!element) return false;
    const tag = (element.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || element.isContentEditable;
  };

  const markTarget = (id) => {
    state.activeTargetId = id;
  };

  const findRoot = (id) => document.getElementById(id);

  const findFileInput = (root) => root ? root.querySelector('input[type="file"]') : null;

  const attachFileInputNormalization = (root) => {
    const input = findFileInput(root);
    if (!input || input.dataset.qwenNormalizeBound === "1") return;
    input.dataset.qwenNormalizeBound = "1";
    input.addEventListener("change", async () => {
      if (input.dataset.qwenSkipNormalizeOnce === "1") {
        input.dataset.qwenSkipNormalizeOnce = "0";
        return;
      }
      const file = input.files && input.files[0];
      if (!file || !(file.type || "").startsWith("image/")) return;
      const normalized = await fileFromImageBlobWithWhiteBackground(file);
      input.dataset.qwenSkipNormalizeOnce = "1";
      setInputFiles(input, [normalized]);
    });
  };

  const attachTargetTracking = (id) => {
    const root = findRoot(id);
    if (!root || root.dataset.qwenClipboardBound === "1") return;
    root.dataset.qwenClipboardBound = "1";
    root.tabIndex = 0;
    attachFileInputNormalization(root);
    root.addEventListener("pointerenter", () => markTarget(id));
    root.addEventListener("mousedown", () => {
      markTarget(id);
      root.focus();
    });
    root.addEventListener("focusin", () => markTarget(id));
  };

  const blobToFile = (blob, name) => new File([blob], name, { type: blob.type || "image/png" });

  const fileFromImageBlobWithWhiteBackground = async (blob) => {
    const bitmap = await createImageBitmap(blob);
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0);
    const pngBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    return blobToFile(pngBlob, "clipboard.png");
  };

  const setInputFiles = (input, files) => {
    const dt = new DataTransfer();
    files.forEach((file) => dt.items.add(file));
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    input.dispatchEvent(new Event("input", { bubbles: true }));
  };

  const pasteIntoImageEditor = async (root, clipboardData) => {
    const fileInput = findFileInput(root);
    if (!fileInput || !clipboardData) return false;
    const items = Array.from(clipboardData.items || []);
    const imageItem = items.find((item) => item.type && item.type.startsWith("image/"));
    if (!imageItem) return false;
    const file = imageItem.getAsFile();
    if (!file) return false;
    const normalized = await fileFromImageBlobWithWhiteBackground(file);
    setInputFiles(fileInput, [normalized]);
    return true;
  };
  const handlePaste = async (event) => {
    const targetId = state.activeTargetId;
    if (!IDS.imageEditors.includes(targetId)) return;
    const root = findRoot(targetId);
    if (!root) return;
    const pasted = await pasteIntoImageEditor(root, event.clipboardData);
    if (pasted) {
      event.preventDefault();
      event.stopPropagation();
    }
  };

  const handleCopy = async (event) => {
    const targetId = state.activeTargetId;
    if (!targetId) return;
    let copied = false;
    if (IDS.imageEditors.includes(targetId)) {
      copied = await copyFromRoot(findRoot(targetId), { composite: true });
    } else if (targetId === IDS.outputImage || IDS.fourviewOutputs.includes(targetId)) {
      copied = await copyFromRoot(findRoot(targetId));
    }
    if (copied) {
      event.preventDefault();
      event.stopPropagation();
    }
  };

  const attach = () => {
    [...IDS.imageEditors, IDS.outputImage, ...IDS.fourviewOutputs].forEach(attachTargetTracking);
  };

  document.addEventListener("paste", (event) => {
    if (isEditable(document.activeElement) && !state.activeTargetId) return;
    handlePaste(event);
  });

  new MutationObserver(attach).observe(document.documentElement, { childList: true, subtree: true });
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", attach, { once: true });
  } else {
    attach();
  }
})();
</script>
    """


def _install_print_filter() -> None:
    def filtered_print(*args, **kwargs):
        if len(args) >= 2 and args[0] == "content_type":
            content_type = args[1]
            if isinstance(content_type, str) and content_type.startswith("multipart/form-data"):
                return
        return _ORIGINAL_PRINT(*args, **kwargs)

    if builtins.print is not filtered_print:
        builtins.print = filtered_print


def save_uploaded_image(image: Image.Image | None, temp_dir: Path, name: str) -> Path | None:
    if image is None:
        return None
    path = temp_dir / f"{name}.png"
    image.save(path)
    return path


def flatten_image_alpha(image: Image.Image) -> Image.Image:
    prepared = image.convert("RGBA")
    white = Image.new("RGBA", prepared.size, (255, 255, 255, 255))
    white.alpha_composite(prepared)
    return white.convert("RGB")


def normalize_image_value(value: Any, *, flatten_alpha: bool = True) -> Image.Image | None:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    elif hasattr(value, "dict") and callable(value.dict):
        value = value.dict()
    if isinstance(value, Image.Image):
        image = value
    elif isinstance(value, np.ndarray):
        if value.dtype != np.uint8:
            value = np.clip(value, 0, 255).astype(np.uint8)
        image = Image.fromarray(value)
    elif isinstance(value, (str, Path)):
        image = Image.open(value)
    else:
        return None
    if flatten_alpha and ("A" in image.getbands() or "transparency" in image.info):
        return flatten_image_alpha(image)
    return image


def merge_editor_layers(background: Image.Image | None, layers: list[Image.Image]) -> Image.Image | None:
    if background is None and not layers:
        return None

    if background is not None:
        merged = background.convert("RGBA")
    else:
        merged = layers[0].convert("RGBA")
        layers = layers[1:]

    for layer in layers:
        prepared = layer.convert("RGBA")
        if prepared.size != merged.size:
            prepared = prepared.resize(merged.size, Image.LANCZOS)
        merged.alpha_composite(prepared)
    return merged


def project_editor_layer_to_background(layer: Image.Image, background_size: tuple[int, int]) -> Image.Image:
    bg_width, bg_height = background_size
    if bg_width <= 0 or bg_height <= 0:
        return layer.convert("RGBA")

    prepared = layer.convert("RGBA")
    canvas_width, canvas_height = prepared.size
    if canvas_width <= 0 or canvas_height <= 0:
        return Image.new("RGBA", background_size, (0, 0, 0, 0))
    if prepared.size == background_size:
        return prepared

    scale = min(canvas_width / bg_width, canvas_height / bg_height)
    fitted_width = max(1, int(round(bg_width * scale)))
    fitted_height = max(1, int(round(bg_height * scale)))
    offset_x = max(0, (canvas_width - fitted_width) // 2)
    offset_y = max(0, (canvas_height - fitted_height) // 2)
    crop_box = (offset_x, offset_y, offset_x + fitted_width, offset_y + fitted_height)
    cropped = prepared.crop(crop_box)
    if cropped.size != background_size:
        cropped = cropped.resize(background_size, Image.LANCZOS)
    return cropped


def merge_editor_layers_on_original_background(background: Image.Image | None, layers: list[Image.Image]) -> Image.Image | None:
    if background is None:
        return merge_editor_layers(None, layers)

    merged = background.convert("RGBA")
    for layer in layers:
        projected = project_editor_layer_to_background(layer, merged.size)
        merged.alpha_composite(projected)
    return merged


def extract_editor_image(value: Any) -> Image.Image | None:
    normalized = normalize_image_value(value)
    if normalized is not None:
        return normalized
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    elif hasattr(value, "dict") and callable(value.dict):
        value = value.dict()
    if isinstance(value, dict):
        background = normalize_image_value(value.get("background"))
        layers = value.get("layers")
        normalized_layers: list[Image.Image] = []
        if isinstance(layers, list):
            for layer in layers:
                candidate = normalize_image_value(layer, flatten_alpha=False)
                if candidate is not None:
                    normalized_layers.append(candidate)
        merged = merge_editor_layers_on_original_background(background, normalized_layers)
        if merged is not None:
            return merged
        return normalize_image_value(value.get("composite"))
    return None


def toggle_custom_ratio(size_mode: str):
    return gr.update(visible=size_mode == "custom")


def make_lora_choices(config_path: str) -> tuple[list[str], list[tuple[str, float]]]:
    config = load_config(config_path)
    choices = list_lora_files(config.loras_dir)
    for preset in config.presets.values():
        for raw_path, _scale in preset["loras"]:
            if raw_path not in choices:
                choices.append(raw_path)
    choices = sorted(set(choices), key=str.lower)
    return choices, config.presets["default"]["loras"][:MAX_LORA_SLOTS]


def build_preset_choices(language: str, preset_labels: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(t(language, "preset_current"), "__current__")] + [
        (japanese_label if language == "ja" else key, key) for key, japanese_label in preset_labels
    ]


def build_image_labels(language: str, preset_image_inputs: int, preset_image_labels: list[str], visible_count: int) -> list[str]:
    labels: list[str] = []
    for index in range(3):
        default_label = t(language, f"image{index + 1}")
        if index < visible_count and index < preset_image_inputs and index < len(preset_image_labels):
            labels.append(preset_image_labels[index] or default_label)
        else:
            labels.append(default_label)
    return labels


def apply_language(language: str, preset_labels: list[tuple[str, str]]):
    updates: list[gr.Update] = [
        gr.update(value=t(language, "title")),
        gr.update(label=t(language, "language")),
        gr.update(label=t(language, "preset"), choices=build_preset_choices(language, preset_labels)),
        gr.update(label=t(language, "image1"), placeholder=image_input_placeholder(language)),
        gr.update(label=t(language, "image2"), placeholder=image_input_placeholder(language)),
        gr.update(label=t(language, "image3"), placeholder=image_input_placeholder(language)),
        gr.update(
            label=t(language, "size_mode"),
            choices=[
                t(language, "choice_image1"),
                t(language, "choice_image2"),
                t(language, "choice_image3"),
                t(language, "choice_custom"),
            ],
        ),
        gr.update(label=t(language, "custom_ratio")),
        gr.update(label=t(language, "prompt")),
        gr.update(label=t(language, "steps")),
        gr.update(label=t(language, "cfg")),
        gr.update(label=t(language, "seed")),
        gr.update(value=t(language, "lora_section")),
        gr.update(value=t(language, "add_image")),
        gr.update(value=t(language, "remove_image")),
        gr.update(value=t(language, "remove_image")),
        gr.update(value=t(language, "add_lora")),
    ]
    for index in range(1, MAX_LORA_SLOTS + 1):
        updates.append(gr.update(label=t(language, "lora_name", index=index)))
        updates.append(gr.update(label=t(language, "lora_strength", index=index)))
        updates.append(gr.update(value=t(language, "remove_lora")))
    updates.extend([
        gr.update(value=t(language, "generate")),
        gr.update(label=t(language, "output")),
        gr.update(label=t(language, "fourview_front")),
        gr.update(label=t(language, "fourview_left")),
        gr.update(label=t(language, "fourview_back")),
        gr.update(label=t(language, "fourview_right")),
        gr.update(label=t(language, "fourview_combined")),
        gr.update(value=stop_generation_label(language)),
        gr.update(label=t(language, "fourview_regenerate_target"), choices=build_fourview_choices(language)),
        gr.update(value=t(language, "fourview_regenerate_button")),
    ])
    return updates


def build_fourview_choices(language: str) -> list[tuple[str, str]]:
    del language
    return [(characterfourview.DISPLAY_LABELS[key], key) for key in characterfourview.DISPLAY_ORDER]


def build_fourview_output_labels(language: str) -> dict[str, str]:
    return {
        "front": t(language, "fourview_front"),
        "left": t(language, "fourview_left"),
        "back": t(language, "fourview_back"),
        "right": t(language, "fourview_right"),
        "combined": t(language, "fourview_combined"),
    }


def show_next_lora_row(slot_count: int):
    next_count = min(MAX_LORA_SLOTS, int(slot_count) + 1)
    updates = [next_count]
    for index in range(MAX_LORA_SLOTS):
        updates.append(gr.update(visible=index < next_count))
    return updates


def show_next_image_row(image_count: int):
    next_count = min(3, int(image_count) + 1)
    updates = [next_count]
    for index in range(3):
        updates.append(gr.update(visible=index < next_count))
    updates.append(gr.update(visible=next_count < 3))
    return updates


def remove_image_row(target_index: int, image_count: int, image2_value: Any, image3_value: Any):
    visible_count = max(1, min(3, int(image_count)))
    next_image2 = image2_value
    next_image3 = image3_value

    if target_index == 1 and visible_count >= 2:
        if visible_count == 3:
            next_image2 = image3_value
        else:
            next_image2 = None
        next_image3 = None
        visible_count -= 1
    elif target_index == 2 and visible_count >= 3:
        next_image3 = None
        visible_count -= 1

    updates = [visible_count]
    for index in range(3):
        updates.append(gr.update(visible=index < visible_count))
    updates.append(gr.update(visible=visible_count < 3))
    updates.append(gr.update(value=next_image2))
    updates.append(gr.update(value=next_image3))
    return updates


def update_image_ui(language: str, image_count: int, preset_image_inputs: int, preset_image_labels: list[str]):
    visible_count = max(1, min(3, int(image_count)))
    labels = build_image_labels(language, preset_image_inputs, preset_image_labels, visible_count)
    updates: list[Any] = [visible_count]
    for index in range(3):
        updates.append(gr.update(visible=index < visible_count))
    updates.append(gr.update(visible=visible_count < 3))
    for label in labels:
        updates.append(gr.update(label=label))
    return updates


def add_image_row(language: str, image_count: int, preset_image_inputs: int, preset_image_labels: list[str]):
    next_count = min(3, int(image_count) + 1)
    return update_image_ui(language, next_count, preset_image_inputs, preset_image_labels)


def remove_image_and_update_ui(
    language: str,
    target_index: int,
    image_count: int,
    preset_image_inputs: int,
    preset_image_labels: list[str],
    image2_value: Any,
    image3_value: Any,
):
    base_updates = remove_image_row(target_index, image_count, image2_value, image3_value)
    next_count = base_updates[0]
    labels = build_image_labels(language, preset_image_inputs, preset_image_labels, next_count)
    return [
        next_count,
        gr.update(visible=True),
        gr.update(visible=next_count >= 2),
        gr.update(visible=next_count >= 3),
        gr.update(visible=next_count < 3),
        gr.update(label=labels[0]),
        gr.update(label=labels[1], value=base_updates[5]),
        gr.update(label=labels[2], value=base_updates[6]),
    ]


def remove_lora_row(target_index: int, slot_count: int, *values):
    entries: list[tuple[str | None, float]] = []
    iterator = iter(values)
    for name, scale in zip(iterator, iterator):
        entries.append((name, scale))

    visible_count = max(0, min(MAX_LORA_SLOTS, int(slot_count)))
    if 0 <= target_index < visible_count:
        entries.pop(target_index)
        entries.append((None, 1.0))
        visible_count -= 1

    updates: list = [visible_count]
    for index in range(MAX_LORA_SLOTS):
        updates.append(gr.update(visible=index < visible_count))
    for name, scale in entries:
        updates.append(gr.update(value=name or None))
        updates.append(gr.update(value=scale))
    return updates


def apply_preset_selection(selected: str, config_path: str):
    config = load_config(config_path)
    is_ma = multiangle_ui.is_multiangle(selected)
    if selected == "__current__":
        preset = config.presets["default"]
        prompt = preset["prompt"]
        loras = preset["loras"][:MAX_LORA_SLOTS]
    else:
        preset = config.presets.get(
            selected,
            {
                "prompt": "",
                "loras": [],
                "image_inputs": 1,
                "image_labels": ["image1", "image2", "image3"],
                "size_mode": "image1",
                "custom_ratio": "1:1",
            },
        )
        prompt = preset["prompt"]
        loras = preset["loras"][:MAX_LORA_SLOTS]
    if is_ma:
        prompt = ""

    padded = list(loras) + [("", 1.0)] * (MAX_LORA_SLOTS - len(loras))
    visible_count = len(loras)
    image_inputs = max(1, min(3, int(preset.get("image_inputs", 1))))
    image_labels = list(preset.get("image_labels", ["image1", "image2", "image3"]))[:3]
    while len(image_labels) < 3:
        image_labels.append(f"image{len(image_labels) + 1}")
    updates: list = [prompt, image_inputs, image_inputs, image_labels, visible_count]
    for index in range(MAX_LORA_SLOTS):
        updates.append(gr.update(visible=index < visible_count))
    for raw_path, scale in padded:
        updates.append(gr.update(value=raw_path or None))
        updates.append(gr.update(value=scale))
    return updates


def apply_preset_ui(
    language: str,
    selected: str,
    config_path: str,
):
    config = load_config(config_path)
    if selected == "__current__":
        preset = config.presets["default"]
    else:
        preset = config.presets.get(selected, config.presets["default"])
    image_inputs = max(1, min(3, int(preset.get("image_inputs", 1))))
    image_labels = list(preset.get("image_labels", ["image1", "image2", "image3"]))[:3]
    while len(image_labels) < 3:
        image_labels.append(f"image{len(image_labels) + 1}")
    labels = build_image_labels(language, image_inputs, image_labels, image_inputs)
    image2_update = {"label": labels[1]}
    image3_update = {"label": labels[2]}
    if image_inputs < 2:
        image2_update["value"] = None
    if image_inputs < 3:
        image3_update["value"] = None
    return [
        image_inputs,
        gr.update(visible=True),
        gr.update(visible=image_inputs >= 2),
        gr.update(visible=image_inputs >= 3),
        gr.update(visible=image_inputs < 3),
        gr.update(label=labels[0]),
        gr.update(**image2_update),
        gr.update(**image3_update),
    ]


def _coerce_int(value: Any, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def multiangle_h_label(language: str) -> str:
    return "水平アングル（左 ← 0 → 右）" if language == "ja" else "Horizontal angle (left <- 0 -> right)"


def multiangle_v_label(language: str) -> str:
    return "垂直アングル（見上げる ← 0 → 見下ろす）" if language == "ja" else "Vertical angle (look up <- 0 -> look down)"


def multiangle_z_label(language: str) -> str:
    return "距離（近い ← 0 → 遠い）" if language == "ja" else "Distance (near <- 0 -> far)"


def ui_horizontal_to_internal(value: Any) -> int:
    return int(_coerce_int(value, 0)) % 360


def ui_distance_to_internal(value: Any) -> float:
    distance_map = {-1: 0.6, 0: 1.0, 1: 1.8}
    return distance_map.get(_coerce_int(value, 0), 1.0)


def apply_preset_multiangle_ui(selected: str, image1_value: Any, h_value: Any, v_value: Any, z_value: Any):
    is_ma = multiangle_ui.is_multiangle(selected)
    is_cfv = characterfourview.is_character_fourview(selected)
    if is_ma:
        return [
            gr.update(visible=True),
            gr.update(value="", visible=True),
        ]
    if is_cfv:
        return [
            gr.update(visible=False),
            gr.update(visible=True),
        ]
    return [
        gr.update(visible=False),
        gr.update(visible=True),
    ]


def apply_preset_output_ui(selected: str):
    is_cfv = characterfourview.is_character_fourview(selected)
    return [
        gr.update(visible=not is_cfv),
        gr.update(visible=is_cfv),
        gr.update(visible=is_cfv),
        gr.update(
            visible=is_cfv,
            choices=build_fourview_choices("ja"),
            value=characterfourview.DISPLAY_ORDER[0],
        ),
    ]


def _build_fourview_outputs(language: str, generated: dict[str, Image.Image], composite: Image.Image | None):
    labels = build_fourview_output_labels(language)
    updates: list[Any] = []
    for key in characterfourview.DISPLAY_ORDER:
        value = np.array(generated[key]) if key in generated else None
        updates.append(gr.update(value=value, label=labels[key]))
    updates.append(gr.update(value=np.array(composite) if composite is not None else None, label=labels["combined"]))
    return updates


def _get_fourview_prompts(config_path: str, preset_value: str) -> dict[str, str]:
    config = load_config(config_path)
    preset = config.presets["default"] if preset_value == "__current__" else config.presets.get(preset_value, config.presets["default"])
    view_prompts = preset.get("view_prompts")
    if isinstance(view_prompts, dict):
        return {
            key: str(view_prompts.get(key) or "")
            for key in characterfourview.DISPLAY_ORDER
        }
    return {
        key: ""
        for key in characterfourview.DISPLAY_ORDER
    }


def _merge_fourview_prompt(base_prompt: str, extra_prompt: str) -> str:
    base = str(base_prompt or "").strip()
    extra = str(extra_prompt or "").strip()
    if base and extra:
        return f"{base} {extra}"
    if base:
        return base
    return extra


def _run_character_fourview(
    config_path: str,
    language: str,
    preset_value: str,
    image1_pil: Image.Image,
    extra_prompt: str,
    size_mode: str,
    custom_ratio: str,
    steps: int,
    cfg: float,
    seed: float,
    lora_entries: list[tuple[str | None, float]],
):
    config = load_config(config_path)
    view_prompts = _get_fourview_prompts(config_path, preset_value)
    selected_loras: list[Path] = []
    selected_scales: list[float] = []
    for name, scale in lora_entries:
        if name and str(name).strip():
            selected_loras.append(resolve_lora_selection(str(name), config.loras_dir, config.project_root))
            selected_scales.append(float(scale))

    seed_value = None if seed in (None, "", -1) else int(seed)

    with tempfile.TemporaryDirectory(prefix="qwen_edit_webui_") as temp_dir_raw:
        temp_dir = Path(temp_dir_raw)
        saved1 = save_uploaded_image(image1_pil, temp_dir, "image1")
        image_slots = [saved1, None, None]
        width, height = derive_output_size(size_mode, image_slots, custom_ratio)

        generated: dict[str, Image.Image] = {}
        for view_key, default_view_prompt in characterfourview.VIEW_PROMPTS:
            view_prompt = _merge_fourview_prompt(view_prompts.get(view_key) or default_view_prompt, extra_prompt)
            control_source = image1_pil if view_key == "front" else generated["front"]
            saved_control = save_uploaded_image(control_source, temp_dir, f"fourview_{view_key}_control")
            with prepared_control_images([saved_control]) as prepared_images:
                result = _generate_fourview_image(
                    config=config,
                    prepared_images=prepared_images,
                    view_prompt=view_prompt,
                    selected_loras=selected_loras,
                    selected_scales=selected_scales,
                    width=width,
                    height=height,
                    steps=steps,
                    cfg=cfg,
                    seed_value=seed_value,
                )
            generated[view_key] = result
            yield (gr.update(), *_build_fourview_outputs(language, generated, composite=None), generated.copy())

        composite = characterfourview.compose_horizontal(
            [generated[key] for key in characterfourview.DISPLAY_ORDER]
        )
        yield (gr.update(), *_build_fourview_outputs(language, generated, composite=composite), generated.copy())


def _generate_fourview_image(
    *,
    config: Any,
    prepared_images: list[Path],
    view_prompt: str,
    selected_loras: list[Path],
    selected_scales: list[float],
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed_value: int | None,
) -> Image.Image:
    request = InferenceRequest(
        prompt=view_prompt,
        control_images=prepared_images,
        lora_paths=selected_loras,
        lora_scales=selected_scales,
        width=width,
        height=height,
        steps=int(steps),
        cfg=float(cfg),
        seed=seed_value,
    )
    return run_inference_image(config, request)


def regenerate_character_fourview_image(
    config_path: str,
    language: str,
    preset_value: str,
    image1: Any,
    extra_prompt: str,
    size_mode: str,
    custom_ratio: str,
    steps: int,
    cfg: float,
    seed: float,
    regenerate_target: str,
    generated_state: dict[str, Image.Image] | None,
    lora1_name: str | None,
    lora1_scale: float,
    lora2_name: str | None,
    lora2_scale: float,
    lora3_name: str | None,
    lora3_scale: float,
    lora4_name: str | None,
    lora4_scale: float,
    lora5_name: str | None,
    lora5_scale: float,
):
    if not regenerate_target:
        raise gr.Error(t(language, "error_fourview_regenerate_target"))
    if not generated_state:
        raise gr.Error(t(language, "error_fourview_regenerate_state"))

    image1_pil = extract_editor_image(image1)
    if image1_pil is None:
        raise gr.Error(t(language, "error_image1"))

    generated = dict(generated_state)
    if regenerate_target not in generated:
        raise gr.Error(t(language, "error_fourview_regenerate_state"))
    view_prompts = _get_fourview_prompts(config_path, preset_value)

    lora_entries: list[tuple[str | None, float]] = [
        (lora1_name, lora1_scale),
        (lora2_name, lora2_scale),
        (lora3_name, lora3_scale),
        (lora4_name, lora4_scale),
        (lora5_name, lora5_scale),
    ]
    config = load_config(config_path)
    selected_loras: list[Path] = []
    selected_scales: list[float] = []
    for name, scale in lora_entries:
        if name and str(name).strip():
            selected_loras.append(resolve_lora_selection(str(name), config.loras_dir, config.project_root))
            selected_scales.append(float(scale))

    seed_value = None if seed in (None, "", -1) else int(seed) + random.randint(1, 1_000_000_000)
    with tempfile.TemporaryDirectory(prefix="qwen_edit_webui_") as temp_dir_raw:
        temp_dir = Path(temp_dir_raw)
        saved1 = save_uploaded_image(image1_pil, temp_dir, "image1")
        image_slots = [saved1, None, None]
        width, height = derive_output_size(size_mode, image_slots, custom_ratio)

        control_source = image1_pil if regenerate_target == "front" else generated["front"]
        saved_control = save_uploaded_image(control_source, temp_dir, f"fourview_{regenerate_target}_control")
        with prepared_control_images([saved_control]) as prepared_images:
            generated[regenerate_target] = _generate_fourview_image(
                config=config,
                prepared_images=prepared_images,
                view_prompt=_merge_fourview_prompt(
                    view_prompts.get(regenerate_target) or dict(characterfourview.VIEW_PROMPTS)[regenerate_target],
                    extra_prompt,
                ),
                selected_loras=selected_loras,
                selected_scales=selected_scales,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed_value=seed_value,
            )

    composite = characterfourview.compose_horizontal([generated[key] for key in characterfourview.DISPLAY_ORDER])
    return (*_build_fourview_outputs(language, generated, composite=composite), generated)


def apply_language_multiangle(language: str, h_value: Any, v_value: Any, z_value: Any):
    return [
        gr.update(label=multiangle_h_label(language), value=_coerce_int(h_value, 0)),
        gr.update(label=multiangle_v_label(language), value=_coerce_int(v_value, 0)),
        gr.update(label=multiangle_z_label(language), value=_coerce_int(z_value, 0)),
    ]


def apply_preset_size_ui(selected: str, config_path: str):
    config = load_config(config_path)
    if selected == "__current__":
        preset = config.presets["default"]
    else:
        preset = config.presets.get(selected, config.presets["default"])
    size_mode = str(preset.get("size_mode", "image1"))
    custom_ratio = str(preset.get("custom_ratio", "1:1"))
    return [
        gr.update(value=size_mode),
        gr.update(value=custom_ratio, visible=size_mode == "custom"),
    ]


def run_from_ui(
    config_path: str,
    language: str,
    image1: Any,
    image2: Any,
    image3: Any,
    size_mode: str,
    custom_ratio: str,
    prompt: str,
    steps: int,
    cfg: float,
    seed: float,
    preset_value: str,
    multiangle_h_value: Any,
    multiangle_v_value: Any,
    multiangle_z_value: Any,
    lora1_name: str | None,
    lora1_scale: float,
    lora2_name: str | None,
    lora2_scale: float,
    lora3_name: str | None,
    lora3_scale: float,
    lora4_name: str | None,
    lora4_scale: float,
    lora5_name: str | None,
    lora5_scale: float,
):
    image1_pil = extract_editor_image(image1)
    image2_pil = extract_editor_image(image2)
    image3_pil = extract_editor_image(image3)

    if image1_pil is None:
        raise gr.Error(t(language, "error_image1"))

    lora_entries: list[tuple[str | None, float]] = [
        (lora1_name, lora1_scale),
        (lora2_name, lora2_scale),
        (lora3_name, lora3_scale),
        (lora4_name, lora4_scale),
        (lora5_name, lora5_scale),
    ]

    if characterfourview.is_character_fourview(preset_value):
        yield from _run_character_fourview(
            config_path,
            language,
            preset_value,
            image1_pil,
            prompt,
            size_mode,
            custom_ratio,
            steps,
            cfg,
            seed,
            lora_entries,
        )
        return

    if multiangle_ui.is_multiangle(preset_value):
        prompt = multiangle_ui.build_prompt(
            ui_horizontal_to_internal(multiangle_h_value),
            _coerce_int(multiangle_v_value, 0),
            ui_distance_to_internal(multiangle_z_value),
            prompt,
        )

    if not prompt.strip():
        raise gr.Error(t(language, "error_prompt"))

    config = load_config(config_path)
    with tempfile.TemporaryDirectory(prefix="qwen_edit_webui_") as temp_dir_raw:
        temp_dir = Path(temp_dir_raw)
        saved1 = save_uploaded_image(image1_pil, temp_dir, "image1")
        saved2 = save_uploaded_image(image2_pil, temp_dir, "image2")
        saved3 = save_uploaded_image(image3_pil, temp_dir, "image3")

        image_slots = [saved1, saved2, saved3]
        raw_control_images = [path for path in image_slots if path is not None]
        width, height = derive_output_size(size_mode, image_slots, custom_ratio)

        restore_size: tuple[int, int] | None = None
        if size_mode in {"image1", "image2", "image3"}:
            source_index = {"image1": 0, "image2": 1, "image3": 2}[size_mode]
            source_image = [image1_pil, image2_pil, image3_pil][source_index]
            if source_image is not None:
                restore_size = source_image.size

        selected_loras: list[Path] = []
        selected_scales: list[float] = []
        for name, scale in lora_entries:
            if name and name.strip():
                selected_loras.append(resolve_lora_selection(name, config.loras_dir, config.project_root))
                selected_scales.append(scale)

        with prepared_control_images(raw_control_images) as prepared_images:
            request = InferenceRequest(
                prompt=prompt.strip(),
                control_images=prepared_images,
                lora_paths=selected_loras,
                lora_scales=selected_scales,
                width=width,
                height=height,
                steps=int(steps),
                cfg=float(cfg),
                seed=None if seed in (None, "", -1) else int(seed),
            )
            result = run_inference_image(config, request)
            if restore_size is not None and result.size != restore_size:
                result = result.resize(restore_size, Image.NEAREST)
            empty_fourview = _build_fourview_outputs(language, {}, composite=None)
            yield (np.array(result), *empty_fourview, None)


def create_app(config_path: str) -> gr.Blocks:
    config = load_config(config_path)
    lora_choices, _unused = make_lora_choices(config_path)
    preset_labels = [
        (name, str(preset.get("japanese_preset") or name))
        for name, preset in config.presets.items()
    ]
    initial_preset_key = "default"
    initial_preset = config.presets["default"]
    initial_prompt = initial_preset["prompt"]
    initial_loras = initial_preset["loras"][:MAX_LORA_SLOTS]
    visible_slots = len(initial_loras)
    initial_image_slots = max(1, min(3, int(initial_preset.get("image_inputs", 1))))
    initial_image_labels = list(initial_preset.get("image_labels", ["image1", "image2", "image3"]))[:3]
    initial_size_mode = str(initial_preset.get("size_mode", "image1"))
    initial_custom_ratio = str(initial_preset.get("custom_ratio", "1:1"))
    while len(initial_image_labels) < 3:
        initial_image_labels.append(f"image{len(initial_image_labels) + 1}")
    initial_display_labels = build_image_labels("ja", initial_image_slots, initial_image_labels, initial_image_slots)
    padded_defaults = list(initial_loras) + [("", 1.0)] * (MAX_LORA_SLOTS - len(initial_loras))

    with gr.Blocks(title="Qwen Image Edit Lite", head=build_head()) as demo:
        config_state = gr.State(config_path)
        lora_count_state = gr.State(visible_slots)
        image_count_state = gr.State(initial_image_slots)
        preset_image_input_count_state = gr.State(initial_image_slots)
        preset_image_labels_state = gr.State(initial_image_labels)
        fourview_generated_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                title_md = gr.Markdown(t("ja", "title"))
                language = gr.Dropdown(
                    choices=[("日本語", "ja"), ("English", "en")],
                    value="ja",
                    label=t("ja", "language"),
                )
                preset = gr.Dropdown(
                    choices=build_preset_choices("ja", preset_labels),
                    value=initial_preset_key,
                    label=t("ja", "preset"),
                )

                with gr.Group(visible=True) as image_group1:
                    image1 = gr.ImageEditor(
                        label=initial_display_labels[0],
                        placeholder=image_input_placeholder("ja"),
                        type="pil",
                        format="png",
                        height=320,
                        brush=gr.Brush(default_color="#FF00FF"),
                        canvas_size=(768, 768),
                        elem_id="image1_editor",
                    )
                with gr.Group(visible=initial_image_slots >= 2) as image_group2:
                    remove_image2_button = gr.Button(t("ja", "remove_image"), scale=0, min_width=80)
                    image2 = gr.ImageEditor(
                        label=initial_display_labels[1],
                        placeholder=image_input_placeholder("ja"),
                        type="pil",
                        format="png",
                        height=320,
                        brush=gr.Brush(default_color="#FF00FF"),
                        canvas_size=(768, 768),
                        elem_id="image2_editor",
                    )
                with gr.Group(visible=initial_image_slots >= 3) as image_group3:
                    remove_image3_button = gr.Button(t("ja", "remove_image"), scale=0, min_width=80)
                    image3 = gr.ImageEditor(
                        label=initial_display_labels[2],
                        placeholder=image_input_placeholder("ja"),
                        type="pil",
                        format="png",
                        height=320,
                        brush=gr.Brush(default_color="#FF00FF"),
                        canvas_size=(768, 768),
                        elem_id="image3_editor",
                    )
                add_image_button = gr.Button(t("ja", "add_image"), visible=initial_image_slots < 3)

                with gr.Row():
                    size_mode = gr.Radio(
                        choices=[t("ja", "choice_image1"), t("ja", "choice_image2"), t("ja", "choice_image3"), t("ja", "choice_custom")],
                        value=initial_size_mode,
                        label=t("ja", "size_mode"),
                    )
                    custom_ratio = gr.Textbox(
                        label=t("ja", "custom_ratio"),
                        value=initial_custom_ratio,
                        visible=initial_size_mode == "custom",
                    )

                initial_is_ma = multiangle_ui.is_multiangle(initial_preset_key)
                initial_h = 0
                initial_v = 0
                initial_z = 0
                initial_prompt_value = "" if initial_is_ma else initial_prompt
                prompt = gr.Textbox(label=t("ja", "prompt"), lines=4, value=initial_prompt_value)

                with gr.Group(visible=initial_is_ma) as multiangle_panel:
                    multiangle_section_md = gr.Markdown(t("ja", "multiangle_section"))
                    multiangle_h_preset = gr.Slider(
                        label=multiangle_h_label("ja"),
                        minimum=-180,
                        maximum=180,
                        step=45,
                        value=initial_h,
                    )
                    multiangle_v_preset = gr.Slider(
                        label=multiangle_v_label("ja"),
                        minimum=-30,
                        maximum=60,
                        step=30,
                        value=initial_v,
                    )
                    multiangle_z_preset = gr.Slider(
                        label=multiangle_z_label("ja"),
                        minimum=-1,
                        maximum=1,
                        step=1,
                        value=initial_z,
                    )

                with gr.Row():
                    steps = gr.Slider(label=t("ja", "steps"), minimum=1, maximum=100, value=config.default_steps, step=1)
                    cfg = gr.Slider(label=t("ja", "cfg"), minimum=1.0, maximum=10.0, value=config.default_cfg, step=0.1)
                    seed = gr.Number(label=t("ja", "seed"), value=-1, precision=0)

                lora_section = gr.Markdown(t("ja", "lora_section"))

                lora_groups = []
                lora_names = []
                lora_scales = []
                lora_remove_buttons = []
                for index in range(MAX_LORA_SLOTS):
                    default_name, default_scale = padded_defaults[index]
                    with gr.Group(visible=index < visible_slots) as group:
                        with gr.Row():
                            name = gr.Dropdown(
                                label=t("ja", "lora_name", index=index + 1),
                                choices=lora_choices,
                                value=default_name or None,
                                allow_custom_value=True,
                                scale=5,
                            )
                            remove_button = gr.Button(t("ja", "remove_lora"), scale=0, min_width=80)
                        scale = gr.Slider(
                            label=t("ja", "lora_strength", index=index + 1),
                            minimum=-2.0,
                            maximum=2.0,
                            value=default_scale,
                            step=0.05,
                        )
                    lora_groups.append(group)
                    lora_names.append(name)
                    lora_scales.append(scale)
                    lora_remove_buttons.append(remove_button)

                add_lora_button = gr.Button(t("ja", "add_lora"))
                run_button = gr.Button(t("ja", "generate"), variant="primary", visible=True)
                stop_button = gr.Button(stop_generation_label("ja"), variant="stop", visible=False)

            with gr.Column(scale=1):
                output_image = gr.Image(label=t("ja", "output"), type="numpy", format="png", height=720, elem_id="output_image_view")
                with gr.Group(visible=False) as fourview_output_group:
                    with gr.Row():
                        fourview_output_front = gr.Image(label=t("ja", "fourview_front"), type="numpy", format="png", interactive=False, height=340, elem_id="fourview_output_front_view")
                        fourview_output_left = gr.Image(label=t("ja", "fourview_left"), type="numpy", format="png", interactive=False, height=340, elem_id="fourview_output_left_view")
                    with gr.Row():
                        fourview_output_back = gr.Image(label=t("ja", "fourview_back"), type="numpy", format="png", interactive=False, height=340, elem_id="fourview_output_back_view")
                        fourview_output_right = gr.Image(label=t("ja", "fourview_right"), type="numpy", format="png", interactive=False, height=340, elem_id="fourview_output_right_view")
                    fourview_output_combined = gr.Image(label=t("ja", "fourview_combined"), type="numpy", format="png", interactive=False, height=260, elem_id="fourview_output_combined_view")
                with gr.Group(visible=False) as fourview_regenerate_group:
                    regenerate_target = gr.Dropdown(
                        label=t("ja", "fourview_regenerate_target"),
                        choices=build_fourview_choices("ja"),
                        value=characterfourview.DISPLAY_ORDER[0],
                    )
                    regenerate_button = gr.Button(t("ja", "fourview_regenerate_button"))

        size_mode.change(toggle_custom_ratio, inputs=size_mode, outputs=custom_ratio)
        language.change(
            lambda language_value: apply_language(language_value, preset_labels),
            inputs=language,
            outputs=[
                title_md,
                language,
                preset,
                image1,
                image2,
                image3,
                size_mode,
                custom_ratio,
                prompt,
                steps,
                cfg,
                seed,
                lora_section,
                add_image_button,
                remove_image2_button,
                remove_image3_button,
                multiangle_section_md,
                add_lora_button,
                *[item for triple in zip(lora_names, lora_scales, lora_remove_buttons) for item in triple],
                run_button,
                stop_button,
                output_image,
                fourview_output_front,
                fourview_output_left,
                fourview_output_back,
                fourview_output_right,
                fourview_output_combined,
                regenerate_target,
                regenerate_button,
            ],
        )
        language.change(
            update_image_ui,
            inputs=[language, image_count_state, preset_image_input_count_state, preset_image_labels_state],
            outputs=[image_count_state, image_group1, image_group2, image_group3, add_image_button, image1, image2, image3],
        )
        language.change(
            apply_language_multiangle,
            inputs=[language, multiangle_h_preset, multiangle_v_preset, multiangle_z_preset],
            outputs=[multiangle_h_preset, multiangle_v_preset, multiangle_z_preset],
        )
        add_image_button.click(
            add_image_row,
            inputs=[language, image_count_state, preset_image_input_count_state, preset_image_labels_state],
            outputs=[image_count_state, image_group1, image_group2, image_group3, add_image_button, image1, image2, image3],
        )
        remove_image2_button.click(
            lambda language_value, image_count, preset_image_inputs, preset_image_labels, image2_value, image3_value: remove_image_and_update_ui(
                language_value, 1, image_count, preset_image_inputs, preset_image_labels, image2_value, image3_value
            ),
            inputs=[language, image_count_state, preset_image_input_count_state, preset_image_labels_state, image2, image3],
            outputs=[image_count_state, image_group1, image_group2, image_group3, add_image_button, image1, image2, image3],
        )
        remove_image3_button.click(
            lambda language_value, image_count, preset_image_inputs, preset_image_labels, image2_value, image3_value: remove_image_and_update_ui(
                language_value, 2, image_count, preset_image_inputs, preset_image_labels, image2_value, image3_value
            ),
            inputs=[language, image_count_state, preset_image_input_count_state, preset_image_labels_state, image2, image3],
            outputs=[image_count_state, image_group1, image_group2, image_group3, add_image_button, image1, image2, image3],
        )
        preset.change(
            apply_preset_selection,
            inputs=[preset, config_state],
            outputs=[
                prompt,
                image_count_state,
                preset_image_input_count_state,
                preset_image_labels_state,
                lora_count_state,
                *lora_groups,
                *[item for pair in zip(lora_names, lora_scales) for item in pair],
            ],
        )
        preset.change(
            apply_preset_ui,
            inputs=[language, preset, config_state],
            outputs=[image_count_state, image_group1, image_group2, image_group3, add_image_button, image1, image2, image3],
        )
        preset.change(
            apply_preset_size_ui,
            inputs=[preset, config_state],
            outputs=[size_mode, custom_ratio],
        )
        preset.change(
            apply_preset_multiangle_ui,
            inputs=[preset, image1, multiangle_h_preset, multiangle_v_preset, multiangle_z_preset],
            outputs=[multiangle_panel, prompt],
        )
        preset.change(
            apply_preset_output_ui,
            inputs=preset,
            outputs=[output_image, fourview_output_group, fourview_regenerate_group, regenerate_target],
        )
        preset.change(lambda: None, outputs=fourview_generated_state)
        fourview_output_front.select(lambda: fourview_target_update("front"), outputs=regenerate_target, queue=False)
        fourview_output_left.select(lambda: fourview_target_update("left"), outputs=regenerate_target, queue=False)
        fourview_output_back.select(lambda: fourview_target_update("back"), outputs=regenerate_target, queue=False)
        fourview_output_right.select(lambda: fourview_target_update("right"), outputs=regenerate_target, queue=False)

        add_lora_button.click(show_next_lora_row, inputs=lora_count_state, outputs=[lora_count_state, *lora_groups])

        remove_outputs = [lora_count_state, *lora_groups, *[item for pair in zip(lora_names, lora_scales) for item in pair]]
        remove_inputs = [lora_count_state, *[item for pair in zip(lora_names, lora_scales) for item in pair]]
        for index, remove_button in enumerate(lora_remove_buttons):
            remove_button.click(
                lambda slot_count, *values, target_index=index: remove_lora_row(target_index, slot_count, *values),
                inputs=remove_inputs,
                outputs=remove_outputs,
            )

        start_generation = run_button.click(
            lambda language_value: generation_button_updates(True, language_value),
            inputs=[language],
            outputs=[run_button, stop_button],
            queue=False,
        )
        run_generation = start_generation.then(
            run_from_ui,
            inputs=[
                config_state,
                language,
                image1,
                image2,
                image3,
                size_mode,
                custom_ratio,
                prompt,
                steps,
                cfg,
                seed,
                preset,
                multiangle_h_preset,
                multiangle_v_preset,
                multiangle_z_preset,
                *[item for pair in zip(lora_names, lora_scales) for item in pair],
            ],
            outputs=[
                output_image,
                fourview_output_front,
                fourview_output_left,
                fourview_output_back,
                fourview_output_right,
                fourview_output_combined,
                fourview_generated_state,
            ],
        )
        run_generation.success(
            lambda language_value: generation_button_updates(False, language_value),
            inputs=[language],
            outputs=[run_button, stop_button],
            queue=False,
        )
        run_generation.failure(
            lambda language_value: generation_button_updates(False, language_value),
            inputs=[language],
            outputs=[run_button, stop_button],
            queue=False,
        )
        stop_button.click(
            lambda language_value: generation_button_updates(False, language_value),
            inputs=[language],
            outputs=[run_button, stop_button],
            cancels=[run_generation],
            queue=False,
        )
        regenerate_button.click(
            regenerate_character_fourview_image,
            inputs=[
                config_state,
                language,
                preset,
                image1,
                prompt,
                size_mode,
                custom_ratio,
                steps,
                cfg,
                seed,
                regenerate_target,
                fourview_generated_state,
                *[item for pair in zip(lora_names, lora_scales) for item in pair],
            ],
            outputs=[
                fourview_output_front,
                fourview_output_left,
                fourview_output_back,
                fourview_output_right,
                fourview_output_combined,
                fourview_generated_state,
            ],
        )

    return demo


def main() -> None:
    args = build_parser().parse_args()
    _install_print_filter()
    demo = create_app(args.config)
    if args.host == "0.0.0.0":
        print("[QwenImageEditLite] WebUI will listen on all network interfaces (0.0.0.0).")
        print(f"[QwenImageEditLite] Local URL: http://127.0.0.1:{args.port}")
        for address in get_local_ipv4_addresses():
            print(f"[QwenImageEditLite] LAN URL:   http://{address}:{args.port}")
    max_port_attempts = 100
    last_error: OSError | None = None
    for offset in range(max_port_attempts):
        launch_port = args.port + offset
        if launch_port != args.port:
            print(f"[QwenImageEditLite] Port {args.port} is in use. Falling back to {launch_port}.")
        try:
            demo.launch(server_name=args.host, server_port=launch_port, share=args.share)
            print_access_urls(args.host, launch_port)
            return
        except OSError as exc:
            last_error = exc
            if "Cannot find empty port in range" not in str(exc):
                raise
    if last_error is not None:
        raise last_error


if __name__ == "__main__":
    main()
