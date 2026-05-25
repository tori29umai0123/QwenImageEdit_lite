# Qwen Image Edit Lite

[日本語](E:\QwenImageEdit_lite\README.md) | [English](E:\QwenImageEdit_lite\README.en.md)

Simple Gradio WebUI and CLI for `Qwen-Image-Edit-2511`.

This repository no longer uses `musubi-tuner`.  
Inference runs on bundled runtime code copied into `vendor/comfyui`.

## License

Treat this repository as `GPLv3`.

Why:

- It distributes copied ComfyUI runtime code inside this repository.
- Runtime execution is fixed to the bundled `vendor/comfyui`.
- The local `C:\ComfyUI` install is not used at inference time.

License files:

- [LICENSE](E:\QwenImageEdit_lite\LICENSE)
- [THIRD_PARTY_NOTICES.md](E:\QwenImageEdit_lite\THIRD_PARTY_NOTICES.md)

## Bundled Code

Copied from:

- `C:\ComfyUI`

Bundled into:

- [vendor/comfyui](E:\QwenImageEdit_lite\vendor\comfyui)

Main bundled parts:

- `comfy/`
- `comfy_api/`
- `comfy_execution/`
- `comfy_extras/`
- `comfy_aimdo/`
- `comfy_kitchen/`
- `nodes.py`
- `folder_paths.py`
- `node_helpers.py`
- `latent_preview.py`
- `cuda_malloc.py`
- `protocol.py`
- `LICENSE`

## Supported

- Windows x64
- Linux x64
- DGX Spark

CUDA target: `13.0`

## Install

```bash
uv venv .venv --python 3.13
uv sync --extra cu130
```

Helper scripts:

- Windows: [install.bat](E:\QwenImageEdit_lite\install.bat)
- Linux / DGX Spark: [install.sh](E:\QwenImageEdit_lite\install.sh)

The helper scripts also install extra attention backends when compatible wheels are available for the target platform.

## config.ini

`config.ini` only defines model paths and defaults.  
The runtime itself always uses bundled `vendor/comfyui`.

Example:

```ini
[paths]
diffusion_models = "C:\ComfyUI\models\diffusion_models\qwen_image_edit_2511_bf16.safetensors"
vae = "C:\ComfyUI\models\vae\qwen_image_vae.safetensors"
text_encoders = "C:\ComfyUI\models\text_encoders\qwen_2.5_vl_7b.safetensors"
loras = "C:\ComfyUI\models\loras\QIE"

[runtime]
text_encoder_cpu = false
attn_mode = torch

[defaults]
steps = 4
cfg = 1.0
flow_shift = 3.0
lora1_path = "C:\ComfyUI\models\loras\QIE\Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
lora1_scale = 1.0
```

Notes:

- `diffusion_models`, `vae`, and `text_encoders` accept either a directory or a direct `.safetensors` / `.gguf` path.
- Qwen Image Edit GGUF is supported for the diffusion model and text encoder. When the text encoder is GGUF, place the matching `mmproj` GGUF in the same directory.
- Absolute paths, relative paths, and Japanese paths are supported.
- `attn_mode` supports `torch`, `sdpa`, `flash`, and `xformers`.
- When `attn_mode = xformers`, masked Qwen Image Edit attention is compacted before execution, matching the musubi-tuner approach.
- Extra attention backends require wheels that match the active Python version and platform. For example, `cp311` wheels will not install into a Python 3.12 environment.

## Attention Backends

`torch` and `sdpa` use the PyTorch runtime already installed by `uv sync --extra cu130`.

`xformers`

- Linux x64: `https://download.pytorch.org/whl/cu130` + `xformers==0.0.35`
- Windows x64: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/xformers-0.0.35%2Bcu130.torch2.11-cp313-cp313-win_amd64.whl`
- DGX Spark: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/xformers-0.0.35%2Bcu130.torch2.11-cp313-cp313-linux_aarch64.whl`

`flash`

- Linux x64: `https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.11/flash_attn-2.8.3%2Bcu12torch2.11cxx11abiTRUE-cp313-cp313-linux_x86_64.whl`
- Windows x64: `https://huggingface.co/ussoewwin/Flash-Attention-2_for_Windows/resolve/main/flash_attn-2.8.4%2Bcu130torch2.11.0cxx11abiTRUE-cp313-cp313-win_amd64.whl`
- DGX Spark: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/flash_attn-2.8.4%2Bcu130.torch2.11-cp313-cp313-linux_aarch64.whl`

## WebUI

Start:

```bash
qwen-edit-webui
```

Helper scripts:

- Windows: [run_webui.bat](E:\QwenImageEdit_lite\run_webui.bat)
- Linux / DGX Spark: [run_webui.sh](E:\QwenImageEdit_lite\run_webui.sh)

Features:

- `image1` required
- `image2` and `image3` optional
- transparent regions are composited onto white
- input images are resized to about 1 megapixel
- output size modes: `image1`, `image2`, `image3`, `custom`
- custom aspect ratio box is shown only for `custom`
- LoRA rows start empty
- `+ LoRA` adds more rows
- default LoRAs, steps, and cfg can be set in `config.ini`
- generated image is shown in the UI directly
- UI language switch: `Japanese / English`, default `Japanese`

## CLI

Example:

```bash
qwen-edit-lora ^
  --input images\input.png ^
  --prompt "make the jacket red" ^
  --lora example.safetensors ^
  --steps 4 ^
  --cfg 1.0 ^
  --output-dir outputs
```

Multiple LoRAs:

```bash
qwen-edit-lora ^
  --input images\input1.png images\input2.png ^
  --prompt "merge these references into one clean illustration" ^
  --lora style_a.safetensors style_b.safetensors ^
  --lora-scale 0.8 0.5 ^
  --steps 4 ^
  --cfg 1.0
```

## Benchmark

`benchmark/` ships scripts for measuring attention backend speed.

- [bench_attn_inference.py](E:\QwenImageEdit_lite\benchmark\bench_attn_inference.py): measures encode / sample / decode times for a single mode (`torch` / `sdpa` / `xformers` / `flash`).
- [bench_attn_compare.py](E:\QwenImageEdit_lite\benchmark\bench_attn_compare.py): runs the four modes in separate subprocesses and prints averages and a recommended mode.

Example (1 warmup + 3 measured runs averaged, using a preset):

```bash
.venv\Scripts\python.exe benchmark\bench_attn_compare.py ^
  --image path\to\input.png ^
  --preset TextErase ^
  --warmup-runs 1 ^
  --runs 3
```

## Notes

- Current implementation is focused on Qwen Image Edit only.
- Inference is based on bundled `vendor/comfyui`.
- Distribution should follow GPLv3 terms.
