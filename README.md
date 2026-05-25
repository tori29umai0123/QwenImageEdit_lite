# Qwen Image Edit Lite

[日本語](E:\QwenImageEdit_lite\README.md) | [English](E:\QwenImageEdit_lite\README.en.md)

`Qwen-Image-Edit-2511` 用のシンプルな Gradio WebUI / CLI です。

このリポジトリは `musubi-tuner` を使いません。  
推論は、`vendor/comfyui` に同梱したランタイムコードで動作します。

## ライセンス

このリポジトリは `GPLv3` 扱いとして運用してください。

理由:

- ComfyUI のランタイムコードをこのリポジトリ内に複製して配布しているため
- 実行ランタイムが同梱の `vendor/comfyui` に固定されているため
- ローカルの `C:\ComfyUI` を推論時に使わないため

ライセンス関連ファイル:

- [LICENSE](E:\QwenImageEdit_lite\LICENSE)
- [THIRD_PARTY_NOTICES.md](E:\QwenImageEdit_lite\THIRD_PARTY_NOTICES.md)

## 同梱コード

コピー元:

- `C:\ComfyUI`

同梱先:

- [vendor/comfyui](E:\QwenImageEdit_lite\vendor\comfyui)

主な同梱対象:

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

## 対応環境

- Windows x64
- Linux x64
- DGX Spark

CUDA ターゲット: `13.0`

## インストール

```bash
uv venv .venv --python 3.13
uv sync --extra cu130
```

補助スクリプト:

- Windows: [install.bat](E:\QwenImageEdit_lite\install.bat)
- Linux / DGX Spark: [install.sh](E:\QwenImageEdit_lite\install.sh)

補助スクリプトは、対象プラットフォーム向けの互換ホイールがある場合に追加の attention backend も入れます。

## config.ini

`config.ini` はモデルパスと既定値だけを定義します。  
ランタイム本体は常に同梱の `vendor/comfyui` を使います。

例:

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

注意:

- `diffusion_models`、`vae`、`text_encoders` には、ディレクトリまたは直接の `.safetensors` / `.gguf` パスを指定できます。
- Qwen Image Edit の GGUF は diffusion model と text encoder に対応しています。text encoder を GGUF にする場合は、対応する `mmproj` GGUF を同じディレクトリに置いてください。
- 絶対パス、相対パス、日本語パスに対応しています。
- `attn_mode` は `torch`、`sdpa`、`flash`、`xformers` をサポートします。
- `attn_mode = xformers` のときは、Qwen Image Edit の mask 付き attention を musubi-tuner と同じ方針で compact してから実行します。
- 追加の attention backend は、使用中の Python バージョンとプラットフォームに一致するホイールが必要です。例えば `cp311` ホイールは Python 3.12 環境には入りません。

## Attention Backend

`torch` と `sdpa` は、`uv sync --extra cu130` で入る PyTorch ランタイムをそのまま使います。

`xformers`

- Linux x64: `https://download.pytorch.org/whl/cu130` + `xformers==0.0.35`
- Windows x64: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/xformers-0.0.35%2Bcu130.torch2.11-cp313-cp313-win_amd64.whl`
- DGX Spark: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/xformers-0.0.35%2Bcu130.torch2.11-cp313-cp313-linux_aarch64.whl`

`flash`

- Linux x64: `https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.11/flash_attn-2.8.3%2Bcu12torch2.11cxx11abiTRUE-cp313-cp313-linux_x86_64.whl`
- Windows x64: `https://huggingface.co/ussoewwin/Flash-Attention-2_for_Windows/resolve/main/flash_attn-2.8.4%2Bcu130torch2.11.0cxx11abiTRUE-cp313-cp313-win_amd64.whl`
- DGX Spark: `https://huggingface.co/datasets/tori29umai/PrecompiledWheels/resolve/main/flash_attn-2.8.4%2Bcu130.torch2.11-cp313-cp313-linux_aarch64.whl`

## WebUI

起動:

```bash
qwen-edit-webui
```

補助スクリプト:

- Windows: [run_webui.bat](E:\QwenImageEdit_lite\run_webui.bat)
- Linux / DGX Spark: [run_webui.sh](E:\QwenImageEdit_lite\run_webui.sh)

機能:

- `image1` は必須
- `image2` と `image3` は任意
- 透過領域は白背景に合成
- 入力画像は約 1 メガピクセルにリサイズ
- 出力サイズモードは `image1`、`image2`、`image3`、`custom`
- `custom` のときだけカスタムアスペクト比入力欄を表示
- LoRA 行は空で開始
- `+ LoRA` で行を追加
- 既定の LoRA、steps、cfg は `config.ini` で設定可能
- 生成画像は UI に直接表示
- UI 言語切り替え: `Japanese / English`、既定は `Japanese`

## CLI

例:

```bash
qwen-edit-lora ^
  --input images\input.png ^
  --prompt "make the jacket red" ^
  --lora example.safetensors ^
  --steps 4 ^
  --cfg 1.0 ^
  --output-dir outputs
```

複数 LoRA:

```bash
qwen-edit-lora ^
  --input images\input1.png images\input2.png ^
  --prompt "merge these references into one clean illustration" ^
  --lora style_a.safetensors style_b.safetensors ^
  --lora-scale 0.8 0.5 ^
  --steps 4 ^
  --cfg 1.0
```

## ベンチマーク

`benchmark/` には attention backend の速度比較スクリプトを同梱しています。

- [bench_attn_inference.py](E:\QwenImageEdit_lite\benchmark\bench_attn_inference.py): 単一モード (`torch` / `sdpa` / `xformers` / `flash`) の encode / sample / decode 時間を計測
- [bench_attn_compare.py](E:\QwenImageEdit_lite\benchmark\bench_attn_compare.py): 上記を 4 モード分まとめて別プロセスで実行し、平均時間と推奨モードを表示

実行例（preset の設定で 1 ウォームアップ + 3 計測の平均）:

```bash
.venv\Scripts\python.exe benchmark\bench_attn_compare.py ^
  --image path\to\input.png ^
  --preset TextErase ^
  --warmup-runs 1 ^
  --runs 3
```

## メモ

- 現状の実装は Qwen Image Edit 専用です。
- 推論は同梱の `vendor/comfyui` ベースです。
- 配布は GPLv3 に従って扱ってください。
