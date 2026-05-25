from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / "src")))

from qwen_image_edit_lite.backend import load_config, prepared_control_images, resolve_lora_selection
from qwen_image_edit_lite.comfy_bridge import (
    _configure_attention_args,
    _detect_comfy_root,
    _ensure_comfy_imports,
    _load_vae_from_path,
    _pil_to_comfy_tensor,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("torch", "flash", "xformers", "sdpa"))
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--diffusion-model", default=None)
    parser.add_argument("--text-encoder", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--cfg", type=float, default=None)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--preset", default="default")
    parser.add_argument("--skip-decode", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config = load_config(repo_root / "config.ini")
    config.attn_mode = args.mode
    if args.diffusion_model:
        config.diffusion_models_dir = Path(args.diffusion_model).expanduser().resolve()
    if args.text_encoder:
        config.text_encoders_dir = Path(args.text_encoder).expanduser().resolve()
    steps = args.steps if args.steps is not None else config.default_steps
    cfg = args.cfg if args.cfg is not None else config.default_cfg
    if args.preset not in config.presets:
        raise SystemExit(f"preset '{args.preset}' not found in config.ini")
    preset = config.presets[args.preset]
    prompt = args.prompt if args.prompt is not None else preset["prompt"]

    comfy_root = _detect_comfy_root(config)
    _configure_attention_args(comfy_root, config.attn_mode)
    imports = _ensure_comfy_imports(comfy_root)
    comfy_nodes = imports["comfy_nodes"]
    nodes_cfg = imports["nodes_cfg"]
    nodes_model_advanced = imports["nodes_model_advanced"]
    nodes_qwen = imports["nodes_qwen"]

    import comfy.sd
    import comfy.utils
    import PIL.Image

    setup_t0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(str(config.diffusion_models_dir), model_options={})
    for path, scale in preset["loras"]:
        resolved = resolve_lora_selection(path, config.loras_dir, config.project_root)
        lora_sd = comfy.utils.load_torch_file(str(resolved.resolve()), safe_load=True)
        model, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, float(scale), 0.0)
    model = nodes_model_advanced.ModelSamplingAuraFlow().patch_aura(model, config.default_flow_shift)[0]
    model = nodes_cfg.CFGNorm().execute(model, 1.0).result[0]

    clip_type = getattr(comfy.sd.CLIPType, "QWEN_IMAGE")
    clip = comfy.sd.load_clip(
        ckpt_paths=[str(config.text_encoders_dir)],
        embedding_directory=[],
        clip_type=clip_type,
        model_options={},
    )
    vae = _load_vae_from_path(config.vae_dir)

    with prepared_control_images([Path(args.image).resolve()]) as prepared:
        with PIL.Image.open(prepared[0]) as image:
            image1 = _pil_to_comfy_tensor(image)

    setup_dt = time.perf_counter() - setup_t0
    print(
        f"mode={args.mode} setup={setup_dt:.3f}s width={args.width} height={args.height} steps={steps} cfg={cfg} "
        f"dit={config.diffusion_models_dir.name} te={config.text_encoders_dir.name}"
    )

    encode_times: list[float] = []
    sample_times: list[float] = []
    decode_times: list[float] = []
    total_times: list[float] = []
    total_runs = args.warmup_runs + args.runs

    for index in range(total_runs):
        encode_t0 = time.perf_counter()
        positive = nodes_qwen.TextEncodeQwenImageEditPlus.execute(
            clip=clip,
            prompt=prompt,
            vae=vae,
            image1=image1,
            image2=None,
            image3=None,
        ).result[0]
        negative = nodes_qwen.TextEncodeQwenImageEditPlus.execute(
            clip=clip,
            prompt=args.negative_prompt,
            vae=vae,
            image1=image1,
            image2=None,
            image3=None,
        ).result[0]
        encode_dt = time.perf_counter() - encode_t0

        latent = comfy_nodes.EmptyLatentImage().generate(args.width, args.height, 1)[0]
        sample_t0 = time.perf_counter()
        sampled = comfy_nodes.common_ksampler(
            model,
            args.seed,
            steps,
            cfg,
            "euler",
            "simple",
            positive,
            negative,
            latent,
            denoise=1.0,
        )[0]
        sample_dt = time.perf_counter() - sample_t0
        label = "warmup" if index < args.warmup_runs else f"run={index - args.warmup_runs + 1}"

        if index >= args.warmup_runs:
            encode_times.append(encode_dt)
            sample_times.append(sample_dt)

        if not args.skip_decode:
            decode_t0 = time.perf_counter()
            decoded = vae.decode(sampled["samples"])
            decode_dt = time.perf_counter() - decode_t0
            total_dt = encode_dt + sample_dt + decode_dt
            if index >= args.warmup_runs:
                decode_times.append(decode_dt)
                total_times.append(total_dt)
            print(
                f"mode={args.mode} {label} encode={encode_dt:.3f}s sample={sample_dt:.3f}s decode={decode_dt:.3f}s total={total_dt:.3f}s shape={tuple(decoded.shape)}"
            )
        else:
            total_dt = encode_dt + sample_dt
            if index >= args.warmup_runs:
                total_times.append(total_dt)
            print(f"mode={args.mode} {label} encode={encode_dt:.3f}s sample={sample_dt:.3f}s total={total_dt:.3f}s")

    encode_avg = sum(encode_times) / len(encode_times)
    sample_avg = sum(sample_times) / len(sample_times)
    total_avg = sum(total_times) / len(total_times)
    if not args.skip_decode:
        decode_avg = sum(decode_times) / len(decode_times)
        print(
            f"mode={args.mode} avg_encode={encode_avg:.3f}s avg_sample={sample_avg:.3f}s avg_decode={decode_avg:.3f}s avg_total={total_avg:.3f}s runs={args.runs}"
        )
    else:
        print(f"mode={args.mode} avg_encode={encode_avg:.3f}s avg_sample={sample_avg:.3f}s avg_total={total_avg:.3f}s runs={args.runs}")


if __name__ == "__main__":
    main()
