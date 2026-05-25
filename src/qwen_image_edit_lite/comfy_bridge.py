from __future__ import annotations

import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


_COMFY_CACHE: dict[str, object] = {}
_ACTIVE_COMFY_ATTN_MODE: str | None = None
_SUPPORTED_ATTN_MODES = {"torch", "sdpa", "flash", "xformers"}
_XFORMERS_QWEN_PATCH_APPLIED = False


def _detect_comfy_root(config) -> Path:
    candidate = (config.project_root / "vendor" / "comfyui").resolve()
    if (candidate / "nodes.py").exists() and (candidate / "comfy").exists():
        return candidate
    raise FileNotFoundError(f"Bundled ComfyUI runtime not found: {candidate}")


def _ensure_comfy_imports(comfy_root: Path):
    comfy_root_str = str(comfy_root)
    if comfy_root_str not in sys.path:
        sys.path.insert(0, comfy_root_str)

    import comfy.sd  # noqa: F401
    import comfy.utils  # noqa: F401
    import nodes as comfy_nodes
    from comfy.cli_args import args as comfy_args
    from comfy_extras import nodes_cfg, nodes_model_advanced, nodes_qwen, nodes_sd3

    return {
        "comfy_nodes": comfy_nodes,
        "comfy_args": comfy_args,
        "nodes_cfg": nodes_cfg,
        "nodes_model_advanced": nodes_model_advanced,
        "nodes_qwen": nodes_qwen,
        "nodes_sd3": nodes_sd3,
    }


def _normalize_xformers_mask(mask: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor | None:
    if mask.ndim == 4:
        if mask.shape[1] == 1 and mask.shape[2] == 1:
            mask = mask[:, 0, 0, :]
        else:
            return None
    elif mask.ndim == 3:
        if mask.shape[1] == 1:
            mask = mask[:, 0, :]
        else:
            return None
    elif mask.ndim != 2:
        return None

    if mask.shape[0] != batch_size or mask.shape[-1] != seq_len:
        return None

    if mask.dtype == torch.bool:
        return mask
    return mask >= 0


def _compact_qwen_masked_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    mask: torch.Tensor,
    skip_reshape: bool,
):
    batch_size, q_bshd, k_bshd, v_bshd, num_heads, dim_head = _reshape_attention_to_bshd(q, k, v, heads, skip_reshape)
    if q_bshd.shape[1] != k_bshd.shape[1]:
        return None

    valid_mask = _normalize_xformers_mask(mask, batch_size, q_bshd.shape[1])
    if valid_mask is None:
        return None

    return q_bshd, k_bshd, v_bshd, valid_mask, num_heads, dim_head


def _reshape_attention_to_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    skip_reshape: bool,
):
    batch_size = q.shape[0]
    if skip_reshape:
        num_heads = q.shape[1]
        dim_head = q.shape[-1]
        q_bshd, k_bshd, v_bshd = [tensor.permute(0, 2, 1, 3) for tensor in (q, k, v)]
    else:
        dim_head = q.shape[-1] // heads
        num_heads = heads
        q_bshd, k_bshd, v_bshd = [tensor.reshape(batch_size, -1, heads, dim_head) for tensor in (q, k, v)]
    return batch_size, q_bshd, k_bshd, v_bshd, num_heads, dim_head


def _apply_xformers_qwen_patch() -> None:
    global _XFORMERS_QWEN_PATCH_APPLIED
    if _XFORMERS_QWEN_PATCH_APPLIED:
        return

    import comfy.ldm.modules.attention as comfy_attention
    import comfy.ldm.qwen_image.model as qwen_image_model

    original_attention_xformers = comfy_attention.attention_xformers
    xops = comfy_attention.xformers.ops

    @comfy_attention.wrap_attn
    def attention_xformers_compacted(
        q,
        k,
        v,
        heads,
        mask=None,
        attn_precision=None,
        skip_reshape=False,
        skip_output_reshape=False,
        **kwargs,
    ):
        if mask is None:
            return original_attention_xformers(
                q,
                k,
                v,
                heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )

        compacted = _compact_qwen_masked_qkv(q, k, v, heads, mask, skip_reshape)
        if compacted is None:
            return original_attention_xformers(
                q,
                k,
                v,
                heads,
                mask=mask,
                attn_precision=attn_precision,
                skip_reshape=skip_reshape,
                skip_output_reshape=skip_output_reshape,
                **kwargs,
            )
        q_bshd, k_bshd, v_bshd, valid_mask, num_heads, dim_head = compacted
        batch_size = q_bshd.shape[0]

        compacted_out = torch.zeros_like(q_bshd)
        for batch_index in range(batch_size):
            valid_indices = torch.nonzero(valid_mask[batch_index], as_tuple=False).flatten()
            if valid_indices.numel() == 0:
                continue

            q_i = q_bshd[batch_index : batch_index + 1].index_select(1, valid_indices)
            k_i = k_bshd[batch_index : batch_index + 1].index_select(1, valid_indices)
            v_i = v_bshd[batch_index : batch_index + 1].index_select(1, valid_indices)
            out_i = xops.memory_efficient_attention(q_i, k_i, v_i)
            compacted_out[batch_index : batch_index + 1].index_copy_(1, valid_indices, out_i)

        if skip_output_reshape:
            return compacted_out.permute(0, 2, 1, 3)
        return compacted_out.reshape(batch_size, -1, num_heads * dim_head)

    comfy_attention.attention_xformers = attention_xformers_compacted
    comfy_attention.optimized_attention = attention_xformers_compacted
    comfy_attention.optimized_attention_masked = attention_xformers_compacted
    comfy_attention.REGISTERED_ATTENTION_FUNCTIONS["xformers"] = attention_xformers_compacted
    qwen_image_model.optimized_attention_masked = attention_xformers_compacted
    _XFORMERS_QWEN_PATCH_APPLIED = True


def _normalize_attn_mode(raw_attn_mode: str | None) -> str:
    attn_mode = (raw_attn_mode or "torch").strip().lower()
    if attn_mode not in _SUPPORTED_ATTN_MODES:
        supported = ", ".join(sorted(_SUPPORTED_ATTN_MODES))
        raise ValueError(f"Unsupported attn_mode '{raw_attn_mode}'. Supported values: {supported}.")
    return attn_mode


def _require_module(module_name: str, attn_mode: str) -> None:
    if importlib.util.find_spec(module_name) is not None:
        return

    python_tag = f"{sys.version_info.major}.{sys.version_info.minor}"
    raise RuntimeError(
        f"attn_mode='{attn_mode}' requires the '{module_name}' package, but it is not installed in the current "
        f"environment (Python {python_tag})."
    )


def _configure_attention_args(comfy_root: Path, attn_mode: str):
    global _ACTIVE_COMFY_ATTN_MODE

    normalized_mode = _normalize_attn_mode(attn_mode)
    if _ACTIVE_COMFY_ATTN_MODE is not None and _ACTIVE_COMFY_ATTN_MODE != normalized_mode:
        raise RuntimeError(
            f"attn_mode is already initialized as '{_ACTIVE_COMFY_ATTN_MODE}'. "
            f"Restart the process to switch to '{normalized_mode}'."
        )

    if normalized_mode == "xformers":
        _require_module("xformers", normalized_mode)
    elif normalized_mode == "flash":
        _require_module("flash_attn", normalized_mode)

    if normalized_mode == "flash" and not os.environ.get("TRITON_CACHE_DIR"):
        cache_dir = (comfy_root.parent.parent / ".triton-cache").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(cache_dir)

    comfy_root_str = str(comfy_root)
    if comfy_root_str not in sys.path:
        sys.path.insert(0, comfy_root_str)

    original_argv = sys.argv[:]
    try:
        # ComfyUI parses args at import time, so seed argv before importing it.
        sys.argv = [original_argv[0]]
        from comfy.cli_args import args as comfy_args
    finally:
        sys.argv = original_argv

    comfy_args.use_split_cross_attention = False
    comfy_args.use_quad_cross_attention = False
    comfy_args.use_pytorch_cross_attention = False
    comfy_args.use_sage_attention = False
    comfy_args.use_flash_attention = False
    comfy_args.disable_xformers = False
    comfy_args.force_upcast_attention = False
    comfy_args.dont_upcast_attention = False

    if normalized_mode in {"torch", "sdpa"}:
        comfy_args.use_pytorch_cross_attention = True
        comfy_args.disable_xformers = True
    elif normalized_mode == "flash":
        comfy_args.use_flash_attention = True
        comfy_args.disable_xformers = True
    elif normalized_mode == "xformers":
        comfy_args.disable_xformers = False

    _ACTIVE_COMFY_ATTN_MODE = normalized_mode


def _pil_to_comfy_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    data = torch.from_numpy(np.array(image)).float() / 255.0
    return data.unsqueeze(0)


def _load_vae_from_path(vae_path: Path):
    import comfy.sd
    import comfy.utils

    sd, metadata = comfy.utils.load_torch_file(str(vae_path), return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


def _resolve_model_path(raw_path: Path, default_name: str, fallback_prefixes: tuple[str, ...] = ()) -> Path:
    if raw_path.is_file():
        return raw_path.resolve()

    default_path = (raw_path / default_name).resolve()
    if default_path.exists():
        return default_path

    candidates = []
    for prefix in fallback_prefixes:
        candidates.extend(sorted(raw_path.glob(f"{prefix}*.gguf")))
        candidates.extend(sorted(raw_path.glob(f"{prefix}*.safetensors")))
    if candidates:
        return candidates[0].resolve()

    return default_path


def _load_unet_model(dit_path: Path):
    import comfy.sd

    if dit_path.suffix.lower() == ".gguf":
        from qwen_image_edit_lite.gguf_support import load_gguf_unet

        return load_gguf_unet(str(dit_path))
    return comfy.sd.load_diffusion_model(str(dit_path), model_options={})


def _load_clip_model(te_paths: list[Path], clip_type, config):
    import comfy.sd

    clip_options = {}
    if config.text_encoder_cpu:
        cpu_device = torch.device("cpu")
        clip_options["load_device"] = cpu_device
        clip_options["offload_device"] = cpu_device
        clip_options["initial_device"] = cpu_device

    if any(path.suffix.lower() == ".gguf" for path in te_paths):
        from qwen_image_edit_lite.gguf_support import load_gguf_clip

        return load_gguf_clip(
            [str(path) for path in te_paths],
            clip_type=clip_type,
            model_options=clip_options,
            embedding_directory=[],
        )

    return comfy.sd.load_clip(
        ckpt_paths=[str(path) for path in te_paths],
        embedding_directory=[],
        clip_type=clip_type,
        model_options=clip_options,
    )


def _build_lora_signature(request) -> tuple[tuple[str, float, float], ...]:
    signature = []
    for path, scale in zip(request.lora_paths, request.lora_scales):
        resolved = Path(path).resolve()
        stat = resolved.stat()
        signature.append((str(resolved), float(scale), float(stat.st_mtime)))
    return tuple(signature)


def run_comfyui_qwen_edit(config, request) -> Image.Image:
    comfy_root = _detect_comfy_root(config)
    _configure_attention_args(comfy_root, config.attn_mode)
    imports = _ensure_comfy_imports(comfy_root)
    if _ACTIVE_COMFY_ATTN_MODE == "xformers":
        _apply_xformers_qwen_patch()
    comfy_nodes = imports["comfy_nodes"]
    nodes_cfg = imports["nodes_cfg"]
    nodes_model_advanced = imports["nodes_model_advanced"]
    nodes_qwen = imports["nodes_qwen"]
    nodes_sd3 = imports["nodes_sd3"]

    dit_path = _resolve_model_path(
        Path(config.diffusion_models_dir),
        "qwen_image_edit_2511_bf16.safetensors",
        ("qwen_image_edit_2511", "qwen-image-edit-2511"),
    )
    vae_path = _resolve_model_path(Path(config.vae_dir), "qwen_image_vae.safetensors", ("qwen_image_vae",))
    te_path = _resolve_model_path(
        Path(config.text_encoders_dir),
        "qwen_2.5_vl_7b.safetensors",
        ("qwen_2.5_vl_7b", "qwen-2.5-vl-7b", "qwen25_vl_7b"),
    )
    te_paths = [te_path]

    cache_key = f"{dit_path}|{vae_path}|{'|'.join(str(path) for path in te_paths)}|{config.text_encoder_cpu}"
    cached = _COMFY_CACHE.get(cache_key)
    if cached is None:
        import comfy.sd

        clip_type = getattr(comfy.sd.CLIPType, "QWEN_IMAGE")
        model = _load_unet_model(dit_path)
        clip = _load_clip_model(te_paths, clip_type, config)
        vae = _load_vae_from_path(vae_path)
        cached = {
            "model": model,
            "clip": clip,
            "vae": vae,
            "patched_models": {},
        }
        _COMFY_CACHE[cache_key] = cached

    base_model = cached["model"]
    clip = cached["clip"]
    vae = cached["vae"]
    flow_shift = request.flow_shift if request.flow_shift is not None else config.default_flow_shift
    lora_signature = _build_lora_signature(request)
    patched_key = (lora_signature, float(flow_shift))
    patched_models = cached["patched_models"]

    model = patched_models.get(patched_key)
    if model is None:
        model = base_model
        for lora_path, scale in zip(request.lora_paths, request.lora_scales):
            import comfy.sd
            import comfy.utils

            lora_sd = comfy.utils.load_torch_file(str(Path(lora_path).resolve()), safe_load=True)
            model, _ = comfy.sd.load_lora_for_models(model, None, lora_sd, float(scale), 0.0)

        model = nodes_model_advanced.ModelSamplingAuraFlow().patch_aura(model, flow_shift)[0]
        model = nodes_cfg.CFGNorm().execute(model, 1.0).result[0]
        patched_models[patched_key] = model

    control_tensors = []
    for path in request.control_images:
        with Image.open(path) as image:
            control_tensors.append(_pil_to_comfy_tensor(image))
    image1 = control_tensors[0] if len(control_tensors) > 0 else None
    image2 = control_tensors[1] if len(control_tensors) > 1 else None
    image3 = control_tensors[2] if len(control_tensors) > 2 else None

    positive = nodes_qwen.TextEncodeQwenImageEditPlus.execute(
        clip=clip,
        prompt=request.prompt or "",
        vae=vae,
        image1=image1,
        image2=image2,
        image3=image3,
    ).result[0]
    negative = nodes_qwen.TextEncodeQwenImageEditPlus.execute(
        clip=clip,
        prompt=request.negative_prompt or "",
        vae=vae,
        image1=image1,
        image2=image2,
        image3=image3,
    ).result[0]

    latent = nodes_sd3.EmptySD3LatentImage().generate(request.width, request.height, 1).result[0]
    seed_value = int(request.seed) if request.seed is not None else random.randint(0, 2**63 - 1)
    sampled = comfy_nodes.common_ksampler(
        model,
        seed_value,
        int(request.steps),
        float(request.cfg),
        "euler",
        "simple",
        positive,
        negative,
        latent,
        denoise=1.0,
    )[0]
    decoded = vae.decode(sampled["samples"])
    if len(decoded.shape) == 5:
        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
    image = decoded[0].clamp(0, 1).mul(255).byte().cpu().numpy()
    return Image.fromarray(image, mode="RGB")
