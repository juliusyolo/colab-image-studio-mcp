"""Registry of mainstream open-source image generation & editing models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

IMAGE_MODELS: Dict[str, Dict[str, Any]] = {
    "flux-1-schnell": {
        "name": "FLUX.1-schnell (12B Fast, 4-Step)",
        "family": "flux1",
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "pipeline_class": "FluxPipeline",
        "modes": ["t2i", "i2i"],
        "gated": True,
        "license": "Apache-2.0 (HF gated repo)",
        "recommended_gpus": ["L4", "A100", "H100", "T4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 4,
        "default_guidance": 0.0,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "4-step Apache-2.0 FLUX.1 photorealistic T2I & I2I workhorse (requires HF license acceptance).",
    },
    "flux-1-dev": {
        "name": "FLUX.1-dev (12B Flagship Quality)",
        "family": "flux1",
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "pipeline_class": "FluxPipeline",
        "modes": ["t2i", "i2i"],
        "gated": True,
        "license": "FLUX.1 Non-Commercial",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 3.5,
        "default_max_seq_len": 512,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Gold-standard 12B guidance-distilled FLUX.1 model for high-detail typography & photorealism (requires HF token).",
    },
    "flux-1-kontext-dev": {
        "name": "FLUX.1-Kontext-dev (12B Instruction Image Editing)",
        "family": "flux_kontext",
        "repo_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "pipeline_class": "FluxKontextPipeline",
        "modes": ["i2i_edit"],
        "gated": True,
        "license": "FLUX.1 Non-Commercial",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 2.5,
        "default_max_seq_len": 512,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Character- and scene-consistent instruction-guided image editing & style transfer (pass `ref_image`).",
    },
    "flux-2-dev": {
        "name": "FLUX.2-dev (32B Next-Gen T2I & Multi-Ref Editing)",
        "family": "flux2",
        "repo_id": "black-forest-labs/FLUX.2-dev",
        "pipeline_class": "Flux2Pipeline",
        "modes": ["t2i", "i2i_edit", "multi_ref"],
        "gated": True,
        "license": "FLUX Non-Commercial",
        "recommended_gpus": ["H100", "A100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "32B next-generation rectified-flow DiT with Mistral 3 text encoder for T2I and multi-reference editing (auto pre-quantized 4-bit on L4/A100).",
    },
    "qwen-image": {
        "name": "Qwen-Image (20B Bilingual Text & Photorealism, Ungated)",
        "family": "qwen_image",
        "repo_id": "Qwen/Qwen-Image",
        "pipeline_class": "QwenImagePipeline",
        "modes": ["t2i"],
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1328,
        "default_height": 1328,
        "default_steps": 40,
        "default_guidance": 4.0,
        "default_true_cfg": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Alibaba 20B MMDiT excelling at dense Chinese & English typography, posters, and complex scenes (ungated Apache-2.0).",
    },
    "qwen-image-edit": {
        "name": "Qwen-Image-Edit (Bilingual Instruction Editing, Ungated)",
        "family": "qwen_image_edit",
        "repo_id": "Qwen/Qwen-Image-Edit",
        "pipeline_class": "QwenImageEditPipeline",
        "modes": ["i2i_edit"],
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 40,
        "default_guidance": 4.0,
        "default_true_cfg": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "SOTA Chinese & English instruction-based image & text editing (ungated Apache-2.0; pass `ref_image`).",
    },
    "z-image-turbo": {
        "name": "Z-Image-Turbo (6B Ultra-Fast Bilingual, Ungated)",
        "family": "z_image",
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "pipeline_class": "ZImagePipeline",
        "modes": ["t2i", "i2i", "inpaint"],
        "gated": False,
        "license": "Apache-2.0",
        "recommended_gpus": ["T4", "L4", "A100", "H100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 8,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Fast 6B distilled 8-step bilingual photorealism model that runs smoothly even on Colab T4 (ungated Apache-2.0).",
    },
    "sd-3.5-large": {
        "name": "Stable Diffusion 3.5 Large (8B MMDiT)",
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-large",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "gated": True,
        "license": "Stability AI Community License",
        "recommended_gpus": ["A100", "H100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.5,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "8B Multimodal Diffusion Transformer with triple text encoders for rich artistic versatility.",
    },
    "sd-3.5-large-turbo": {
        "name": "Stable Diffusion 3.5 Large Turbo (4-Step)",
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-large-turbo",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "gated": True,
        "license": "Stability AI Community License",
        "recommended_gpus": ["L4", "A100", "H100", "T4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 4,
        "default_guidance": 0.0,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Distilled 4-step Stable Diffusion 3.5 Large for ultra-fast high-aesthetic generation.",
    },
    "sd-3.5-medium": {
        "name": "Stable Diffusion 3.5 Medium (2.5B)",
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-medium",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "gated": True,
        "license": "Stability AI Community License",
        "recommended_gpus": ["T4", "L4", "A100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.5,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Compact 2.5B MMDiT model balanced for Colab T4 and L4 GPUs.",
    },
    "sdxl-base": {
        "name": "Stable Diffusion XL 1.0 Base (Ungated)",
        "family": "sdxl",
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline_class": "StableDiffusionXLPipeline",
        "modes": ["t2i", "i2i", "inpaint"],
        "gated": False,
        "license": "CreativeML OpenRAIL++",
        "recommended_gpus": ["T4", "L4", "A100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 30,
        "default_guidance": 7.0,
        "res_divisor": 8,
        "prefer_bf16": False,
        "summary": "Classic ungated SDXL workhorse with massive LoRA ecosystem, full T2I/I2I/inpainting & fast FP16 T4 speed.",
    },
    "hidream-i1-full": {
        "name": "HiDream-I1-Full (17B Sparse DiT, 50-Step Max Quality)",
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Full",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "gated": True,
        "license": "MIT (Llama 3.1 gated encoder)",
        "recommended_gpus": ["H100", "A100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 50,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Full 50-step 17B sparse DiT with quadruple CLIP+T5+Llama3.1 text encoders for highest compositional accuracy.",
    },
    "hidream-i1-dev": {
        "name": "HiDream-I1-Dev (17B Sparse DiT, 28-Step Distilled)",
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Dev",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "gated": True,
        "license": "MIT (Llama 3.1 gated encoder)",
        "recommended_gpus": ["H100", "A100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "28-step guidance-distilled 17B sparse DiT with quadruple CLIP+T5+Llama3.1 text encoders.",
    },
    "hidream-i1-fast": {
        "name": "HiDream-I1-Fast (17B 16-Step)",
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Fast",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "gated": True,
        "license": "MIT (Llama 3.1 gated encoder)",
        "recommended_gpus": ["H100", "A100", "L4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 16,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Fast 16-step distilled variant of HiDream-I1.",
    },
    "custom": {
        "name": "Custom Hugging Face Diffusers Image Model",
        "family": "diffusers_generic",
        "repo_id": "",
        "pipeline_class": "AutoPipeline",
        "modes": ["t2i", "i2i", "inpaint"],
        "gated": False,
        "license": "Model-specific",
        "recommended_gpus": ["A100", "L4", "T4", "H100"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "summary": "Load any Hugging Face Diffusers image repo via `model_id` (T2I, I2I, or Inpainting).",
    },
    "demo": {
        "name": "Zero-Weight Pipeline Smoke Test",
        "family": "demo",
        "repo_id": "builtin/demo",
        "pipeline_class": "Demo",
        "modes": ["t2i", "i2i"],
        "gated": False,
        "license": "MIT",
        "recommended_gpus": ["CPU", "T4"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 1,
        "default_guidance": 0.0,
        "res_divisor": 8,
        "prefer_bf16": False,
        "summary": "Instant 0-weight test image generator to verify Colab connectivity before downloading weights.",
    },
}

VALID_IMAGE_MODELS = tuple(IMAGE_MODELS.keys())
DEFAULT_IMAGE_MODEL = "z-image-turbo"

_ALIASES = {
    "flux": "flux-1-schnell",
    "flux-schnell": "flux-1-schnell",
    "flux1-schnell": "flux-1-schnell",
    "flux-dev": "flux-1-dev",
    "flux1-dev": "flux-1-dev",
    "flux-kontext": "flux-1-kontext-dev",
    "kontext": "flux-1-kontext-dev",
    "flux2": "flux-2-dev",
    "qwen": "qwen-image",
    "qwen-edit": "qwen-image-edit",
    "z-image": "z-image-turbo",
    "zimage": "z-image-turbo",
    "sd3.5": "sd-3.5-large",
    "sd35": "sd-3.5-large",
    "sdxl": "sdxl-base",
    "hidream": "hidream-i1-dev",
}

ASPECT_RATIO_PRESETS: Dict[str, Tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "3:2": (1216, 832),
    "2:3": (832, 1216),
    "21:9": (1536, 640),
}


def normalize_image_model(model: Optional[str]) -> str:
    if not model or not model.strip():
        return DEFAULT_IMAGE_MODEL
    key = model.strip().lower().replace("_", "-")
    key = _ALIASES.get(key, key)
    if key not in IMAGE_MODELS:
        raise ValueError(
            f"Unsupported image model '{model}'. Valid presets: {', '.join(VALID_IMAGE_MODELS)}."
        )
    return key


def snap_resolution(width: int, height: int, divisor: int = 16) -> Tuple[int, int]:
    min_dim = max(64, divisor * 4)
    w = max(min_dim, int(round(int(width) / divisor)) * divisor)
    h = max(min_dim, int(round(int(height) / divisor)) * divisor)
    return w, h


def resolve_image_dimensions(
    spec: Dict[str, Any],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
) -> Tuple[int, int]:
    div = int(spec.get("res_divisor", 16))
    if width is not None and height is not None:
        return snap_resolution(width, height, div)
    ar = (aspect_ratio or "").strip()
    if ar in ASPECT_RATIO_PRESETS:
        pw, ph = ASPECT_RATIO_PRESETS[ar]
        return snap_resolution(pw, ph, div)
    return snap_resolution(int(width or spec["default_width"]), int(height or spec["default_height"]), div)


def list_models_payload() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, spec in IMAGE_MODELS.items():
        row = {"id": key}
        row.update(spec)
        rows.append(row)
    return rows
