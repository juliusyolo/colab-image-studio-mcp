"""Remote multi-model image worker executed inside a persistent Google Colab kernel.

Supports mainstream open-source image generation & editing models:
  - FLUX family (`flux-1-schnell`, `flux-1-dev`, `flux-1-kontext-dev`, `flux-2-dev`, `flux-2-klein-4b`)
  - Qwen-Image family (`qwen-image`, `qwen-image-edit`)
  - Z-Image (`z-image-turbo`)
  - Stable Diffusion 3.5 (`sd-3.5-large`, `sd-3.5-large-turbo`, `sd-3.5-medium`)
  - Stable Diffusion XL (`sdxl-base`)
  - HiDream-I1 (`hidream-i1-full`, `hidream-i1-dev`, `hidream-i1-fast`)
  - Any custom Hugging Face Diffusers image repo (`custom` + `model_id`)
  - Built-in zero-weight smoke test (`demo`)
"""

from __future__ import annotations

import builtins
import gc
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_IMAGE_STUDIO_RESULT_JSON__:"
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

DIFFUSERS_IMAGE_PIP_DEPS = [
    "diffusers>=0.34.0",
    "transformers>=4.49.0",
    "accelerate>=1.0.0",
    "huggingface_hub>=0.30.0",
    "hf_xet>=1.0.0",
    "safetensors>=0.4.5",
    "sentencepiece>=0.2.0",
    "protobuf>=7.36.1",
    "peft>=0.14.0",
    "pillow>=10.0.0",
    "einops>=0.8.0",
]

# Self-contained preset metadata mirror (worker.py runs standalone inside Colab VM)
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "flux-1-schnell": {
        "family": "flux1",
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "pipeline_class": "FluxPipeline",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 4,
        "default_guidance": 0.0,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "flux-1-dev": {
        "family": "flux1",
        "repo_id": "black-forest-labs/FLUX.1-dev",
        "pipeline_class": "FluxPipeline",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 3.5,
        "default_max_seq_len": 512,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "flux-1-kontext-dev": {
        "family": "flux_kontext",
        "repo_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "pipeline_class": "FluxKontextPipeline",
        "modes": ["i2i_edit"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 2.5,
        "default_max_seq_len": 512,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "flux-2-dev": {
        "family": "flux2",
        "repo_id": "black-forest-labs/FLUX.2-dev",
        "repo_id_bnb_4bit": "diffusers/FLUX.2-dev-bnb-4bit",
        "pipeline_class": "Flux2Pipeline",
        "modes": ["t2i", "i2i_edit", "multi_ref"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "flux-2-klein-4b": {
        "family": "flux2_klein",
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
        "pipeline_class": "Flux2KleinPipeline",
        "modes": ["t2i", "i2i_edit", "multi_ref"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 4,
        "default_guidance": 1.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "light",
    },
    "qwen-image": {
        "family": "qwen_image",
        "repo_id": "Qwen/Qwen-Image",
        "pipeline_class": "QwenImagePipeline",
        "modes": ["t2i"],
        "default_width": 1328,
        "default_height": 1328,
        "default_steps": 40,
        "default_guidance": 4.0,
        "default_true_cfg": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "qwen-image-edit": {
        "family": "qwen_image_edit",
        "repo_id": "Qwen/Qwen-Image-Edit",
        "pipeline_class": "QwenImageEditPipeline",
        "modes": ["i2i_edit"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 40,
        "default_guidance": 4.0,
        "default_true_cfg": 4.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "z-image-turbo": {
        "family": "z_image",
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "pipeline_class": "ZImagePipeline",
        "modes": ["t2i", "i2i", "inpaint"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 8,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "light",
    },
    "sd-3.5-large": {
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-large",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.5,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "sd-3.5-large-turbo": {
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-large-turbo",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 4,
        "default_guidance": 0.0,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "sd-3.5-medium": {
        "family": "sd35",
        "repo_id": "stabilityai/stable-diffusion-3.5-medium",
        "pipeline_class": "StableDiffusion3Pipeline",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 4.5,
        "default_max_seq_len": 256,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "light",
    },
    "sdxl-base": {
        "family": "sdxl",
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline_class": "StableDiffusionXLPipeline",
        "modes": ["t2i", "i2i", "inpaint"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 30,
        "default_guidance": 7.0,
        "res_divisor": 8,
        "prefer_bf16": False,
        "size_tier": "light",
    },
    "hidream-i1-full": {
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Full",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 50,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "hidream-i1-dev": {
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Dev",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "hidream-i1-fast": {
        "family": "hidream",
        "repo_id": "HiDream-ai/HiDream-I1-Fast",
        "pipeline_class": "HiDreamImagePipeline",
        "modes": ["t2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 16,
        "default_guidance": 0.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "heavy",
    },
    "custom": {
        "family": "diffusers_generic",
        "repo_id": "",
        "pipeline_class": "AutoPipelineForText2Image",
        "modes": ["t2i", "i2i", "inpaint"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 28,
        "default_guidance": 5.0,
        "res_divisor": 16,
        "prefer_bf16": True,
        "size_tier": "medium",
    },
    "demo": {
        "family": "demo",
        "repo_id": "builtin/demo",
        "pipeline_class": "Demo",
        "modes": ["t2i", "i2i"],
        "default_width": 1024,
        "default_height": 1024,
        "default_steps": 1,
        "default_guidance": 0.0,
        "res_divisor": 8,
        "prefer_bf16": False,
        "size_tier": "light",
    },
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


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_image_studio_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_image_studio_cache__", cache)
    return cache


def clear_model_cache() -> None:
    cache = _get_cache()
    cache.clear()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_cmd(cmd: List[str], *, env: Optional[Dict[str, str]] = None) -> None:
    print(f"[image-worker] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def _pip_install(packages: List[str]) -> None:
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--system", "--quiet"] + packages
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade"] + packages
    _run_cmd(cmd)


def _purge_modules(prefixes: Tuple[str, ...]) -> None:
    """Drop previously imported packages so newly installed/upgraded wheels take effect in-process."""
    for mod_name in list(sys.modules.keys()):
        if any(mod_name == p or mod_name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()


def _ensure_diffusers_deps(*, need_bnb: bool = False, required_class: Optional[str] = None) -> None:
    state = getattr(builtins, "__colab_image_deps_state__", None)
    if state is None:
        state = {"base": False, "bnb": False, "git_diffusers": False}
        setattr(builtins, "__colab_image_deps_state__", state)

    if not state["base"]:
        missing = any(
            importlib.util.find_spec(pkg) is None
            for pkg in ("accelerate", "diffusers", "peft", "PIL", "safetensors", "transformers", "sentencepiece", "google.protobuf")
        )
        if not missing:
            try:
                pb_parts = tuple(int("".join(c for c in p if c.isdigit()) or "0") for p in importlib.metadata.version("protobuf").split(".")[:3])
                if pb_parts < (7, 36, 1):
                    missing = True
            except Exception:
                pass
        if missing:
            _pip_install(DIFFUSERS_IMAGE_PIP_DEPS)
            _purge_modules(("diffusers", "transformers", "huggingface_hub", "accelerate", "peft", "google.protobuf", "sentencepiece"))
        state["base"] = True

    if need_bnb and not state["bnb"]:
        if importlib.util.find_spec("bitsandbytes") is None:
            _pip_install(["bitsandbytes>=0.45.0"])
            _purge_modules(("bitsandbytes", "diffusers", "transformers"))
        state["bnb"] = True

    if required_class and required_class not in {"AutoPipeline", "AutoPipelineForText2Image", "Demo"}:
        import diffusers  # type: ignore

        if not hasattr(diffusers, required_class) and not state["git_diffusers"]:
            print(
                f"[image-worker] `{required_class}` not in installed diffusers; upgrading diffusers from GitHub main...",
                flush=True,
            )
            _pip_install(["git+https://github.com/huggingface/diffusers.git", "transformers>=4.51.0"])
            _purge_modules(("diffusers", "transformers"))
            import diffusers  # type: ignore  # noqa: F401
            state["git_diffusers"] = True


def probe_runtime() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cwd": os.getcwd(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_cc": None,
        "bf16_supported": False,
        "system_ram_gb": None,
        "disk_free_gb": None,
        "cached_models": list(_get_cache().keys()),
    }
    try:
        du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
        info["disk_free_gb"] = round(du.free / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["system_ram_gb"] = round(kb / (1024**2), 2)
                    break
    except Exception:
        pass
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["gpu_cc"] = f"{props.major}.{props.minor}"
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception:
        pass
    return info


def _snap_res(width: int, height: int, divisor: int) -> Tuple[int, int]:
    min_dim = max(64, divisor * 4)
    w = max(min_dim, int(round(int(width) / divisor)) * divisor)
    h = max(min_dim, int(round(int(height) / divisor)) * divisor)
    return w, h


def _resolve_dimensions(
    spec: Dict[str, Any], params: Dict[str, Any], ref_size: Optional[Tuple[int, int]] = None
) -> Tuple[int, int]:
    div = int(spec.get("res_divisor", 16))
    w_raw = params.get("width")
    h_raw = params.get("height")
    if w_raw is not None and h_raw is not None:
        return _snap_res(int(w_raw), int(h_raw), div)
    ar = str(params.get("aspect_ratio") or "").strip()
    if ar in ASPECT_RATIO_PRESETS:
        pw, ph = ASPECT_RATIO_PRESETS[ar]
        return _snap_res(pw, ph, div)
    if ref_size is not None and w_raw is None and h_raw is None:
        # Preserve reference image aspect ratio near default megapixel budget
        rw, rh = ref_size
        target_area = int(spec["default_width"]) * int(spec["default_height"])
        scale = (target_area / max(1, rw * rh)) ** 0.5
        return _snap_res(int(round(rw * scale)), int(round(rh * scale)), div)
    return _snap_res(int(w_raw or spec["default_width"]), int(h_raw or spec["default_height"]), div)


def _resolve_dtype(spec: Dict[str, Any], dtype_arg: str, rt: Dict[str, Any]):
    import torch  # type: ignore

    choice = (dtype_arg or "auto").strip().lower()
    if choice == "bfloat16":
        return torch.bfloat16, "bfloat16"
    if choice == "float16":
        return torch.float16, "float16"
    if not rt.get("cuda_available"):
        return torch.float32, "float32"
    if spec.get("prefer_bf16", True) and rt.get("bf16_supported"):
        return torch.bfloat16, "bfloat16"
    return torch.float16, "float16"


def _resolve_offload(spec: Dict[str, Any], offload_arg: str, rt: Dict[str, Any], quant: str = "none") -> str:
    choice = (offload_arg or "auto").strip().lower()
    if choice in {"none", "model_cpu", "sequential_cpu"}:
        return choice
    if not rt.get("cuda_available"):
        return "none"
    vram = float(rt.get("gpu_vram_gb") or 16.0)
    tier = spec.get("size_tier", "medium")
    if quant in {"bnb-4bit", "bnb-8bit"}:
        return "none" if vram >= 75.0 else "model_cpu"
    if tier == "heavy":
        if vram >= 75.0:
            return "none"
        if vram >= 36.0:
            return "model_cpu"
        return "sequential_cpu"
    if tier == "medium":
        if vram >= 36.0:
            return "none"
        if vram >= 18.0:
            return "model_cpu"
        return "sequential_cpu"
    if vram >= 18.0:
        return "none"
    return "model_cpu"


def _apply_scheduler(pipe: Any, scheduler_name: str, flow_shift: Optional[float]) -> Optional[str]:
    import diffusers  # type: ignore

    sched = (scheduler_name or "auto").strip().lower()
    if sched == "auto" and flow_shift is None:
        return getattr(getattr(pipe, "scheduler", None), "__class__", type(None)).__name__

    if sched == "auto" and flow_shift is not None:
        if hasattr(pipe, "scheduler") and hasattr(pipe.scheduler, "config"):
            cfg = dict(pipe.scheduler.config)
            if "shift" in cfg:
                cfg["shift"] = float(flow_shift)
                pipe.scheduler = pipe.scheduler.__class__.from_config(cfg)
            elif "flow_shift" in cfg:
                cfg["flow_shift"] = float(flow_shift)
                pipe.scheduler = pipe.scheduler.__class__.from_config(cfg)
        return pipe.scheduler.__class__.__name__

    mapping = {
        "euler": ("EulerDiscreteScheduler", {}),
        "euler_a": ("EulerAncestralDiscreteScheduler", {}),
        "dpmpp_2m": ("DPMSolverMultistepScheduler", {}),
        "dpmpp_2m_karras": ("DPMSolverMultistepScheduler", {"use_karras_sigmas": True}),
        "flow_match_euler": ("FlowMatchEulerDiscreteScheduler", {}),
        "ddim": ("DDIMScheduler", {}),
        "unipc": ("UniPCMultistepScheduler", {}),
    }
    if sched not in mapping:
        raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Valid: auto, {', '.join(mapping)}.")
    cls_name, extra_cfg = mapping[sched]
    cls = getattr(diffusers, cls_name)
    kw = dict(extra_cfg)
    if flow_shift is not None:
        if cls_name == "FlowMatchEulerDiscreteScheduler":
            kw["shift"] = float(flow_shift)
        elif cls_name == "UniPCMultistepScheduler":
            kw["flow_shift"] = float(flow_shift)
    pipe.scheduler = cls.from_config(pipe.scheduler.config, **kw)
    return cls_name


def _write_minimal_png(path: Path, width: int, height: int, seed: int) -> None:
    """Zero-dependency pure-Python PNG writer for `demo` mode if Pillow isn't installed."""
    rng = random.Random(seed)
    c1 = (rng.randint(25, 110), rng.randint(40, 140), rng.randint(120, 230))
    c2 = (rng.randint(140, 240), rng.randint(60, 180), rng.randint(40, 150))
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0
        ty = y / max(1, height - 1)
        for x in range(width):
            tx = x / max(1, width - 1)
            r = int(c1[0] * (1 - tx) + c2[0] * tx) & 0xFF
            g = int(c1[1] * (1 - ty) + c2[1] * ty) & 0xFF
            b = int(c1[2] * (1 - 0.5 * (tx + ty)) + c2[2] * 0.5 * (tx + ty)) & 0xFF
            rows.extend((r, g, b))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _save_pil_image(img: Any, out_path: Path, output_format: str, jpeg_quality: int) -> None:
    fmt = output_format.lower()
    if fmt in {"jpg", "jpeg"}:
        img.convert("RGB").save(out_path, format="JPEG", quality=int(jpeg_quality), optimize=True)
    elif fmt == "webp":
        img.save(out_path, format="WEBP", quality=int(jpeg_quality))
    else:
        img.save(out_path, format="PNG")


def _build_batch_paths(base_output: Path, count: int, output_format: str) -> List[Path]:
    ext = ".jpg" if output_format.lower() in {"jpg", "jpeg"} else f".{output_format.lower()}"
    stem = base_output.stem
    parent = base_output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if count <= 1:
        return [parent / f"{stem}{ext}"]
    return [parent / f"{stem}_{i + 1:02d}{ext}" for i in range(count)]


def _run_demo(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    params = job.get("params") or {}
    spec = MODEL_SPECS["demo"]
    w, h = _resolve_dimensions(spec, params)
    num_images = max(1, min(4, int(params.get("num_images", 1))))
    seed = int(params.get("seed", 42))
    fmt = str(params.get("output_format") or "png").lower()
    quality = int(params.get("jpeg_quality", 95))
    paths = _build_batch_paths(Path(job["output_path"]), num_images, fmt)

    t0 = time.time()
    for i, out_p in enumerate(paths):
        cur_seed = seed + i
        try:
            from PIL import Image, ImageDraw  # type: ignore

            rng = random.Random(cur_seed)
            bg = (rng.randint(20, 80), rng.randint(30, 100), rng.randint(80, 180))
            img = Image.new("RGB", (w, h), bg)
            draw = ImageDraw.Draw(img)
            for k in range(8):
                x0 = rng.randint(0, w // 2)
                y0 = rng.randint(0, h // 2)
                x1 = rng.randint(w // 2, w)
                y1 = rng.randint(h // 2, h)
                col = (rng.randint(80, 245), rng.randint(80, 245), rng.randint(80, 245))
                draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
            draw.text((24, 24), f"Colab Image Studio DEMO #{i + 1} ({w}x{h}) seed={cur_seed}", fill=(255, 255, 255))
            draw.text((24, 52), str(job.get("prompt", ""))[:90], fill=(235, 235, 235))
            _save_pil_image(img, out_p, fmt, quality)
        except Exception:
            _write_minimal_png(out_p, min(w, 512), min(h, 512), cur_seed)

    return {
        "ok": True,
        "model": "demo",
        "output_path": str(paths[0]),
        "output_paths": [str(p) for p in paths],
        "cache_hit": True,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": {
            "mode": "demo",
            "width": w,
            "height": h,
            "num_images": num_images,
            "seed": seed,
            "output_format": fmt,
        },
    }


def _select_pipeline_class_name(spec: Dict[str, Any], mode: str) -> str:
    family = spec["family"]
    if mode == "inpaint":
        if family == "z_image":
            return "ZImageInpaintPipeline"
        return "AutoPipelineForInpainting"
    if mode in {"i2i_edit", "multi_ref"}:
        return spec["pipeline_class"]
    if mode == "i2i":
        if family == "z_image":
            return "ZImageImg2ImgPipeline"
        return "AutoPipelineForImage2Image"
    return spec["pipeline_class"]


def _prune_orphaned_hf_blobs(hub_dir: Path) -> None:
    """Reclaim unreferenced blobs in huggingface_hub >= 1.x shared hub/blobs/ cache."""
    shared_blobs = hub_dir / "blobs"
    if not shared_blobs.is_dir():
        return
    referenced: set[str] = set()
    for repo_dir in hub_dir.glob("models--*"):
        if not repo_dir.is_dir():
            continue
        for root, _dirs, files in os.walk(repo_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.islink(p):
                        referenced.add(os.path.realpath(p))
                except Exception:
                    continue
    for root, _dirs, files in os.walk(shared_blobs):
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                if os.path.realpath(fp) not in referenced:
                    os.unlink(fp)
            except Exception:
                continue


def _ensure_disk_headroom(
    min_free_gb: float = 85.0, keep_substr: str = "", keep_substrs: Tuple[str, ...] = ()
) -> None:
    """Prune oldest Hugging Face hub model caches (incl. HF 1.x shared hub/blobs) when Colab disk runs low."""
    target = "/content" if os.path.isdir("/content") else "."
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        return
    if free_gb >= min_free_gb:
        return
    hub_dir = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    if not hub_dir.is_dir():
        return
    protected = [s.lower() for s in ((keep_substr,) + tuple(keep_substrs)) if s]
    candidates = [
        p for p in hub_dir.glob("models--*")
        if not any(sub in p.name.lower() for sub in protected)
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime)
    for victim in candidates:
        try:
            print(
                f"[image-worker] Low disk ({free_gb:.1f} GB free < {min_free_gb:.0f} GB); pruning cached weights: {victim}",
                flush=True,
            )
            shutil.rmtree(victim, ignore_errors=True)
            _prune_orphaned_hf_blobs(hub_dir)
            free_gb = shutil.disk_usage(target).free / (1024**3)
            if free_gb >= min_free_gb:
                break
        except Exception:
            continue
    if free_gb < min_free_gb:
        _prune_orphaned_hf_blobs(hub_dir)
        xet_dir = hub_dir.parent / "xet"
        if xet_dir.is_dir():
            shutil.rmtree(xet_dir, ignore_errors=True)


def _load_diffusers_pipeline(
    *,
    model_key: str,
    spec: Dict[str, Any],
    mode: str,
    params: Dict[str, Any],
    rt: Dict[str, Any],
    reload_model: bool,
) -> Tuple[Any, bool, Dict[str, Any]]:
    repo_id = str(params.get("model_id") or spec["repo_id"]).strip()
    if not repo_id:
        raise ValueError("`model_id` (Hugging Face repo ID) is required when `model='custom'`.")

    vram = float(rt.get("gpu_vram_gb") or 16.0)
    quant = str(params.get("quantization") or "auto").strip().lower()
    if quant == "auto":
        # Auto-enable NF4 4-bit quantization on <=26 GB GPUs (L4/T4) for heavy 8B-32B models,
        # and on <=48 GB GPUs (L4/A100-40GB) for 32B+24B FLUX.2.
        if spec["family"] == "flux2" and rt.get("cuda_available") and vram <= 48.0:
            quant = "bnb-4bit"
        elif spec.get("size_tier") == "heavy" and rt.get("cuda_available") and vram <= 26.0:
            quant = "bnb-4bit"
        else:
            quant = "none"
    prequantized_4bit = False
    if quant == "bnb-4bit" and not params.get("model_id") and spec.get("repo_id_bnb_4bit"):
        repo_id = str(spec["repo_id_bnb_4bit"])
        prequantized_4bit = True
    need_bnb = quant in {"bnb-4bit", "bnb-8bit"}
    cls_name = _select_pipeline_class_name(spec, mode)
    _ensure_diffusers_deps(need_bnb=need_bnb, required_class=cls_name)

    import diffusers  # type: ignore
    import torch  # type: ignore

    torch_dtype, dtype_label = _resolve_dtype(spec, str(params.get("dtype") or "auto"), rt)
    offload = _resolve_offload(spec, str(params.get("offload_mode") or "auto"), rt, quant=quant)
    cache_dir = params.get("model_dir") or None
    llama_repo = str((params.get("extra_params") or {}).get("llama_repo_id") or "meta-llama/Meta-Llama-3.1-8B-Instruct")

    cache_key = (
        f"{model_key}|{repo_id}|{cls_name}|{dtype_label}|{offload}|{quant}|{cache_dir or ''}"
    )
    cache = _get_cache()
    if not reload_model and cache_key in cache:
        entry = cache[cache_key]
        return entry["pipe"], True, entry["meta"]

    # Evict prior cached models to free GPU/host RAM cleanly before loading a new model
    clear_model_cache()

    pipe_cls = getattr(diffusers, cls_name, None)
    if pipe_cls is None:
        if mode == "inpaint":
            pipe_cls = diffusers.AutoPipelineForInpainting
        elif mode == "i2i":
            pipe_cls = diffusers.AutoPipelineForImage2Image
        else:
            pipe_cls = diffusers.AutoPipelineForText2Image
        cls_name = pipe_cls.__name__

    load_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    if cache_dir:
        load_kwargs["cache_dir"] = str(cache_dir)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        load_kwargs["token"] = hf_token

    if need_bnb and not prequantized_4bit:
        try:
            from diffusers.quantizers import PipelineQuantizationConfig  # type: ignore

            q_kwargs: Dict[str, Any] = (
                {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch_dtype}
                if quant == "bnb-4bit"
                else {"load_in_8bit": True}
            )
            q_components = (
                ["transformer", "unet", "text_encoder"]
                if spec["family"] == "flux2"
                else ["transformer", "unet"]
            )
            load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit" if quant == "bnb-4bit" else "bitsandbytes_8bit",
                quant_kwargs=q_kwargs,
                components_to_quantize=q_components,
            )
        except Exception as exc:
            print(f"[image-worker] PipelineQuantizationConfig unavailable ({exc}); proceeding without quantization.", flush=True)

    keep_repos: Tuple[str, ...] = (repo_id.replace("/", "--"),)
    if spec["family"] == "hidream":
        keep_repos = keep_repos + (llama_repo.replace("/", "--"),)
    _ensure_disk_headroom(min_free_gb=90.0, keep_substrs=keep_repos)

    if spec["family"] == "flux2" and prequantized_4bit:
        # Load pre-quantized 4-bit Mistral-3 text_encoder & 32B DiT directly onto CPU RAM
        # so initial load never spikes >22 GB VRAM; enable_model_cpu_offload swaps them cleanly.
        from transformers import Mistral3ForConditionalGeneration  # type: ignore

        sub_kw: Dict[str, Any] = {"torch_dtype": torch_dtype, "device_map": "cpu"}
        if cache_dir:
            sub_kw["cache_dir"] = str(cache_dir)
        if hf_token:
            sub_kw["token"] = hf_token
        print(f"[image-worker] Loading pre-quantized 4-bit FLUX.2 text_encoder & transformer on CPU from {repo_id}...", flush=True)
        load_kwargs["text_encoder"] = Mistral3ForConditionalGeneration.from_pretrained(
            repo_id, subfolder="text_encoder", **sub_kw
        )
        dit_cls = getattr(diffusers, "Flux2Transformer2DModel", None) or getattr(diffusers, "AutoModel")
        load_kwargs["transformer"] = dit_cls.from_pretrained(
            repo_id, subfolder="transformer", **sub_kw
        )

    if spec["family"] == "hidream":
        from transformers import LlamaForCausalLM, PreTrainedTokenizerFast  # type: ignore

        print(f"[image-worker] Loading HiDream Llama-3.1 text_encoder_4 from {llama_repo} (quant={quant})...", flush=True)
        tok4_kw: Dict[str, Any] = {}
        enc4_kw: Dict[str, Any] = {
            "output_hidden_states": True,
            "output_attentions": True,
            "torch_dtype": torch_dtype,
        }
        if need_bnb:
            try:
                from transformers import BitsAndBytesConfig as TransformersBnbConfig  # type: ignore

                enc4_kw["quantization_config"] = (
                    TransformersBnbConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch_dtype,
                    )
                    if quant == "bnb-4bit"
                    else TransformersBnbConfig(load_in_8bit=True)
                )
            except Exception:
                pass
        if cache_dir:
            tok4_kw["cache_dir"] = str(cache_dir)
            enc4_kw["cache_dir"] = str(cache_dir)
        if hf_token:
            tok4_kw["token"] = hf_token
            enc4_kw["token"] = hf_token
        load_kwargs["tokenizer_4"] = PreTrainedTokenizerFast.from_pretrained(llama_repo, **tok4_kw)
        load_kwargs["text_encoder_4"] = LlamaForCausalLM.from_pretrained(llama_repo, **enc4_kw)

    print(f"[image-worker] Loading {cls_name} from {repo_id} (dtype={dtype_label}, offload={offload}, quant={quant})...", flush=True)
    pipe = pipe_cls.from_pretrained(repo_id, **load_kwargs)

    if rt.get("cuda_available"):
        if offload == "sequential_cpu" and hasattr(pipe, "enable_sequential_cpu_offload"):
            pipe.enable_sequential_cpu_offload()
        elif offload == "model_cpu" and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")

    vram = float(rt.get("gpu_vram_gb") or 16.0)
    vae_tiling = params.get("vae_tiling")
    if vae_tiling is None:
        vae_tiling = vram < 32.0
    if vae_tiling:
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()

    if params.get("vae_slicing"):
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()

    if params.get("attention_slicing") and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    meta = {
        "repo_id": repo_id,
        "pipeline_class": cls_name,
        "dtype": dtype_label,
        "offload_mode": offload,
        "quantization": quant,
        "loaded_lora": None,
    }
    cache[cache_key] = {"pipe": pipe, "meta": meta}
    return pipe, False, meta


def _sync_lora(pipe: Any, meta: Dict[str, Any], params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    lora_path = params.get("lora_path")
    lora_weight_name = params.get("lora_weight_name")
    lora_scale = float(params.get("lora_scale", 1.0)) if params.get("lora_scale") is not None else 1.0
    desired = (lora_path, lora_weight_name) if lora_path else None
    current = meta.get("loaded_lora")

    if current != desired:
        if current is not None and hasattr(pipe, "unload_lora_weights"):
            pipe.unload_lora_weights()
            meta["loaded_lora"] = None
        if desired is not None:
            if not hasattr(pipe, "load_lora_weights"):
                raise ValueError(f"Pipeline {pipe.__class__.__name__} does not support LoRA weights.")
            kw: Dict[str, Any] = {}
            if lora_weight_name:
                kw["weight_name"] = str(lora_weight_name)
            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if hf_token:
                kw["token"] = hf_token
            print(f"[image-worker] Loading LoRA {lora_path} (weight_name={lora_weight_name}, scale={lora_scale})...", flush=True)
            pipe.load_lora_weights(str(lora_path), **kw)
            meta["loaded_lora"] = desired

    if desired is not None:
        return {"lora_path": str(lora_path), "lora_weight_name": lora_weight_name, "lora_scale": lora_scale}
    return None


def _run_generate(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    model_key = str(job.get("model") or "flux-1-schnell").strip().lower()
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_key}'. Valid: {', '.join(MODEL_SPECS)}.")
    if model_key == "demo":
        return _run_demo(job, rt)

    spec = MODEL_SPECS[model_key]
    params = dict(job.get("params") or {})

    ref_paths: List[str] = []
    if job.get("ref_image_path"):
        ref_paths.append(str(job["ref_image_path"]))
    for extra_ref in job.get("ref_image_paths") or []:
        s = str(extra_ref)
        if s and s not in ref_paths:
            ref_paths.append(s)
    mask_path = str(job["mask_image_path"]) if job.get("mask_image_path") else None

    family = spec["family"]
    if mask_path:
        if not ref_paths:
            raise ValueError("Inpainting requires `ref_image` alongside `mask_image`.")
        mode = "inpaint"
    elif ref_paths:
        if family in {"flux_kontext", "qwen_image_edit", "flux2", "flux2_klein"}:
            mode = "multi_ref" if len(ref_paths) > 1 else "i2i_edit"
        else:
            mode = "i2i"
    else:
        if family in {"flux_kontext", "qwen_image_edit"}:
            raise ValueError(
                f"Model '{model_key}' is an instruction-based image editing model and requires `ref_image`."
            )
        mode = "t2i"

    t0 = time.time()
    pipe, cache_hit, meta = _load_diffusers_pipeline(
        model_key=model_key,
        spec=spec,
        mode=mode,
        params=params,
        rt=rt,
        reload_model=bool(job.get("reload_model", False)),
    )

    active_scheduler = _apply_scheduler(
        pipe,
        str(params.get("scheduler") or "auto"),
        float(params["flow_shift"]) if params.get("flow_shift") is not None else None,
    )
    lora_info = _sync_lora(pipe, meta, params)

    from PIL import Image  # type: ignore
    import torch  # type: ignore

    ref_imgs: List[Any] = [Image.open(p).convert("RGB") for p in ref_paths]
    mask_img = Image.open(mask_path).convert("L") if mask_path else None
    ref_size = ref_imgs[0].size if ref_imgs else None
    width, height = _resolve_dimensions(spec, params, ref_size=ref_size)

    if mask_img is not None:
        ref_imgs = [im.resize((width, height), Image.Resampling.LANCZOS) for im in ref_imgs]
        mask_img = mask_img.resize((width, height), Image.Resampling.LANCZOS)
    elif mode == "i2i" and ref_imgs:
        ref_imgs = [im.resize((width, height), Image.Resampling.LANCZOS) for im in ref_imgs]

    steps = int(params["steps"]) if params.get("steps") is not None else int(spec["default_steps"])
    guidance = (
        float(params["guidance_scale"])
        if params.get("guidance_scale") is not None
        else float(spec["default_guidance"])
    )
    num_images = max(1, min(4, int(params.get("num_images", 1))))
    seed = int(params["seed"]) if params.get("seed") is not None else random.randint(0, 2**31 - 1)
    fmt = str(params.get("output_format") or "png").lower()
    quality = int(params.get("jpeg_quality", 95))

    gen_device = "cuda" if (rt.get("cuda_available") and meta.get("offload_mode") == "none") else "cpu"
    generators = [torch.Generator(device=gen_device).manual_seed(seed + i) for i in range(num_images)]

    candidate_kwargs: Dict[str, Any] = {
        "prompt": str(job["prompt"]),
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "num_images_per_prompt": num_images,
        "generator": generators if num_images > 1 else generators[0],
    }

    if params.get("prompt_2"):
        candidate_kwargs["prompt_2"] = str(params["prompt_2"])
    if params.get("negative_prompt") is not None:
        candidate_kwargs["negative_prompt"] = str(params["negative_prompt"])
    elif family in {"qwen_image", "qwen_image_edit"}:
        candidate_kwargs["negative_prompt"] = " "
    if params.get("negative_prompt_2"):
        candidate_kwargs["negative_prompt_2"] = str(params["negative_prompt_2"])

    if params.get("true_cfg_scale") is not None:
        candidate_kwargs["true_cfg_scale"] = float(params["true_cfg_scale"])
    elif "default_true_cfg" in spec:
        candidate_kwargs["true_cfg_scale"] = float(spec["default_true_cfg"])

    if params.get("max_sequence_length") is not None:
        candidate_kwargs["max_sequence_length"] = int(params["max_sequence_length"])
    elif "default_max_seq_len" in spec:
        candidate_kwargs["max_sequence_length"] = int(spec["default_max_seq_len"])

    if ref_imgs:
        candidate_kwargs["image"] = ref_imgs if len(ref_imgs) > 1 else ref_imgs[0]
    if mask_img is not None:
        candidate_kwargs["mask_image"] = mask_img
    if mode in {"i2i", "inpaint"}:
        candidate_kwargs["strength"] = (
            float(params["strength"]) if params.get("strength") is not None else 0.75
        )

    if lora_info is not None:
        scale_val = lora_info["lora_scale"]
        candidate_kwargs["joint_attention_kwargs"] = {"scale": scale_val}
        candidate_kwargs["cross_attention_kwargs"] = {"scale": scale_val}

    extra = params.get("extra_params")
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k != "llama_repo_id":
                candidate_kwargs[k] = v

    # Filter strictly against the pipeline's `__call__` signature so model-specific args never crash
    sig = inspect.signature(pipe.__call__)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw:
        call_kwargs = candidate_kwargs
    else:
        allowed = set(sig.parameters.keys())
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in allowed}

    print(
        f"[image-worker] Generating {num_images} image(s) with {model_key} ({mode}) "
        f"{width}x{height} steps={steps} cfg={guidance} seed={seed}...",
        flush=True,
    )
    result = pipe(**call_kwargs)
    images = list(getattr(result, "images", []))
    if not images:
        raise RuntimeError(f"Pipeline {pipe.__class__.__name__} returned no images.")

    out_paths = _build_batch_paths(Path(job["output_path"]), len(images), fmt)
    for img, out_p in zip(images, out_paths):
        _save_pil_image(img, out_p, fmt, quality)

    return {
        "ok": True,
        "model": model_key,
        "output_path": str(out_paths[0]),
        "output_paths": [str(p) for p in out_paths],
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": {
            "mode": mode,
            "repo_id": meta["repo_id"],
            "pipeline_class": meta["pipeline_class"],
            "dtype": meta["dtype"],
            "offload_mode": meta["offload_mode"],
            "quantization": meta["quantization"],
            "scheduler": active_scheduler,
            "lora": lora_info,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance,
            "true_cfg_scale": call_kwargs.get("true_cfg_scale"),
            "strength": call_kwargs.get("strength"),
            "seed": seed,
            "seeds": [seed + i for i in range(len(out_paths))],
            "num_images": len(out_paths),
            "output_format": fmt,
        },
    }


def _run_warmup(job: Dict[str, Any], rt: Dict[str, Any]) -> Dict[str, Any]:
    model_key = str(job.get("model") or "flux-1-schnell").strip().lower()
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_key}'. Valid: {', '.join(MODEL_SPECS)}.")
    if model_key == "demo":
        return {"ok": True, "model": "demo", "warmed": True, "runtime": rt}
    spec = MODEL_SPECS[model_key]
    default_mode = spec["modes"][0]
    t0 = time.time()
    _, cache_hit, meta = _load_diffusers_pipeline(
        model_key=model_key,
        spec=spec,
        mode=default_mode,
        params=dict(job.get("params") or {}),
        rt=rt,
        reload_model=bool(job.get("reload_model", False)),
    )
    return {
        "ok": True,
        "model": model_key,
        "warmed": True,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": rt,
        "metadata": meta,
    }


def _materialize_remote_url(value: Optional[str], label: str, jid: str) -> Optional[str]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return raw
    root = os.environ.get("COLAB_IMAGE_REMOTE_ROOT") or "/content/colab_image_studio_worker"
    in_dir = Path(root) / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    ct_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
    }
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
    last_exc: Optional[Exception] = None
    data = b""
    ctype = ""
    for attempt in range(4):
        req = urllib.request.Request(raw, headers={"User-Agent": "colab-image-studio/1.2.0"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise RuntimeError(f"Colab worker failed to download {label} URL: {last_exc}") from last_exc
    if not data:
        raise RuntimeError(f"Colab worker downloaded empty {label} URL.")
    ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
    if ext not in valid_exts:
        ext = ct_map.get(ctype, ".png")
    dest = in_dir / f"{label}_{jid}{ext}"
    dest.write_bytes(data)
    print(f"[colab-image-studio] Downloaded {label} directly on Colab ({len(data)} bytes) -> {dest}", flush=True)
    return str(dest)


def _materialize_job_urls(job: Dict[str, Any]) -> Dict[str, Any]:
    jid = str(job.get("job_id") or "job")
    out = dict(job)
    if out.get("ref_image_paths"):
        refs = [
            _materialize_remote_url(str(item), f"ref_{idx}", jid)
            for idx, item in enumerate(out.get("ref_image_paths") or [])
            if item
        ]
        refs = [r for r in refs if r]
        out["ref_image_paths"] = refs
        if refs:
            out["ref_image_path"] = refs[0]
    elif out.get("ref_image_path"):
        out["ref_image_path"] = _materialize_remote_url(str(out["ref_image_path"]), "ref_0", jid)
    if out.get("mask_image_path"):
        out["mask_image_path"] = _materialize_remote_url(str(out["mask_image_path"]), "mask", jid)
    return out


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    action = str(job.get("action") or "generate").strip().lower()
    rt = probe_runtime()
    if action == "probe":
        return {"ok": True, "runtime": rt}
    if action == "warmup":
        return _run_warmup(job, rt)
    if action == "generate":
        return _run_generate(_materialize_job_urls(job), rt)
    raise ValueError(f"Unsupported worker action: {action}")


def main_from_env() -> None:
    import traceback

    job_path = os.environ["COLAB_IMAGE_JOB_PATH"]
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    result_path = job.get("result_path")
    try:
        payload = run_job(job)
    except Exception as exc:
        payload = {
            "ok": False,
            "error": f"{exc.__class__.__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
    print(RESULT_SENTINEL + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main_from_env()
