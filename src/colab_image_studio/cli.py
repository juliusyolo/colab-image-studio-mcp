"""Universal CLI entrypoint (`colab-image-studio`) for open-source image models on Google Colab."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .client import ColabImageClient, ColabImageError
from .config import load_config
from .jobs import cancel_job, get_job_status
from .models import ASPECT_RATIO_PRESETS, VALID_IMAGE_MODELS


def _print_json(payload: Dict[str, Any], *, compact: bool = False) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=None if compact else 2))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="colab-image-studio",
        description=(
            "Universal CLI for open-source image generation & editing on Google Colab "
            "(FLUX.1/FLUX.2/Kontext, Qwen-Image/Edit, Z-Image-Turbo, SD 3.5, SDXL, HiDream-I1, custom Diffusers)."
        ),
    )
    p.add_argument("--version", action="version", version=f"colab-image-studio {__version__}")
    p.add_argument("--config", default=None)
    p.add_argument("--compact", action="store_true")

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List all supported open-source image models.")
    sub.add_parser("doctor", help="Check colab CLI, auth, quota, and HF_TOKEN.")
    sub.add_parser("login", help="Run interactive Google Colab OAuth login.")
    sub.add_parser("sessions", help="List active Colab sessions.")

    ps = sub.add_parser("status", help="Show session status and Compute Units balance.")
    ps.add_argument("-s", "--session", default=None)
    ps.add_argument("--probe", action="store_true")
    ps.add_argument("--no-usage", action="store_true")

    pst = sub.add_parser("start", help="Start or reuse a persistent Colab GPU session.")
    pst.add_argument("-s", "--session", default=None)
    pst.add_argument("--gpu", default=None)
    pst.add_argument("--tpu", default=None)
    pst.add_argument("--high-mem", action="store_true", default=None)
    pst.add_argument("--model", default=None, choices=list(VALID_IMAGE_MODELS))
    pst.add_argument("--model-id", default=None)
    pst.add_argument("--model-dir", default=None)
    pst.add_argument("--offload-mode", default=None, choices=["auto", "none", "model_cpu", "sequential_cpu"])
    pst.add_argument("--quantization", default=None, choices=["auto", "none", "bnb-4bit", "bnb-8bit"])
    pst.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16"])
    pst.add_argument("--warmup", action="store_true")
    pst.add_argument("--recreate", action="store_true")

    pg = sub.add_parser("generate", aliases=["gen"], help="Generate or edit images on Colab and download locally.")
    pg.add_argument("-p", "--prompt", required=True)
    pg.add_argument("-m", "--model", default=None, choices=list(VALID_IMAGE_MODELS))
    pg.add_argument("--model-id", default=None)
    pg.add_argument("--model-dir", default=None)
    pg.add_argument("--prompt-2", default=None)
    pg.add_argument("--negative-prompt", default=None)
    pg.add_argument("--negative-prompt-2", default=None)
    pg.add_argument("-r", "--ref-image", default=None)
    pg.add_argument("--ref-images", nargs="*", default=None, help="Additional reference images (e.g. FLUX.2 multi-ref).")
    pg.add_argument("--mask-image", default=None, help="Optional binary mask image for inpainting.")
    pg.add_argument("--strength", type=float, default=None, help="I2I/inpaint denoising strength (0.0-1.0).")
    pg.add_argument("--aspect-ratio", default=None, choices=list(ASPECT_RATIO_PRESETS.keys()))
    pg.add_argument("--width", type=int, default=None)
    pg.add_argument("--height", type=int, default=None)
    pg.add_argument("--steps", type=int, default=None)
    pg.add_argument("--guidance-scale", type=float, default=None)
    pg.add_argument("--true-cfg-scale", type=float, default=None)
    pg.add_argument("--max-sequence-length", type=int, default=None)
    pg.add_argument(
        "--scheduler",
        default=None,
        choices=["auto", "euler", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "flow_match_euler", "ddim", "unipc"],
    )
    pg.add_argument("--flow-shift", type=float, default=None)
    pg.add_argument("--seed", type=int, default=None)
    pg.add_argument("--num-images", type=int, default=None)
    pg.add_argument("--output-format", default=None, choices=["png", "jpg", "webp"])
    pg.add_argument("--jpeg-quality", type=int, default=None)
    pg.add_argument("--lora-path", default=None)
    pg.add_argument("--lora-weight-name", default=None)
    pg.add_argument("--lora-scale", type=float, default=None)
    pg.add_argument("--offload-mode", default=None, choices=["auto", "none", "model_cpu", "sequential_cpu"])
    pg.add_argument("--quantization", default=None, choices=["auto", "none", "bnb-4bit", "bnb-8bit"])
    pg.add_argument("--dtype", default=None, choices=["auto", "bfloat16", "float16"])
    pg.add_argument("--vae-tiling", action="store_true", default=None)
    pg.add_argument("--vae-slicing", action="store_true", default=None)
    pg.add_argument("--attention-slicing", action="store_true", default=None)
    pg.add_argument("-o", "--output-dir", default=None)
    pg.add_argument("--output-name", default=None)
    pg.add_argument("-s", "--session", default=None)
    pg.add_argument("--gpu", default=None)
    pg.add_argument("--extra-json", default=None)
    pg.add_argument("--reload-model", action="store_true")
    pg.add_argument("--no-auto-start", action="store_true")
    pg.add_argument("--stop-after", action="store_true")

    pr = sub.add_parser("restart", help="Restart remote kernel (clears VRAM).")
    pr.add_argument("-s", "--session", default=None)

    pj = sub.add_parser("job-status", help="Inspect background job status or list recent jobs.")
    pj.add_argument("job_id", nargs="?", default=None)
    pj.add_argument("--wait", type=float, default=0.0)

    pjc = sub.add_parser("job-cancel", help="Cancel a running background job.")
    pjc.add_argument("job_id")

    px = sub.add_parser("stop", help="Stop one or all Colab sessions.")
    px.add_argument("-s", "--session", default=None)
    px.add_argument("--all", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        client = ColabImageClient(load_config(args.config))
        if args.command == "models":
            _print_json(client.list_models(), compact=args.compact)
            return 0
        if args.command == "login":
            return subprocess.run(client._base_cmd() + ["sessions"], env=client._subprocess_env(), check=False).returncode
        if args.command == "doctor":
            r = client.doctor()
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "sessions":
            _print_json(client.list_sessions(), compact=args.compact)
            return 0
        if args.command == "status":
            _print_json(
                client.status(args.session, include_usage=not args.no_usage, probe_remote=args.probe),
                compact=args.compact,
            )
            return 0
        if args.command == "start":
            extra = {
                k: getattr(args, k)
                for k in ("model_id", "model_dir", "offload_mode", "quantization", "dtype")
                if getattr(args, k, None) is not None
            }
            _print_json(
                client.start_session(
                    session_name=args.session,
                    gpu=args.gpu,
                    tpu=args.tpu,
                    high_mem=args.high_mem,
                    warmup=args.warmup,
                    model=args.model,
                    params=extra,
                    force_recreate=args.recreate,
                ),
                compact=args.compact,
            )
            return 0
        if args.command in {"generate", "gen"}:
            params: Dict[str, Any] = {}
            if args.extra_json:
                parsed = json.loads(args.extra_json)
                if not isinstance(parsed, dict):
                    raise ValueError("--extra-json must be a JSON object.")
                params["extra_params"] = parsed
            for key in (
                "model_id", "model_dir", "prompt_2", "negative_prompt", "negative_prompt_2",
                "strength", "aspect_ratio", "width", "height", "steps", "guidance_scale",
                "true_cfg_scale", "max_sequence_length", "scheduler", "flow_shift", "seed",
                "num_images", "output_format", "jpeg_quality", "lora_path", "lora_weight_name",
                "lora_scale", "offload_mode", "quantization", "dtype", "vae_tiling",
                "vae_slicing", "attention_slicing",
            ):
                val = getattr(args, key, None)
                if val is not None:
                    params[key] = val
            _print_json(
                client.generate(
                    prompt=args.prompt,
                    model=args.model,
                    ref_image=args.ref_image,
                    ref_images=args.ref_images,
                    mask_image=args.mask_image,
                    output_dir=args.output_dir,
                    output_name=args.output_name,
                    session_name=args.session,
                    gpu=args.gpu,
                    params=params,
                    reload_model=args.reload_model,
                    auto_start=False if args.no_auto_start else None,
                    stop_after=args.stop_after,
                ),
                compact=args.compact,
            )
            return 0
        if args.command == "restart":
            _print_json(client.restart_kernel(args.session), compact=args.compact)
            return 0
        if args.command == "job-status":
            r = get_job_status(client.config, job_id=args.job_id, wait_seconds=args.wait)
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "job-cancel":
            r = cancel_job(client.config, job_id=args.job_id)
            _print_json(r, compact=args.compact)
            return 0 if r.get("ok") else 1
        if args.command == "stop":
            _print_json(client.stop_session(session_name=args.session, stop_all=args.all), compact=args.compact)
            return 0
        raise ValueError(f"Unknown command: {args.command}")
    except ColabImageError as exc:
        payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
        if exc.returncode is not None:
            payload["returncode"] = exc.returncode
        if exc.remote_traceback:
            payload["remote_traceback"] = exc.remote_traceback
        _print_json(payload, compact=args.compact)
        return 1
    except Exception as exc:
        _print_json({"ok": False, "error": str(exc)}, compact=args.compact)
        return 1


if __name__ == "__main__":
    sys.exit(main())
