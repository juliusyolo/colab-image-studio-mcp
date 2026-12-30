"""Universal Zero-Dependency Stdio MCP Server for Colab Image Studio.

Supports FLUX.1 (schnell / dev / Kontext), FLUX.2 (dev / klein-4B), Qwen-Image & Qwen-Image-Edit,
Z-Image-Turbo, Stable Diffusion 3.5 (Large / Large Turbo / Medium), SDXL 1.0 Base,
HiDream-I1 (Full / Dev / Fast), and arbitrary Hugging Face Diffusers image repos on Google Colab GPUs.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO

from . import __version__
from .client import ColabImageClient, ColabImageError
from .config import ImageStudioConfig, load_config
from .jobs import cancel_job, get_job_status, start_background_job
from .models import ASPECT_RATIO_PRESETS, VALID_IMAGE_MODELS

SERVER_NAME = "colab-image-studio-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab Image Studio generates and edits high-resolution images on Google Colab GPUs using mainstream open-source models:\n"
    "- FLUX family: `flux-1-schnell` (4-step Apache-2.0), `flux-1-dev`, `flux-1-kontext-dev` (instruction editing), `flux-2-dev` (32B multi-ref), `flux-2-klein-4b` (4B ungated Apache-2.0 sub-second T2I & multi-ref editing)\n"
    "- Qwen-Image family (ungated Apache-2.0): `qwen-image` (bilingual Chinese/English text & posters), `qwen-image-edit` (instruction editing)\n"
    "- Z-Image (ungated Apache-2.0): `z-image-turbo` (fast 6B 8-step T2I/I2I/Inpaint, T4-friendly)\n"
    "- Stable Diffusion 3.5: `sd-3.5-large`, `sd-3.5-large-turbo`, `sd-3.5-medium`\n"
    "- Stable Diffusion XL (ungated): `sdxl-base` (T2I/I2I/Inpaint + LoRA ecosystem)\n"
    "- HiDream-I1: `hidream-i1-full`, `hidream-i1-dev`, `hidream-i1-fast`\n"
    "- Any custom Diffusers image repo via `model='custom'` + `model_id`.\n\n"
    "Workflow:\n"
    "1. Call `image_list_models` to inspect available models, modes, and defaults, or `image_doctor` to check Colab auth & CU balance.\n"
    "2. Call `image_generate` (or `image_start_session`) with `prompt` and model params. Long downloads/inference run in a detached background job and return early within `wait_seconds` (default 18s) with `job_id`.\n"
    "3. If `status == 'running'`, poll `image_job_status(job_id=..., wait_seconds=60)` until `status == 'completed'`.\n"
    "4. Always call `image_stop_session` when finished to stop Google Colab Compute Units billing."
)

_MAX_MCP_WAIT_SECONDS = 540.0


def _clamp_wait(raw: Any, default: float = 18.0) -> float:
    if raw is None:
        return default
    try:
        return max(0.0, min(_MAX_MCP_WAIT_SECONDS, float(raw)))
    except Exception:
        return default

_MODEL_ENUM = list(VALID_IMAGE_MODELS)
_GPU_ENUM = ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"]
_AR_ENUM = list(ASPECT_RATIO_PRESETS.keys())
_SCHEDULER_ENUM = [
    "auto",
    "euler",
    "euler_a",
    "dpmpp_2m",
    "dpmpp_2m_karras",
    "flow_match_euler",
    "ddim",
    "unipc",
]

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "image_list_models",
        "description": "List all built-in mainstream open-source image models with repo IDs, T2I/I2I/Edit/Inpaint capabilities, defaults, license, gated status, and recommended GPUs.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "image_doctor",
        "description": "Check bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, HF_TOKEN readiness, and actionable setup steps.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "image_sessions",
        "description": "List all active Google Colab sessions on the authenticated account.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "image_status",
        "description": "Check target Colab session status and Compute Units balance; optionally probe remote GPU hardware and cached image models.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string", "description": "Optional Colab session name."},
                "probe_remote": {"type": "boolean", "description": "Probe remote GPU model, VRAM, RAM, disk, and cached models."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "image_start_session",
        "description": "Start or reuse a persistent Colab GPU runtime (with AUTO capacity fallback A100 -> L4 -> T4), sync worker, and optionally pre-warm a selected open-source image model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "gpu": {"type": "string", "enum": _GPU_ENUM},
                "high_mem": {"type": "boolean"},
                "model": {"type": "string", "enum": _MODEL_ENUM},
                "model_id": {"type": "string", "description": "Hugging Face repo ID override (required for model='custom')."},
                "model_dir": {"type": "string", "description": "Remote cache directory on Colab VM or Google Drive."},
                "offload_mode": {"type": "string", "enum": ["auto", "none", "model_cpu", "sequential_cpu"]},
                "quantization": {"type": "string", "enum": ["auto", "none", "bnb-4bit", "bnb-8bit"]},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16"]},
                "warmup": {"type": "boolean"},
                "force_recreate": {"type": "boolean"},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning running job_id (default 18s)."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "image_generate",
        "description": (
            "Generate or edit images (Text-to-Image, Image-to-Image, Instruction Editing, Multi-Ref Editing, or Mask Inpainting) "
            "on Google Colab using mainstream open-source models (FLUX.1/FLUX.2/Kontext, Qwen-Image/Edit, Z-Image-Turbo, "
            "SD 3.5, SDXL, HiDream-I1, or custom HF Diffusers repos) and download output image(s) locally."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "minLength": 1, "description": "Text prompt or editing instruction."},
                "model": {"type": "string", "enum": _MODEL_ENUM, "description": "Open-source image model preset (default: flux-1-schnell)."},
                "model_id": {"type": "string", "description": "Custom Hugging Face Diffusers repo ID (required when model='custom', optional override otherwise)."},
                "model_dir": {"type": "string", "description": "Remote cache directory on Colab VM or mounted Google Drive."},
                "prompt_2": {"type": "string", "description": "Secondary prompt for dual-encoder models (FLUX.1, SDXL, SD 3.5)."},
                "negative_prompt": {"type": "string", "description": "Negative prompt (supported by Qwen-Image/Edit, SD 3.5, SDXL, HiDream, FLUX with true_cfg_scale)."},
                "negative_prompt_2": {"type": "string", "description": "Secondary negative prompt for dual-encoder models (SDXL, SD 3.5)."},
                "ref_image": {"type": "string", "description": "Optional local path to input image (for I2I, instruction editing, or inpainting)."},
                "ref_images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of local reference image paths for multi-reference editing (e.g. FLUX.2-dev, FLUX.2-klein-4B).",
                },
                "mask_image": {"type": "string", "description": "Optional local path to white-on-black mask image for inpainting (requires ref_image)."},
                "strength": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "Denoising strength for I2I / inpainting (default 0.75)."},
                "aspect_ratio": {"type": "string", "enum": _AR_ENUM, "description": "Aspect ratio preset auto-mapped to model's optimal resolution."},
                "width": {"type": "integer", "minimum": 128, "description": "Explicit output width in pixels (auto-snapped to model stride)."},
                "height": {"type": "integer", "minimum": 128, "description": "Explicit output height in pixels (auto-snapped to model stride)."},
                "steps": {"type": "integer", "minimum": 1, "description": "Denoising steps (`num_inference_steps`)."},
                "guidance_scale": {"type": "number", "minimum": 0.0, "description": "Guidance scale (CFG or distilled guidance)."},
                "true_cfg_scale": {"type": "number", "minimum": 0.0, "description": "True classifier-free guidance scale (Qwen-Image, Qwen-Image-Edit, FLUX)."},
                "max_sequence_length": {"type": "integer", "minimum": 64, "maximum": 1024, "description": "Max T5/text encoder sequence length (FLUX.1, SD 3.5)."},
                "scheduler": {"type": "string", "enum": _SCHEDULER_ENUM, "description": "Sampler / scheduler override (default: auto keeps model native scheduler)."},
                "flow_shift": {"type": "number", "minimum": 0.1, "description": "Optional flow matching shift override for FlowMatch / UniPC schedulers."},
                "seed": {"type": "integer", "description": "Deterministic random seed (batch images use seed, seed+1, ...)."},
                "num_images": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Number of images to generate in one batch (1-4)."},
                "output_format": {"type": "string", "enum": ["png", "jpg", "webp"], "description": "Output image format (default: png)."},
                "jpeg_quality": {"type": "integer", "minimum": 1, "maximum": 100, "description": "Quality for jpg/webp output (default: 95)."},
                "lora_path": {"type": "string", "description": "Optional Hugging Face LoRA repo ID or remote .safetensors path."},
                "lora_weight_name": {"type": "string", "description": "Optional specific .safetensors filename inside lora_path repo."},
                "lora_scale": {"type": "number", "minimum": 0.0, "maximum": 2.0, "description": "LoRA weight scale (default 1.0)."},
                "offload_mode": {"type": "string", "enum": ["auto", "none", "model_cpu", "sequential_cpu"], "description": "Memory offload strategy (auto adapts to detected GPU VRAM)."},
                "quantization": {"type": "string", "enum": ["auto", "none", "bnb-4bit", "bnb-8bit"], "description": "Optional bitsandbytes 4-bit/8-bit quantization for large models (FLUX.2, Qwen-Image, HiDream)."},
                "dtype": {"type": "string", "enum": ["auto", "bfloat16", "float16"], "description": "Compute precision (auto picks bfloat16 on Ampere+ and float16 on T4/SDXL)."},
                "vae_tiling": {"type": "boolean", "description": "Enable VAE spatial tiling to reduce peak VRAM."},
                "vae_slicing": {"type": "boolean", "description": "Enable VAE slicing for batch memory savings."},
                "attention_slicing": {"type": "boolean", "description": "Enable attention slicing for lower VRAM usage."},
                "output_dir": {"type": "string", "description": "Local output directory override."},
                "output_name": {"type": "string", "description": "Optional base filename for downloaded image(s)."},
                "session_name": {"type": "string", "description": "Optional Colab session name."},
                "gpu": {"type": "string", "enum": _GPU_ENUM, "description": "GPU type to request if auto-starting."},
                "extra_params": {"type": "object", "description": "Additional pipeline-specific kwargs forwarded to the model (e.g. `llama_repo_id` for HiDream)."},
                "reload_model": {"type": "boolean", "description": "Force reloading cached model weights."},
                "stop_after": {"type": "boolean", "description": "Immediately stop Colab VM after download to stop billing."},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning running job_id (default 18s)."},
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "image_job_status",
        "description": "Poll a running background image_start_session or image_generate job (waiting up to wait_seconds) or list recent jobs if job_id is omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Background job ID returned by image_start_session or image_generate."},
                "wait_seconds": {"type": "number", "minimum": 0, "maximum": 540, "description": "Max seconds to wait before returning status & log_tail."},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "image_job_cancel",
        "description": "Cancel a running local background image job process by job_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "image_restart_kernel",
        "description": "Restart the remote Colab kernel to clear GPU VRAM and cached models without terminating the VM.",
        "inputSchema": {
            "type": "object",
            "properties": {"session_name": {"type": "string"}},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "image_stop_session",
        "description": "Terminate one or all active Google Colab GPU sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "stop_all": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]

_GEN_PARAM_KEYS = (
    "model_id", "model_dir", "prompt_2", "negative_prompt", "negative_prompt_2",
    "strength", "aspect_ratio", "width", "height", "steps", "guidance_scale",
    "true_cfg_scale", "max_sequence_length", "scheduler", "flow_shift", "seed",
    "num_images", "output_format", "jpeg_quality", "lora_path", "lora_weight_name",
    "lora_scale", "offload_mode", "quantization", "dtype", "vae_tiling",
    "vae_slicing", "attention_slicing", "extra_params",
)


class ImageStudioMcpServer:
    def __init__(self, client: ColabImageClient) -> None:
        self.client = client

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(arguments, dict):
            return self._err("Tool arguments must be a JSON object.")
        try:
            if name == "image_list_models":
                return self._ok(self.client.list_models())
            if name == "image_doctor":
                res = self.client.doctor()
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "image_sessions":
                return self._ok(self.client.list_sessions())
            if name == "image_status":
                return self._ok(
                    self.client.status(
                        session_name=arguments.get("session_name"),
                        probe_remote=bool(arguments.get("probe_remote", False)),
                    )
                )
            if name == "image_start_session":
                extra = {
                    k: arguments[k]
                    for k in ("model_id", "model_dir", "offload_mode", "quantization", "dtype")
                    if k in arguments and arguments[k] is not None
                }
                res = start_background_job(
                    self.client.config,
                    action="start_session",
                    kwargs={
                        "session_name": arguments.get("session_name"),
                        "gpu": arguments.get("gpu"),
                        "high_mem": arguments.get("high_mem"),
                        "warmup": bool(arguments.get("warmup", False)),
                        "model": arguments.get("model"),
                        "params": extra,
                        "force_recreate": bool(arguments.get("force_recreate", False)),
                    },
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "image_generate":
                prompt = arguments.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    return self._err("Missing required non-empty string parameter: prompt")
                params = {
                    k: arguments[k]
                    for k in _GEN_PARAM_KEYS
                    if k in arguments and arguments[k] is not None
                }
                res = start_background_job(
                    self.client.config,
                    action="generate",
                    kwargs={
                        "prompt": prompt,
                        "model": arguments.get("model"),
                        "ref_image": arguments.get("ref_image"),
                        "ref_images": arguments.get("ref_images"),
                        "mask_image": arguments.get("mask_image"),
                        "output_dir": arguments.get("output_dir"),
                        "output_name": arguments.get("output_name"),
                        "session_name": arguments.get("session_name"),
                        "gpu": arguments.get("gpu"),
                        "params": params,
                        "reload_model": bool(arguments.get("reload_model", False)),
                        "stop_after": bool(arguments.get("stop_after", False)),
                    },
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "image_job_status":
                res = get_job_status(
                    self.client.config,
                    job_id=arguments.get("job_id"),
                    wait_seconds=_clamp_wait(arguments.get("wait_seconds"), default=18.0 if arguments.get("job_id") else 0.0),
                )
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "image_job_cancel":
                jid = arguments.get("job_id")
                if not isinstance(jid, str) or not jid.strip():
                    return self._err("Missing required string parameter: job_id")
                res = cancel_job(self.client.config, job_id=jid)
                return self._ok(res, is_error=not res.get("ok", False))
            if name == "image_restart_kernel":
                return self._ok(self.client.restart_kernel(arguments.get("session_name")))
            if name == "image_stop_session":
                return self._ok(
                    self.client.stop_session(
                        session_name=arguments.get("session_name"),
                        stop_all=bool(arguments.get("stop_all", False)),
                    )
                )
            return self._err(f"Unknown tool: {name}")
        except ColabImageError as exc:
            payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
            if exc.returncode is not None:
                payload["returncode"] = exc.returncode
            if exc.remote_traceback:
                payload["remote_traceback"] = exc.remote_traceback
            return self._ok(payload, is_error=True)
        except Exception as exc:
            return self._err(str(exc))

    @staticmethod
    def _ok(payload: Dict[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}]
        }
        if is_error:
            out["isError"] = True
        return out

    @staticmethod
    def _err(msg: str) -> Dict[str, Any]:
        return {
            "isError": True,
            "content": [{"type": "text", "text": json.dumps({"ok": False, "error": msg}, ensure_ascii=False)}],
        }

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = message.get("method")
        if method is None or "id" not in message:
            return None
        req_id = message.get("id")
        params = message.get("params") or {}
        try:
            if method == "initialize":
                proto = (
                    params.get("protocolVersion")
                    if isinstance(params, dict) and params.get("protocolVersion")
                    else DEFAULT_PROTOCOL_VERSION
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "serverInfo": {"name": SERVER_NAME, "version": __version__},
                        "capabilities": {"tools": {}},
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                }
            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}
            if method == "tools/list":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
            if method == "tools/call":
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid tools/call params."},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": self._call_tool(params["name"], params.get("arguments") or {}),
                }
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        except Exception as exc:
            print(f"[{SERVER_NAME}] Unhandled error:\n{traceback.format_exc()}", file=sys.stderr)
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for raw in stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._write(stdout, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON."}})
                continue
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                self._write(
                    stdout,
                    {
                        "jsonrpc": "2.0",
                        "id": msg.get("id") if isinstance(msg, dict) else None,
                        "error": {"code": -32600, "message": "Invalid JSON-RPC request."},
                    },
                )
                continue
            resp = self.handle_message(msg)
            if resp is not None:
                self._write(stdout, resp)

    @staticmethod
    def _write(stdout: TextIO, payload: Dict[str, Any]) -> None:
        stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stdout.flush()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab Image Studio Stdio MCP Server")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg: ImageStudioConfig = load_config(args.config)
    ImageStudioMcpServer(ColabImageClient(cfg)).serve_stdio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
