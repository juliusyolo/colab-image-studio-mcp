# Colab Image Studio (`colab-image-studio-mcp`)

Universal, zero-clone, cross-platform (macOS / Linux / Windows) **MCP Server** & **CLI** for running mainstream open-source AI image generation and editing models on **Google Colab GPUs** (`H100`, `A100`, `L4`, `T4`).

---

## Supported Open-Source Image Models

| Preset (`model`) | Hugging Face Repo | Modes | Default Size | Steps / CFG | License | HF Token | Recommended GPUs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `flux-1-schnell` *(default)* | `black-forest-labs/FLUX.1-schnell` | T2I, I2I | 1024×1024 | 4 / 0.0 | Apache-2.0 | Not needed | L4, A100, H100, T4 |
| `flux-1-dev` | `black-forest-labs/FLUX.1-dev` | T2I, I2I | 1024×1024 | 28 / 3.5 | FLUX.1 Non-Commercial | Gated | A100, H100, L4 |
| `flux-1-kontext-dev` | `black-forest-labs/FLUX.1-Kontext-dev` | Instruction Edit | 1024×1024 | 28 / 2.5 | FLUX.1 Non-Commercial | Gated | A100, H100, L4 |
| `flux-2-dev` | `black-forest-labs/FLUX.2-dev` | T2I, Edit, Multi-Ref | 1024×1024 | 28 / 4.0 | FLUX Non-Commercial | Gated | H100, A100 |
| `flux-2-klein-4b` | `black-forest-labs/FLUX.2-klein-4B` | T2I, Edit, Multi-Ref | 1024×1024 | 4 / 1.0 | Apache-2.0 | Not needed | T4, L4, A100, H100 |
| `qwen-image` | `Qwen/Qwen-Image` | T2I (Bilingual ZH/EN) | 1328×1328 | 40 / 4.0 (`true_cfg=4.0`) | Apache-2.0 | Not needed | A100, H100, L4 |
| `qwen-image-edit` | `Qwen/Qwen-Image-Edit` | Instruction Edit | 1024×1024 | 40 / 4.0 (`true_cfg=4.0`) | Apache-2.0 | Not needed | A100, H100, L4 |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | T2I, I2I, Inpaint | 1024×1024 | 8 / 0.0 | Apache-2.0 | Not needed | T4, L4, A100, H100 |
| `sd-3.5-large` | `stabilityai/stable-diffusion-3.5-large` | T2I, I2I | 1024×1024 | 28 / 4.5 | Stability Community | Gated | A100, H100, L4 |
| `sd-3.5-large-turbo` | `stabilityai/stable-diffusion-3.5-large-turbo` | T2I, I2I | 1024×1024 | 4 / 0.0 | Stability Community | Gated | L4, A100, H100, T4 |
| `sd-3.5-medium` | `stabilityai/stable-diffusion-3.5-medium` | T2I, I2I | 1024×1024 | 28 / 4.5 | Stability Community | Gated | T4, L4, A100 |
| `sdxl-base` | `stabilityai/stable-diffusion-xl-base-1.0` | T2I, I2I, Inpaint | 1024×1024 | 30 / 7.0 | OpenRAIL++ | Not needed | T4, L4, A100 |
| `hidream-i1-full` | `HiDream-ai/HiDream-I1-Full` | T2I | 1024×1024 | 50 / 5.0 | MIT + Llama 3.1 | Gated | H100, A100 |
| `hidream-i1-dev` | `HiDream-ai/HiDream-I1-Dev` | T2I | 1024×1024 | 28 / 0.0 | MIT + Llama 3.1 | Gated | H100, A100 |
| `hidream-i1-fast` | `HiDream-ai/HiDream-I1-Fast` | T2I | 1024×1024 | 16 / 0.0 | MIT + Llama 3.1 | Gated | H100, A100, L4 |
| `custom` | Any HF Diffusers `model_id` | T2I, I2I, Inpaint | 1024×1024 | 28 / 5.0 | Model-specific | Optional | A100, L4, T4, H100 |
| `demo` | Zero-weight smoke test | T2I, I2I | 1024×1024 | 1 / 0.0 | MIT | Not needed | CPU, T4 |

---

## Comprehensive Model Parameters

`image_generate` exposes full model-specific controls and filters them cleanly per pipeline via `inspect.signature`:

- **Prompting**: `prompt`, `prompt_2` (SDXL / SD 3.5 / FLUX dual text encoders), `negative_prompt`, `negative_prompt_2`
- **Image Conditioning & Editing**: `ref_image` (I2I / Kontext / Qwen-Image-Edit / Inpaint), `ref_images` (multi-reference list for FLUX.2-dev), `mask_image` (white-on-black mask for inpainting), `strength` (I2I/inpaint denoising strength `0.0–1.0`)
- **Geometry**: `aspect_ratio` (`1:1`, `16:9`, `9:16`, `4:3`, `3:4`, `3:2`, `2:3`, `21:9`), `width`, `height` (auto-snapped to model stride)
- **Sampling & Guidance**: `steps`, `guidance_scale`, `true_cfg_scale` (Qwen-Image / Qwen-Image-Edit / FLUX), `max_sequence_length` (FLUX.1 / SD 3.5), `scheduler` (`auto`, `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_karras`, `flow_match_euler`, `ddim`, `unipc`), `flow_shift`, `seed`
- **Batch & Output**: `num_images` (1–4 with deterministic `seed + i`), `output_format` (`png`, `jpg`, `webp`), `jpeg_quality` (1–100)
- **LoRA**: `lora_path`, `lora_weight_name`, `lora_scale`
- **VRAM / Runtime**: `offload_mode` (`auto`, `none`, `model_cpu`, `sequential_cpu`), `quantization` (`auto`, `none`, `bnb-4bit`, `bnb-8bit`), `dtype` (`auto`, `bfloat16`, `float16`), `vae_tiling`, `vae_slicing`, `attention_slicing`
- **Escape Hatch**: `extra_params` (forwarded directly to the pipeline call; also accepts `llama_repo_id` override for HiDream)

---

## One-Click Quick Start (No Cloning Required)

### Prerequisites
1. Install [`uv`](https://docs.astral.sh/uv/) (`uvx` available on `PATH`). `google-colab-cli` is bundled automatically.
2. Sign in to Google Colab once:
   ```bash
   uvx --from google-colab-cli colab --auth oauth2 sessions
   ```
3. *(Optional)* Set `HF_TOKEN` only if using gated repos (`FLUX.1-dev`, `FLUX.1-Kontext-dev`, `FLUX.2-dev`, `SD 3.5`, `HiDream-I1`). Ungated models (`FLUX.1-schnell`, `Qwen-Image`, `Qwen-Image-Edit`, `Z-Image-Turbo`, `SDXL`) work out of the box.

### MCP Client Configuration (Avemo, Claude Desktop, Cursor, Windsurf)

```json
{
  "mcpServers": {
    "colab-image-studio": {
      "command": "uvx",
      "args": [
        "--quiet",
        "--from",
        "git+https://github.com/juliusyolo/colab-image-studio-mcp@v1.2.0",
        "colab-image-studio-mcp"
      ],
      "env": {
        "COLAB_IMAGE_MODEL": "flux-1-schnell",
        "COLAB_GPU": "AUTO",
        "HF_TOKEN": ""
      }
    }
  }
}
```

### CLI Usage

```bash
# List all 17 built-in models
uvx --from git+https://github.com/juliusyolo/colab-image-studio-mcp@v1.2.0 colab-image-studio models

# Check Colab auth & Compute Units balance (0 CU)
uvx --from git+https://github.com/juliusyolo/colab-image-studio-mcp@v1.0.0 colab-image-studio doctor

# Generate a bilingual poster with Qwen-Image (ungated)
uvx --from git+https://github.com/juliusyolo/colab-image-studio-mcp@v1.0.0 colab-image-studio generate \
  -m qwen-image \
  -p 'Minimalist coffee shop poster reading "MORNING BREW 晨光咖啡", warm sunlight, editorial photography' \
  --aspect-ratio 3:4 --steps 40 --true-cfg-scale 4.0 --num-images 2

# Always stop the Colab GPU session when finished
uvx --from git+https://github.com/juliusyolo/colab-image-studio-mcp@v1.0.0 colab-image-studio stop
```

---

## MCP Tools (8)

| Tool | Risk | Description |
| --- | --- | --- |
| `image_list_models` | read | List all 16 built-in open-source image models, defaults, and GPU recommendations |
| `image_doctor` | read | Check Colab CLI, auth, Compute Units balance, HF_TOKEN, and setup instructions |
| `image_sessions` | read | List all active Google Colab sessions |
| `image_status` | read | Inspect session status, CU balance, and optional remote GPU/model cache probe |
| `image_start_session` | write | Provision or reuse a persistent Colab VM (`AUTO` GPU fallback) + optional model warmup |
| `image_generate` | write | Generate/edit images (T2I/I2I/Edit/Multi-Ref/Inpaint) and download locally |
| `image_restart_kernel` | write | Restart remote Colab kernel to flush VRAM without terminating the VM |
| `image_stop_session` | destructive | Terminate one or all Colab GPU sessions immediately to stop CU billing |

## License

MIT — see [LICENSE](LICENSE).
