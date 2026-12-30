"""Unit and fake-Colab integration tests for Colab Image Studio."""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_image_studio import remote_worker  # noqa: E402
from colab_image_studio.client import ColabImageClient  # noqa: E402
from colab_image_studio.config import ImageStudioConfig, load_config, parse_gpu_ladder  # noqa: E402
from colab_image_studio.mcp_server import TOOL_DEFINITIONS, ImageStudioMcpServer  # noqa: E402
from colab_image_studio.models import (  # noqa: E402
    ASPECT_RATIO_PRESETS,
    IMAGE_MODELS,
    VALID_IMAGE_MODELS,
    normalize_image_model,
    resolve_image_dimensions,
)

FAKE_COLAB_SCRIPT = """#!{python}
import json, os, shutil, subprocess, sys
from pathlib import Path

STATE_DIR = Path(os.environ["FAKE_COLAB_STATE"])
STATE_DIR.mkdir(parents=True, exist_ok=True)
SESS_FILE = STATE_DIR / "sessions.json"
REMOTE_FS = STATE_DIR / "remote_fs"
REMOTE_FS.mkdir(parents=True, exist_ok=True)
FAIL_GPUS = set(x.strip() for x in os.environ.get("FAKE_503_GPUS", "").split(",") if x.strip())

def load_s():
    return json.loads(SESS_FILE.read_text()) if SESS_FILE.is_file() else {{}}

def save_s(d):
    SESS_FILE.write_text(json.dumps(d))

args = sys.argv[1:]
while args and args[0] in ("--auth", "--config"):
    args = args[2:]

cmd = args[0] if args else ""
rest = args[1:]

def get_flag(flag, default=None):
    if flag in rest:
        i = rest.index(flag)
        if i + 1 < len(rest):
            return rest[i + 1]
    return default

if cmd == "version":
    print("colab-cli 0.8.9-fake")
    sys.exit(0)
if cmd == "usage":
    print("Compute units: 999.00")
    sys.exit(0)
if cmd == "sessions":
    s = load_s()
    print(f"Active assignments: {{len(s)}}")
    for k, v in s.items():
        print(f"  {{k}} ({{v.get('gpu')}})")
    sys.exit(0)
if cmd == "status":
    name = get_flag("-s", "default")
    s = load_s()
    if name in s:
        print(f"Session {{name}} ACTIVE gpu={{s[name].get('gpu')}}")
        sys.exit(0)
    print(f"session not found: {{name}}", file=sys.stderr)
    sys.exit(1)
if cmd == "new":
    name = get_flag("-s", "default")
    gpu = get_flag("--gpu", "CPU")
    hm = "--high-mem" in rest
    key = f"{{gpu}}:hm" if hm else gpu
    if key in FAIL_GPUS or gpu in FAIL_GPUS:
        print(f"HTTP 503 temporarily unavailable for {{key}}", file=sys.stderr)
        sys.exit(1)
    s = load_s()
    s[name] = {{"gpu": gpu, "high_mem": hm}}
    save_s(s)
    print(f"Created {{name}} on {{gpu}} high_mem={{hm}}")
    sys.exit(0)
if cmd == "upload":
    pos = []
    i = 0
    while i < len(rest):
        if rest[i] == "-s":
            i += 2
        else:
            pos.append(rest[i])
            i += 1
    src, dst = Path(pos[0]), REMOTE_FS / pos[1].lstrip("/")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Uploaded {{src}} -> {{dst}}")
    sys.exit(0)
if cmd == "download":
    pos = []
    i = 0
    while i < len(rest):
        if rest[i] == "-s":
            i += 2
        else:
            pos.append(rest[i])
            i += 1
    src, dst = REMOTE_FS / pos[0].lstrip("/"), Path(pos[1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Downloaded {{src}} -> {{dst}}")
    sys.exit(0)
if cmd == "exec":
    env = dict(os.environ)
    i = 0
    while i < len(rest):
        if rest[i] == "--env" and i + 1 < len(rest):
            k, v = rest[i + 1].split("=", 1)
            if k in ("COLAB_IMAGE_REMOTE_ROOT", "COLAB_IMAGE_JOB_PATH"):
                v = str(REMOTE_FS / v.lstrip("/"))
            env[k] = v
            i += 2
        elif rest[i] in ("-s", "--timeout"):
            i += 2
        else:
            i += 1
    if "COLAB_IMAGE_JOB_PATH" in env:
        jp = Path(env["COLAB_IMAGE_JOB_PATH"])
        job = json.loads(jp.read_text())
        for k in ("output_path", "result_path", "ref_image_path", "mask_image_path"):
            if job.get(k):
                job[k] = str(REMOTE_FS / str(job[k]).lstrip("/"))
        if job.get("ref_image_paths"):
            job["ref_image_paths"] = [str(REMOTE_FS / str(p).lstrip("/")) for p in job["ref_image_paths"]]
        jp.write_text(json.dumps(job))
    code = sys.stdin.read()
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    # Remap absolute REMOTE_FS paths in output back to virtual /content paths for download
    out = proc.stdout.replace(str(REMOTE_FS), "")
    sys.stdout.write(out)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)
if cmd == "restart-kernel":
    print("Kernel restarted")
    sys.exit(0)
if cmd == "stop":
    if "--all" in rest:
        save_s({{}})
        print("Stopped all")
    else:
        name = get_flag("-s", "default")
        s = load_s()
        s.pop(name, None)
        save_s(s)
        print(f"Stopped {{name}}")
    sys.exit(0)
print(f"Unknown command: {{cmd}}", file=sys.stderr)
sys.exit(2)
"""


class ImageStudioUnitTests(unittest.TestCase):
    def test_all_17_presets_and_aliases(self) -> None:
        self.assertEqual(len(IMAGE_MODELS), 17)
        self.assertEqual(set(IMAGE_MODELS.keys()), set(remote_worker.MODEL_SPECS.keys()))
        self.assertEqual(normalize_image_model(None), "z-image-turbo")
        self.assertEqual(normalize_image_model("flux"), "flux-1-schnell")
        self.assertEqual(normalize_image_model("kontext"), "flux-1-kontext-dev")
        self.assertEqual(normalize_image_model("flux2"), "flux-2-dev")
        self.assertEqual(normalize_image_model("flux2-klein"), "flux-2-klein-4b")
        self.assertEqual(normalize_image_model("klein-4b"), "flux-2-klein-4b")
        self.assertFalse(IMAGE_MODELS["flux-2-klein-4b"]["gated"])
        self.assertEqual(IMAGE_MODELS["flux-2-klein-4b"]["license"], "Apache-2.0")
        self.assertEqual(normalize_image_model("qwen"), "qwen-image")
        self.assertEqual(normalize_image_model("qwen-edit"), "qwen-image-edit")
        self.assertEqual(normalize_image_model("zimage"), "z-image-turbo")
        self.assertEqual(normalize_image_model("sd3.5"), "sd-3.5-large")
        self.assertEqual(normalize_image_model("sdxl"), "sdxl-base")
        self.assertEqual(normalize_image_model("hidream-i1-full"), "hidream-i1-full")
        with self.assertRaises(ValueError):
            normalize_image_model("nonexistent-image-model")

    def test_aspect_ratio_and_stride_snapping(self) -> None:
        for ar, (pw, ph) in ASPECT_RATIO_PRESETS.items():
            w, h = resolve_image_dimensions(IMAGE_MODELS["flux-1-schnell"], aspect_ratio=ar)
            self.assertEqual((w, h), (pw, ph))
            self.assertEqual(w % 16, 0)
            self.assertEqual(h % 16, 0)
        # SDXL stride is 8
        w, h = resolve_image_dimensions(IMAGE_MODELS["sdxl-base"], width=771, height=1027)
        self.assertEqual(w % 8, 0)
        self.assertEqual(h % 8, 0)

    def test_config_ignores_template_placeholders(self) -> None:
        old = dict(os.environ)
        try:
            os.environ["COLAB_GPU"] = "{{config.defaultGpu}}"
            os.environ["COLAB_IMAGE_MODEL"] = "{{config.defaultModel}}"
            os.environ["HF_TOKEN"] = "{{secret.hfToken}}"
            os.environ["COLAB_HIGH_MEM"] = "{{config.highMem}}"
            cfg = load_config()
            self.assertEqual(cfg.gpu, "AUTO")
            self.assertEqual(cfg.default_model, "z-image-turbo")
            self.assertTrue(cfg.high_mem)
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_gpu_ladder_parser(self) -> None:
        ladder = parse_gpu_ladder("H100:hm, A100:hm, L4, T4:hm")
        self.assertEqual(ladder, (("H100", True), ("A100", True), ("L4", False), ("T4", True)))

    def test_manifest_consistency(self) -> None:
        manifest_path = PACKAGE_ROOT / "manifest.avemo.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["slug"], "colab-image-studio")
        self.assertEqual(manifest["name"], "Colab Image Studio")
        self.assertEqual(manifest["category"], "automation")
        self.assertEqual(manifest["driver"]["kind"], "mcp")
        self.assertEqual(manifest["driver"]["transport"], "stdio")
        self.assertEqual(
            [a["name"] for a in manifest["actions"]],
            [t["name"] for t in TOOL_DEFINITIONS],
        )
        self.assertEqual(manifest["configSchema"]["defaultModel"]["enum"], list(VALID_IMAGE_MODELS))
        gen_action = next(a for a in manifest["actions"] if a["name"] == "image_generate")
        self.assertEqual(gen_action["inputSchema"]["properties"]["model"]["enum"], list(VALID_IMAGE_MODELS))

    def test_mode_pipeline_selection(self) -> None:
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-1-schnell"], "t2i"),
            "FluxPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-1-schnell"], "i2i"),
            "AutoPipelineForImage2Image",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-1-kontext-dev"], "i2i_edit"),
            "FluxKontextPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-2-dev"], "multi_ref"),
            "Flux2Pipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-2-klein-4b"], "t2i"),
            "Flux2KleinPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["flux-2-klein-4b"], "multi_ref"),
            "Flux2KleinPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["z-image-turbo"], "i2i"),
            "ZImageImg2ImgPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["z-image-turbo"], "inpaint"),
            "ZImageInpaintPipeline",
        )
        self.assertEqual(
            remote_worker._select_pipeline_class_name(remote_worker.MODEL_SPECS["sdxl-base"], "inpaint"),
            "AutoPipelineForInpainting",
        )


class ImageStudioIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="image_studio_test_")
        self.tmp = Path(self._tmp.name)
        self.fake_bin = self.tmp / "fake_colab"
        self.fake_bin.write_text(FAKE_COLAB_SCRIPT.format(python=sys.executable), encoding="utf-8")
        self.fake_bin.chmod(self.fake_bin.stat().st_mode | stat.S_IXUSR)
        self.fake_state = self.tmp / "fake_state"
        self._old_env = dict(os.environ)
        os.environ["FAKE_COLAB_STATE"] = str(self.fake_state)
        os.environ["FAKE_503_GPUS"] = "A100:hm,A100"

        self.cfg = ImageStudioConfig(
            colab_bin=str(self.fake_bin),
            session_name="test-img-session",
            gpu="AUTO",
            high_mem=True,
            output_dir=self.tmp / "outputs",
            state_dir=self.tmp / "state",
            default_model="demo",
        ).validate()
        self.client = ColabImageClient(self.cfg)
        self.server = ImageStudioMcpServer(self.client)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._old_env)
        self._tmp.cleanup()

    def test_auto_gpu_503_fallback_and_batch_demo_generate(self) -> None:
        # Prepare dummy reference + mask files to verify upload pipeline
        ref1 = self.tmp / "ref1.png"
        ref2 = self.tmp / "ref2.png"
        mask = self.tmp / "mask.png"
        remote_worker._write_minimal_png(ref1, 64, 64, 1)
        remote_worker._write_minimal_png(ref2, 64, 64, 2)
        remote_worker._write_minimal_png(mask, 64, 64, 3)

        # Start session with AUTO fallback (A100:hm & A100 return 503 -> falls back to L4:hm)
        start_res = self.client.start_session(gpu="AUTO", warmup=True, model="demo")
        self.assertTrue(start_res["ok"])
        self.assertEqual(start_res["gpu"], "L4")
        self.assertEqual(len(start_res["allocation_attempts"]), 3)

        # Batch generate 2 images with ref_image + ref_images + mask_image + stop_after
        gen = self.client.generate(
            prompt="Editorial architectural photograph of a glass conservatory",
            model="demo",
            ref_image=str(ref1),
            ref_images=[str(ref2)],
            mask_image=str(mask),
            params={"width": 256, "height": 256, "num_images": 2, "seed": 77, "output_format": "png"},
            stop_after=True,
        )
        self.assertTrue(gen["ok"])
        self.assertTrue(gen["session_stopped"])
        self.assertEqual(len(gen["output_paths"]), 2)
        for p_str in gen["output_paths"]:
            p = Path(p_str)
            self.assertTrue(p.is_file())
            self.assertGreater(p.stat().st_size, 100)

    def test_mcp_all_8_tools_roundtrip(self) -> None:
        init = self.server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init)
        self.assertEqual(init["result"]["serverInfo"]["name"], "colab-image-studio-mcp")

        listed = self.server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = [t["name"] for t in listed["result"]["tools"]]
        self.assertEqual(len(names), 10)
        self.assertIn("image_generate", names)
        self.assertIn("image_job_status", names)
        self.assertIn("image_job_cancel", names)

        for idx, (tool, args) in enumerate(
            [
                ("image_list_models", {}),
                ("image_doctor", {}),
                ("image_sessions", {}),
                ("image_status", {}),
                ("image_start_session", {"gpu": "AUTO", "model": "demo", "warmup": True}),
                ("image_status", {"probe_remote": True}),
                ("image_generate", {"prompt": "Minimalist zen garden", "model": "demo", "num_images": 2, "aspect_ratio": "16:9"}),
                ("image_restart_kernel", {}),
                ("image_stop_session", {}),
            ],
            start=10,
        ):
            resp = self.server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "tools/call",
                    "params": {"name": tool, "arguments": args},
                }
            )
            self.assertFalse(resp["result"].get("isError", False), f"Tool {tool} failed: {resp}")
            payload = json.loads(resp["result"]["content"][0]["text"])
            self.assertTrue(payload["ok"], f"Tool {tool} returned ok=False: {payload}")


if __name__ == "__main__":
    unittest.main()
