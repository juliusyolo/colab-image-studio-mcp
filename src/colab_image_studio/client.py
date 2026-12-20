"""Cross-platform Colab Image Studio client with AUTO GPU fallback and self-healing."""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .config import ImageStudioConfig, normalize_gpu, normalize_tpu
from .models import IMAGE_MODELS, list_models_payload, normalize_image_model

try:
    import fcntl  # type: ignore
except ImportError:
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None  # type: ignore

RESULT_SENTINEL = "__COLAB_IMAGE_STUDIO_RESULT_JSON__:"

_STALE_PATTERNS = (
    "session not found",
    "no active session",
    "assignment not found",
    "kernel not found",
    "runtime not found",
    "runtime disconnected",
    "kernel died",
    "websocketconnectionclosedexception",
    "connection is already closed",
)

_CAPACITY_503_PATTERNS = (
    "http 503",
    "503",
    "temporarily unavailable",
    "no backend",
    "capacity",
    "unable to assign",
)

_TRANSIENT_NET_PATTERNS = (
    "connectionreseterror",
    "connection aborted",
    "connection reset by peer",
    "remotedisconnected",
    "ssleoferror",
    "unexpected eof while reading",
    "proxyerror",
    "tunnel connection failed",
)

_AUTH_ERR_PATTERNS = (
    "401",
    "403",
    "unauthorized",
    "unauthenticated",
    "invalid_grant",
    "refresherror",
    "credentials",
    "not logged in",
    "oauth",
)

_REMOTE_DISPATCH = """\
import importlib, os, sys
_root = os.environ["COLAB_IMAGE_REMOTE_ROOT"]
if _root not in sys.path:
    sys.path.insert(0, _root)
_wf = os.path.join(_root, "worker.py")
_st = os.stat(_wf)
_sig = (_st.st_mtime_ns, _st.st_size)
if "worker" in sys.modules:
    import worker
    if getattr(worker, "__image_studio_sig__", None) != _sig:
        worker = importlib.reload(worker)
else:
    import worker
worker.__image_studio_sig__ = _sig
worker.main_from_env()
"""


class ColabImageError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        returncode: Optional[int] = None,
        stdout: str = "",
        stderr: str = "",
        remote_traceback: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.remote_traceback = remote_traceback


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_slug(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug[:max_len] or "image"


def _extract_sentinel(stdout: str) -> Optional[Dict[str, Any]]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith(RESULT_SENTINEL):
            return json.loads(s[len(RESULT_SENTINEL) :])
    return None


def _redact_args(args: List[str]) -> str:
    safe: List[str] = []
    for arg in args:
        if "=" in arg:
            k, _ = arg.split("=", 1)
            if any(tok in k.upper() for tok in ("TOKEN", "SECRET", "KEY", "PASSWORD")):
                safe.append(f"{k}=<REDACTED>")
                continue
        safe.append(arg)
    return " ".join(safe)


def _match_any(text: str, patterns: Tuple[str, ...]) -> bool:
    low = text.lower()
    return any(p in low for p in patterns)


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
_CT_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}


def _is_remote_public_http_url(value: Optional[str]) -> bool:
    if not value:
        return False
    raw = str(value).strip()
    if not raw.lower().startswith(("http://", "https://")):
        return False
    host = (urllib.parse.urlparse(raw).hostname or "").lower()
    if not host or host in {"localhost"} or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    except ValueError:
        pass
    return True


def _resolve_image_input(value: Optional[str], label: str, tmpdir: Path, idx: int = 0) -> Optional[Union[Path, str]]:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    if _is_remote_public_http_url(raw):
        return raw
    if raw.lower().startswith(("http://", "https://")):
        last_exc: Optional[Exception] = None
        data = b""
        ctype = ""
        for attempt in range(4):
            req = urllib.request.Request(raw, headers={"User-Agent": "colab-image-studio/1.1.5"})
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
            raise ColabImageError(f"Failed to download {label} URL: {last_exc}") from last_exc
        if not data:
            raise ColabImageError(f"Downloaded {label} URL is empty.")
        ext = Path(urllib.parse.urlparse(raw).path).suffix.lower()
        if ext not in _IMAGE_EXTS:
            ext = _CT_TO_EXT.get(ctype, ".png")
        dest = tmpdir / f"{_sanitize_slug(label, 18)}_{idx}{ext}"
        dest.write_bytes(data)
        return dest
    p = Path(os.path.expanduser(raw)).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{label} not found: {p}")
    return p


def _normalize_ext(output_format: Optional[str]) -> str:
    fmt = (output_format or "png").strip().lower()
    if fmt in {"jpg", "jpeg"}:
        return ".jpg"
    if fmt == "webp":
        return ".webp"
    return ".png"


class ColabImageClient:
    """Drives persistent Google Colab GPU VMs for mainstream open-source image models."""

    def __init__(self, config: ImageStudioConfig) -> None:
        self.config = config
        self._colab_bin: Optional[str] = None

    @property
    def colab_bin(self) -> str:
        if self._colab_bin is None:
            self._colab_bin = self.config.resolve_colab_bin()
        return self._colab_bin

    def _base_cmd(self) -> List[str]:
        cmd = [self.colab_bin]
        if self.config.auth_mode:
            cmd.extend(["--auth", self.config.auth_mode])
        if self.config.colab_state_config:
            cmd.extend(["--config", self.config.colab_state_config])
        return cmd

    def _subprocess_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        extra = [str(Path(sys.executable).resolve().parent), str(Path.home() / ".local" / "bin")]
        if os.name != "nt":
            extra.extend(["/opt/homebrew/bin", "/usr/local/bin"])
        parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        for p in extra:
            if p and p not in parts:
                parts.insert(0, p)
        env["PATH"] = os.pathsep.join(parts)
        return env

    def _run_colab(
        self,
        args: List[str],
        *,
        stdin_text: Optional[str] = None,
        timeout: Optional[float] = None,
        check: bool = True,
        retry_transient: bool = False,
    ) -> CommandResult:
        cmd = self._base_cmd() + args
        eff_timeout = timeout if timeout is not None else self.config.control_timeout
        max_attempts = 3 if retry_transient else 1
        res = CommandResult(1, "", "")
        stream_logs = os.environ.get("COLAB_IMAGE_STREAM_LOGS") == "1"
        if stream_logs:
            print(f"[colab-cli] $ {_redact_args(args)}", flush=True)
        for attempt in range(max_attempts):
            try:
                if stream_logs and args and args[0] in {"exec", "new", "upload", "download"}:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=self._subprocess_env(),
                        bufsize=1,
                    )
                    if stdin_text is not None and proc.stdin is not None:
                        try:
                            proc.stdin.write(stdin_text)
                            proc.stdin.close()
                        except Exception:
                            pass
                    out_chunks: List[str] = []
                    err_chunks: List[str] = []

                    def _pump(pipe: Any, bucket: List[str], tag: str) -> None:
                        if pipe is None:
                            return
                        try:
                            for line in pipe:
                                bucket.append(line)
                                if not line.startswith(RESULT_SENTINEL):
                                    sys.stdout.write(f"{tag}{line}")
                                    sys.stdout.flush()
                        finally:
                            try:
                                pipe.close()
                            except Exception:
                                pass

                    t_out = threading.Thread(target=_pump, args=(proc.stdout, out_chunks, ""), daemon=True)
                    t_err = threading.Thread(target=_pump, args=(proc.stderr, err_chunks, "[stderr] "), daemon=True)
                    t_out.start()
                    t_err.start()
                    try:
                        rc = proc.wait(timeout=eff_timeout)
                    except subprocess.TimeoutExpired as exc:
                        proc.kill()
                        t_out.join(timeout=2.0)
                        t_err.join(timeout=2.0)
                        raise ColabImageError(
                            f"Colab CLI timed out after {eff_timeout:.0f}s: {_redact_args(args)}",
                            stdout="".join(out_chunks),
                            stderr="".join(err_chunks),
                        ) from exc
                    t_out.join(timeout=2.0)
                    t_err.join(timeout=2.0)
                    res = CommandResult(rc, "".join(out_chunks), "".join(err_chunks))
                else:
                    kw: Dict[str, Any] = {
                        "capture_output": True,
                        "text": True,
                        "timeout": eff_timeout,
                        "env": self._subprocess_env(),
                        "check": False,
                    }
                    if stdin_text is not None:
                        kw["input"] = stdin_text
                    else:
                        kw["stdin"] = subprocess.DEVNULL
                    proc = subprocess.run(cmd, **kw)
                    res = CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
            except subprocess.TimeoutExpired as exc:
                raise ColabImageError(
                    f"Colab CLI timed out after {eff_timeout:.0f}s: {_redact_args(args)}",
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                ) from exc

            if res.returncode == 0:
                return res
            if attempt + 1 < max_attempts and _match_any(
                f"{res.stdout}\n{res.stderr}", _TRANSIENT_NET_PATTERNS
            ):
                time.sleep(1.5 * (attempt + 1))
                continue
            break

        if check and res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabImageError(
                f"Colab CLI failed ({_redact_args(args)}): {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )
        return res

    @contextlib.contextmanager
    def _session_lock(self, session_name: str) -> Iterator[None]:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        lock_file = self.config.state_dir / f"session_{_sanitize_slug(session_name, 48)}.lock"
        with lock_file.open("a+b") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                fh.seek(0)
                if lock_file.stat().st_size == 0:
                    fh.write(b"\0")
                    fh.flush()
                    fh.seek(0)
                locked = False
                for _ in range(600):
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        time.sleep(0.2)
                try:
                    yield
                finally:
                    if locked:
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
            else:
                yield

    def _sync_file(self, name: str) -> Path:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        return self.config.state_dir / f"sync_{_sanitize_slug(name, 48)}.json"

    def _read_sync(self, name: str) -> Dict[str, Any]:
        p = self._sync_file(name)
        if not p.is_file():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_sync(self, name: str, data: Dict[str, Any]) -> None:
        self._sync_file(name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _clear_sync(self, name: str) -> None:
        p = self._sync_file(name)
        if p.is_file():
            p.unlink()

    def list_models(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "default_model": self.config.default_model,
            "models": list_models_payload(),
        }

    def doctor(self) -> Dict[str, Any]:
        report: Dict[str, Any] = {
            "ok": True,
            "colab_bin": None,
            "colab_version": None,
            "worker_script": str(self.config.worker_script),
            "worker_script_exists": self.config.worker_script.is_file(),
            "output_dir": str(self.config.output_dir),
            "state_dir": str(self.config.state_dir),
            "default_session": self.config.session_name,
            "default_gpu": self.config.gpu or "CPU",
            "default_high_mem": self.config.high_mem,
            "default_model": self.config.default_model,
            "supported_model_count": len(IMAGE_MODELS),
            "auth_mode": self.config.auth_mode,
            "hf_token_configured": bool(self.config.resolve_hf_token()),
            "sessions_output": "",
            "usage_output": "",
            "errors": [],
            "warnings": [],
            "setup_steps": [],
        }
        if not report["hf_token_configured"]:
            report["warnings"].append(
                "HF_TOKEN is not set locally. Ungated models (FLUX.1-schnell, Qwen-Image/Edit, "
                "Z-Image-Turbo, SDXL) work without a token; gated models (FLUX.1-dev/Kontext, "
                "FLUX.2-dev, SD 3.5, HiDream-I1) require HF_TOKEN."
            )

        try:
            report["colab_bin"] = self.colab_bin
        except Exception as exc:
            report["ok"] = False
            report["errors"].append(str(exc))
            report["setup_steps"].append("Install uv (https://docs.astral.sh/uv/) or `uv tool install google-colab-cli`.")
            return report

        ver = self._run_colab(["version"], check=False, timeout=20)
        if ver.returncode == 0:
            report["colab_version"] = ver.stdout.strip() or ver.stderr.strip()
        else:
            report["ok"] = False
            report["errors"].append(f"`colab version` failed: {ver.stderr.strip() or ver.stdout.strip()}")

        sess = self._run_colab(["sessions"], check=False, timeout=30, retry_transient=True)
        report["sessions_output"] = (sess.stdout + "\n" + sess.stderr).strip()
        if sess.returncode != 0:
            report["ok"] = False
            if _match_any(report["sessions_output"], _AUTH_ERR_PATTERNS) or "eof" in report["sessions_output"].lower():
                report["errors"].append("Google Colab CLI is not authenticated on this machine.")
                report["setup_steps"].append(
                    "Run `uvx --from google-colab-cli colab --auth oauth2 sessions` once in a terminal to complete Google OAuth sign-in."
                )
            else:
                report["errors"].append("`colab sessions` failed. Inspect `sessions_output` for details.")

        usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
        if usage.returncode == 0:
            report["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()
        return report

    def list_sessions(self) -> Dict[str, Any]:
        res = self._run_colab(["sessions"], timeout=30, retry_transient=True)
        return {"ok": True, "output": (res.stdout + "\n" + res.stderr).strip()}

    def session_exists(self, session_name: Optional[str] = None) -> bool:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        return res.returncode == 0 and not _match_any(f"{res.stdout}\n{res.stderr}", _STALE_PATTERNS)

    def status(
        self,
        session_name: Optional[str] = None,
        *,
        include_usage: bool = True,
        probe_remote: bool = False,
    ) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        combined = (res.stdout + "\n" + res.stderr).strip()
        active = res.returncode == 0 and not _match_any(combined, _STALE_PATTERNS)
        out: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "active": active,
            "status_output": combined,
            "default_gpu": self.config.gpu or "CPU",
            "default_model": self.config.default_model,
            "output_dir": str(self.config.output_dir),
        }
        if include_usage:
            usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
            if usage.returncode == 0:
                out["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()
        if active and probe_remote:
            try:
                out["remote_probe"] = self._execute_worker(name, {"action": "probe"}, wall_timeout=60.0)
            except Exception as exc:
                out["remote_probe_error"] = str(exc)
        return out

    def _provision_vm(
        self, *, name: str, gpu: Optional[str], tpu: Optional[str], high_mem: bool
    ) -> Tuple[str, List[Dict[str, Any]]]:
        attempts: List[Dict[str, Any]] = []
        if tpu:
            args = ["new", "-s", name, "--tpu", tpu] + (["--high-mem"] if high_mem else [])
            self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
            attempts.append({"target": f"TPU:{tpu}", "high_mem": high_mem, "ok": True})
            return f"TPU:{tpu}", attempts

        candidates = (
            list(self.config.gpu_fallback_ladder)
            if gpu == "AUTO"
            else [(gpu, high_mem)]
        )
        last_exc: Optional[ColabImageError] = None
        for cg, chm in candidates:
            args = ["new", "-s", name]
            if cg:
                args.extend(["--gpu", cg])
            if chm:
                args.append("--high-mem")
            try:
                self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
                attempts.append({"gpu": cg or "CPU", "high_mem": chm, "ok": True})
                return cg or "CPU", attempts
            except ColabImageError as exc:
                last_exc = exc
                attempts.append({"gpu": cg or "CPU", "high_mem": chm, "ok": False, "error": str(exc)[:260]})
                if gpu == "AUTO" and _match_any(f"{exc}\n{exc.stdout}\n{exc.stderr}", _CAPACITY_503_PATTERNS):
                    time.sleep(2.0)
                    continue
                raise
        raise last_exc or ColabImageError("Failed to allocate any Colab GPU.")

    def _ensure_worker(self, name: str, *, force: bool = False) -> None:
        wp = self.config.worker_script
        if not wp.is_file():
            raise FileNotFoundError(f"Worker script not found: {wp}")
        whash = _sha256_file(wp)
        st = self._read_sync(name)
        need_dirs = force or st.get("remote_root") != self.config.remote_root
        need_up = force or need_dirs or st.get("worker_sha256") != whash
        if need_dirs:
            code = (
                "import os\n"
                "r = os.environ['COLAB_IMAGE_REMOTE_ROOT']\n"
                "for s in ('', 'inputs', 'jobs', 'outputs'):\n"
                "    os.makedirs(os.path.join(r, s) if s else r, exist_ok=True)\n"
                "print('DIRS_OK')\n"
            )
            self._run_colab(
                ["exec", "-s", name, "--timeout", "60", "--env", f"COLAB_IMAGE_REMOTE_ROOT={self.config.remote_root}"],
                stdin_text=code,
                timeout=90,
            )
        if need_up:
            self._run_colab(["upload", "-s", name, str(wp), f"{self.config.remote_root}/worker.py"], timeout=120, retry_transient=True)
            st["remote_root"] = self.config.remote_root
            st["worker_sha256"] = whash
            st["synced_at"] = time.time()
            self._write_sync(name, st)

    def _execute_worker(self, name: str, job: Dict[str, Any], *, wall_timeout: float) -> Dict[str, Any]:
        jid = job.get("job_id") or uuid.uuid4().hex[:12]
        r_job = f"{self.config.remote_root}/jobs/job_{jid}.json"
        r_res = f"{self.config.remote_root}/jobs/result_{jid}.json"
        payload = dict(job)
        payload["job_id"] = jid
        payload["result_path"] = r_res

        with tempfile.TemporaryDirectory(prefix="colab_image_job_") as tmpdir:
            lj = Path(tmpdir) / f"job_{jid}.json"
            lj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self._run_colab(["upload", "-s", name, str(lj), r_job], timeout=60, retry_transient=True)

            exec_args = [
                "exec",
                "-s",
                name,
                "--timeout",
                str(self.config.exec_idle_timeout),
                "--env",
                f"COLAB_IMAGE_REMOTE_ROOT={self.config.remote_root}",
                "--env",
                f"COLAB_IMAGE_JOB_PATH={r_job}",
                "--env",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "--env",
                "HF_XET_HIGH_PERFORMANCE=1",
            ]
            tok = self.config.resolve_hf_token()
            if tok:
                exec_args.extend(["--env", f"HF_TOKEN={tok}"])
            res = self._run_colab(exec_args, stdin_text=_REMOTE_DISPATCH, timeout=wall_timeout, check=False)

            parsed = _extract_sentinel(res.stdout)
            if parsed is None:
                lr = Path(tmpdir) / f"result_{jid}.json"
                dl = self._run_colab(["download", "-s", name, r_res, str(lr)], check=False, timeout=60)
                if dl.returncode == 0 and lr.is_file():
                    parsed = json.loads(lr.read_text(encoding="utf-8"))

            if parsed is not None:
                if not parsed.get("ok"):
                    raise ColabImageError(
                        f"Remote image worker error: {parsed.get('error', 'Unknown error')}",
                        returncode=res.returncode,
                        stdout=res.stdout,
                        stderr=res.stderr,
                        remote_traceback=str(parsed.get("traceback", "")),
                    )
                return parsed

            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabImageError(
                f"Remote Colab execution did not return structured result: {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )

    def start_session(
        self,
        *,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: Optional[bool] = None,
        warmup: bool = False,
        model: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        force_recreate: bool = False,
    ) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        ctpu = normalize_tpu(tpu) if tpu is not None else self.config.tpu
        chm = self.config.high_mem if high_mem is None else high_mem
        cmodel = normalize_image_model(model) if model is not None else self.config.default_model
        with self._session_lock(name):
            return self._start_unlocked(
                name=name,
                gpu=cgpu,
                tpu=ctpu,
                high_mem=chm,
                warmup=warmup,
                model=cmodel,
                params=params or {},
                force_recreate=force_recreate,
            )

    def _start_unlocked(
        self,
        *,
        name: str,
        gpu: Optional[str],
        tpu: Optional[str],
        high_mem: bool,
        warmup: bool,
        model: str,
        params: Dict[str, Any],
        force_recreate: bool,
    ) -> Dict[str, Any]:
        t0 = time.time()
        created = False
        alloc_gpu = gpu or (f"TPU:{tpu}" if tpu else "CPU")
        attempts: List[Dict[str, Any]] = []
        if force_recreate and self.session_exists(name):
            self._run_colab(["stop", "-s", name], check=False, timeout=60)
            self._clear_sync(name)
        if not self.session_exists(name):
            alloc_gpu, attempts = self._provision_vm(name=name, gpu=gpu, tpu=tpu, high_mem=high_mem)
            self._clear_sync(name)
            created = True
        self._ensure_worker(name, force=created)

        warm_res = None
        if warmup:
            merged = dict(self.config.default_params)
            merged.update(params)
            warm_res = self._execute_worker(
                name,
                {"action": "warmup", "model": model, "params": merged},
                wall_timeout=self.config.job_wall_timeout,
            )
        out: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "created": created,
            "reused": not created,
            "gpu": alloc_gpu,
            "model": model,
            "worker_synced": True,
            "warmup": warm_res,
            "elapsed_seconds": round(time.time() - t0, 3),
        }
        if attempts:
            out["allocation_attempts"] = attempts
        return out

    def generate(
        self,
        *,
        prompt: str,
        model: Optional[str] = None,
        ref_image: Optional[str] = None,
        ref_images: Optional[Sequence[str]] = None,
        mask_image: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        reload_model: bool = False,
        auto_start: Optional[bool] = None,
        stop_after: bool = False,
    ) -> Dict[str, Any]:
        if not prompt or not prompt.strip():
            raise ValueError("`prompt` must be a non-empty string.")

        cmodel = normalize_image_model(model) if model is not None else self.config.default_model

        name = session_name or self.config.session_name
        cgpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        allow_auto = self.config.auto_start if auto_start is None else auto_start
        out_dir = Path(os.path.expanduser(output_dir)).resolve() if output_dir else self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        merged = dict(self.config.default_params)
        if params:
            merged.update(params)

        ext = _normalize_ext(merged.get("output_format"))
        jid = uuid.uuid4().hex[:10]
        ts = time.strftime("%Y%m%d_%H%M%S")
        if output_name:
            safe_name = os.path.basename(output_name.strip())
            if safe_name in {"", ".", ".."}:
                raise ValueError(f"Invalid output_name: '{output_name}'")
            if not os.path.splitext(safe_name)[1]:
                safe_name += ext
        else:
            safe_name = f"{_sanitize_slug(cmodel, 18)}_{ts}_{_sanitize_slug(prompt, 20)}_{jid}{ext}"

        remote_out = f"{self.config.remote_root}/outputs/{safe_name}"

        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="colab_image_refs_") as ref_tmp:
            ref_tmp_p = Path(ref_tmp)
            local_refs: List[Union[Path, str]] = []
            seen_raw: List[str] = []
            if ref_image:
                seen_raw.append(str(ref_image).strip())
            if ref_images:
                for item in ref_images:
                    s = str(item).strip() if item else ""
                    if s and s not in seen_raw:
                        seen_raw.append(s)
            for idx, raw_ref in enumerate(seen_raw):
                rp = _resolve_image_input(raw_ref, "Reference image", ref_tmp_p, idx=idx)
                if rp and rp not in local_refs:
                    local_refs.append(rp)
            mask_p = _resolve_image_input(mask_image, "Mask image", ref_tmp_p, idx=99)

            with self._session_lock(name):
                recreated = False
                if not self.session_exists(name):
                    if not allow_auto:
                        raise ColabImageError(f"Session '{name}' is not active and auto_start is disabled.")
                    self._start_unlocked(
                        name=name,
                        gpu=cgpu,
                        tpu=self.config.tpu,
                        high_mem=self.config.high_mem,
                        warmup=False,
                        model=cmodel,
                        params=merged,
                        force_recreate=False,
                    )
                    recreated = True

                remote_res: Optional[Dict[str, Any]] = None
                last_err: Optional[Exception] = None
                for attempt in range(2):
                    try:
                        if not recreated and attempt == 0:
                            self._ensure_worker(name, force=False)
                        r_refs: List[str] = []
                        for idx, rp in enumerate(local_refs):
                            if isinstance(rp, str):
                                r_refs.append(rp)
                            else:
                                r_path = f"{self.config.remote_root}/inputs/ref_{jid}_{idx}{rp.suffix or '.png'}"
                                self._run_colab(["upload", "-s", name, str(rp), r_path], timeout=120, retry_transient=True)
                                r_refs.append(r_path)
                        r_mask = None
                        if mask_p:
                            if isinstance(mask_p, str):
                                r_mask = mask_p
                            else:
                                r_mask = f"{self.config.remote_root}/inputs/mask_{jid}{mask_p.suffix or '.png'}"
                                self._run_colab(["upload", "-s", name, str(mask_p), r_mask], timeout=120, retry_transient=True)

                        remote_res = self._execute_worker(
                            name,
                            {
                                "action": "generate",
                                "job_id": jid,
                                "model": cmodel,
                                "prompt": prompt,
                                "ref_image_path": r_refs[0] if r_refs else None,
                                "ref_image_paths": r_refs,
                                "mask_image_path": r_mask,
                                "output_path": remote_out,
                                "params": merged,
                                "reload_model": reload_model,
                            },
                            wall_timeout=self.config.job_wall_timeout,
                        )
                        break
                    except ColabImageError as exc:
                        last_err = exc
                        is_worker = str(exc).startswith("Remote image worker error:")
                        if (
                            attempt == 0
                            and allow_auto
                            and not is_worker
                            and _match_any(f"{exc}\n{exc.stdout}\n{exc.stderr}", _STALE_PATTERNS)
                        ):
                            self._start_unlocked(
                                name=name,
                                gpu=cgpu,
                                tpu=self.config.tpu,
                                high_mem=self.config.high_mem,
                                warmup=False,
                                model=cmodel,
                                params=merged,
                                force_recreate=True,
                            )
                            recreated = True
                            continue
                        raise

                if remote_res is None:
                    raise last_err or ColabImageError("Image generation failed unexpectedly.")

                remote_paths = remote_res.get("output_paths")
                if not isinstance(remote_paths, list) or not remote_paths:
                    remote_paths = [str(remote_res.get("output_path") or remote_out)]

                local_paths: List[Path] = []
                for r_file in remote_paths:
                    fname = os.path.basename(str(r_file))
                    dest = out_dir / fname
                    self._run_colab(["download", "-s", name, str(r_file), str(dest)], timeout=300, retry_transient=True)
                    if not dest.is_file() or dest.stat().st_size == 0:
                        raise ColabImageError(f"Downloaded image is missing or empty: {dest}")
                    local_paths.append(dest)

                stopped = False
                if stop_after:
                    self._run_colab(["stop", "-s", name], check=False, timeout=60)
                    self._clear_sync(name)
                    stopped = True

        sizes = [p.stat().st_size for p in local_paths]
        return {
            "ok": True,
            "model": cmodel,
            "output_path": str(local_paths[0]),
            "output_paths": [str(p) for p in local_paths],
            "file_size_bytes": sizes[0],
            "file_sizes_bytes": sizes,
            "session": name,
            "session_created": recreated,
            "session_stopped": stopped,
            "model_cache_hit": bool(remote_res.get("cache_hit", False)),
            "elapsed_seconds": round(time.time() - t0, 3),
            "remote_elapsed_seconds": remote_res.get("elapsed_seconds"),
            "remote_metadata": remote_res.get("metadata", {}),
            "remote_runtime": remote_res.get("runtime", {}),
            "next_step_hint": (
                f"Saved {len(local_paths)} image(s) starting at {local_paths[0]}. "
                "Call image_stop_session when finished to stop Google Colab Compute Units billing."
            ),
        }

    def restart_kernel(self, session_name: Optional[str] = None) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["restart-kernel", "-s", name], timeout=60)
            return {"ok": True, "session": name, "output": (res.stdout + "\n" + res.stderr).strip()}

    def stop_session(self, *, session_name: Optional[str] = None, stop_all: bool = False) -> Dict[str, Any]:
        if stop_all:
            res = self._run_colab(["stop", "--all"], timeout=60)
            if self.config.state_dir.is_dir():
                for p in self.config.state_dir.glob("sync_*.json"):
                    p.unlink()
            return {"ok": True, "stopped_all": True, "output": (res.stdout + "\n" + res.stderr).strip()}
        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["stop", "-s", name], timeout=60)
            self._clear_sync(name)
            return {"ok": True, "session": name, "stopped": True, "output": (res.stdout + "\n" + res.stderr).strip()}
