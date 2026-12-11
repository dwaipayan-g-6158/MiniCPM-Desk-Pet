"""whisper.cpp `whisper-server` subprocess manager for push-to-talk.

Speech-to-text is optional and lazy: nothing is downloaded or spawned until
the chat bubble asks for voice. `prepare()` fetches the GGML model on first
use and starts `whisper-server`; `transcribe()` forwards a 16 kHz mono WAV
clip to its `/inference` endpoint and returns the text.

The binary lives in its own `whisper/` directory next to llama-server (see
scripts/build-whisper.sh) so the two ggml builds never share libraries.
"""

from __future__ import annotations

import asyncio
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

from .lifecycle import (
    cleanup_stale_llama_server,
    clear_pid_file,
    pdeathsig_preexec,
    write_pid_file,
)
from .llama_client import _find_free_port, _platform_triple
from .log_setup import get_logger

WHISPER_MODEL_REPO = "ggerganov/whisper.cpp"
# Multilingual (the pet speaks en/zh/ja/ko), ~57 MB, fast enough on CPU
# for short push-to-talk clips.
DEFAULT_WHISPER_MODEL = "ggml-base-q5_1.bin"
MAX_CLIP_BYTES = 16 * 1024 * 1024  # ~8 minutes of 16 kHz mono PCM16


def _exe() -> str:
    return "whisper-server.exe" if platform.system() == "Windows" else "whisper-server"


def candidate_binary_paths() -> list[Path]:
    """Where to look for whisper-server, in priority order.

    1. $MINICPM_WHISPER_SERVER (explicit override)
    2. Packaged: <sidecar-bin>/whisper/
    3. Dev: minicpm-sidecar/bin/<os>-<arch>/whisper/
    4. PATH (e.g. `brew install whisper-cpp`)
    """
    out: list[Path] = []
    override = os.environ.get("MINICPM_WHISPER_SERVER")
    if override:
        out.append(Path(override).expanduser())
    if getattr(sys, "frozen", False):
        out.append(Path(sys.executable).resolve().parent / "whisper" / _exe())
    else:
        pkg_root = Path(__file__).resolve().parent.parent
        out.append(pkg_root / "bin" / _platform_triple() / "whisper" / _exe())
    which = shutil.which(_exe())
    if which:
        out.append(Path(which))
    return out


def default_model_path(model_root: Optional[Path]) -> Path:
    override = os.environ.get("MINICPM_WHISPER_MODEL")
    if override:
        return Path(override).expanduser()
    name = os.environ.get("MINICPM_WHISPER_MODEL_FILE", DEFAULT_WHISPER_MODEL)
    root = model_root or (Path.home() / ".minicpm" / "models")
    return root / "whisper" / name


def _default_pid_file() -> Path:
    from .log_setup import resolve_log_dir  # local import: avoid cycle

    return resolve_log_dir() / "whisper-server.pid"


def _download_model(dest: Path) -> None:
    """Fetch the GGML model from Hugging Face (honours HF_ENDPOINT mirrors)."""
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=WHISPER_MODEL_REPO,
        filename=dest.name,
        local_dir=str(dest.parent),
    )
    if Path(downloaded).resolve() != dest.resolve():
        shutil.move(downloaded, dest)


class WhisperServer:
    """Owns one whisper-server subprocess, started on first use."""

    def __init__(self, *, model_root: Optional[Path], threads: Optional[int] = None) -> None:
        self.model_path = default_model_path(model_root)
        self.threads = threads
        self.host = "127.0.0.1"
        self.port = 0
        self.status = "idle"  # idle | downloading | starting | ready | error
        self.error: Optional[str] = None
        self.last_stderr: list[str] = []
        self._proc: Optional[subprocess.Popen] = None
        self._lock = asyncio.Lock()
        self._pid_file = _default_pid_file()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def binary(self) -> Optional[Path]:
        for cand in candidate_binary_paths():
            if cand.is_file():
                return cand
        return None

    def info(self) -> dict:
        binary = self.binary()
        return {
            "status": "ready" if self.alive else self.status,
            "error": self.error,
            "binary": str(binary) if binary else None,
            "model": str(self.model_path),
            "model_present": self.model_path.is_file(),
        }

    async def prepare(self) -> dict:
        """Download the model if needed and start whisper-server. Idempotent."""
        async with self._lock:
            if self.alive:
                return self.info()
            self.error = None
            try:
                binary = self.binary()
                if binary is None:
                    searched = ", ".join(str(p) for p in candidate_binary_paths())
                    raise FileNotFoundError(
                        "whisper-server not found. Build it with "
                        "minicpm-sidecar/scripts/build-whisper.sh "
                        f"(searched: {searched})"
                    )
                if not self.model_path.is_file():
                    self.status = "downloading"
                    get_logger().info("downloading whisper model -> %s", self.model_path)
                    await asyncio.to_thread(_download_model, self.model_path)
                self.status = "starting"
                await self._start(binary)
                self.status = "ready"
            except Exception as exc:
                self.status = "error"
                self.error = str(exc)
                get_logger().exception("whisper prepare failed: %s", exc)
            return self.info()

    def _argv(self, binary: Path) -> list[str]:
        argv = [
            str(binary),
            "--host", self.host,
            "--port", str(self.port),
            "--model", str(self.model_path),
            "--language", "auto",
            "--no-timestamps",
        ]
        if self.threads:
            argv += ["--threads", str(self.threads)]
        return argv

    async def _start(self, binary: Path) -> None:
        log = get_logger()
        cleanup_stale_llama_server(self._pid_file, expected_name="whisper-server")
        self.port = _find_free_port(18801, 18830)
        argv = self._argv(binary)
        log.info("spawn whisper-server: %s", " ".join(argv))
        kwargs: dict = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "bufsize": 1,
            # whisper-server resolves relative paths (e.g. its public dir)
            # from the cwd; keep it next to the binary.
            "cwd": str(binary.parent),
        }
        preexec = pdeathsig_preexec()
        if preexec is not None:
            kwargs["preexec_fn"] = preexec
        self._proc = subprocess.Popen(argv, **kwargs)
        write_pid_file(self._pid_file, self._proc.pid)
        self._spawn_tailer(self._proc)
        await self._await_ready(timeout=60.0)

    def _spawn_tailer(self, proc: subprocess.Popen) -> None:
        log = get_logger()

        def reader(stream, kind: str) -> None:
            try:
                for line in iter(stream.readline, ""):
                    line = line.rstrip()
                    if kind == "stderr":
                        self.last_stderr.append(line)
                        if len(self.last_stderr) > 80:
                            self.last_stderr.pop(0)
                    log.debug("[whisper-server] %s", line)
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        threading.Thread(target=reader, args=(proc.stdout, "stdout"), daemon=True).start()
        threading.Thread(target=reader, args=(proc.stderr, "stderr"), daemon=True).start()

    async def _await_ready(self, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=2.0) as probe:
            while time.monotonic() < deadline:
                if self._proc and self._proc.poll() is not None:
                    tail = "\n".join(self.last_stderr[-20:]) or "(no stderr)"
                    raise RuntimeError(
                        f"whisper-server exited early code={self._proc.returncode}\n{tail}"
                    )
                try:
                    # whisper-server serves its HTML page on / once the
                    # model has loaded.
                    r = await probe.get(f"http://{self.host}:{self.port}/")
                    if r.status_code < 500:
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.3)
        raise TimeoutError(f"whisper-server did not become ready in {timeout:.0f}s")

    async def transcribe(self, wav: bytes, *, language: Optional[str] = None) -> str:
        if not self.alive:
            info = await self.prepare()
            if info["status"] != "ready":
                raise RuntimeError(info.get("error") or "speech-to-text is not available")
        data = {"response_format": "json", "temperature": "0.0"}
        if language:
            data["language"] = language
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0)) as client:
            r = await client.post(
                f"http://{self.host}:{self.port}/inference",
                files={"file": ("clip.wav", wav, "audio/wav")},
                data=data,
            )
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise RuntimeError(str(body["error"]))
        return " ".join(str(body.get("text", "")).split())

    async def stop(self, *, timeout: float = 3.0) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                if platform.system() == "Windows":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGTERM)
            except Exception:
                pass
            for _ in range(int(timeout * 10)):
                if proc.poll() is not None:
                    break
                await asyncio.sleep(0.1)
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
        clear_pid_file(self._pid_file)
        if self.status == "ready":
            self.status = "idle"
