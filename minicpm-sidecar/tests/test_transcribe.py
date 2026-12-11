"""Push-to-talk speech-to-text: /api/stt/* + /api/transcribe with the
whisper-server subprocess mocked out, plus WhisperServer path/argv rules."""

from __future__ import annotations

import struct
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from gateway import server as server_mod
from gateway import whisper_client


def _wav(n_samples: int = 160) -> bytes:
    data = b"\x00\x00" * n_samples
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
    return header + fmt + b"data" + struct.pack("<I", len(data)) + data


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"x")
    monkeypatch.setenv("MINICPM_ADAPTER_DIR", str(tmp_path / "adapters"))
    with patch.object(server_mod, "LlamaServer") as MockLlama, \
         patch.object(server_mod, "WhisperServer") as MockWhisper:
        llama = MockLlama.return_value
        llama.start = AsyncMock()
        llama.stop = AsyncMock()
        llama.model_path = model
        llama.alive = True
        whisper = MockWhisper.return_value
        whisper.info.return_value = {"status": "idle", "error": None}
        whisper.prepare = AsyncMock(return_value={"status": "ready", "error": None})
        whisper.transcribe = AsyncMock(return_value="hello pet")
        whisper.stop = AsyncMock()
        app = server_mod.build_app(initial_model=model)
        yield app, whisper, MockWhisper


def test_status_reports_whisper_info(stubbed):
    app, _, _ = stubbed
    with TestClient(app) as client:
        r = client.get("/api/stt/status")
    assert r.status_code == 200
    assert r.json()["status"] == "idle"


def test_prepare_returns_503_when_engine_fails(stubbed):
    app, whisper, _ = stubbed
    whisper.prepare.return_value = {"status": "error", "error": "whisper-server not found"}
    with TestClient(app) as client:
        r = client.post("/api/stt/prepare")
    assert r.status_code == 503
    assert "not found" in r.json()["error"]


def test_transcribe_forwards_wav_and_language(stubbed):
    app, whisper, _ = stubbed
    wav = _wav()
    with TestClient(app) as client:
        r = client.post("/api/transcribe?language=en", content=wav,
                        headers={"content-type": "audio/wav"})
    assert r.status_code == 200
    assert r.json()["text"] == "hello pet"
    whisper.transcribe.assert_awaited_once_with(wav, language="en")


@pytest.mark.parametrize("body,status", [
    (b"", 400),
    (b"not a wav file at all", 415),
])
def test_transcribe_rejects_bad_input(stubbed, body, status):
    app, whisper, _ = stubbed
    with TestClient(app) as client:
        r = client.post("/api/transcribe", content=body)
    assert r.status_code == status
    whisper.transcribe.assert_not_awaited()


def test_transcribe_rejects_oversized_clip(stubbed, monkeypatch):
    app, whisper, _ = stubbed
    monkeypatch.setattr(server_mod, "MAX_CLIP_BYTES", 100)
    with TestClient(app) as client:
        r = client.post("/api/transcribe", content=_wav(1000))
    assert r.status_code == 413
    whisper.transcribe.assert_not_awaited()


def test_transcribe_maps_engine_errors_to_503(stubbed):
    app, whisper, _ = stubbed
    whisper.transcribe.side_effect = RuntimeError("speech-to-text is not available")
    with TestClient(app) as client:
        r = client.post("/api/transcribe", content=_wav())
    assert r.status_code == 503
    assert "not available" in r.json()["error"]


def test_whisper_stopped_on_shutdown(stubbed):
    app, whisper, _ = stubbed
    with TestClient(app):
        pass
    whisper.stop.assert_awaited_once()


def test_whisper_model_lives_next_to_llm_models(stubbed, tmp_path):
    _, _, MockWhisper = stubbed
    assert MockWhisper.call_args.kwargs["model_root"] == tmp_path


# ── WhisperServer unit rules ────────────────────────────────────────────────


def test_default_model_path_and_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("MINICPM_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("MINICPM_WHISPER_MODEL_FILE", raising=False)
    assert whisper_client.default_model_path(tmp_path) == \
        tmp_path / "whisper" / whisper_client.DEFAULT_WHISPER_MODEL
    monkeypatch.setenv("MINICPM_WHISPER_MODEL_FILE", "ggml-small.bin")
    assert whisper_client.default_model_path(tmp_path).name == "ggml-small.bin"
    monkeypatch.setenv("MINICPM_WHISPER_MODEL", str(tmp_path / "custom.bin"))
    assert whisper_client.default_model_path(tmp_path) == tmp_path / "custom.bin"


def test_binary_override_is_searched_first(tmp_path, monkeypatch):
    fake = tmp_path / "whisper-server"
    fake.write_bytes(b"")
    monkeypatch.setenv("MINICPM_WHISPER_SERVER", str(fake))
    assert whisper_client.candidate_binary_paths()[0] == fake


def test_argv_binds_loopback_and_autodetects_language(tmp_path):
    ws = whisper_client.WhisperServer(model_root=tmp_path, threads=4)
    ws.port = 18801
    argv = ws._argv(Path("/bin/whisper-server"))
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("--port") + 1] == "18801"
    assert argv[argv.index("--language") + 1] == "auto"
    assert argv[argv.index("--threads") + 1] == "4"


@pytest.mark.asyncio
async def test_prepare_reports_missing_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_client, "candidate_binary_paths", lambda: [tmp_path / "nope"])
    ws = whisper_client.WhisperServer(model_root=tmp_path)
    info = await ws.prepare()
    assert info["status"] == "error"
    assert "build-whisper.sh" in info["error"]
