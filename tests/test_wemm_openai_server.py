"""Unit tests for the WeMM OpenAI-compatible server content bridge."""
from __future__ import annotations

import base64
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = REPO_ROOT / "scripts" / "wemm_openai_server.py"


def _load_server_module():
    spec = importlib.util.spec_from_file_location("wemm_openai_server", SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_content_to_media_decodes_image_and_audio() -> None:
    mod = _load_server_module()
    image_b64 = base64.b64encode(b"fake-jpeg").decode("ascii")
    audio_b64 = base64.b64encode(b"fake-wav").decode("ascii")
    temps: list[Path] = []
    text, media = mod._content_to_media(
        [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            {"type": "text", "text": "hello"},
        ],
        temps,
    )
    assert text == "hello"
    assert [m["type"] for m in media] == ["image", "audio"]
    assert Path(media[0]["image"]).read_bytes() == b"fake-jpeg"
    assert Path(media[1]["audio"]).read_bytes() == b"fake-wav"
    assert len(temps) == 2
    for p in temps:
        p.unlink(missing_ok=True)


def test_data_uri_rejects_non_data_url() -> None:
    mod = _load_server_module()
    with pytest.raises(ValueError):
        mod._data_uri_bytes("https://example.com/x.jpg")
