"""Unified OpenAI-Compatible Multimodal (Video + Audio) Client for 2026 Omni LLMs.

Works with OpenAI-compatible `/chat/completions` endpoints:
  - Self-hosted 2xA800 vLLM / SGLang (`Qwen3-Omni-30B-A3B`, `Nemotron-3-Nano-Omni`;
    `WeMM-Video-9B` requires its patched vLLM and is optional);
  - Cloud / internal Omni gateways (`qwen3.8-omni-flash`, `gemini-3.8-flash`,
    `gemini-3.1-pro`, `gemini-4-hydrogen`).

Model-specific media fields may need adapters; the default is 2 fps JPEG frames + WAV.
Security invariant: NEVER hardcodes API keys; resolves credentials strictly from environment variables.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any
import urllib.request

import cv2
import numpy as np


@dataclass(frozen=True)
class OmniModelEndpoint:
    name: str
    base_url: str
    model_id: str
    api_key_env: str = "AVTSE_OMNI_API_KEY"
    media_mode: str = "frames_plus_audio"  # "frames_plus_audio" | "video_url" | "audio_only"
    sample_fps: float = 2.0
    max_frames: int = 24
    timeout_sec: float = 90.0

    def resolve_api_key(self) -> str:
        return (
            os.environ.get(self.api_key_env)
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"  # Local vLLM / SGLang servers typically accept "EMPTY"
        )


def encode_frames_to_content_parts(
    frames_rgb: np.ndarray,
    *,
    src_fps: float = 25.0,
    sample_fps: float = 2.0,
    max_frames: int = 24,
    jpeg_quality: int = 80,
) -> list[dict[str, Any]]:
    """Sample representative frames from `(T, H, W, 3)` RGB array as OpenAI `image_url` data URIs."""
    T = int(len(frames_rgb))
    if T == 0:
        return []
    step = max(1, int(round(src_fps / max(0.5, sample_fps))))
    idxs = list(range(0, T, step))
    if len(idxs) > max_frames:
        lin = np.linspace(0, len(idxs) - 1, max_frames).astype(int)
        idxs = [idxs[int(i)] for i in lin]
    parts: list[dict[str, Any]] = []
    for t in idxs:
        bgr = cv2.cvtColor(np.asarray(frames_rgb[t], dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if ok:
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


def encode_wav_bytes_to_audio_part(wav_bytes: bytes, *, audio_format: str = "wav") -> dict[str, Any]:
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": b64, "format": audio_format}}


class OpenAICompatibleOmniClient:
    """Zero-dependency HTTP client speaking `/chat/completions` to local vLLM or cloud Omni APIs."""

    def __init__(self, endpoint: OmniModelEndpoint) -> None:
        self.endpoint = endpoint

    def build_chat_payload(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        frames_rgb: np.ndarray | None = None,
        wav_bytes: bytes | None = None,
        mp4_path: str | Path | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        mode = self.endpoint.media_mode
        if mode == "video_url":
            if mp4_path is None or not Path(mp4_path).is_file():
                raise ValueError(f"media_mode='video_url' requires an existing mp4_path, got {mp4_path!r}")
            b64_v = base64.b64encode(Path(mp4_path).read_bytes()).decode("ascii")
            content.append({"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64_v}"}})
        elif mode == "frames_plus_audio":
            if frames_rgb is not None and len(frames_rgb) > 0:
                content.extend(
                    encode_frames_to_content_parts(
                        frames_rgb,
                        sample_fps=self.endpoint.sample_fps,
                        max_frames=self.endpoint.max_frames,
                    )
                )
            if wav_bytes:
                content.append(encode_wav_bytes_to_audio_part(wav_bytes, audio_format="wav"))
        elif mode == "audio_only" and wav_bytes:
            content.append(encode_wav_bytes_to_audio_part(wav_bytes, audio_format="wav"))

        content.append({"type": "text", "text": user_prompt})
        return {
            "model": self.endpoint.model_id,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }

    def infer_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        frames_rgb: np.ndarray | None = None,
        wav_bytes: bytes | None = None,
        mp4_path: str | Path | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
        payload = self.build_chat_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            frames_rgb=frames_rgb,
            wav_bytes=wav_bytes,
            mp4_path=mp4_path,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.endpoint.resolve_api_key()}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.endpoint.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg_content = body["choices"][0]["message"].get("content")
        if isinstance(msg_content, list):
            parts = [str(p.get("text", "")) for p in msg_content if isinstance(p, dict) and p.get("type") == "text"]
            return "\n".join(parts).strip()
        return "" if msg_content is None else str(msg_content)
