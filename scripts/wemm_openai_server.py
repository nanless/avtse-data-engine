#!/usr/bin/env python3
"""Minimal OpenAI-compatible `/v1/chat/completions` server for WeMM-Video-9B.

This is a smoke/low-concurrency bridge, not a production vLLM replacement. It accepts
OpenAI-style text, image_url, input_audio, and video_url content parts and forwards
them to the local Transformers model.
"""
from __future__ import annotations

import argparse
import base64
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_MODEL = "/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B"
MAX_BODY_BYTES = 128 * 1024 * 1024
MAX_IMAGES = 8
TMP_ROOT = Path(tempfile.mkdtemp(prefix="wemm_openai_"))

PROCESSOR: Any = None
MODEL: Any = None
MODEL_LOCK = threading.Lock()
ARGS: argparse.Namespace | None = None


def _data_uri_bytes(uri: str) -> bytes:
    if not isinstance(uri, str) or not uri.startswith("data:") or "," not in uri:
        raise ValueError("only base64 data: URIs are supported")
    return base64.b64decode(uri.split(",", 1)[1])


def _content_to_media(content: Any, temps: list[Path]) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []
    text_parts: list[str] = []
    images: list[Path] = []
    audio: Path | None = None
    video: Path | None = None
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            text_parts.append(str(part.get("text", "")))
        elif kind == "image_url":
            raw = _data_uri_bytes(part["image_url"]["url"])
            p = TMP_ROOT / f"img_{time.time_ns()}_{len(images)}.jpg"
            p.write_bytes(raw)
            images.append(p)
            temps.append(p)
        elif kind == "input_audio":
            raw = base64.b64decode(part["input_audio"]["data"])
            p = TMP_ROOT / f"audio_{time.time_ns()}.wav"
            p.write_bytes(raw)
            audio = p
            temps.append(p)
        elif kind == "video_url":
            raw = _data_uri_bytes(part["video_url"]["url"])
            p = TMP_ROOT / f"video_{time.time_ns()}.mp4"
            p.write_bytes(raw)
            video = p
            temps.append(p)
    media: list[dict[str, Any]] = []
    if video is not None:
        media.append(
            {
                "type": "video_audio",
                "video": str(video),
                "fps": 2.0,
                "min_frames": 4,
                "max_frames": 16,
                "total_pixels": 262144,
            }
        )
    else:
        for p in images[:MAX_IMAGES]:
            media.append({"type": "image", "image": str(p)})
        if audio is not None:
            media.append({"type": "audio", "audio": str(audio)})
    return "\n".join(text_parts).strip(), media


def _generate(payload: dict[str, Any]) -> dict[str, Any]:
    if PROCESSOR is None or MODEL is None:
        raise RuntimeError("model not loaded")
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    system_parts: list[str] = []
    user_text: list[str] = []
    temps: list[Path] = []
    media: list[dict[str, Any]] = []
    try:
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")
            if role == "system":
                if isinstance(content, str):
                    system_parts.append(content)
                continue
            if role == "user":
                text, media_parts = _content_to_media(content, temps)
                if text:
                    user_text.append(text)
                media.extend(media_parts)
        prompt = "\n\n".join([*system_parts, *user_text]).strip()
        chat_content = [*media, {"type": "text", "text": prompt}]
        inputs = PROCESSOR.apply_chat_template(
            [{"role": "user", "content": chat_content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(device=MODEL.device, dtype=MODEL.dtype)
        max_new = int(payload.get("max_tokens") or (ARGS.max_new_tokens if ARGS else 512))
        max_new = max(1, min(max_new, 2048))
        with MODEL_LOCK, torch.inference_mode():
            output = MODEL.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        answer_ids = output[0, inputs.input_ids.shape[1] :]
        answer = PROCESSOR.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
        prompt_tokens = int(inputs.input_ids.shape[1])
        completion_tokens = int(answer_ids.shape[0])
        return {
            "answer": answer,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    finally:
        for p in temps:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    server_version = "WeMMOpenAI/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/health", "/v1/health"):
            self._send(200, {"ok": True, "model": ARGS.model if ARGS else DEFAULT_MODEL})
            return
        if self.path == "/v1/models":
            self._send(
                200,
                {
                    "object": "list",
                    "data": [{"id": ARGS.model if ARGS else DEFAULT_MODEL, "object": "model"}],
                },
            )
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY_BYTES:
                raise ValueError(f"invalid Content-Length: {n}")
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            t0 = time.time()
            result = _generate(payload)
            self._send(
                200,
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": ARGS.model if ARGS else DEFAULT_MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result["answer"]},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": result["completion_tokens"],
                        "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                    },
                    "elapsed_s": round(time.time() - t0, 2),
                },
            )
        except Exception as exc:
            self._send(500, {"error": repr(exc)})


def main() -> int:
    global PROCESSOR, MODEL, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ARGS = ap.parse_args()

    print("loading processor...", flush=True)
    PROCESSOR = AutoProcessor.from_pretrained(ARGS.model, trust_remote_code=True, local_files_only=True)
    print("loading model...", flush=True)
    MODEL = AutoModelForImageTextToText.from_pretrained(
        ARGS.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    if torch.cuda.is_available():
        print("max_cuda_alloc_gb", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
    print(f"READY http://{ARGS.host}:{ARGS.port}/v1", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
