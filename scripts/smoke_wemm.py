#!/usr/bin/env python3
"""WeMM-Video-9B Transformers smoke test: text + video+audio.

Run through scripts/run_wemm_smoke.sh so PYTHONPATH/LD_LIBRARY_PATH point at the
persistent WeMM runtime (Transformers 5.2 / HF Hub 1.3 / torchcodec 0.10 / FFmpeg 8).
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_MODEL = "/root/group-shared/voiceprint/models/a800_2gpus/code/model_weights/WeMM-Video-9B"
DEFAULT_VIDEO = "/root/code/github_repos/avtse-data-engine/outputs/demo_production_v2p3/demo/media_02/training_01_mixture.mp4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--video", default=DEFAULT_VIDEO)
    ap.add_argument("--text-prompt", default="A 20-minute meeting starts at 09:45. When does it end?")
    ap.add_argument("--video-prompt", default="Describe the scene and summarize the speech.")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--text-only", action="store_true")
    args = ap.parse_args()

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()
    print("load_s", round(time.time() - t0, 1), "device", model.device, flush=True)

    def ask(prompt: str, *media: dict) -> str:
        content = [*media, {"type": "text", "text": prompt}]
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(device=model.device, dtype=model.dtype)
        t = time.time()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        answer_ids = output[0, inputs.input_ids.shape[1] :]
        print(f"generate_s {time.time() - t:.1f}", flush=True)
        return processor.tokenizer.decode(answer_ids, skip_special_tokens=True)

    print("TEXT:", ask(args.text_prompt), flush=True)
    if not args.text_only:
        clip = dict(video=args.video, fps=1.0, min_frames=4, max_frames=16, total_pixels=262144)
        print("VIDEO_AUDIO:", ask(args.video_prompt, {"type": "video_audio", **clip}), flush=True)
    if torch.cuda.is_available():
        print("max_cuda_alloc_gb", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
