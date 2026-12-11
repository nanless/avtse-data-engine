#!/usr/bin/env bash
# Run the WeMM-Video-9B OpenAI-compatible smoke server with the persistent runtime.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${WEMM_RUNTIME:-/root/group-shared/voiceprint/models/a800_2gpus/code/wemm_runtime}"
PYTHON="${PYTHON:-/root/miniforge3/envs/avtse-data-engine/bin/python}"

if [[ ! -d "${RUNTIME}/pydeps/transformers" ]]; then
  echo "WeMM runtime missing: ${RUNTIME}/pydeps/transformers" >&2
  exit 1
fi
if [[ ! -f "${RUNTIME}/ffmpeg8/lib/libavutil.so.60" ]]; then
  echo "FFmpeg 8 runtime missing: ${RUNTIME}/ffmpeg8/lib/libavutil.so.60" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export PYTHONPATH="${RUNTIME}/pydeps${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${RUNTIME}/ffmpeg8/lib:/root/miniforge3/envs/avtse-data-engine/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
exec "${PYTHON}" "${REPO_ROOT}/scripts/wemm_openai_server.py" "$@"
