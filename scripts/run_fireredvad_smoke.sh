#!/usr/bin/env bash
# Run the FireRedVAD AED smoke test with the persistent runtime.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${FIREREDVAD_RUNTIME:-/root/group-shared/voiceprint/models/a800_2gpus/code/fireredvad_runtime}"
PYTHON="${PYTHON:-/root/miniforge3/envs/avtse-data-engine/bin/python}"

if [[ ! -d "${RUNTIME}/pydeps/fireredvad" ]]; then
  echo "FireRedVAD runtime missing: ${RUNTIME}/pydeps/fireredvad" >&2
  exit 1
fi

export PYTHONPATH="${RUNTIME}/pydeps${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON}" "${REPO_ROOT}/scripts/smoke_fireredvad.py" "$@"
