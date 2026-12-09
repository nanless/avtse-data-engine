#!/usr/bin/env bash
# ==============================================================================
# Idempotent Conda Environment Provisioner for avtse-data-engine
# Target environment: avtse-data-engine (Python 3.10 + CUDA 12.x + ORT-GPU)
# Supports fast local cloning from `vp-annotator` on dev_a800_2gpus or clean
# creation from env/environment.yml on fresh Linux servers.
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ROOT="${CONDA_ROOT:-/root/miniforge3}"
ENV_NAME="${ENV_NAME:-avtse-data-engine}"
BASE_CLONE_ENV="${BASE_CLONE_ENV:-vp-annotator}"
PROXY_URL="${AVTSE_HTTP_PROXY:-}"

if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
    CONDA_ROOT="$(cd "$(dirname "${CONDA_BIN}")/.." && pwd)"
  else
    echo "[ERROR] Conda executable not found at ${CONDA_ROOT}/bin/conda" >&2
    exit 1
  fi
fi

CONDA_BIN="${CONDA_ROOT}/bin/conda"
ENV_DIR="${CONDA_ROOT}/envs/${ENV_NAME}"

if [[ -n "${PROXY_URL}" ]]; then
  export http_proxy="${PROXY_URL}"
  export https_proxy="${PROXY_URL}"
  export HTTP_PROXY="${PROXY_URL}"
  export HTTPS_PROXY="${PROXY_URL}"
  export no_proxy="127.0.0.1,localhost,::1"
  export NO_PROXY="127.0.0.1,localhost,::1"
fi

echo "[1/4] Provisioning Conda environment '${ENV_NAME}' at ${ENV_DIR} ..."
if [[ ! -d "${ENV_DIR}" ]]; then
  if [[ -d "${CONDA_ROOT}/envs/${BASE_CLONE_ENV}" ]]; then
    echo "      Fast-cloning base CUDA/ORT environment '${BASE_CLONE_ENV}' via hardlinks..."
    "${CONDA_BIN}" create -y -n "${ENV_NAME}" --clone "${BASE_CLONE_ENV}"
  else
    echo "      Creating fresh environment from env/environment.yml..."
    "${CONDA_BIN}" env create -y -n "${ENV_NAME}" -f "${REPO_ROOT}/env/environment.yml"
  fi
else
  echo "      Environment '${ENV_NAME}' already exists; verifying incremental packages..."
fi

PY_BIN="${ENV_DIR}/bin/python"
PIP_BIN="${ENV_DIR}/bin/pip"

echo "[2/4] Verifying & installing incremental packages without clobbering onnxruntime-gpu..."
CONDA_ROOT="${CONDA_ROOT}" BASE_CLONE_ENV="${BASE_CLONE_ENV}" "${PY_BIN}" - <<'PY'
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

needed = []
for mod, pkg in [
    ("yaml", "PyYAML>=6.0"),
    ("tqdm", "tqdm>=4.66"),
    ("pytest", "pytest>=8.0"),
    ("ruff", "ruff>=0.6"),
    ("pyroomacoustics", "pyroomacoustics>=0.7.3"),
    ("skimage", "scikit-image>=0.22"),
    ("easydict", "easydict>=1.10"),
    ("prettytable", "prettytable>=3.9"),
    ("onnx", "onnx>=1.16"),
]:
    try:
        importlib.import_module(mod)
    except ImportError:
        needed.append(pkg)

if needed:
    print("Installing standard packages:", needed)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-build-isolation", *needed])

# Install insightface with --no-deps so its upstream CPU `onnxruntime` pin never overwrites `onnxruntime-gpu`
try:
    importlib.import_module("insightface")
except ImportError:
    print("Installing insightface (--no-deps to preserve onnxruntime-gpu)...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "insightface>=0.7.3"]
    )

# Verify CUDAExecutionProvider when running on a CUDA-capable host; auto-heal if CPU onnxruntime overwrote it
import torch
import onnxruntime as ort

if torch.cuda.is_available() and "CUDAExecutionProvider" not in ort.get_available_providers():
    print("[WARN] CPU onnxruntime detected on CUDA host; restoring onnxruntime-gpu...")
    purelib = Path(sysconfig.get_paths()["purelib"])
    for cpu_dist in purelib.glob("onnxruntime-*.dist-info"):
        shutil.rmtree(cpu_dist, ignore_errors=True)

    conda_root = Path(os.environ.get("CONDA_ROOT", "/root/miniforge3"))
    base_env = os.environ.get("BASE_CLONE_ENV", "vp-annotator")
    donor_sp = conda_root / "envs" / base_env / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    donor_ort = donor_sp / "onnxruntime"
    donor_dists = list(donor_sp.glob("onnxruntime_gpu-*.dist-info"))

    if donor_ort.is_dir() and donor_dists:
        shutil.rmtree(purelib / "onnxruntime", ignore_errors=True)
        for old_gpu_dist in purelib.glob("onnxruntime_gpu-*.dist-info"):
            shutil.rmtree(old_gpu_dist, ignore_errors=True)
        shutil.copytree(donor_ort, purelib / "onnxruntime")
        for d in donor_dists:
            shutil.copytree(d, purelib / d.name)
        print(f"      Restored onnxruntime-gpu directly from '{base_env}'.")
    else:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "onnxruntime-gpu==1.23.2"]
        )
PY

echo "[3/4] Installing avtse-data-engine in editable mode (--no-deps)..."
"${PIP_BIN}" install --no-deps --no-build-isolation -e "${REPO_ROOT}"

echo "[4/4] Verifying GPU PyTorch, ONNXRuntime CUDAExecutionProvider, PyAV, OpenCV & Acoustics..."
"${PY_BIN}" - <<'PY'
import sys
import av
import cv2
import onnxruntime as ort
import pyarrow
import scipy
import torch
import torchaudio
import avtse_curator

providers = ort.get_available_providers()
print("=== avtse-data-engine Environment Verification ===")
print(f"Python        : {sys.version.split()[0]}")
print(f"PyTorch       : {torch.__version__} (CUDA available={torch.cuda.is_available()}, GPUs={torch.cuda.device_count()})")
print(f"Torchaudio    : {torchaudio.__version__}")
print(f"ONNXRuntime   : {ort.__version__} | Providers={providers}")
print(f"PyAV / OpenCV : {av.__version__} / {cv2.__version__}")
print(f"PyArrow/SciPy : {pyarrow.__version__} / {scipy.__version__}")
for opt in ("insightface", "pyroomacoustics"):
    try:
        m = __import__(opt)
        print(f"{opt:<14}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"{opt:<14}: optional (fallback active)")
print(f"avtse_engine  : {avtse_curator.__version__} OK")

if torch.cuda.is_available() and "CUDAExecutionProvider" not in providers:
    raise RuntimeError(f"CUDA is available in PyTorch, but CUDAExecutionProvider is missing from ONNXRuntime: {providers}")
PY
