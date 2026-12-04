#!/usr/bin/env bash
# run-qwen4.sh - one command from a fresh clone of the qwen4-35b branch to a running
# Qwen4-35B-A3B server. Idempotent: existing artifacts are reused, so re-running is safe.
#
#   ./run-qwen4.sh                 prepare whatever is missing, then serve
#   ./run-qwen4.sh --download      also fetch the Unsloth GGUF files (~32 GiB)
#   ./run-qwen4.sh --check         preflight only; change nothing
#   ./run-qwen4.sh --build-only    prepare everything, do not start the server
#   ./run-qwen4.sh --rebuild       force a rebuild of the engine
#
# Overrides: QWEN4_MODEL_DIR, QWEN4_PACK_DIR, QWEN4_PORT, QWEN4_HOST.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/PolyStrata-data/models/Qwen4-35B-A3B-GGUF}"
PACK_DIR="${QWEN4_PACK_DIR:-$HOME/PolyStrata-data/packs/qwen4-35b-ud-iq4_xs-trunk40}"
HOST="${QWEN4_HOST:-127.0.0.1}"
PORT="${QWEN4_PORT:-8080}"
SHARD1="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
MTP="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
TRUNK="trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
ENGINE="$ROOT/build-q4lite/strata"
VENV="$ROOT/terminal/.venv"
CONFIG="$ROOT/terminal/strata-qwen4-35b-ud-iq4_xs.json"
SHARED="$ROOT/terminal/strata-qwen4-35b-ud-iq4_xs.shared-settings.json"
DOWNLOAD=0; CHECK=0; SERVE=1; REBUILD=0

usage() { sed -n '2,16p' "${BASH_SOURCE[0]}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --download) DOWNLOAD=1 ;;
    --check) CHECK=1 ;;
    --build-only) SERVE=0 ;;
    --rebuild) REBUILD=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found. $2"; }

say "Preflight"
need python3 "Install Python 3.10 or newer."
need nvidia-smi "This model needs an NVIDIA card with 12 GB or more of VRAM."
need cmake "Install cmake."
need ninja "Install ninja-build."
need gcc-14 "Install gcc-14/g++-14 (the engine is built with them)."
need g++-14 "Install gcc-14/g++-14."
command -v nvcc >/dev/null 2>&1 || die "nvcc not found. Install the CUDA toolkit (12.x) first."
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
[ "${VRAM_MIB:-0}" -ge 11264 ] || die "GPU has ${VRAM_MIB:-0} MiB; 12 GB (12288 MiB) is the tested minimum."
RAM_GIB=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) / 1048576 ))
[ "$RAM_GIB" -ge 30 ] || die "System RAM is ${RAM_GIB} GiB; 32 GB or more is required (46 GiB tested)."
echo "GPU ${VRAM_MIB} MiB, RAM ${RAM_GIB} GiB, CUDA $(nvcc --version | awk '/release/{print $6}')"
echo "models: $MODEL_DIR"
echo "pack:   $PACK_DIR"
[ "$CHECK" -eq 0 ] || { say "Preflight passed (--check: nothing was changed)"; exit 0; }

mkdir -p "$MODEL_DIR" "$PACK_DIR"
FREE_GIB=$(( $(df -Pk "$MODEL_DIR" | awk 'NR==2{print $4}') / 1048576 ))
if [ ! -f "$MODEL_DIR/$TRUNK" ] || [ ! -f "$PACK_DIR/index.txt" ]; then
  [ "$FREE_GIB" -ge 60 ] || die "Only ${FREE_GIB} GiB free under $MODEL_DIR; about 60 GiB is needed for the first run."
fi

if [ "$DOWNLOAD" -eq 1 ]; then
  say "Downloading the Unsloth files (about 32 GiB)"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip huggingface_hub
  HF_HUB_ENABLE_HF_TRANSFER=0 "$VENV/bin/python" - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download
dest = sys.argv[1]
for rel in ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"):
    p = hf_hub_download(repo_id="unsloth/Qwen4-35B-A3B-GGUF", filename=rel, local_dir=dest)
    print("downloaded:", p)
PY
fi
[ -f "$MODEL_DIR/$SHARD1" ] || die "Missing $MODEL_DIR/$SHARD1
Download it from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF or re-run with --download."
[ -f "$MODEL_DIR/$SHARD2" ] || die "Missing $MODEL_DIR/$SHARD2 (the PLE table)."
[ -f "$MODEL_DIR/$MTP" ] || die "Missing $MODEL_DIR/$MTP (the drafter)."

if [ ! -x "$VENV/bin/python" ]; then
  say "Creating the Python environment"
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -c 'import numpy' 2>/dev/null || "$VENV/bin/python" -m pip install -q numpy
PY="$VENV/bin/python"

if [ "$REBUILD" -eq 1 ] || [ ! -x "$ENGINE" ]; then
  say "Building the engine (geometry q4_lite)"
  cmake -G Ninja -S "$ROOT/engine" -B "$ROOT/build-q4lite" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
  cmake --build "$ROOT/build-q4lite" --target strata -j"$(nproc)"
fi

if [ ! -f "$MODEL_DIR/$TRUNK" ]; then
  say "1/4 Writing the 40-layer trunk view (quantized bytes are copied, not requantized)"
  "$PY" "$ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$MODEL_DIR/$SHARD1" --out "$MODEL_DIR/$TRUNK"
fi
if [ ! -f "$PACK_DIR/index.txt" ]; then
  say "2/4 Building the native pack"
  "$PY" "$ROOT/terminal/tools/iq_pack.py" --gguf "$MODEL_DIR/$TRUNK" --out "$PACK_DIR" --compat-bf16
fi
if [ ! -f "$PACK_DIR/expert-profile.bin" ]; then
  say "3/4 Writing the even expert profile (40 layers x 256 experts)"
  "$PY" "$ROOT/terminal/tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 \
    --out "$PACK_DIR/expert-profile.bin"
fi
if [ ! -f "$PACK_DIR/mtp-rt/dense.bin" ]; then
  say "4/4 Turning the MTP sidecar into a drafter runtime"
  "$PY" "$ROOT/terminal/tools/mtp_qwen4_rt.py" --gguf "$MODEL_DIR/$MTP" --out "$PACK_DIR/mtp-rt"
fi

say "Writing the run config"
"$PY" - "$ROOT" "$MODEL_DIR" "$PACK_DIR" "$CONFIG" "$SHARED" "$HOST" "$PORT" <<'PY'
import json, sys
from pathlib import Path
root, m, p, cfg_path, shared_path, host, port = sys.argv[1:]
cfg = {
    "exe": str(Path(root) / "build-q4lite/strata"),
    "args": [
        "--pack", str(Path(p)),
        "--native", str(Path(m) / "trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"),
        "--native-dense-gguf", str(Path(m) / "trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"),
        "--ple-gguf", str(Path(m) / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
        "--expert-profile", str(Path(p) / "expert-profile.bin"),
        "--mtp", str(Path(p) / "mtp-rt"),
        "--spec", "2", "--prefill", "auto",
        "--max-context", "131072", "--kv-grow", "--vram-reserve-mib", "512",
    ],
    "cwd": str(Path(root)),
    "tokenizer": str(Path(p) / "tokenizer"),
    "model_name": "qwen4-35b-a3b-ud-iq4_xs",
    "display_name": "Qwen4-35B-A3B UD-IQ4_XS (MTP)",
    "log": str(Path(root) / "terminal/strata-qwen4-35b-ud-iq4_xs.log"),
    "port": int(port), "gpu": 0, "host": host,
    "open_browser": False, "answer_room": True, "reasoning_budget_tokens": 512,
}
Path(cfg_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
Path(shared_path).write_text(json.dumps({"max_tokens": 65536}, indent=2) + "\n", encoding="utf-8")
print("wrote", cfg_path)
print("wrote", shared_path)
PY

if [ "$SERVE" -eq 0 ]; then
  say "Ready (--build-only). Start with: cd terminal && .venv/bin/python -m serve.server --engine strata --config $(basename "$CONFIG") --host $HOST --port $PORT"
  exit 0
fi

say "Serving on http://$HOST:$PORT/v1 (Ctrl-C stops; the first load takes 1-3 minutes)"
cd "$ROOT/terminal"
exec "$PY" -m serve.server --engine strata --config "$(basename "$CONFIG")" --host "$HOST" --port "$PORT"
