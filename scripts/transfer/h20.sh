#!/usr/bin/env bash
# Single-node Ubuntu 22.04 setup and SEVIR conversion for the eight-H20 server.
set -euo pipefail
cd "$(dirname "$0")/../.."

base=${SEVIR_BASE:-"$PWD/.sevir"}
raw="$base/data/sevir-data"
root="$base/result/sevir-data-zarr"
env_dir="$base/env/met-sevir"
ae="$base/model/flowcast/ae_early_stopping_model.pt"
sha=88aa0572774211ccb2ffe89ade5ba7a7a664b62154156705c9abf52dd213133a
gpus=${GPUS:-8}
workers=${H5_WORKERS:-12}
batch=${ENCODE_BATCH:-49}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
step=${1:-help}

if [[ "$step" == setup ]]; then
    nvidia-smi -L
    if [[ ! -x "$env_dir/bin/python" ]]; then
        python3 -m venv "$env_dir"
    fi
fi
if [[ "$step" == help ]]; then
    echo "Usage: bash scripts/transfer/h20.sh setup|smoke|convert|check|pixels|latents"
    exit 0
fi
source "$env_dir/bin/activate"
mkdir -p "$base/result"

if [[ "$step" == setup ]]; then
    python -m pip install --upgrade pip
    python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt lightning==2.6.5 diffusers==0.39.0 zarr==2.18.3 numcodecs==0.13.1
    python -m pip check
    python -m unittest discover -s tests -v
    mkdir -p "$(dirname "$ae")"
    if [[ ! -f "$ae" ]]; then
        curl -fL --retry 3 -o "$ae.part" \
            https://huggingface.co/b-rbmp/flowcast-cfm-sevir/resolve/main/saved_models/sevir/autoencoder/models/early_stopping_model.pt
        echo "$sha  $ae.part" | sha256sum -c -
        mv -n "$ae.part" "$ae"
    fi
fi

if [[ "$step" != pixels ]]; then
    echo "$sha  $ae" | sha256sum -c -
fi
if [[ "$step" == setup || "$step" == smoke || "$step" == convert || "$step" == latents ]]; then
    python - "$gpus" <<'PY'
import sys
import torch
from diffusers import AutoencoderKL

count = int(sys.argv[1])
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "visible GPUs", torch.cuda.device_count())
if not 1 <= count <= torch.cuda.device_count():
    raise SystemExit(f"Expected {count} GPUs. Check nvidia-smi and CUDA_VISIBLE_DEVICES.")
for i in range(count):
    x = torch.ones(1, device=f"cuda:{i}")
    print(i, torch.cuda.get_device_name(i), "CUDA result", (x + 1).item())
PY
fi
if [[ "$step" == setup ]]; then
    python -m pip freeze > "$env_dir/installed.txt"
    exit 0
fi

types=(storm random)
limit=()
read_batch=16
if [[ "$step" == smoke ]]; then
    root=$(mktemp -d "$base/result/met-smoke.XXXXXXXX")
    echo "Smoke output: $root"
    types=(storm)
    limit=(--limit-events 16)
    read_batch=2
elif [[ "$step" == pixels || "$step" == latents ]]; then
    if [[ $# -gt 1 ]]; then types=("${@:2}"); fi
elif [[ "$step" != convert && "$step" != check ]]; then
    echo "Unknown step: $step" >&2
    exit 2
fi

df -h "$base/data" "$base/result"
if [[ "$step" == convert ]]; then
    python scripts/transfer/check_h20.py --base "$base" --zarr-root "$root" --preflight
fi
if [[ "$step" == smoke || "$step" == convert || "$step" == pixels ]]; then
    time python scripts/transfer/h5_to_zarr.py --data-root "$raw" --output-root "$root" \
        --workers "$workers" --batch-size "$read_batch" --event-types "${types[@]}" "${limit[@]}"
fi
if [[ "$step" == smoke || "$step" == convert || "$step" == latents ]]; then
    time python scripts/transfer/precompute_latents.py --zarr-root "$root" --ae-ckpt "$ae" \
        --device cuda --gpus "$gpus" --encode-batch "$batch" --event-types "${types[@]}" "${limit[@]}"
fi
if [[ "$step" == smoke || "$step" == convert || "$step" == check ]]; then
    python scripts/transfer/check_h20.py --base "$base" --zarr-root "$root" "${limit[@]}"
fi
