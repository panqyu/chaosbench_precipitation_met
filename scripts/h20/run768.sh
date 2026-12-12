#!/usr/bin/env bash
# Single-node launcher. Run in an activated training environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
cfg=${MET_CONFIG:-configs/met_sevir_768.yaml}
action=${1:-help}
case "$action" in
    check|probe|start|pause|status) ;;
    *) echo 'Usage: bash scripts/h20/run768.sh check|probe|start|pause|status'; exit 2 ;;
esac
export PYTHONUNBUFFERED=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export BLOSC_NTHREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_ALLOC_CONF=expandable_segments:True
out=$(python - "$cfg" <<'PY'
import sys
from met_lfm.config import load_config
print(load_config(sys.argv[1])["train_args"]["output_dir"])
PY
)
[[ -n "$out" ]] || { echo 'Missing output directory' >&2; exit 1; }
entry=scripts/h20/train768.py

if [[ "$action" == check ]]; then
    exec env CUDA_VISIBLE_DEVICES="" python "$entry" check --config "$cfg"
fi
if [[ "$action" == status || "$action" == pause ]]; then
    if [[ ! -f "$out/run.lock" ]] || flock -n "$out/run.lock" true; then
        echo "No active launcher for this output directory"
        [[ "$action" == status ]] || exit 1
    elif [[ "$action" == pause ]]; then
        touch "$out/PAUSE"
        echo "Pause requested after validation and checkpoint write"
        exit 0
    else
        echo "Launcher active"
    fi
    if [[ -f "$out/events.jsonl" ]]; then tail -n 2 "$out/events.jsonl"; fi
    exit 0
fi

: "${CUDA_VISIBLE_DEVICES:?Select the GPUs assigned to this job}"
n=$(python - <<'PY'
import os
devices = [item.strip() for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
if (len(devices) not in (2, 4, 6, 8) or not all(devices) or len(devices) != len(set(devices))):
    raise SystemExit("Select 2, 4, 6 or 8 distinct devices")
print(len(devices))
PY
)
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || { echo "Output directory in use" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="" python "$entry" check --config "$cfg"
export H20_SEGMENT
H20_SEGMENT=$(python -c 'import uuid; print(uuid.uuid4().hex)')
if [[ "$action" == probe ]]; then
    probe=$(mktemp -d "$out/probe.XXXXXXXX")
    args=(probe --test-out "$probe")
else
    [[ ! -e "$out/PAUSE" ]] || { echo "Pending PAUSE request; inspect the previous run" >&2; exit 1; }
    args=(train)
fi
# Use loopback even when the system hostname is not resolvable.
port=$(python - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("localhost", 0))
    print(sock.getsockname()[1])
PY
)
exec python -m torch.distributed.run --nnodes=1 --master-addr=localhost --master-port="$port" --nproc-per-node="$n" \
    "$entry" "${args[@]}" --config "$cfg"
