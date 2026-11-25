#!/usr/bin/env bash
# =============================================================================
# Launch, monitor, or stop the 5-run Trial-58 controlled ablation on 2 GPUs
# (1 run per GPU at a time -> zero contention, ~65 min total).
#
# Usage:
#   ./run_ablation_trial58.sh                # auto-pick 2 freest GPUs & launch
#   ./run_ablation_trial58.sh --gpus 4,5     # force specific 2 GPUs
#   ./run_ablation_trial58.sh --status       # check queues + ranked comparison table
#   ./run_ablation_trial58.sh --stop         # stop running queues cleanly
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif python -c "import torch, yaml" 2>/dev/null; then
  PY="python"
elif [[ -x "/home/simone.sarrocco/miniforge3/envs/cinema/bin/python3" ]]; then
  PY="/home/simone.sarrocco/miniforge3/envs/cinema/bin/python3"
else
  PY="python3"
fi

GPUS=""
MAX_EPOCHS=30
NUM_WORKERS=4
ACTION="start"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)        GPUS="$2"; shift 2;;
    --max_epochs)  MAX_EPOCHS="$2"; shift 2;;
    --num_workers) NUM_WORKERS="$2"; shift 2;;
    --status)      ACTION="status"; shift;;
    --stop)        ACTION="stop"; shift;;
    -h|--help)     sed -n '2,12p' "$0"; exit 0;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

OUT_ROOT="$HERE/runs/ablation_trial58"
PID_FILE="$OUT_ROOT/queue_pids.txt"

if [[ "$ACTION" == "stop" ]]; then
  if [[ ! -f "$PID_FILE" ]]; then
    echo "No PID file at $PID_FILE"
    exit 0
  fi
  while read -r pid; do
    [[ -z "$pid" ]] && continue
    pkill -P "$pid" 2>/dev/null || true
    kill "$pid" 2>/dev/null && echo "Stopped queue PID $pid" || true
  done < "$PID_FILE"
  rm -f "$PID_FILE"
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  echo "=== Running ablation queues ==="
  if [[ -f "$PID_FILE" ]]; then
    alive=0
    while read -r pid; do
      [[ -z "$pid" ]] && continue
      if kill -0 "$pid" 2>/dev/null; then
        echo "  ALIVE: queue PID $pid"
        alive=$((alive + 1))
      fi
    done < "$PID_FILE"
    echo "Total active queues: $alive"
  else
    echo "  (no queue_pids.txt found)"
  fi
  "$PY" ablation_trial58.py --summarize
  exit 0
fi

if [[ -z "$GPUS" ]]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
         | sort -t, -k2 -nr | head -2 | cut -d, -f1 | tr -d ' ' | paste -sd,)
fi
IFS=',' read -ra GPU_LIST <<< "$GPUS"
if [[ "${#GPU_LIST[@]}" -lt 2 ]]; then
  GPU_LIST=("${GPU_LIST[0]}" "${GPU_LIST[0]}")
fi

mkdir -p "$OUT_ROOT/logs"
: > "$PID_FILE"

echo "================================================================"
echo " Launching Trial-58 5-Run Controlled Ablation (VAL_EVAL only)"
echo "   Queue A (GPU ${GPU_LIST[0]}): 01_trial58_anchor -> 03_plus_sra -> 05_grid_64"
echo "   Queue B (GPU ${GPU_LIST[1]}): 02_no_age         -> 04_cond_mlp"
echo "   Epochs: $MAX_EPOCHS | Logs: $OUT_ROOT/logs/"
echo "================================================================"

run_queue() {
  local gpu="$1"; shift
  local qname="$1"; shift
  local log="$OUT_ROOT/logs/${qname}_gpu${gpu}.log"
  nohup bash -c '
    set -euo pipefail
    gpu="$1"; py="$2"; max_ep="$3"; nw="$4"; shift 4
    export CUDA_VISIBLE_DEVICES="$gpu"
    for v in "$@"; do
      echo "[$(date "+%H:%M:%S")] === START $v on GPU $gpu ==="
      "$py" ablation_trial58.py --run "$v" --max_epochs "$max_ep" --num_workers "$nw"
      echo "[$(date "+%H:%M:%S")] === DONE  $v on GPU $gpu ==="
    done
    "$py" ablation_trial58.py --summarize
  ' _ "$gpu" "$PY" "$MAX_EPOCHS" "$NUM_WORKERS" "$@" > "$log" 2>&1 &
  local pid=$!
  echo "$pid" >> "$PID_FILE"
  echo "  Started $qname -> GPU $gpu | PID $pid | log: $log"
}

run_queue "${GPU_LIST[0]}" "queueA" 01_trial58_anchor 03_plus_sra 05_grid_64
run_queue "${GPU_LIST[1]}" "queueB" 02_no_age 04_cond_mlp

echo
echo "Launched in background (safe to close terminal)."
echo "  Monitor + table : ./run_ablation_trial58.sh --status"
echo "  Stop            : ./run_ablation_trial58.sh --stop"
