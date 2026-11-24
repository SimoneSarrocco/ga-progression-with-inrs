#!/usr/bin/env bash
# =============================================================================
# Launch, monitor, or stop a parallel 2-GPU Optuna sweep for GAP-INR.
#
# Quick start (auto-picks the 2 freest GPUs, 2 workers per GPU = 4 workers,
# 15 trials/worker = 60 trials total):
#   ./run_optuna_sweep.sh
#
# Common options:
#   ./run_optuna_sweep.sh --gpus 3,4 --workers_per_gpu 2 --trials_per_worker 15
#   ./run_optuna_sweep.sh --gpus 3,4 --workers_per_gpu 3 --study gapinr_omega_v1
#   ./run_optuna_sweep.sh --status --study gapinr_omega_v1
#   ./run_optuna_sweep.sh --stop   --study gapinr_omega_v1
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# Auto-detect python (prefer cinema conda env if active python lacks optuna/torch)
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif python -c "import torch, optuna" 2>/dev/null; then
  PY="python"
elif [[ -x "/home/simone.sarrocco/miniforge3/envs/cinema/bin/python3" ]]; then
  PY="/home/simone.sarrocco/miniforge3/envs/cinema/bin/python3"
else
  PY="python3"
fi

STUDY="gapinr_omega_v1"
GPUS=""
WORKERS_PER_GPU=2
TRIALS_PER_WORKER=15
MAX_EPOCHS=30
MIN_EPOCHS=20
OBJECTIVE="composite"
NUM_WORKERS=4
CONFIG_DATA=""
ACTION="start"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --study)             STUDY="$2"; shift 2;;
    --gpus)              GPUS="$2"; shift 2;;
    --workers_per_gpu)   WORKERS_PER_GPU="$2"; shift 2;;
    --trials_per_worker) TRIALS_PER_WORKER="$2"; shift 2;;
    --max_epochs)        MAX_EPOCHS="$2"; shift 2;;
    --min_epochs)        MIN_EPOCHS="$2"; shift 2;;
    --objective)         OBJECTIVE="$2"; shift 2;;
    --num_workers)       NUM_WORKERS="$2"; shift 2;;
    --config_data)       CONFIG_DATA="$2"; shift 2;;
    --status)            ACTION="status"; shift;;
    --stop)              ACTION="stop"; shift;;
    -h|--help)
      sed -n '2,15p' "$0"; exit 0;;
    *) echo "Unknown argument: $1"; exit 1;;
  esac
done

SWEEP_DIR="$HERE/runs/optuna_sweeps/$STUDY"
PID_FILE="$SWEEP_DIR/worker_pids.txt"

if [[ "$ACTION" == "stop" ]]; then
  if [[ ! -f "$PID_FILE" ]]; then
    echo "No PID file found at $PID_FILE"
    exit 0
  fi
  echo "Stopping workers for study '$STUDY'..."
  while read -r pid; do
    [[ -z "$pid" ]] && continue
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" && echo "  Stopped PID $pid"
    fi
  done < "$PID_FILE"
  rm -f "$PID_FILE"
  exit 0
fi

if [[ "$ACTION" == "status" ]]; then
  echo "=== Running workers for '$STUDY' ==="
  if [[ -f "$PID_FILE" ]]; then
    alive=0
    while read -r pid; do
      [[ -z "$pid" ]] && continue
      if kill -0 "$pid" 2>/dev/null; then
        echo "  ALIVE: PID $pid"
        alive=$((alive + 1))
      fi
    done < "$PID_FILE"
    echo "Total active workers: $alive"
  else
    echo "  (no worker_pids.txt found)"
  fi
  echo
  "$PY" summarize_sweep.py --study "$STUDY"
  exit 0
fi

# Auto-pick the 2 freest GPUs if --gpus was not passed
if [[ -z "$GPUS" ]]; then
  GPUS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
         | sort -t, -k2 -nr | head -2 | cut -d, -f1 | tr -d ' ' | paste -sd,)
fi

mkdir -p "$SWEEP_DIR/logs"
: > "$PID_FILE"

IFS=',' read -ra GPU_LIST <<< "$GPUS"
TOTAL_WORKERS=$(( ${#GPU_LIST[@]} * WORKERS_PER_GPU ))
TOTAL_TRIALS=$(( TOTAL_WORKERS * TRIALS_PER_WORKER ))

echo "================================================================"
echo " Launching GAP-INR Optuna Sweep: $STUDY"
echo "   Python            : $PY"
echo "   GPUs              : ${GPU_LIST[*]}"
echo "   Workers / GPU     : $WORKERS_PER_GPU  (total parallel workers: $TOTAL_WORKERS)"
echo "   Trials / worker   : $TRIALS_PER_WORKER  (total trials: $TOTAL_TRIALS)"
echo "   Max epochs / trial: $MAX_EPOCHS  (MedianPruner warmup: epoch $MIN_EPOCHS)"
echo "   Objective         : $OBJECTIVE"
echo "   Logs              : $SWEEP_DIR/logs/"
echo "================================================================"

EXTRA_ARGS=()
[[ -n "$CONFIG_DATA" ]] && EXTRA_ARGS+=(--config_data "$CONFIG_DATA")

w_idx=0
for gpu in "${GPU_LIST[@]}"; do
  for ((w=0; w<WORKERS_PER_GPU; w++)); do
    seed=$((1927 + w_idx * 17))
    log_file="$SWEEP_DIR/logs/worker_gpu${gpu}_w${w}.log"
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$PY" sweep_optuna.py \
      --study "$STUDY" \
      --n_trials "$TRIALS_PER_WORKER" \
      --max_epochs "$MAX_EPOCHS" \
      --min_epochs "$MIN_EPOCHS" \
      --objective "$OBJECTIVE" \
      --num_workers "$NUM_WORKERS" \
      --seed "$seed" \
      "${EXTRA_ARGS[@]}" \
      > "$log_file" 2>&1 &
    pid=$!
    echo "$pid" >> "$PID_FILE"
    echo "  Started worker #$w_idx -> GPU $gpu | PID $pid | seed $seed | log: $log_file"
    w_idx=$((w_idx + 1))
    sleep 3
  done
done

echo
echo "All $TOTAL_WORKERS workers launched in the background (safe to close terminal)."
echo "  Check progress : ./run_optuna_sweep.sh --status --study $STUDY"
echo "  Tail a log     : tail -f $SWEEP_DIR/logs/worker_gpu${GPU_LIST[0]}_w0.log"
echo "  Stop all       : ./run_optuna_sweep.sh --stop --study $STUDY"
