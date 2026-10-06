#!/bin/bash
set -eo pipefail

# Batch evaluation wrapper around test_three_datasets.sh.
#
# Usage:
#   cd verl
#   MODEL_PATH=/path/to/checkpoint bash eval.sh
#   EVAL_MODEL_PATHS=$' /path/to/ckpt_a\n/path/to/ckpt_b' bash eval.sh
#
# Optional environment:
#   CONDA_ENV_NAME, CONDA_SH
#   CUDA_VISIBLE_DEVICES, NUM_GPUS, RAY_NUM_CPUS
#   MICRO_BATCH_SIZE, LOG_PROB_MICRO_BATCH_SIZE
#   GPU_MEMORY_UTILIZATION, TENSOR_MODEL_PARALLEL_SIZE
#   TTRL_VERIFY_* verifier knobs
#   EVAL_LOG_DIR

CONDA_ENV_NAME="${CONDA_ENV_NAME:-}"
if [ -n "$CONDA_ENV_NAME" ]; then
  CONDA_SH="${CONDA_SH:-}"
  if [ -z "$CONDA_SH" ]; then
    for candidate in \
      "$HOME/miniconda3/etc/profile.d/conda.sh" \
      "$HOME/anaconda3/etc/profile.d/conda.sh" \
      "/opt/conda/etc/profile.d/conda.sh"; do
      if [ -f "$candidate" ]; then
        CONDA_SH="$candidate"
        break
      fi
    done
  fi
  if [ -n "$CONDA_SH" ] && [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$CONDA_ENV_NAME"
  fi
fi

export OMP_NUM_THREADS="${EVAL_OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${EVAL_MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${EVAL_OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${EVAL_NUMEXPR_NUM_THREADS:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *"expandable_segments:True"* ]]; then
  echo "Warning: unsetting PYTORCH_CUDA_ALLOC_CONF because vLLM sleep-mode memory pool is incompatible with expandable_segments"
  unset PYTORCH_CUDA_ALLOC_CONF
fi

export NUM_GPUS="${NUM_GPUS:-4}"
IFS=',' read -r -a VISIBLE_GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#VISIBLE_GPU_IDS[@]}" -ne "$NUM_GPUS" ]; then
  echo "Error: CUDA_VISIBLE_DEVICES exposes ${#VISIBLE_GPU_IDS[@]} GPUs, but NUM_GPUS=$NUM_GPUS." >&2
  exit 1
fi

export RAY_NUM_CPUS="${RAY_NUM_CPUS:-40}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
export LOG_PROB_MICRO_BATCH_SIZE="${LOG_PROB_MICRO_BATCH_SIZE:-16}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.65}"
export TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"

export TTRL_VERIFY_NUM_WORKERS="${TTRL_VERIFY_NUM_WORKERS:-16}"
export TTRL_VERIFY_PROCESS_START_METHOD="${TTRL_VERIFY_PROCESS_START_METHOD:-spawn}"
export TTRL_VERIFY_MIN_PARALLEL_BATCH="${TTRL_VERIFY_MIN_PARALLEL_BATCH:-256}"
export TTRL_VERIFY_CHUNK_SIZE="${TTRL_VERIFY_CHUNK_SIZE:-64}"
export TTRL_VERIFY_TIMEOUT_SECONDS="${TTRL_VERIFY_TIMEOUT_SECONDS:-10}"
export TTRL_VERIFY_PROGRESS_EVERY="${TTRL_VERIFY_PROGRESS_EVERY:-1024}"

MODELS=()
if [ -n "${EVAL_MODEL_PATHS:-}" ]; then
  mapfile -t MODELS < <(printf '%s\n' "$EVAL_MODEL_PATHS" | sed '/^[[:space:]]*$/d')
elif [ -n "${MODEL_PATH:-}" ]; then
  MODELS=("$MODEL_PATH")
fi

if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "Error: set MODEL_PATH or EVAL_MODEL_PATHS before running eval.sh" >&2
  echo "Example: MODEL_PATH=/path/to/checkpoint bash eval.sh" >&2
  exit 1
fi

SCRIPT="$(cd "$(dirname "$0")" && pwd)/test_three_datasets.sh"
LOG_DIR="${EVAL_LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

OVERALL_STATUS=0
for MODEL in "${MODELS[@]}"; do
  if [ -z "$MODEL" ]; then
    continue
  fi

  MODEL_NAME=$(basename "$MODEL")
  LOG_FILE="$LOG_DIR/${MODEL_NAME}.log"

  if [ ! -d "$MODEL" ]; then
    OVERALL_STATUS=1
    echo "[$(date '+%F %T')] SKIPPED missing model: $MODEL"
    continue
  fi

  echo "======================================"
  echo "Running model_path: $MODEL"
  echo "GPUs: $CUDA_VISIBLE_DEVICES (count=$NUM_GPUS)"
  echo "Ray CPUs: $RAY_NUM_CPUS"
  echo "Verifier workers: $TTRL_VERIFY_NUM_WORKERS (spawn, bounded chunks)"
  echo "Log: $LOG_FILE"
  echo "======================================"

  EXTRA_ARGS=()
  if [ -n "${BACKBONE:-}" ]; then
    EXTRA_ARGS+=(--backbone "$BACKBONE")
  fi
  if [ -n "${DATASETS:-}" ]; then
    EXTRA_ARGS+=(--datasets "$DATASETS")
  fi

  if bash "$SCRIPT" \
      --model_path "$MODEL" \
      "${EXTRA_ARGS[@]}" \
      2>&1 | tee "$LOG_FILE"; then
    echo "[$(date '+%F %T')] SUCCESS: $MODEL"
  else
    OVERALL_STATUS=1
    echo "[$(date '+%F %T')] FAILED: $MODEL (see $LOG_FILE)"
  fi
done

exit "$OVERALL_STATUS"
