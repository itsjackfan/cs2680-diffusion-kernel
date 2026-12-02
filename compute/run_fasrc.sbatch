#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
export HF_HOME=/n/netscratch/ydu_lab/Lab/jfan425/hf_cache
export UV_CACHE_DIR=/n/holylabs/ydu_lab/Lab/jfan425/uv_cache
export WANDB_MODE=offline
export TRITON_CACHE_DIR=/scratch/$SLURM_JOB_ID/triton TMPDIR=/scratch/$SLURM_JOB_ID/tmp
mkdir -p "$TRITON_CACHE_DIR" "$TMPDIR"
(
  flock 9
  uv sync --inexact
) 9> .venv.lock
D=$(dirname "$1")
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$D/gpu.txt"
uv pip freeze > "$D/freeze.txt"
case "${PROFILE_NCU:-}" in
  kernel) NCU_ARGS=(--kernel-name 'regex:.*flash_sample.*' --launch-count 1) ;;
  graph) NCU_ARGS=(--nvtx --nvtx-include 'graph_step/' --graph-profiling graph --launch-count 1) ;;  # one replay
esac
if [ -n "${PROFILE_NCU:-}" ]; then
  ncu "${NCU_ARGS[@]}" \
    --section SpeedOfLight --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis \
    --section Occupancy --section InstructionStats --export "$D/$(basename "$D")" \
    uv run --no-sync python -m src.run "$1"
else
  uv run --no-sync python -m src.run "$1"
fi
