#!/bin/bash
# Local, from the fusion worktree: GPU tests on g7 -> cuda-graph profile sweep on CS2680 (g7, eager vs graph,
# batch 1-64) -> commit the launcher's log links -> FASRC sync -> Nsight Compute on one graph replay (batch 1-64).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
CODE=/shared/home/jaf7025/cs2680-diffusion-kernel/code/fusion

ssh cs2680 "cd $CODE && srun -p gpu-g7-reserved --gres=gpu:1 --cpus-per-task=8 --mem=28G --time=00:30:00 \
  bash -c 'export PATH=\$HOME/.local/bin:\$PATH; (flock 9; uv sync --inexact) 9> .venv.lock && uv run --no-sync pytest -q tests/test_flash_sample.py'"

uv run python -m research_infra.launch cuda-graph \
  "engine=hf_flash_bf16,hf_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 slurm.partition=gpu-g7-reserved slurm.mem=28G wandb.mode=offline"

git commit -qm "log: cuda-graph CS2680 job links" EXPERIMENT_LOG.md
DK_CLUSTER=fasrc uv run python -m research_infra.sync
DK_CLUSTER=fasrc uv run python -m research_infra.launch cuda-graph \
  "ncu=graph engine=hf_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline"
