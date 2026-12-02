#!/bin/bash
# Local, from the fusion worktree (GPU tests passed: job 27388): cuda-graph profile sweep on CS2680 (g7, eager vs graph,
# batch 1-64) -> commit the launcher's log links -> FASRC sync -> Nsight Compute on one graph replay (batch 1-64).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

uv run python -m research_infra.launch cuda-graph \
  "engine=hf_flash_bf16,hf_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 slurm.partition=gpu-g7-reserved slurm.mem=28G wandb.mode=offline"

git commit -qm "log: cuda-graph CS2680 job links" EXPERIMENT_LOG.md
DK_CLUSTER=fasrc uv run python -m research_infra.sync
DK_CLUSTER=fasrc uv run python -m research_infra.launch cuda-graph \
  "ncu=graph engine=hf_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline"
