#!/bin/bash
# Local, from the fusion worktree. Rerun after b5b259b: peak_reserved_gb (counts the CUDA-graph pool) on CS2680 g7,
# eager vs graph at batch 1-32 (graph OOMs at 64 on 32 GB) -> commit log links -> FASRC sync -> NCU on one graph
# replay (NVTX range graph_step), batch 1-64. --force-override replaces the earlier cuda-graph run dirs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

uv run python -m research_infra.launch cuda-graph \
  "engine=hf_flash_bf16,hf_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32 slurm.partition=gpu-g7-reserved slurm.mem=28G wandb.mode=offline" --force-override

git commit -qm "log: cuda-graph CS2680 rerun links" EXPERIMENT_LOG.md
DK_CLUSTER=fasrc uv run python -m research_infra.sync
DK_CLUSTER=fasrc uv run python -m research_infra.launch cuda-graph \
  "ncu=graph engine=hf_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline" --force-override
