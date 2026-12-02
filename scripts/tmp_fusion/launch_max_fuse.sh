#!/bin/bash
# Local, from the fusion worktree. max-fuse, all CS2680 work as srun steps in the held allocation (27420, 4 g7 nodes):
#  1. (GPU tests passed in step 27420.1)
#  2. profile sweep: eager / graph / fused / fused+graph x batch 1-64 (20 steps; graph at 64 may OOM on 32 GB)
#  3. quality: fused+graph gen-ppl at batch 8 (1024 steps; compare fp32-bf16-kernel bf16 batch 8)
#  4. commit the launcher's log links -> FASRC sync -> Nsight Compute on one fused graph replay, batch 1-64
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ALLOC=27420
G7="slurm.partition=gpu-g7-reserved slurm.mem=28G slurm.jobid=$ALLOC wandb.mode=offline"

uv run python -m research_infra.launch max-fuse \
  "engine=hf_flash_bf16,hf_graph_bf16,hf_fused_bf16,hf_fused_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7" --force-override
uv run python -m research_infra.launch max-fuse "engine=hf_fused_graph_bf16 eval=genppl eval.batch_size=8 $G7" --force-override

git commit -qm "log: max-fuse CS2680 job links" EXPERIMENT_LOG.md
DK_CLUSTER=fasrc uv run python -m research_infra.sync
DK_CLUSTER=fasrc uv run python -m research_infra.launch max-fuse \
  "ncu=graph engine=hf_fused_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline"
