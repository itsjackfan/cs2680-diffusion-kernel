#!/bin/bash
# Local, from the fusion worktree. max-fuse, all CS2680 work as srun steps in the held allocation (27420, 4 g7 nodes):
#  1. GPU tests (fused forward vs oracle, fused graph vs eager, sampler tests)
#  2. profile sweep: eager / graph / fused / fused+graph x batch 1-64 (20 steps; graph at 64 may OOM on 32 GB)
#  3. quality: fused+graph gen-ppl at batch 8 (1024 steps; compare fp32-bf16-kernel bf16 batch 8)
#  4. commit the launcher's log links -> FASRC sync -> Nsight Compute on one fused graph replay, batch 1-64
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ALLOC=27420
CODE=/shared/home/jaf7025/cs2680-diffusion-kernel/code/fusion
G7="slurm.partition=gpu-g7-reserved slurm.mem=28G slurm.jobid=$ALLOC wandb.mode=offline"

ssh cs2680 "cd $CODE && srun --jobid=$ALLOC -N1 -n1 --gres=gpu:1 --exact --cpus-per-task=8 --mem=28G \
  bash -c 'export PATH=\$HOME/.local/bin:\$PATH; uv run --no-sync pytest -q tests/test_duo_fused.py tests/test_flash_sample.py'"

uv run python -m research_infra.launch max-fuse \
  "engine=hf_flash_bf16,hf_graph_bf16,hf_fused_bf16,hf_fused_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7"
uv run python -m research_infra.launch max-fuse "engine=hf_fused_graph_bf16 eval=genppl eval.batch_size=8 $G7"

git commit -qm "log: max-fuse CS2680 job links" EXPERIMENT_LOG.md
DK_CLUSTER=fasrc uv run python -m research_infra.sync
DK_CLUSTER=fasrc uv run python -m research_infra.launch max-fuse \
  "ncu=graph engine=hf_fused_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline"
