#!/bin/bash
# Local, from the deploy worktree, after scripts/tmp_deploy/gpu_check.sh passed. All runs are srun steps in the held
# allocation (27420, 4 g7 nodes):
#  1. profile sweep: baseline vLLM port (max_num_seqs 8) vs vllm_deploy (fused + graphs, max_num_seqs 64), batch 1-64
#  2. quality: vllm_deploy gen-ppl at batch 8 (1024 steps; compare HF max-fuse 77.10 @ 5.563)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
G7="slurm.partition=gpu-g7-reserved slurm.mem=28G slurm.jobid=27420 wandb.mode=offline"

uv run python -m research_infra.launch deploy \
  "engine=vllm,vllm_deploy eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7"
git commit -qm "log: deploy profile links" EXPERIMENT_LOG.md
uv run python -m research_infra.sync
uv run python -m research_infra.launch deploy "engine=vllm_deploy eval=genppl eval.batch_size=8 $G7"
git commit -qm "log: deploy gen-ppl link" EXPERIMENT_LOG.md
