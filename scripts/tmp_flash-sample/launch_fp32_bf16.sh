#!/bin/bash
# Local, from the flash-sample worktree: GPU kernel tests on g7 -> fp32-bf16-kernel runs on CS2680 (g7) + NCU on FASRC.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
CODE=/shared/home/jaf7025/cs2680-diffusion-kernel/code/flash-sample

ssh cs2680 "cd $CODE && srun -p gpu-g7-reserved --gres=gpu:1 --cpus-per-task=8 --mem=28G --time=00:30:00 \
  bash -c 'export PATH=\$HOME/.local/bin:\$PATH; uv run --no-sync pytest -q tests/test_flash_sample.py'"

uv run python -m research_infra.launch fp32-bf16-kernel \
  "engine=hf_flash_fp32,hf_flash_bf16 eval=genppl,profile eval.batch_size=1,8 slurm.partition=gpu-g7-reserved slurm.mem=28G wandb.mode=offline"

DK_CLUSTER=fasrc uv run python -m research_infra.launch fp32-bf16-kernel \
  "ncu=true engine=hf_flash_fp32,hf_flash_bf16 eval.batch_size=1 eval.n_samples=1 eval.steps=1 wandb.mode=offline"
