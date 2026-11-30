#!/bin/bash
# Local: sync -> exact-match kernel test on a GPU node -> launch flash-kernel (hf_flash, batch 1 and 8).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
CODE=/shared/home/jaf7025/cs2680-diffusion-kernel/code/flash-sample

uv run python -m research_infra.sync
ssh cs2680 "cd $CODE && srun -p gpu-cs2680-long --gres=gpu:1 --cpus-per-task=8 --mem=56G --time=00:30:00 \
  bash -c 'export PATH=\$HOME/.local/bin:\$PATH; (flock 9; uv sync --inexact) 9> .venv.lock && uv run --no-sync pytest -q tests/test_flash_sample.py'"
uv run python -m research_infra.launch flash-kernel "engine=hf_flash eval.batch_size=1,8"
