# cs2680-diffusion-kernel

Profiling and fused kernels for uniform-state diffusion LMs (Duo first), served through a vLLM fork, run on the
CS2680 cluster (SLURM), tracked in WandB. Proposal: [CS2680_Proposal.pdf](CS2680_Proposal.pdf).
**Read [AGENTS.md](AGENTS.md) first** (protocol, workflow, metrics, code idioms).

## Setup

Code is edited and committed locally only. `uv run python -m research_infra.sync` rsyncs the current worktree (incl. the
`third_party/vllm/` checkout) to `cs2680:/shared/home/jaf7025/cs2680-diffusion-kernel/code/<exp>/`; no git or hooks on the
cluster. Needs `Host cs2680` in `~/.ssh/config`, an open ControlMaster connection, and the Harvard VPN.

```bash
git submodule update --init                # third_party/vllm/ (fork, branch cs2680) + research-infra/ (pinned)
uv sync && uv run pytest -q                # local: Python 3.12 .venv, mocked CPU-only tests (no vLLM needed)
scp .env cs2680:cs2680-diffusion-kernel/.env       # once: keys, sourced by compute/run.sbatch
curl -LsSf https://astral.sh/uv/install.sh | sh   # on cs2680, once
```

The first job in each synced `code/<exp>` dir builds `.venv` on its compute node (about 5 minutes); later jobs reuse it.

Pull results when needed: `rsync -az cs2680:cs2680-diffusion-kernel/<exp>/outputs/<ablation>/ outputs/<exp>/<ablation>/`

## Run (humans only)

1. Work in a worktree: `git worktree add .codex/worktrees/<exp> -b <exp>`, then `git -C .codex/worktrees/<exp> submodule update --init`.
2. Tag `` `<ablation>` `` under `## <exp>` in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), with QUESTION and HYPOTHESIS (format: `research-infra/EXPERIMENT_LOG.example.md`).
3. Commit, sync from the worktree, then launch locally from any checkout:
   ```bash
   uv run python -m research_infra.sync
   uv run python -m research_infra.launch <ablation> "<hydra overrides>"   # --dry-run prints the sbatch commands
   ```
   Comma values sweep (`engine=hf,vllm`), one sbatch job each. A finished run with the same config is a no-op;
   a different config in the same run dir needs a new ablation name or `--force-override`.

## Where things go

| What | Where |
| --- | --- |
| Run outputs (`config.yaml`, `DONE`, `freeze.txt`, `gpu.txt`, `slurm-*.out`, `metrics.jsonl`, `samples.jsonl`, `wandb/`) | `cs2680:~/cs2680-diffusion-kernel/<exp>/outputs/<ablation>/` |
| Legacy runs (pre-migration) | `cs2680:~/cs2680-diffusion-kernel/<exp>/outputs/<exp>/<ablation>/` |
| Weights + judge (HF cache) | `$HF_HOME` |
| Metrics | WandB `jackfandev-harvard-university/cs2680-diffusion-kernel`, name `<exp>/<ablation>`, group `<exp>` |
| Reported tables/plots | `results/` in Git |

Delete smoke or failed runs as soon as you've processed them (run dir + WandB run).
