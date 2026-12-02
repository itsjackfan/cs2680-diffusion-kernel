# cs2680-diffusion-kernel

Profiling and fused kernels for uniform-state diffusion LMs (Duo first), served through a vLLM fork, run on the
CS2680 cluster (SLURM), tracked in WandB. Proposal: [CS2680_Proposal.pdf](CS2680_Proposal.pdf).
Blog post: [HarvardMadSys/cs2680-blog#79](https://github.com/HarvardMadSys/cs2680-blog/pull/79).

Stack for every reported number: Python 3.12, PyTorch 2.13.0, transformers 5.17.0, vLLM fork v0.31.0
(`third_party/vllm`, branch `cs2680`), Triton as bundled with PyTorch. Timing: RTX PRO 4500 Blackwell (32 GB, driver
580.126.20). Nsight Compute: RTX PRO 6000 (FASRC, locked clocks). Workload: unconditional generation of 1,024-token
canvases with the `s-sahoo/duo` checkpoint (tokenizer `gpt2`); seed 0, one run per configuration. Each run's `config.yaml`
and `gpu.txt` under `results/` record its exact code commit, vLLM commit and GPU.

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

1. Work in a worktree: `git worktree add .pi/worktrees/<exp> -b <exp>`, then `git -C .pi/worktrees/<exp> submodule update --init`.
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
| Reported run artifacts, tables, plots | `results/` in Git (see below) |
| Nsight Compute reports (`*.ncu-rep`) | `fasrc:/n/holylabs/ydu_lab/Lab/jfan425/cs2680-diffusion-kernel/<exp>/outputs/<ablation>/` |
| Profiler traces (`trace.json`), samples (`samples.jsonl`) | the run dirs on the cluster (not in Git) |

Delete smoke or failed runs as soon as you've processed them (run dir + WandB run).

## Poster / blog protocol

Every number, table and figure in the poster or blog comes from `results/` through `scripts/figures.py`, at a
committed state of this repo. Nothing is copied by hand from WandB, terminals or chat.

1. **Source.** Only runs that are logged under their `## <exp>` in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and
   finished (`DONE` on the cluster). Cite a number as `<exp>/<ablation>`; the run's `config.yaml` holds the code
   (`git.commit`) and vLLM fork (`git.vllm`) commits it ran.
2. **Speed.** Compare only runs on the same GPU type (`gpu.txt`). Every run so far is on the RTX PRO 4500
   (`gpu-g7-reserved`). Step time and throughput come from the 8-step profile runs (`eval=profile`):
   `step_ms` = wall time of one `generate` call / (steps + 1). The 1024-step runs' timings are reported only next
   to their quality numbers.
3. **Quality.** Gen-ppl only from 1024-step runs (`eval=genppl`, or the 1024-step `baseline-profile` runs), and
   only next to the entropy at which it was measured (compare at matched entropy). The 8-step profile runs'
   gen-ppl is not a quality number. All runs use seed 0; say so.
4. **Memory.** `peak_reserved_gb` (caching allocator, includes CUDA-graph pools) is comparable across HF engines.
   vLLM's memory includes its up-front pre-allocation (`gpu_memory_utilization`), so it is not comparable to HF.
5. **Nsight Compute.** Measured with locked clocks: compare Nsight Compute numbers with each other, never with
   wall-clock step times.
6. **Labels.** Engine names come from each run's `config.yaml` (`label()` in `scripts/figures.py`):

   | label | config |
   | --- | --- |
   | HF reference | `engine=hf` (src/duo.py, fp64 sampler) |
   | flash fp64 / fp32 / bf16 | `engine=hf_flash` / `hf_flash_fp32` / `hf_flash_bf16` (fused sampler, src/flash_sample.py) |
   | flash bf16 + graph | `engine=hf_graph_bf16` (+ CUDA graph per denoising step) |
   | max-fuse / max-fuse + graph | `engine=hf_fused_bf16` / `hf_fused_graph_bf16` (src/duo_fused.py) |
   | vLLM baseline | `engine=vllm` (third_party/vllm/.../models/duo.py) |
   | vLLM deploy | `engine=vllm_deploy` (models/duo_fused.py: fused forward + sampler, FULL decode CUDA graphs) |

   When several runs share (label, batch, mode, GPU), the latest ablation in `ABLATIONS` wins.
7. **Changes.** Edit figures only in `scripts/figures.py`; regenerate and commit `scripts/figures.py` and
   `results/figures/` together.

### Poster

`results/poster/` (36x24 in, landscape) follows the shape-rl poster style: `poster.sty` + `poster.tex`, figures in
`results/poster/figures/` from the `poster()` section of `scripts/figures.py` (same runs as the tables), and
`kernel_stats.json` (kernels / launches per step, counted in the batch-8 profiler traces named in its `_source`).
Fonts (Google Sans) are not in Git: copy `shape-rl/outputs/poster/fonts/*.ttf` to `results/poster/fonts/`.

```bash
uv run python scripts/figures.py                 # regenerate tables + poster figures
cd results/poster && lualatex poster.tex         # no local TeX: rsync results/poster/ to cs2680 and run lualatex there
```

### Results layout and refresh

`results/<exp>/outputs/<ablation>/` mirrors the cluster run dirs, keeping only `config.yaml`, `metrics.jsonl`,
`gpu.txt` and, for Nsight Compute runs, `ncu.csv` (`ncu --import <report> --csv --page details`).
`results/flash-sample/outputs/quant-analysis/` holds that analysis's `metrics.json` and plots. The legacy
`baseline` runs sit one level deeper (`results/baseline/outputs/baseline/<ablation>/`).

```bash
F=(--prune-empty-dirs --include='*/' --include='config.yaml' --include='metrics.jsonl' --include='metrics.json' \
   --include='gpu.txt' --include='ncu.csv' --include='quant-analysis/*.png' --exclude='*')
rsync -az "${F[@]}" cs2680:/shared/home/jaf7025/cs2680-diffusion-kernel/<exp>/outputs/ results/<exp>/outputs/
# FASRC Nsight Compute runs: export ncu.csv next to each report first, then pull the same way
ssh fasrc 'module load cuda/12.9.1-fasrc01; cd /n/holylabs/ydu_lab/Lab/jfan425/cs2680-diffusion-kernel; for r in <exp>/outputs/*/*.ncu-rep; do ncu --import "$r" --csv --page details > "$(dirname "$r")/ncu.csv"; done'
rsync -az "${F[@]}" fasrc:/n/holylabs/ydu_lab/Lab/jfan425/cs2680-diffusion-kernel/<exp>/outputs/ results/<exp>/outputs/
uv run python scripts/figures.py           # -> results/figures/{ladder,throughput,memory,ncu}.png, tables.md
```

### Reproduce

Each run's `config.yaml` is authoritative; to rerun exactly, check out its `git.commit`. From the experiment's
worktree, after logging the ablation and syncing (CS2680: `uv run python -m research_infra.sync`; FASRC:
`DK_CLUSTER=fasrc uv run python -m research_infra.sync`). `$G7` is
`slurm.partition=gpu-g7-reserved slurm.mem=28G wandb.mode=offline`; to run inside a held allocation
(`ssh cs2680 "salloc -p gpu-g7-reserved -N 4 --ntasks-per-node=1 --gres=gpu:1 --cpus-per-task=8 --mem=28G -t 4:00:00 --no-shell"`)
append `slurm.jobid=<allocation id>`. FASRC launches prefix `DK_CLUSTER=fasrc` (kempner_rtx, RTX PRO 6000).

| exp / ablation | launch overrides |
| --- | --- |
| baseline / `baseline-profile` | legacy launcher (pre-migration); see its `config.yaml` |
| flash-sample / `flash-kernel` | `engine=hf_flash eval.batch_size=1,8 $G7` |
| flash-sample / `flash-to-decorator` | `eval=profile engine=hf,hf_flash eval.batch_size=1,8 $G7` |
| flash-sample / `sample-only-fasrc` (FASRC) | `ncu=kernel engine=hf_flash eval.batch_size=1 eval.n_samples=1 eval.steps=1 wandb.mode=offline` |
| flash-sample / `fp32-bf16-kernel` | `engine=hf_flash_fp32,hf_flash_bf16 eval=genppl,profile eval.batch_size=1,8 $G7` |
| flash-sample / `fp32-bf16-kernel` (FASRC) | `ncu=kernel engine=hf_flash_fp32,hf_flash_bf16 eval.batch_size=1 eval.n_samples=1 eval.steps=1 wandb.mode=offline` |
| flash-sample / `quant-analysis` | `srun` of `git show a00f15c:scripts/tmp_flash-sample/quant_analysis.py` (`<out_dir> 8 1024`) |
| fusion / `cuda-graph` | `engine=hf_flash_bf16,hf_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7` |
| fusion / `cuda-graph` (FASRC) | `ncu=graph engine=hf_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline` |
| fusion / `max-fuse` | `engine=hf_flash_bf16,hf_graph_bf16,hf_fused_bf16,hf_fused_graph_bf16 eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7`; `engine=hf_fused_graph_bf16 eval=genppl eval.batch_size=8 $G7` |
| fusion / `max-fuse` (FASRC) | `ncu=graph engine=hf_fused_graph_bf16 eval.n_samples=64 eval.steps=1 eval.batch_size=1,8,32,64 wandb.mode=offline` |
| deploy / `deploy` | `engine=vllm,vllm_deploy eval=profile eval.n_samples=64 eval.batch_size=1,8,16,32,64 $G7`; `engine=vllm_deploy eval=genppl eval.batch_size=8 $G7` |

The first `sample-only-fasrc` and `fp32-bf16-kernel` FASRC runs predate the `ncu` modes and used `ncu=true`
(same as `ncu=kernel` now). Graph runs at batch 64 run out of memory on the 32 GB RTX PRO 4500.
