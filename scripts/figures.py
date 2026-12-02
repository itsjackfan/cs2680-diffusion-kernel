"""Poster / blog figures and tables from results/<exp>/outputs/<run>/ (config.yaml, metrics.jsonl, gpu.txt, ncu.csv).
`uv run python scripts/figures.py` -> results/figures/{ladder,throughput,memory,ncu}.png + tables.md.
A run's engine label, batch, mode and GPU come from its own config.yaml / gpu.txt; when several runs share
(label, batch, mode, GPU), the one from the latest ablation in ABLATIONS wins."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
from omegaconf import OmegaConf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "figures"
ABLATIONS = ["baseline-profile", "flash-kernel", "flash-to-decorator", "sample-only-fasrc", "fp32-bf16-kernel",
             "cuda-graph", "max-fuse", "deploy"]
LADDER = ["HF reference", "flash fp64", "flash fp32", "flash bf16", "flash bf16 + graph", "max-fuse",
          "max-fuse + graph", "vLLM baseline", "vLLM deploy"]
SPEED_GPU = "RTX PRO 4500"


def label(cfg):
    engine = cfg.engine._target_.split(".")[-1]
    dtype = {"float64": "fp64", "float32": "fp32", "bfloat16": "bf16"}[cfg.engine.get("dtype", "float64")]
    if engine == "VLLMEngine":
        return "vLLM deploy" if "DuoFused" in str(cfg.engine.llm.get("hf_overrides", "")) else "vLLM baseline"
    return {"HFEngine": "HF reference", "HFFlashEngine": f"flash {dtype}", "HFGraphEngine": "flash bf16 + graph",
            "HFFusedEngine": "max-fuse", "HFFusedGraphEngine": "max-fuse + graph"}[engine]


def metric(m, key):
    return m.get(f"test/perf/generate/{key}", m.get(f"perf/{key}"))


def load_runs():
    runs = []
    for run in sorted(ROOT.glob("*/outputs/**/config.yaml")):
        d = run.parent
        cfg = OmegaConf.load(run)
        ev = cfg.eval
        mode = "ncu" if (d / "ncu.csv").exists() else "genppl" if ev.steps == 1024 else \
            "profile" if "profile_steps" in ev else "other"
        gpu = (d / "gpu.txt").read_text().splitlines()[1].split(",")[0].replace("NVIDIA ", "").replace(
            " Blackwell Server Edition", "")
        m = json.loads((d / "metrics.jsonl").read_text().splitlines()[-1]) if (d / "metrics.jsonl").exists() else {}
        runs.append(dict(run=d.name, exp=d.relative_to(ROOT).parts[0], label=label(cfg), batch=ev.batch_size, mode=mode,
                         gpu=gpu, rank=next(i for i, a in enumerate(ABLATIONS) if d.name.startswith(a)), m=m, dir=d))
    latest = {}
    for r in sorted(runs, key=lambda r: r["rank"]):
        latest[(r["label"], r["batch"], r["mode"], r["gpu"])] = r
    return list(latest.values())


def ncu(d):
    """-> {kernel: {metric: value}} from an Nsight Compute details CSV; durations in ms."""
    scale = {"ns": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0, "s": 1e3, "second": 1e3}
    out = defaultdict(dict)
    for row in csv.DictReader((d / "ncu.csv").open()):
        if not row["Metric Value"]:
            continue
        name, value = row["Metric Name"], float(row["Metric Value"].replace(",", ""))
        if name == "Duration":
            value *= scale[row["Metric Unit"]]
        out[row["Kernel Name"]][name] = value
    return out


def ladder(runs):
    prof = {(r["label"], r["batch"]): r for r in runs if r["mode"] == "profile" and r["gpu"] == SPEED_GPU}
    labels = [l for l in LADDER if (l, 1) in prof or (l, 8) in prof]
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, b in enumerate((1, 8)):
        ys = [metric(prof[(l, b)]["m"], "step_ms") if (l, b) in prof else 0 for l in labels]
        ax.bar([x + 0.4 * i for x in range(len(labels))], ys, 0.4, label=f"batch {b}")
    ax.set(xticks=[x + 0.2 for x in range(len(labels))], yscale="log", ylabel="ms per denoising step (log)",
           title=f"Step time per engine ({SPEED_GPU}, 8-step profile runs)")
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ladder.png", dpi=150)


def versus_batch(runs, key, ylabel, title, name):
    by = defaultdict(dict)
    for r in runs:
        if r["mode"] == "profile" and r["gpu"] == SPEED_GPU and metric(r["m"], key) is not None:
            by[r["label"]][r["batch"]] = metric(r["m"], key)
    fig, ax = plt.subplots(figsize=(7, 4))
    for l in LADDER:
        if len(by[l]) > 1:
            bs = sorted(by[l])
            ax.plot(bs, [by[l][b] for b in bs], "o-", label=l)
    ax.set(xscale="log", xlabel="batch (canvases)", ylabel=ylabel, title=title)
    ax.set_xticks([1, 8, 16, 32, 64], ["1", "8", "16", "32", "64"])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)


def ncu_fig(runs):
    graphs = defaultdict(dict)
    kernels = {}
    for r in runs:
        if r["mode"] != "ncu":
            continue
        for kernel, ms in ncu(r["dir"]).items():
            if kernel == "graph":
                graphs[r["label"]][r["batch"]] = ms
            else:
                kernels[r["label"]] = ms
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
    for l, style in (("flash bf16 + graph", "--"), ("max-fuse + graph", "-")):
        bs = sorted(graphs[l])
        for key, color in (("Compute (SM) Throughput", "C0"), ("DRAM Throughput", "C1")):
            ax.plot(bs, [graphs[l][b][key] for b in bs], style, color=color, marker="o", label=f"{l}: {key}")
    ax.set(xscale="log", xlabel="batch (canvases)", ylabel="% of peak", ylim=(0, 100),
           title="One denoising step (CUDA-graph replay), Nsight Compute")
    ax.set_xticks([1, 8, 32, 64], ["1", "8", "32", "64"])
    ax.legend(fontsize=7)
    ls = [l for l in ("flash fp64", "flash fp32", "flash bf16") if l in kernels]
    bx.bar(ls, [kernels[l]["Duration"] for l in ls])
    bx.set(yscale="log", ylabel="ms (log)", title="Fused sampler kernel, batch 1, Nsight Compute")
    fig.tight_layout()
    fig.savefig(OUT / "ncu.png", dpi=150)
    return graphs, kernels


def tables(runs, graphs, kernels):
    lines = ["# Tables (generated by scripts/figures.py; do not edit)", ""]
    prof = sorted((r for r in runs if r["mode"] == "profile"), key=lambda r: (r["gpu"], LADDER.index(r["label"]),
                                                                               r["batch"]))
    lines += ["## Speed (8-step profile runs)", "", "| GPU | engine | batch | ms/step | samples/s | reserved GB | run |",
              "|---|---|---|---|---|---|---|"]
    for r in prof:
        res = metric(r["m"], "peak_reserved_gb")
        lines.append(f"| {r['gpu']} | {r['label']} | {r['batch']} | {metric(r['m'], 'step_ms'):.2f} | "
                     f"{metric(r['m'], 'samples_per_s'):.2f} | {'-' if res is None else f'{res:.2f}'} | "
                     f"{r['exp']}/{r['run']} |")
    gen = sorted((r for r in runs if r["mode"] == "genppl"), key=lambda r: (r["gpu"], LADDER.index(r["label"]),
                                                                             r["batch"]))
    lines += ["", "## Quality (1024 steps; compare gen-ppl only at matched entropy)", "",
              "| GPU | engine | batch | ms/step | samples/s | gen-ppl | entropy | run |", "|---|---|---|---|---|---|---|---|"]
    for r in gen:
        lines.append(f"| {r['gpu']} | {r['label']} | {r['batch']} | {metric(r['m'], 'step_ms'):.2f} | "
                     f"{metric(r['m'], 'samples_per_s'):.3f} | {r['m']['test/gen_ppl']:.2f} | "
                     f"{r['m']['test/entropy']:.3f} | {r['exp']}/{r['run']} |")
    lines += ["", "## Nsight Compute (locked clocks; compare within this table only)", "",
              "| workload | engine | batch | ms | SM % | DRAM % | occupancy % |", "|---|---|---|---|---|---|---|"]
    for l, by in graphs.items():
        for b in sorted(by):
            g = by[b]
            lines.append(f"| graph replay (1 step) | {l} | {b} | {g['Duration']:.2f} | {g['Compute (SM) Throughput']:.1f} "
                         f"| {g['DRAM Throughput']:.1f} | {g.get('Achieved Occupancy', float('nan')):.1f} |")
    for l, k in kernels.items():
        lines.append(f"| _flash_sample kernel | {l} | 1 | {k['Duration']:.3f} | {k['Compute (SM) Throughput']:.1f} | "
                     f"{k['DRAM Throughput']:.1f} | {k.get('Achieved Occupancy', float('nan')):.1f} |")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    runs = load_runs()
    ladder(runs)
    versus_batch(runs, "samples_per_s", "samples / s", f"Throughput vs batch ({SPEED_GPU})", "throughput.png")
    versus_batch(runs, "peak_reserved_gb", "peak reserved GB (vLLM incl. pre-allocation)",
                 f"Memory vs batch ({SPEED_GPU})", "memory.png")
    tables(runs, *ncu_fig(runs))


if __name__ == "__main__":
    main()
