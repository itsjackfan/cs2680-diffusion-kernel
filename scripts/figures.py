"""Poster / blog figures and tables from results/<exp>/outputs/<run>/ (config.yaml, metrics.jsonl, gpu.txt, ncu.csv).
`uv run python scripts/figures.py` -> results/figures/{ladder,throughput,memory,ncu}.png + tables.md, and the poster
figures results/poster/figures/*.pdf (poster style, Google Sans from results/poster/fonts/).
A run's engine label, batch, mode and GPU come from its own config.yaml / gpu.txt; when several runs share
(label, batch, mode, GPU), the one from the latest ablation in ABLATIONS wins."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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


# ---------------------------------------------------------------- poster (style of shape-rl/outputs/poster)
POSTER = ROOT / "poster"
INK, ACCENT, MUTED, LIGHT = "#1E293B", "#A51C30", "#94A3B8", "#E2E8F0"
W, M, WIDE = 6.4, 4.25, 9.0
POSTER_RC = {"font.family": "Google Sans", "font.size": 16, "text.color": INK, "axes.labelcolor": INK,
             "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 16,
             "ytick.labelsize": 16, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
REGIONS = [("sampling", ACCENT), ("attention", INK), ("mlp", "#475569"), ("output_proj", MUTED), ("adaln", "#CBD5E1")]
PEAK_TFLOPS, PEAK_GBPS = 202, 896  # RTX PRO 4500 datasheet (dense bf16, DRAM), research_infra GPU_SPECS


def save(fig, name):
    fig.savefig(POSTER / "figures" / f"{name}.pdf", bbox_inches="tight", transparent=True, metadata={"CreationDate": None})
    plt.close(fig)


def canvas(w, h, width=W):
    fig, ax = plt.subplots(figsize=(width, width * h / w))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill="white", edge=MUTED, color=INK, size=14):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size)


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.2, shrinkA=0, shrinkB=0))


def clean(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def hbars(ax, labels, values, colors, fmt):
    ys = list(range(len(labels)))[::-1]
    ax.barh(ys, values, height=0.55, color=colors)
    for y, v in zip(ys, values):
        ax.text(v + 0.02 * ax.get_xlim()[1], y, fmt(v), va="center", fontsize=15)
    ax.set_yticks(ys, labels)
    clean(ax)


def poster(runs):
    (POSTER / "figures").mkdir(exist_ok=True)
    for f in ("GoogleSans.ttf", "GoogleSans-Bold.ttf"):
        font_manager.fontManager.addfont(str(POSTER / "fonts" / f))
    at = {(r["label"], r["batch"], r["mode"]): r["m"] for r in runs if r["gpu"] == SPEED_GPU}
    step = lambda l, b: metric(at[(l, b, "profile")], "step_ms")
    with plt.rc_context(POSTER_RC):
        bg_canvas()
        method_arch()
        method_breakdown(at)
        method_roofline(at, json.loads((POSTER / "kernel_stats.json").read_text()))
        method_kernels(json.loads((POSTER / "kernel_stats.json").read_text()))
        result_ladder(step)
        result_throughput(at)
        result_ncu(runs)
        result_vllm(at)
        result_quality(at)


def bg_canvas():
    """Masked diffusion locks decoded tokens (cacheable); uniform-state diffusion can rewrite every token each step."""
    fig, ax = canvas(12, 3.9)
    rows = [("masked", [["[M]"] * 4, ["the", "[M]", "sat", "[M]"], ["the", "cat", "sat", "on"]], "locked once decoded"),
            ("uniform-state", [["ox", "if", "red", "sun"], ["the", "if", "sat", "sun"], ["the", "cat", "sat", "on"]],
             "any token can change")]
    for row, (name, steps, note) in enumerate(rows):
        y = 2.55 - 2.25 * row
        ax.text(0, y + 0.95, name, fontsize=16, fontweight="bold")
        ax.text(12, y + 0.95, note, fontsize=14, ha="right", color=ACCENT if row else MUTED)
        for s, toks in enumerate(steps):
            for i, t in enumerate(toks):
                prev = steps[s - 1][i] if s else None
                changed = s and t != prev
                locked = row == 0 and t != "[M]" and not changed
                fill = ACCENT if changed else INK if locked else LIGHT
                x = 0.1 + 4.0 * s + 0.92 * i
                ax.add_patch(FancyBboxPatch((x, y), 0.82, 0.62, boxstyle="round,pad=0,rounding_size=0.08", fc=fill,
                                            ec="none", alpha=0.85 if changed else 1))
                ax.text(x + 0.41, y + 0.31, t, ha="center", va="center", fontsize=12,
                        color="white" if changed or locked else INK)
            if s < 2:
                arrow(ax, (3.85 + 4.0 * s, y + 0.31), (4.05 + 4.0 * s, y + 0.31))
    save(fig, "bg_canvas")


def method_arch():
    """One denoising step of Duo: DiT forward over the whole canvas, then the vocabulary-sized sampler."""
    fig, ax = canvas(16, 4.8, WIDE)
    box(ax, 0.0, 2.05, 2.4, 1.2, "canvas $x_t$\n1,024 tokens", fill=LIGHT, edge=LIGHT, size=12)
    box(ax, 2.7, 2.05, 1.6, 1.2, "embed", size=12)
    ax.add_patch(FancyBboxPatch((4.7, 1.25), 6.1, 2.95, boxstyle="round,pad=0,rounding_size=0.15", fc="none", ec=MUTED,
                                lw=1.2, ls="--"))
    ax.text(7.75, 4.35, "× 12 DiT blocks, σ-conditioned adaLN", ha="center", fontsize=12, color=MUTED)
    box(ax, 4.9, 2.85, 2.75, 1.15, "adaLN · LN\nQKV · RoPE", size=12)
    box(ax, 7.85, 2.85, 2.75, 1.15, "bidirectional\nattention", size=12)
    box(ax, 4.9, 1.45, 2.75, 1.15, "adaLN · LN", size=12)
    box(ax, 7.85, 1.45, 2.75, 1.15, "MLP (4× wide)\nGELU", size=12)
    box(ax, 11.05, 2.05, 2.3, 1.2, "vocab proj\n768→50,258", size=12)
    box(ax, 13.6, 1.85, 2.4, 1.6, "softmax\nposterior\nGumbel-max", edge=ACCENT, color=ACCENT, size=12)
    ax.text(14.82, 3.65, "sampler over V", ha="center", fontsize=13, color=ACCENT)
    for a, b in [((2.3, 2.65), (2.7, 2.65)), ((4.3, 2.65), (4.7, 2.65)), ((10.8, 2.65), (11.05, 2.65)),
                 ((13.35, 2.65), (13.65, 2.65))]:
        arrow(ax, a, b)
    ax.add_patch(FancyArrowPatch((14.82, 1.85), (1.15, 2.05), connectionstyle="arc3,rad=-0.22", arrowstyle="-|>",
                                 mutation_scale=14, color=ACCENT, lw=1.2))
    ax.text(8.0, -0.25, "repeat for 1,024 denoising steps: each step recomputes the whole canvas", ha="center",
            fontsize=13, color=ACCENT)
    save(fig, "method_arch")


def method_breakdown(at):
    """Per-step GPU time by region at batch 8 (profiler region time; 'other' = step time - regions)."""
    names = [("HF reference", "reference"), ("flash fp64", "fused sampler fp64"), ("flash bf16", "fused sampler bf16")]
    fig, ax = plt.subplots(figsize=(M, 1.9))
    for y, (l, name) in enumerate(names[::-1]):
        m = at[(l, 8, "profile")]
        left = 0
        for r, c in REGIONS:
            v = m[f"test/perf/{r}/region_ms"]
            ax.barh(y, v, left=left, height=0.55, color=c, label=r.replace("_", " ") if y == 0 else None)
            left += v
        ax.barh(y, metric(m, "step_ms") - left, left=left, height=0.55, color=LIGHT,
                label="other" if y == 0 else None)
        ax.text(metric(m, "step_ms") + 4, y, f"{metric(m, 'step_ms'):.0f} ms", va="center", fontsize=14)
    ax.set_yticks(range(3), [n for _, n in names[::-1]])
    ax.set_xlim(0, 300)
    ax.set_xlabel("ms per denoising step (batch 8)")
    clean(ax)
    ax.legend(frameon=False, fontsize=12, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.0,
              columnspacing=0.8)
    save(fig, "method_breakdown")


def method_roofline(at, stats):
    """Roofline of the RTX PRO 4500 at batch 8: analytic FLOP / byte vs achieved TFLOP/s for the reference regions,
    our kernels (fused sampler: profiler region time; max-fuse Triton kernels: trace time in kernel_stats.json, with
    ideal-traffic models: residual + LayerNorm + modulation 12 FLOP and 12 B per element, rotary 6 FLOP and 8 B per
    q/k element pair), and whole steps (all regions' analytic FLOP / bytes over measured step time)."""
    fig, ax = plt.subplots(figsize=(M, 2.7))
    xs = [0.3, 1e4]
    ridge = 1e3 * PEAK_TFLOPS / PEAK_GBPS
    ax.plot([xs[0], ridge, xs[1]], [PEAK_GBPS * xs[0] / 1e3, PEAK_TFLOPS, PEAK_TFLOPS], color=INK, lw=1.5)
    ref = at[("HF reference", 8, "profile")]
    label = lambda x, y, name, dx, dy, c=INK: ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points",
                                                           fontsize=10, color=c, ha="left" if dx > 0 else "right")
    for r, c in REGIONS:
        x, y = ref[f"test/perf/{r}/intensity"], ref[f"test/perf/{r}/tflops"]
        ax.plot(x, y, "o", color=c if r == "sampling" else MUTED, ms=8)
    label(ref["test/perf/sampling/intensity"], ref["test/perf/sampling/tflops"], "reference sampler", 7, -4)
    label(ref["test/perf/output_proj/intensity"], ref["test/perf/output_proj/tflops"], "reference GEMMs, attention", -9, -3)
    for l, mk, name, dy in (("flash fp64", "s", "fused sampler fp64", 5), ("flash bf16", "D", "fused sampler bf16", -11)):
        m = at[(l, 8, "profile")]
        x, y = m["test/perf/sampling/intensity"], m["test/perf/sampling/tflops"]
        ax.plot(x, y, mk, color=ACCENT, ms=7, mfc="white", mew=2)
        label(x, y, name, 7, dy, ACCENT)
    k, N, D = stats["max-fuse kernels"], 8 * 1024, 768
    for key, mk, fl, by, name, dx, dy in (("res_ln_mod", "p", 12, 12, "fused LN (L2)", 6, 5),
                                          ("rotary", "^", 6, 8, "fused rotary", 7, -9)):
        flops, nbytes = fl * N * D * k[key]["calls_per_step"], by * N * D * k[key]["calls_per_step"]
        ax.plot(flops / nbytes, flops / k[key]["ms_per_step"] / 1e9, mk, color=ACCENT, ms=8, mfc="white", mew=2)
        label(flops / nbytes, flops / k[key]["ms_per_step"] / 1e9, name, dx, dy, ACCENT)
    flops = sum(ref[f"test/perf/{r}/flops"] for r, _ in REGIONS)
    nbytes = sum(ref[f"test/perf/{r}/bytes"] for r, _ in REGIONS)
    for l, fc, name, dy in (("HF reference", INK, "reference step", -4), ("max-fuse + graph", ACCENT, "max-fuse / vLLM step", -1),
                            ("vLLM deploy", "white", None, 0)):
        y = flops / metric(at[(l, 8, "profile")], "step_ms") / 1e9
        ax.plot(flops / nbytes, y, "*", color=ACCENT if l != "HF reference" else INK, mfc=fc, mew=1.5, ms=13)
        if name:
            label(flops / nbytes, y, name, 9, dy, ACCENT if l != "HF reference" else INK)
    ax.set(xscale="log", yscale="log", xlabel="FLOP / byte (analytic)", ylabel="achieved TFLOP/s", ylim=(0.01, 500),
           xlim=(0.3, 1e4))
    ax.text(ridge * 1.3, PEAK_TFLOPS * 1.25, f"{PEAK_TFLOPS} TFLOP/s", fontsize=11, color=MUTED)
    save(fig, "method_roofline")


def method_kernels(stats):
    names = ["HF reference", "flash bf16", "max-fuse", "max-fuse + graph"]
    shown = ["reference", "fused sampler bf16", "max-fuse", "max-fuse + graph"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDE, 1.9), gridspec_kw={"wspace": 0.85})
    colors = [LIGHT, MUTED, ACCENT, ACCENT]
    ax1.set_xlim(0, 820)
    hbars(ax1, shown, [stats[n]["gpu_ops_per_step"] for n in names], colors, lambda v: f"{v:.0f}")
    ax1.set_xlabel("GPU kernels per step")
    ax2.set_xlim(0, 860)
    hbars(ax2, shown, [stats[n]["cpu_launches_per_step"] for n in names], colors, lambda v: f"{v:.0f}")
    ax2.set_xlabel("CPU launches per step")
    save(fig, "method_kernels")


def result_ladder(step):
    names = ["HF reference", "flash fp64", "flash bf16", "flash bf16 + graph", "max-fuse", "max-fuse + graph"]
    shown = ["reference", "fused sampler fp64", "fused sampler bf16", "+ CUDA graph", "max-fuse", "max-fuse + graph"]
    colors = [LIGHT, MUTED, MUTED, MUTED, ACCENT, ACCENT]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"wspace": 0.12})
    for ax, b in ((ax1, 1), (ax2, 8)):
        vals = [step(n, b) for n in names]
        ax.set_xlim(0, max(vals) * 1.55)
        hbars(ax, shown, vals, colors, lambda v: f"{v:.1f}")
        ax.set_xlabel(f"ms / step, batch {b}")
        ax.text(vals[-1] + max(vals) * 0.3, 0, f"{vals[0] / vals[-1]:.1f}×", va="center", fontsize=20, color=ACCENT)
    ax2.set_yticks([])
    save(fig, "result_ladder")


def result_throughput(at):
    fig, ax = plt.subplots(figsize=(W, 2.6))
    for l, c, ls in (("flash bf16", MUTED, ":"), ("flash bf16 + graph", MUTED, "--"), ("max-fuse", ACCENT, "--"),
                     ("max-fuse + graph", ACCENT, "-")):
        bs = [b for b in (1, 8, 16, 32, 64) if (l, b, "profile") in at]
        ax.plot(bs, [metric(at[(l, b, "profile")], "samples_per_s") for b in bs], ls, color=c, lw=2, marker="o", ms=5,
                label=l.replace("flash ", "fused sampler "))
    ax.set(xscale="log", xlabel="batch (canvases)", ylabel="samples / s", ylim=(0, 36))
    ax.set_xticks([1, 8, 16, 32, 64], ["1", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=13, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5,
              columnspacing=1.0)
    save(fig, "result_throughput")


def result_ncu(runs):
    by = defaultdict(dict)
    for r in runs:
        if r["mode"] == "ncu" and "graph" in r["label"]:
            by[r["label"]][r["batch"]] = ncu(r["dir"])["graph"]
    fig, ax = plt.subplots(figsize=(W, 1.85))
    for l, ls in (("flash bf16 + graph", "--"), ("max-fuse + graph", "-")):
        bs = sorted(by[l])
        name = "unfused" if ls == "--" else "max-fuse"
        ax.plot(bs, [by[l][b]["DRAM Throughput"] for b in bs], ls, color=INK, lw=2, marker="o", ms=5,
                label=f"DRAM, {name}")
        ax.plot(bs, [by[l][b]["Compute (SM) Throughput"] for b in bs], ls, color=ACCENT, lw=2, marker="o", ms=5,
                label=f"SM, {name}")
    ax.set(xscale="log", xlabel="batch (canvases)", ylabel="% of peak", ylim=(0, 80))
    ax.set_xticks([1, 8, 32, 64], ["1", "8", "32", "64"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=13, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5,
              columnspacing=1.0)
    save(fig, "result_ncu")


def result_vllm(at):
    fig, ax = plt.subplots(figsize=(W, 1.8))
    for l, c, ls, name in (("vLLM baseline", INK, "-", "vLLM baseline port"), ("vLLM deploy", ACCENT, "-", "vLLM deploy"),
                           ("max-fuse + graph", MUTED, "--", "HF max-fuse + graph")):
        bs = [b for b in (1, 8, 16, 32, 64) if (l, b, "profile") in at]
        ax.plot(bs, [metric(at[(l, b, "profile")], "samples_per_s") for b in bs], ls, color=c, lw=2, marker="o", ms=5,
                label=name)
    for b in (1, 64):
        x = metric(at[("vLLM deploy", b, "profile")], "samples_per_s") / metric(at[("vLLM baseline", b, "profile")],
                                                                                 "samples_per_s")
        ax.text(b * (1.25 if b == 1 else 0.8), metric(at[("vLLM deploy", b, "profile")], "samples_per_s") - 9,
                f"{x:.1f}×", ha="left" if b == 1 else "right", fontsize=18, color=ACCENT)
    ax.set(xscale="log", xlabel="batch (canvases)", ylabel="samples / s", ylim=(0, 36))
    ax.set_xticks([1, 8, 16, 32, 64], ["1", "8", "16", "32", "64"])
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=13, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5,
              columnspacing=1.0)
    save(fig, "result_vllm")


def result_quality(at):
    names = [("HF reference", "reference"), ("flash bf16", "fused sampler bf16"), ("max-fuse + graph", "max-fuse + graph"),
             ("vLLM baseline", "vLLM baseline port"), ("vLLM deploy", "vLLM deploy")]
    ms = [at[(l, 8, "genppl")] for l, _ in names]
    fig, ax = plt.subplots(figsize=(W, 1.65))
    ax.set_xlim(0, 125)
    hbars(ax, [n for _, n in names], [m["test/gen_ppl"] for m in ms], [LIGHT, MUTED, ACCENT, INK, ACCENT],
          lambda v: f"{v:.1f}")
    for y, m in zip(range(len(ms))[::-1], ms):
        ax.text(110, y, f"H = {m['test/entropy']:.2f}", va="center", fontsize=14, color=MUTED)
    ax.set_xlabel("gen-ppl, gpt2-large (batch 8, 1,024 steps)")
    save(fig, "result_quality")


def main():
    OUT.mkdir(exist_ok=True)
    runs = load_runs()
    poster(runs)
    ladder(runs)
    versus_batch(runs, "samples_per_s", "samples / s", f"Throughput vs batch ({SPEED_GPU})", "throughput.png")
    versus_batch(runs, "peak_reserved_gb", "peak reserved GB (vLLM incl. pre-allocation)",
                 f"Memory vs batch ({SPEED_GPU})", "memory.png")
    tables(runs, *ncu_fig(runs))


if __name__ == "__main__":
    main()
