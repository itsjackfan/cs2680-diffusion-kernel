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
# Readable at 2 m: every label prints at >= 24 pt. Side-column figures are W wide and print at 9.3 in (x1.45), so
# their text is >= 17 pt; middle-column figures print at x1.6 (WIDE full width, M half width), so >= 15 pt.
POSTER = ROOT / "poster"
INK, ACCENT, MUTED, LIGHT = "#1E293B", "#A51C30", "#94A3B8", "#E2E8F0"
W, M, WIDE = 6.4, 4.25, 9.0
SIDE, MID = 17, 15
POSTER_RC = {"font.family": "Google Sans", "font.size": SIDE, "text.color": INK, "axes.labelcolor": INK,
             "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": SIDE,
             "ytick.labelsize": SIDE, "axes.labelsize": SIDE, "axes.titlesize": SIDE, "axes.spines.top": False,
             "axes.spines.right": False, "pdf.fonttype": 42}
PEAK_TFLOPS, PEAK_GBPS = 202, 896  # RTX PRO 4500 datasheet (dense bf16, DRAM), research_infra GPU_SPECS
BATCHES = (1, 8, 16, 32, 64)


def save(fig, name):
    fig.savefig(POSTER / "figures" / f"{name}.pdf", bbox_inches="tight", transparent=True, metadata={"CreationDate": None})
    plt.close(fig)


def canvas(w, h, width=W):
    fig, ax = plt.subplots(figsize=(width, width * h / w))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, size, fill="white", edge=MUTED, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size)


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color, lw=1.4, shrinkA=0, shrinkB=0))


def hbars(ax, labels, values, colors, fmt, size):
    ys = list(range(len(labels)))[::-1]
    ax.barh(ys, values, height=0.6, color=colors)
    for y, v in zip(ys, values):
        ax.text(v + 0.02 * ax.get_xlim()[1], y, fmt(v), va="center", fontsize=size)
    ax.set_yticks(ys, labels)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def lines(ax, at, specs, key, size):
    """specs: (label, color, linestyle, name, dy); direct label at the last point instead of a legend."""
    for l, c, ls, name, dy in specs:
        bs = [b for b in BATCHES if (l, b, "profile") in at]
        ys = [metric(at[(l, b, "profile")], key[l] if isinstance(key, dict) else key) for b in bs]
        ax.plot(bs, ys, ls, color=c, lw=2.5, marker="o", ms=6)
        ax.text(bs[-1] * 1.2, ys[-1] + dy, name, va="center", fontsize=size, color=c)
    ax.set(xscale="log", xlim=(0.8, 500), xlabel="batch")
    ax.set_xticks([1, 8, 64], ["1", "8", "64"])
    ax.minorticks_off()


def poster(runs):
    (POSTER / "figures").mkdir(exist_ok=True)
    for f in ("GoogleSans.ttf", "GoogleSans-Bold.ttf"):
        font_manager.fontManager.addfont(str(POSTER / "fonts" / f))
    at = {(r["label"], r["batch"], r["mode"]): r["m"] for r in runs if r["gpu"] == SPEED_GPU}
    with plt.rc_context(POSTER_RC):
        bg_canvas()
        method_arch()
        method_breakdown(at)
        method_roofline(at, json.loads((POSTER / "kernel_stats.json").read_text()))
        method_ncu(runs)
        result_ladder(at)
        result_memory(at)
        result_vllm(at)
        result_quality(at)


def bg_canvas():
    """Masked diffusion locks decoded tokens (cacheable); uniform-state diffusion can rewrite every token each step."""
    fig, ax = canvas(12, 4.3)
    rows = [("masked", [["M"] * 4, ["the", "M", "sat", "M"], ["the", "cat", "sat", "on"]], "locked once decoded"),
            ("uniform", [["ox", "if", "a", "up"], ["the", "if", "sat", "up"], ["the", "cat", "sat", "on"]],
             "any token can change")]
    for row, (name, steps, note) in enumerate(rows):
        y = 2.5 - 2.3 * row
        ax.text(0, y + 1.05, name, fontsize=SIDE + 1, fontweight="bold")
        ax.text(12, y + 1.05, note, fontsize=SIDE, ha="right", color=ACCENT if row else MUTED)
        for s, toks in enumerate(steps):
            for i, t in enumerate(toks):
                changed = s and t != steps[s - 1][i]
                locked = row == 0 and t != "M" and not changed
                fill = ACCENT if changed else INK if locked else LIGHT
                x = 0.05 + 4.05 * s + 0.93 * i
                ax.add_patch(FancyBboxPatch((x, y), 0.86, 0.8, boxstyle="round,pad=0,rounding_size=0.08", fc=fill,
                                            ec="none"))
                ax.text(x + 0.43, y + 0.4, t, ha="center", va="center", fontsize=SIDE - 1,
                        color="white" if changed or locked else INK)
    save(fig, "bg_canvas")


def method_arch():
    """One denoising step of Duo: DiT forward over the whole canvas, then the vocabulary-sized sampler."""
    fig, ax = canvas(16, 4.5, WIDE)
    box(ax, 0.0, 2.0, 2.0, 1.4, "canvas\n1,024", MID, fill=LIGHT, edge=LIGHT)
    box(ax, 2.4, 2.0, 1.7, 1.4, "embed", MID)
    ax.add_patch(FancyBboxPatch((4.5, 0.95), 6.2, 3.5, boxstyle="round,pad=0,rounding_size=0.15", fc="none", ec=MUTED,
                                lw=1.4, ls="--"))
    ax.text(7.6, 4.65, "× 12 DiT blocks", ha="center", fontsize=MID, color=MUTED)
    box(ax, 4.7, 2.85, 2.8, 1.4, "adaLN · LN\nQKV · RoPE", MID)
    box(ax, 7.7, 2.85, 2.8, 1.4, "attention", MID)
    box(ax, 4.7, 1.15, 2.8, 1.4, "adaLN · LN", MID)
    box(ax, 7.7, 1.15, 2.8, 1.4, "MLP", MID)
    box(ax, 11.1, 2.0, 2.2, 1.4, "vocab\nproj", MID)
    box(ax, 13.7, 1.75, 2.3, 1.9, "softmax\nposterior\nsample", MID, edge=ACCENT, color=ACCENT)
    for a, b in [((2.0, 2.7), (2.4, 2.7)), ((4.1, 2.7), (4.5, 2.7)), ((10.7, 2.7), (11.1, 2.7)),
                 ((13.3, 2.7), (13.7, 2.7))]:
        arrow(ax, a, b)
    ax.add_patch(FancyArrowPatch((14.85, 1.75), (1.0, 2.0), connectionstyle="arc3,rad=-0.2", arrowstyle="-|>",
                                 mutation_scale=16, color=ACCENT, lw=1.4))
    ax.text(8.0, -0.2, "× 1,024 steps, whole canvas every step", ha="center", fontsize=MID, color=ACCENT)
    save(fig, "method_arch")


def method_breakdown(at):
    """Per-step GPU time at batch 8: sampler vs transformer (attention, MLP, output projection, adaLN) vs other."""
    fig, ax = plt.subplots(figsize=(M, 2.2))
    rows = [("HF reference", "reference"), ("flash bf16", "fused bf16")]
    for y, (l, name) in enumerate(rows[::-1]):
        m = at[(l, 8, "profile")]
        samp = m["test/perf/sampling/region_ms"]
        trans = sum(m[f"test/perf/{r}/region_ms"] for r in ("attention", "mlp", "output_proj", "adaln"))
        step = metric(m, "step_ms")
        for left, v, c, lab in ((0, samp, ACCENT, "sampler"), (samp, trans, INK, "transformer"),
                                (samp + trans, step - samp - trans, LIGHT, "other")):
            ax.barh(y, v, left=left, height=0.6, color=c, label=lab if y == 0 else None)
        ax.text(step + 6, y, f"{step:.0f} ms", va="center", fontsize=MID)
    ax.set_yticks(range(2), [n for _, n in rows[::-1]], fontsize=MID)
    ax.tick_params(axis="x", labelsize=MID)
    ax.set_xlim(0, 330)
    ax.set_xlabel("ms per step", fontsize=MID)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=MID, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), handlelength=1.0,
              columnspacing=0.8)
    save(fig, "method_breakdown")


def method_roofline(at, stats):
    """Roofline of the RTX PRO 4500 at batch 8: analytic FLOP / byte vs achieved TFLOP/s. Points: reference regions
    (grey; sampler red), our kernels (fused sampler: profiler region time; max-fuse Triton kernels: trace time in
    kernel_stats.json with ideal-traffic models: LN + modulation 12 FLOP and 12 B per element, rotary 6 FLOP and 8 B),
    whole steps (all regions' analytic FLOP / bytes over measured step time)."""
    fig, ax = plt.subplots(figsize=(M, 2.6))
    ridge = 1e3 * PEAK_TFLOPS / PEAK_GBPS
    ax.plot([0.3, ridge, 1e4], [PEAK_GBPS * 0.3 / 1e3, PEAK_TFLOPS, PEAK_TFLOPS], color=INK, lw=1.6)
    ref = at[("HF reference", 8, "profile")]
    tag = lambda x, y, name, dx, dy, c: ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points",
                                                     fontsize=MID, color=c, ha="left" if dx > 0 else "right")
    for r in ("attention", "mlp", "output_proj", "adaln"):
        ax.plot(ref[f"test/perf/{r}/intensity"], ref[f"test/perf/{r}/tflops"], "o", color=MUTED, ms=8)
    x, y = ref["test/perf/sampling/intensity"], ref["test/perf/sampling/tflops"]
    ax.plot(x, y, "o", color=ACCENT, ms=9)
    tag(x, y, "ref. sampler", 8, -4, INK)
    m = at[("flash bf16", 8, "profile")]
    x, y = m["test/perf/sampling/intensity"], m["test/perf/sampling/tflops"]
    ax.plot(x, y, "D", color=ACCENT, ms=8, mfc="white", mew=2.2)
    tag(x, y, "fused sampler", 4, -20, ACCENT)
    k, N, D = stats["max-fuse kernels"], 8 * 1024, 768
    for key, mk, fl, by in (("res_ln_mod", "p", 12, 12), ("rotary", "^", 6, 8)):
        flops, nbytes = fl * N * D * k[key]["calls_per_step"], by * N * D * k[key]["calls_per_step"]
        ax.plot(flops / nbytes, flops / k[key]["ms_per_step"] / 1e9, mk, color=ACCENT, ms=9, mfc="white", mew=2.2)
    tag(0.75, 0.4, "fused LN, rotary", 6, -24, ACCENT)
    flops = sum(ref[f"test/perf/{r}/flops"] for r in ("sampling", "attention", "mlp", "output_proj", "adaln"))
    nbytes = sum(ref[f"test/perf/{r}/bytes"] for r in ("sampling", "attention", "mlp", "output_proj", "adaln"))
    for l, c, fc, name, dx in (("HF reference", INK, INK, "ref. step", 10), ("max-fuse + graph", ACCENT, ACCENT, "fused step", -10)):
        y = flops / metric(at[(l, 8, "profile")], "step_ms") / 1e9
        ax.plot(flops / nbytes, y, "*", color=c, mfc=fc, ms=16)
        tag(flops / nbytes, y, name, dx, -5, c)
    ax.set(xscale="log", yscale="log", ylim=(0.01, 600), xlim=(0.3, 1e4))
    ax.set_xlabel("FLOP / byte", fontsize=MID)
    ax.set_ylabel("TFLOP/s", fontsize=MID)
    ax.tick_params(labelsize=MID)
    save(fig, "method_roofline")


def method_ncu(runs):
    """Nsight Compute, one CUDA-graph replay (= one step): DRAM and SM % of peak vs batch, unfused vs max-fuse."""
    by = defaultdict(dict)
    for r in runs:
        if r["mode"] == "ncu" and "graph" in r["label"]:
            by[r["label"]][r["batch"]] = ncu(r["dir"])["graph"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.0), sharey=True, gridspec_kw={"wspace": 0.45})
    for ax, key, title in zip(axes, ("DRAM Throughput", "Compute (SM) Throughput"), ("DRAM", "compute (SM)")):
        for l, c, name in (("flash bf16 + graph", MUTED, "unfused"), ("max-fuse + graph", ACCENT, "max-fuse")):
            bs = sorted(by[l])
            ys = [by[l][b][key] for b in bs]
            ax.plot(bs, ys, "-", color=c, lw=2.5, marker="o", ms=6)
            ax.text(bs[-1] * 1.25, ys[-1], name, va="center", fontsize=MID, color=c)
        ax.set(xscale="log", xlim=(0.8, 500), ylim=(0, 80))
        ax.set_title(title, fontsize=MID)
        ax.set_xticks([1, 8, 64], ["1", "8", "64"])
        ax.minorticks_off()
        ax.set_xlabel("batch", fontsize=MID)
        ax.tick_params(labelsize=MID)
    axes[0].set_ylabel("% of peak", fontsize=MID)
    save(fig, "method_ncu")


def result_ladder(at):
    names = [("HF reference", "reference"), ("flash bf16", "fused sampler"), ("max-fuse", "max-fuse"),
             ("max-fuse + graph", "+ CUDA graph")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"wspace": 0.1})
    for ax, b in ((ax1, 1), (ax2, 8)):
        vals = [metric(at[(l, b, "profile")], "step_ms") for l, _ in names]
        ax.set_xlim(0, max(vals) * 1.6)
        hbars(ax, [n for _, n in names], vals, [LIGHT, MUTED, ACCENT, ACCENT], lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}",
              SIDE)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"batch {b}: {vals[0] / vals[-1]:.1f}× faster", fontsize=SIDE, color=ACCENT)
    ax2.set_yticks([])
    save(fig, "result_ladder")


def result_memory(at):
    """Peak GPU memory vs batch: reference = allocated (pre-dates the reserved metric; no graph pool), the others =
    reserved (incl. the CUDA-graph pool; allocated and reserved agree within 0.25 GB without a graph)."""
    fig, ax = plt.subplots(figsize=(W, 2.1))
    lines(ax, at, (("HF reference", INK, "-", "reference", 0), ("flash bf16", MUTED, "-", "fused sampler", 0),
                   ("max-fuse + graph", ACCENT, "-", "max-fuse", 0)),
          {"HF reference": "peak_mem_gb", "flash bf16": "peak_reserved_gb", "max-fuse + graph": "peak_reserved_gb"}, SIDE)
    ax.set(ylabel="peak GB", ylim=(0, 24))
    save(fig, "result_memory")


def result_vllm(at):
    """Samples / s vs batch: baseline vLLM port, vLLM deploy, and HF max-fuse + graph as the reference ceiling."""
    fig, ax = plt.subplots(figsize=(W, 2.1))
    lines(ax, at, (("vLLM baseline", INK, "-", "vLLM baseline", 0), ("vLLM deploy", ACCENT, "-", "vLLM deploy", -4),
                   ("max-fuse + graph", MUTED, "--", "HF max-fuse", 4)), "samples_per_s", SIDE)
    ax.set(ylabel="samples / s", ylim=(0, 38))
    save(fig, "result_vllm")


def result_quality(at):
    names = [("HF reference", "reference"), ("max-fuse + graph", "HF max-fuse"), ("vLLM baseline", "vLLM baseline"),
             ("vLLM deploy", "vLLM deploy")]
    ms = [at[(l, 8, "genppl")] for l, _ in names]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ax.set_xlim(0, 130)
    hbars(ax, [n for _, n in names], [m["test/gen_ppl"] for m in ms], [LIGHT, ACCENT, INK, ACCENT],
          lambda v: f"{v:.0f}", SIDE)
    for y, m in zip(range(len(ms))[::-1], ms):
        ax.text(130, y, f"H {m['test/entropy']:.2f}", va="center", ha="right", fontsize=SIDE, color=MUTED)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("gen-ppl (H = entropy)", fontsize=SIDE)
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
