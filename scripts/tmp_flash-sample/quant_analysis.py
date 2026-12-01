"""quant-analysis: inference-time error of the fp32 / bf16 fused samplers against the fp64 kernel (= exact oracle).
Teacher-forced token flips on the fp64 trajectory, near-tie margins of each flip, emulated posterior error,
alpha-schedule cancellation, and free-running trajectory divergence. Writes <out>/metrics.json + two plots.
Usage (repo root, GPU): PYTHONPATH=. python scripts/tmp_flash-sample/quant_analysis.py <out_dir> [batch] [steps]
Dims: B batch, L canvas length, V vocab, K flipped rows."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.duo import alpha, load, posterior
from src.flash_sample import flash_sample, philox_uniform

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def oracle_scores(logits_KV, x_K, a_s, a_t, u_KV):
    q_KV = posterior(logits_KV.double().log_softmax(-1).exp()[None], x_K[None], a_s, a_t)[0]
    return q_KV / (1e-10 - (u_KV + 1e-10).log())


def emulate_q(logits_LV, x_L, a_s, a_t, dtype):
    """Torch emulation of the kernel's casts: schedule scalars, exp/log and logsumexp in fp32, posterior in dtype."""
    V = logits_LV.shape[-1]
    l_LV = logits_LV.float()
    lse_L1 = l_LV.logsumexp(-1, keepdim=True)
    p_LV = (l_LV - lse_L1).exp().to(dtype)
    a_s, a_t = a_s.float(), a_t.float()
    a_ts = a_t / a_s
    c_x, c_xt, c_p = (a_t * V).to(dtype), (a_ts - a_t).to(dtype), (a_s - a_t).to(dtype)
    c_u = ((1 - a_ts) * (1 - a_s) / V).to(dtype)
    p_x_L1 = (l_LV.gather(-1, x_L[:, None]) - lse_L1).exp()
    den_L1 = (a_t * V * p_x_L1 + 1 - a_t).to(dtype)
    xt_LV = F.one_hot(x_L, V).to(dtype)
    return (c_x * p_LV * xt_LV + c_xt * xt_LV + c_p * p_LV + c_u) / den_L1


def posterior_error(logits_LV, x_L, a_s, a_t, dtype):
    q64_LV = posterior(logits_LV.double().log_softmax(-1).exp()[None], x_L[None], a_s, a_t)[0]
    q_LV = emulate_q(logits_LV, x_L, a_s, a_t, dtype).double()
    rel_LV = (q_LV - q64_LV).abs() / q64_LV
    qn_LV = q_LV / q_LV.sum(-1, keepdim=True)  # KL on the renormalized q; sum_err reports the normalization error
    kl_L = (q64_LV * (q64_LV.log() - qn_LV.clamp_min(1e-300).log())).sum(-1)
    return {"max_rel": rel_LV.max().item(), "mean_rel": rel_LV.mean().item(), "kl": kl_L.mean().item(),
            "sum_err": (q_LV.sum(-1) - 1).abs().max().item()}


def schedule_cancellation(steps, t_eps, noise_eps):
    ts = torch.linspace(1, t_eps, steps + 1).tolist() + [0.0]
    out = {}
    for name, dtype in DTYPES.items():
        equal, rel = 0, []
        for t, s in zip(ts[:-1], ts[1:]):
            a_t = alpha(torch.tensor(t, dtype=torch.float64), noise_eps)
            a_s = alpha(torch.tensor(s, dtype=torch.float64), noise_eps) if s > 0 else a_t ** 0
            naive = (a_s.to(dtype) - a_t.to(dtype)).double()
            equal += int(naive == 0)
            rel.append(((naive - (a_s - a_t)).abs() / (a_s - a_t)).item())
        out[name] = {"steps_alpha_equal": equal, "steps": len(rel), "max_rel_err_d_alpha": max(rel),
                     "mean_rel_err_d_alpha": sum(rel) / len(rel)}
    return out


@torch.no_grad()
def main(out_dir, B=8, steps=1024, emu_every=16):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = OmegaConf.load("configs/model/duo.yaml")
    torch.manual_seed(0)
    dit = load(m.hf_id).cuda()
    L, V = m.length, m.vocab_size
    x0_BL = torch.randint(0, V, (B, L), device="cuda")
    ts = torch.linspace(1, m.t_eps, steps + 1).tolist() + [0.0]
    seeds = torch.randint(2**31 - 1, (len(ts) - 1,)).tolist()

    x_BL = {"fp64": x0_BL.clone(), **{n: x0_BL.clone() for n in DTYPES}}
    rows = []
    gaps = {n: [] for n in DTYPES}
    runner_up = {n: 0 for n in DTYPES}
    for i, (t, s) in enumerate(zip(ts[:-1], ts[1:])):
        a_t = alpha(torch.tensor(t, dtype=torch.float64, device="cuda"), m.noise_eps)
        a_s = alpha(torch.tensor(s, dtype=torch.float64, device="cuda"), m.noise_eps) if s > 0 else a_t ** 0
        sigma_B = (-a_t.log()).float().expand(B)
        for x in x_BL.values():
            x[:, 0] = m.bos_id
        row = {"step": i, "t": t}

        logits_BLV = dit(x_BL["fp64"], sigma_B)
        ref_BL = flash_sample(logits_BLV, x_BL["fp64"], a_s, a_t, seeds[i], torch.float64)
        u_BLV = None
        for name, dtype in DTYPES.items():
            low_BL = flash_sample(logits_BLV, x_BL["fp64"], a_s, a_t, seeds[i], dtype)
            flip_BL = low_BL != ref_BL
            flip_BL[:, 0] = False
            row[f"flip_{name}"] = flip_BL[:, 1:].float().mean().item()
            if flip_BL.any():
                u_BLV = philox_uniform(seeds[i], B, L, V) if u_BLV is None else u_BLV
                low_K = low_BL[flip_BL]
                s_KV = oracle_scores(logits_BLV[flip_BL], x_BL["fp64"][flip_BL], a_s, a_t, u_BLV[flip_BL])
                top_K2, idx_K2 = s_KV.topk(2, -1)
                gaps[name].append(((top_K2[:, 0] - top_K2[:, 1]) / top_K2[:, 0]).cpu())
                runner_up[name] += int((idx_K2[:, 1] == low_K).sum())
            if i % emu_every == 0 or i == len(ts) - 2:
                for k, v in posterior_error(logits_BLV[0], x_BL["fp64"][0], a_s, a_t, dtype).items():
                    row[f"emu_{k}_{name}"] = v
        del u_BLV
        x_BL["fp64"] = ref_BL

        for name, dtype in DTYPES.items():
            x_BL[name] = flash_sample(dit(x_BL[name], sigma_B), x_BL[name], a_s, a_t, seeds[i], dtype)
            row[f"diverged_{name}"] = (x_BL[name][:, 1:] != x_BL["fp64"][:, 1:]).float().mean().item()
        rows.append(row)

    summary = {"batch": B, "steps": steps, "schedule": schedule_cancellation(steps, m.t_eps, m.noise_eps)}
    for name in DTYPES:
        g_N = torch.cat(gaps[name]) if gaps[name] else torch.zeros(0, dtype=torch.float64)
        first = next((r["step"] for r in rows if r[f"diverged_{name}"] > 0), None)
        summary[name] = {
            "mean_flip_rate": sum(r[f"flip_{name}"] for r in rows) / len(rows),
            "max_flip_rate": max(r[f"flip_{name}"] for r in rows),
            "n_flips": len(g_N),
            "flip_gap_quantiles": {q: g_N.quantile(q).item() for q in (0.5, 0.9, 0.99, 1.0)} if len(g_N) else {},
            "flip_to_runner_up": runner_up[name] / max(len(g_N), 1),
            "first_divergence_step": first,
            "final_token_mismatch": rows[-1][f"diverged_{name}"],
            "emu_max_rel": max(r[f"emu_max_rel_{name}"] for r in rows if f"emu_max_rel_{name}" in r),
            "emu_mean_kl": sum(r[f"emu_kl_{name}"] for r in rows if f"emu_kl_{name}" in r)
                           / sum(f"emu_kl_{name}" in r for r in rows),
        }
    (out_dir / "metrics.json").write_text(json.dumps({"summary": summary, "per_step": rows}, indent=1))
    plot(rows, out_dir)
    print(json.dumps(summary, indent=1))


def plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in DTYPES:
        ax.plot(steps, [max(r[f"flip_{name}"], 1e-6) for r in rows], label=f"{name} flip rate (teacher-forced)")
        ax.plot(steps, [max(r[f"diverged_{name}"], 1e-6) for r in rows], "--", label=f"{name} diverged (free-running)")
    ax.set(yscale="log", xlabel="denoising step", ylabel="fraction of tokens vs fp64 (floored at 1e-6)",
           title="Token disagreement with the fp64 kernel")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "flip_rate.png", dpi=150)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in DTYPES:
        emu = [r for r in rows if f"emu_kl_{name}" in r]
        ax.plot([r["step"] for r in emu], [r[f"emu_max_rel_{name}"] for r in emu], label=f"{name} max relative error of q")
        ax.plot([r["step"] for r in emu], [r[f"emu_kl_{name}"] for r in emu], "--", label=f"{name} KL(q64 || q)")
    ax.set(yscale="log", xlabel="denoising step", ylabel="error (emulated, canvas 0)",
           title="Posterior error against fp64 (torch emulation of kernel casts)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "posterior_error.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
