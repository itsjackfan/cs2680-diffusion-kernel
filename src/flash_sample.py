"""Fused fp64 posterior sampling for uniform-state Duo: logits -> softmax -> posterior -> categorical draw in two
tiled passes (online logsumexp, then posterior + running argmax of q / -log U), nothing [B, L, V] written.
Noise U comes from Philox keyed on (seed, row * V + v); `philox_uniform` exposes it so tests match src/duo.py exactly.
Dims: B batch, L canvas length, V vocab, N = B * L rows."""
import torch
import triton
import triton.language as tl
from research_infra.monitoring import bytes_profiling, flops_profiling

from src.duo import alpha


@triton.jit
def _flash_sample(logits_ptr, x_ptr, out_ptr, coef_ptr, seed, V, BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * V
    x = tl.load(x_ptr + row)
    alpha_s = tl.load(coef_ptr)
    alpha_t = tl.load(coef_ptr + 1)

    m = tl.full((), float("-inf"), tl.float64)
    s = tl.zeros((), tl.float64)
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        l = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float64)
        m_new = tl.maximum(m, tl.max(l))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(l - m_new))
        m = m_new
    lse = m + tl.log(s)

    alpha_ts = alpha_t / alpha_s
    d_alpha = alpha_s - alpha_t
    p_x = tl.exp(tl.load(base + x).to(tl.float64) - lse)
    den = alpha_t * V * p_x + 1 - alpha_t
    best = tl.full((), -1.0, tl.float64)
    best_i = tl.zeros((), tl.int64)
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        p = tl.exp(tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float64) - lse)
        xt = (offs == x).to(tl.float64)
        q = (alpha_t * V * p * xt + (alpha_ts - alpha_t) * xt + d_alpha * p
             + (1 - alpha_ts) * (1 - alpha_s) / V) / den
        u = tl.rand(seed, row * V + offs).to(tl.float64)
        score = tl.where(mask, q / (1e-10 - tl.log(u + 1e-10)), -1.0)
        tile_best = tl.max(score)
        tile_i = start + tl.argmax(score, 0)
        best_i = tl.where(tile_best > best, tile_i.to(tl.int64), best_i)
        best = tl.maximum(best, tile_best)
    tl.store(out_ptr + row, best_i)


@triton.jit
def _philox_uniform(out_ptr, seed, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.rand(seed, offs).to(tl.float64), mask=offs < n)


@flops_profiling("sampling", lambda logits_BLV, x_BL, alpha_s, alpha_t, seed, block_v=1024: 20 * logits_BLV.numel())
@bytes_profiling("sampling", lambda logits_BLV, x_BL, alpha_s, alpha_t, seed, block_v=1024:
                 2 * logits_BLV.numel() + 8 * x_BL.numel())
def flash_sample(logits_BLV, x_BL, alpha_s, alpha_t, seed, block_v=1024):
    B, L, V = logits_BLV.shape
    out_BL = torch.empty_like(x_BL)
    coef = torch.stack([alpha_s, alpha_t]).to(device=x_BL.device, dtype=torch.float64)
    _flash_sample[(B * L,)](logits_BLV.contiguous(), x_BL.contiguous(), out_BL, coef, seed, V, BLOCK_V=block_v)
    return out_BL


def philox_uniform(seed, B, L, V, device="cuda", block=1024):
    n = B * L * V
    u = torch.empty(n, dtype=torch.float64, device=device)
    _philox_uniform[(triton.cdiv(n, block),)](u, seed, n, BLOCK=block)
    return u.view(B, L, V)


@torch.no_grad()
def sample(dit, n, length, vocab_size, steps, bos_id, t_eps=1e-5, noise_eps=1e-3):
    """src/duo.py:sample with the sampling step swapped for flash_sample; Philox seeds drawn from torch's RNG."""
    device = next(dit.parameters()).device
    x_BL = torch.randint(0, vocab_size, (n, length), device=device)
    ts = torch.linspace(1, t_eps, steps + 1).tolist() + [0.0]
    for t, s in zip(ts[:-1], ts[1:]):
        x_BL[:, 0] = bos_id
        alpha_t = alpha(torch.tensor(t, dtype=torch.float64, device=device), noise_eps)
        alpha_s = alpha(torch.tensor(s, dtype=torch.float64, device=device), noise_eps) if s > 0 else alpha_t ** 0
        sigma_B = (-alpha_t.log()).float().expand(n)
        seed = torch.randint(2**31 - 1, (1,)).item()
        x_BL = flash_sample(dit(x_BL, sigma_B), x_BL, alpha_s, alpha_t, seed)
    x_BL[:, 0] = bos_id
    return x_BL
