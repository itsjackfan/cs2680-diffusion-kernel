"""max-fuse Duo forward: the src/duo.py DiT with 8 kernels per block instead of 46.
- weights stored in bf16 once (autocast re-cast them every forward); rotary table cached; all 13 adaLN modulations
  (12 blocks + final layer) in one GEMM; logits returned in bf16 (the sampler upcasts exactly, as .float() did)
- per block: R1 [residual + LayerNorm + modulate] -> QKV GEMM -> E1 [rotary q, k] -> flash attention -> out GEMM
  -> R2 [residual + LayerNorm + modulate] -> MLP1 GEMM + bias + GELU epilogue -> MLP2 GEMM + bias; the MLP residual
  goes into the next R1 (block 0's R1 gathers the embedding), the last into the final R
Rounding follows the autocast reference (modulations, 1 + scale and gate * branch in bf16; residual stream and
LayerNorm in fp32); reduction orders differ, so it matches src/duo.py to tolerance, not bit-exactly.
Dims: B batch, L canvas length, N = B * L tokens, D hidden, H heads, K head dim, C cond dim, V vocab,
M modulation width (12 blocks * 6D + final 2D)."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _res_ln_mod(x_ptr, y_ptr, ids_ptr, emb_ptr, mod_ptr, w_ptr, h_ptr, L, D, M, gate_off, shift_off, scale_off,
                HAS_Y: tl.constexpr, HAS_EMB: tl.constexpr, BLOCK_D: tl.constexpr):
    """One token row: x (+)= bf16(gate * y); x -> x_ptr; h = LN(x) * w * bf16(1 + scale) + shift -> h_ptr (bf16)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    mod = mod_ptr + (row // L).to(tl.int64) * M
    if HAS_EMB:
        x = tl.load(emb_ptr + tl.load(ids_ptr + row).to(tl.int64) * D + offs, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + row.to(tl.int64) * D + offs, mask=mask, other=0.0)
    if HAS_Y:
        gate = tl.load(mod + gate_off + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + row.to(tl.int64) * D + offs, mask=mask, other=0.0)
        x = x + (gate * y).to(tl.float32)
    tl.store(x_ptr + row.to(tl.int64) * D + offs, x, mask=mask)
    mean = tl.sum(x, 0) / D
    xc = tl.where(mask, x - mean, 0.0)
    rstd = 1 / tl.sqrt(tl.sum(xc * xc, 0) / D + 1e-5)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    scale = tl.load(mod + scale_off + offs, mask=mask, other=0.0)
    shift = tl.load(mod + shift_off + offs, mask=mask, other=0.0)
    h = xc * rstd * w * (1 + scale).to(tl.float32) + shift.to(tl.float32)
    tl.store(h_ptr + row.to(tl.int64) * D + offs, h.to(tl.bfloat16), mask=mask)


@triton.jit
def _rotary(qkv_ptr, cos_ptr, sin_ptr, q_ptr, k_ptr, L, D, K: tl.constexpr):
    """One (token, head): q, k from the QKV GEMM output -> x * cos + [-x2, x1] * sin in fp32 -> bf16 [N, D]."""
    row, head = tl.program_id(0), tl.program_id(1)
    offs = tl.arange(0, K)
    partner = tl.where(offs < K // 2, offs + K // 2, offs - K // 2)
    cos = tl.load(cos_ptr + (row % L) * K + offs)
    sin = tl.load(sin_ptr + (row % L) * K + offs)
    src = qkv_ptr + row.to(tl.int64) * 3 * D + head * K
    dst = row.to(tl.int64) * D + head * K + offs
    q, qp = tl.load(src + offs), tl.load(src + partner)
    k, kp = tl.load(src + D + offs), tl.load(src + D + partner)
    q_rot, k_rot = tl.where(offs < K // 2, -qp, qp), tl.where(offs < K // 2, -kp, kp)
    tl.store(q_ptr + dst, (q.to(tl.float32) * cos + q_rot.to(tl.float32) * sin).to(tl.bfloat16))
    tl.store(k_ptr + dst, (k.to(tl.float32) * cos + k_rot.to(tl.float32) * sin).to(tl.bfloat16))


def res_ln_mod(x_ND, y_ND, ids_N, emb_VD, mod_BM, w_D, h_ND, L, gate_off, shift_off, scale_off):
    N, D = x_ND.shape
    _res_ln_mod[(N,)](x_ND, y_ND, ids_N, emb_VD, mod_BM, w_D, h_ND, L, D, mod_BM.shape[1], gate_off, shift_off,
                      scale_off, HAS_Y=y_ND is not None, HAS_EMB=ids_N is not None,
                      BLOCK_D=triton.next_power_of_2(D))


class FusedDiT(nn.Module):
    """Built from a loaded src/duo.py DiT; same call signature: (x_BL, sigma_B) -> logits [B, L, V] (bf16)."""

    def __init__(self, dit):
        super().__init__()
        bf = torch.bfloat16
        blocks = dit.blocks
        self.H, self.D = blocks[0].n_heads, dit.vocab_embed.embedding.shape[1]
        self.sigma_map = dit.sigma_map
        self.emb_VD = dit.vocab_embed.embedding
        self.register_buffer("inv_freq", dit.inv_freq, False)
        mods = [b.adaLN_modulation for b in blocks] + [dit.output_layer.adaLN_modulation]
        self.register_buffer("mod_W", torch.cat([m.weight for m in mods]).to(bf).detach(), False)
        self.register_buffer("mod_b", torch.cat([m.bias for m in mods]).to(bf).detach(), False)
        self.norm_w = [b.norm1.weight.detach() for b in blocks] + [dit.output_layer.norm_final.weight.detach()]
        self.norm2_w = [b.norm2.weight.detach() for b in blocks]
        self.qkv_W = [b.attn_qkv.weight.to(bf).detach() for b in blocks]
        self.out_W = [b.attn_out.weight.to(bf).detach() for b in blocks]
        self.mlp1 = [(b.mlp[0].weight.to(bf).detach(), b.mlp[0].bias.to(bf).detach()) for b in blocks]
        self.mlp2 = [(b.mlp[2].weight.to(bf).detach(), b.mlp[2].bias.to(bf).detach()) for b in blocks]
        self.out_proj = (dit.output_layer.linear.weight.to(bf).detach(), dit.output_layer.linear.bias.to(bf).detach())
        self.rotary = {}

    def cos_sin(self, L, device):
        if L not in self.rotary:
            freqs_LK = torch.outer(torch.arange(L, device=device).float(), self.inv_freq).repeat(1, 2)
            self.rotary[L] = (freqs_LK.cos().contiguous(), freqs_LK.sin().contiguous())
        return self.rotary[L]

    @torch.no_grad()
    def forward(self, x_BL, sigma_B):
        B, L = x_BL.shape
        H, D = self.H, self.D
        N, K, S = B * L, D // H, 6 * D
        cos_LK, sin_LK = self.cos_sin(L, x_BL.device)
        c_BC = F.silu(self.sigma_map(sigma_B))
        mod_BM = F.linear(c_BC.to(torch.bfloat16), self.mod_W, self.mod_b)
        ids_N = x_BL.reshape(N)
        x_ND = torch.empty(N, D, device=x_BL.device)
        h_ND = torch.empty(N, D, dtype=torch.bfloat16, device=x_BL.device)
        q_ND, k_ND = torch.empty_like(h_ND), torch.empty_like(h_ND)
        y_ND = None
        for i in range(len(self.qkv_W)):
            res_ln_mod(x_ND, y_ND, ids_N if i == 0 else None, self.emb_VD, mod_BM, self.norm_w[i], h_ND, L,
                       (i - 1) * S + 5 * D, i * S, i * S + D)
            qkv_N3D = F.linear(h_ND, self.qkv_W[i])
            _rotary[(N, H)](qkv_N3D, cos_LK, sin_LK, q_ND, k_ND, L, D, K=K)
            v_BHLK = qkv_N3D[:, 2 * D:].view(B, L, H, K).transpose(1, 2)
            a_BHLK = F.scaled_dot_product_attention(q_ND.view(B, L, H, K).transpose(1, 2),
                                                    k_ND.view(B, L, H, K).transpose(1, 2), v_BHLK)
            o_ND = F.linear(a_BHLK.transpose(1, 2).reshape(N, D), self.out_W[i])
            res_ln_mod(x_ND, o_ND, None, self.emb_VD, mod_BM, self.norm2_w[i], h_ND, L,
                       i * S + 2 * D, i * S + 3 * D, i * S + 4 * D)
            W1, b1 = self.mlp1[i]
            g_N4D = torch._addmm_activation(b1, h_ND, W1.t(), use_gelu=True)
            y_ND = F.linear(g_N4D, *self.mlp2[i])
        n = len(self.qkv_W)
        res_ln_mod(x_ND, y_ND, None, self.emb_VD, mod_BM, self.norm_w[n], h_ND, L, (n - 1) * S + 5 * D, n * S,
                   n * S + D)
        return F.linear(h_ND, *self.out_proj).view(B, L, -1)
