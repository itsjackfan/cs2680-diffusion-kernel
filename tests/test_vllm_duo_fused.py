"""vLLM max-fuse Duo port (third_party/vllm/vllm/model_executor/models/duo_fused.py) vs the src/duo.py oracle and the
HF fused sampler. GPU + installed vLLM fork only (cluster). Dims: B batch, L canvas length, V vocab, N tokens."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.conftest import TINY, tiny_dit

pytest.importorskip("vllm")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="triton kernels need CUDA")
V, L = TINY["vocab_size"], 8


def build(monkeypatch):
    from vllm.model_executor.models import duo, duo_fused
    monkeypatch.setattr(duo, "Attention", lambda *a, **kw: nn.Identity())  # KV anchor needs a live engine config
    ref = tiny_dit().cuda()
    hf = SimpleNamespace(hidden_size=TINY["hidden_dim"], num_attention_heads=TINY["n_heads"],
                         num_hidden_layers=TINY["n_blocks"], cond_dim=TINY["cond_dim"], vocab_size=V, canvas_length=L)
    model = duo_fused.DuoFusedForDiffusion(vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=hf),
                                                                       cache_config=None)).cuda()
    model.load_weights((f"backbone.{k}", v) for k, v in ref.state_dict().items())
    return ref, model


@pytest.mark.parametrize("mixed", [False, True])
def test_forward_close_to_oracle(monkeypatch, mixed):
    """Uniform decode step (canvas_rows=None, the graph path) and a mixed step with a 1-token prefill first."""
    ref, model = build(monkeypatch)
    x_BL, sigma_B = torch.randint(0, V, (2, L), device="cuda"), torch.tensor([0.3, 2.0], device="cuda")
    pre = int(mixed)
    input_ids = torch.cat([torch.tensor([5] * pre, device="cuda"), x_BL.flatten()])
    sigma_N = torch.cat([torch.zeros(pre, device="cuda"), sigma_B.repeat_interleave(L)])
    rows = torch.arange(pre, pre + 2 * L, device="cuda") if mixed else None
    with torch.no_grad():
        h_ND = model(input_ids, None, sigma=sigma_N, canvas_rows=rows)
        logits_BLV = model.compute_logits(h_ND[pre:]).view(2, L, V)
        torch.testing.assert_close(logits_BLV.float(), ref(x_BL, sigma_B), atol=5e-2, rtol=5e-2)


def test_sampler_matches_hf_kernel():
    """Per-canvas (alpha_s, alpha_t): each canvas equals the HF bf16 kernel run with that canvas's alphas."""
    from src.flash_sample import flash_sample as hf_flash_sample
    from vllm.model_executor.models.duo_fused import flash_sample
    logits_nLV = (4 * torch.randn(2, 64, 3000, device="cuda")).to(torch.bfloat16)
    x_nL = torch.randint(0, 3000, (2, 64), device="cuda")
    alphas = torch.tensor([[0.6, 0.5], [1.0, 0.999]], dtype=torch.float64, device="cuda")
    out_nL = flash_sample(logits_nLV, x_nL, alphas, 1234)
    for i in range(2):
        hf_nL = hf_flash_sample(logits_nLV, x_nL, alphas[i, 0], alphas[i, 1], 1234, torch.bfloat16)
        assert torch.equal(out_nL[i], hf_nL[i])
