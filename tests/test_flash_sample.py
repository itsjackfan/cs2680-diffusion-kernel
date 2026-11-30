"""Fused sampler vs src/duo.py posterior + categorical draw on identical Philox noise. Dims: B batch, L canvas length,
V vocab."""
import pytest
import torch

from src import duo

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="triton kernel needs CUDA")


@pytest.mark.parametrize("V", [3000, 50258])
@pytest.mark.parametrize("alpha_s,alpha_t", [(0.02, 0.01), (0.6, 0.5), (1.0, 0.999)])
def test_matches_oracle(V, alpha_s, alpha_t):
    from src.flash_sample import flash_sample, philox_uniform
    B, L, seed = 2, 64, 1234
    logits_BLV = 4 * torch.randn(B, L, V, device="cuda")
    x_BL = torch.randint(0, V, (B, L), device="cuda")
    a_s, a_t = (torch.tensor(a, dtype=torch.float64, device="cuda") for a in (alpha_s, alpha_t))

    q_BLV = duo.posterior(logits_BLV.double().log_softmax(-1).exp(), x_BL, a_s, a_t)
    u_BLV = philox_uniform(seed, B, L, V)
    expected_BL = (q_BLV / (1e-10 - (u_BLV + 1e-10).log())).argmax(-1)

    assert torch.equal(flash_sample(logits_BLV, x_BL, a_s, a_t, seed), expected_BL)
