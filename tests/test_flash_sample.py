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


@pytest.mark.parametrize("dtype,max_mismatch", [(torch.float32, 1e-3), (torch.bfloat16, 0.1)])
@pytest.mark.parametrize("alpha_s,alpha_t", [(0.02, 0.01), (0.6, 0.5), (1.0, 0.999)])
def test_lower_precision_near_oracle(dtype, max_mismatch, alpha_s, alpha_t):
    """Same noise as the oracle; only near-ties in q / -log U may flip the argmax."""
    from src.flash_sample import flash_sample, philox_uniform
    B, L, V, seed = 2, 64, 50258, 1234
    logits_BLV = 4 * torch.randn(B, L, V, device="cuda")
    x_BL = torch.randint(0, V, (B, L), device="cuda")
    a_s, a_t = (torch.tensor(a, dtype=torch.float64, device="cuda") for a in (alpha_s, alpha_t))

    q_BLV = duo.posterior(logits_BLV.double().log_softmax(-1).exp(), x_BL, a_s, a_t)
    u_BLV = philox_uniform(seed, B, L, V)
    expected_BL = (q_BLV / (1e-10 - (u_BLV + 1e-10).log())).argmax(-1)

    mismatch = (flash_sample(logits_BLV, x_BL, a_s, a_t, seed, dtype) != expected_BL).float().mean().item()
    assert mismatch <= max_mismatch


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_graph_matches_eager(dtype):
    """CUDA-graph replay draws the same RNG in the same order as eager sample(): identical tokens."""
    from src.flash_sample import GraphStep, sample, sample_graph
    from tests.conftest import EOS, TINY, tiny_dit
    dit, V = tiny_dit().cuda(), TINY["vocab_size"]
    torch.manual_seed(0)
    eager_BL = sample(dit, 2, 8, V, 6, EOS, dtype=dtype)
    gs = GraphStep(dit, 2, 8, V, EOS, dtype)
    torch.manual_seed(0)
    assert torch.equal(sample_graph(gs, 2, 8, V, 6, EOS), eager_BL)
