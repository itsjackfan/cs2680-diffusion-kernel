"""max-fuse forward (src/duo_fused.py) vs the src/duo.py oracle on the same weights. Dims: B batch, L canvas length,
V vocab."""
import pytest
import torch

from tests.conftest import EOS, TINY, tiny_dit

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="triton kernels need CUDA")
V = TINY["vocab_size"]


def test_forward_close_to_oracle():
    from src.duo_fused import FusedDiT
    dit = tiny_dit().cuda()
    x_BL, sigma_B = torch.randint(0, V, (3, 8), device="cuda"), torch.rand(3, device="cuda")
    ref_BLV = dit(x_BL, sigma_B)
    out_BLV = FusedDiT(dit)(x_BL, sigma_B)
    assert out_BLV.shape == ref_BLV.shape and out_BLV.dtype == torch.bfloat16
    torch.testing.assert_close(out_BLV.float(), ref_BLV, atol=5e-2, rtol=5e-2)


def test_graph_matches_eager():
    """CUDA-graph replay of the fused forward + sampler gives the same tokens as the eager fused loop."""
    from src.duo_fused import FusedDiT
    from src.flash_sample import GraphStep, sample, sample_graph
    dit = FusedDiT(tiny_dit().cuda())
    torch.manual_seed(0)
    eager_BL = sample(dit, 2, 8, V, 6, EOS, dtype=torch.bfloat16)
    gs = GraphStep(dit, 2, 8, V, EOS, torch.bfloat16)
    torch.manual_seed(0)
    assert torch.equal(sample_graph(gs, 2, 8, V, 6, EOS), eager_BL)
