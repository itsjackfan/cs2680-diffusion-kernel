#!/bin/bash
# On a GPU node in the synced code/deploy dir (srun step in allocation 27420): build .venv as compute/run.sbatch does,
# run the GPU tests, then a vLLM smoke of engine=vllm_deploy (fused model + sampler, FULL decode CUDA graphs).
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; source ~/cs2680-diffusion-kernel/.env; set +a
export PATH="$HOME/.local/bin:$PATH" VLLM_ENABLE_V1_MULTIPROCESSING=0
WHEEL=https://files.pythonhosted.org/packages/e1/98/841d1328827dc082492fcbb0f57bdf6a9d35aa0df52bd47b75be3f504804/vllm-0.31.0-cp38-abi3-manylinux_2_28_x86_64.whl
(
  flock 9
  uv sync --inexact
  uv run --no-sync python -c "import vllm" 2>/dev/null \
    || SETUPTOOLS_SCM_PRETEND_VERSION=0.31.0 VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION=$WHEEL \
       uv pip install -e ./third_party/vllm
) 9> .venv.lock

[ -n "${SKIP_TESTS:-}" ] || uv run --no-sync pytest -q tests/test_vllm_duo_fused.py tests/test_vllm_duo.py tests/test_duo_fused.py tests/test_flash_sample.py

uv run --no-sync python - <<'PY'
import time
from pathlib import Path
import torch
from hydra.utils import instantiate
from research_infra.hydra_compose import compose
cfg = compose(Path("configs").resolve(), "config", ["engine=vllm_deploy"])
engine = instantiate(cfg.engine, model=cfg.model, device="cuda", seed=0, _recursive_=False)
for n in (1, 8):
    engine.generate(n, 8)
    torch.cuda.synchronize(); t = time.perf_counter()
    tokens_NL = engine.generate(n, 8)
    torch.cuda.synchronize(); s = time.perf_counter() - t
    assert tokens_NL.shape == (n, cfg.model.length) and (tokens_NL[:, 0] == cfg.model.bos_id).all()
    print(f"smoke n={n}: {1e3 * s / 9:.2f} ms/step, distinct tokens {tokens_NL.unique().numel()}")
PY
