"""End-to-end smoke of one run (HF engine, tiny Duo, tiny judge, WandB mocked)."""
import json
from pathlib import Path

from src.run import main
from tests.conftest import logged

KEYS = {"test/gen_ppl", "test/entropy"} | {f"test/perf/generate/{k}" for k in (
    "latency_ms", "samples_per_s", "step_ms", "tokens_per_s", "latency_ms_per_token")} | {"test/progress/generate/tokens"}


def test_run_logs_quality_and_perf(cfg, mocks):
    main(cfg)
    ((metrics, step),) = logged(mocks)
    assert set(metrics) == KEYS and step == 0
    run_dir = Path(cfg.run_dir)
    samples = [json.loads(line) for line in (run_dir / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == cfg.eval.n_samples and len(samples[0]["tokens"]) == cfg.model.length
    assert (run_dir / "config.yaml").exists() and (run_dir / "metrics.jsonl").exists() and (run_dir / "DONE").exists()
