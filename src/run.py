"""One run: engine -> timed generation -> sample quality. Cluster entry: `python -m src.run <run_dir>/config.yaml`.
Dims: N samples, L canvas length."""
from pathlib import Path
import json
import random
import sys

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from research_infra.monitoring import Logger, count_tokens, latency_profiling, memory_profiling, meter, profile
from research_infra.run_dir import mark_done, prepare_run_dir

from src.evals import entropy, gen_ppl, load_judge
from src.metrics import samples_per_s, step_ms


@latency_profiling("generate")
@memory_profiling("generate")
@samples_per_s("generate")
@step_ms("generate")
@count_tokens("generate", lambda tokens_NL: tokens_NL.numel())
def generate(engine, n, steps):
    return engine.generate(n, steps)


def main(cfg):
    run_dir = Path(cfg.run_dir)
    if prepare_run_dir(run_dir, OmegaConf.to_yaml(cfg)) == "done":
        return
    random.seed(cfg.seed), np.random.seed(cfg.seed), torch.manual_seed(cfg.seed)
    logger = Logger(cfg)
    ev = cfg.eval
    engine = instantiate(cfg.engine, model=cfg.model, device=cfg.device, seed=cfg.seed, _recursive_=False)

    engine.generate(ev.batch_size, ev.steps)  # warmup: autotune / lazy init / graph capture stay out of the timings
    if cfg.ncu:  # ncu --profile-from-start off starts profiling here
        torch.cuda.cudart().cudaProfilerStart()
    with meter.split("test"):
        tokens_NL = torch.cat([generate(engine, ev.batch_size, ev.steps) for _ in range(ev.n_samples // ev.batch_size)])
    run_metrics = meter.drain()
    profile_metrics = {}
    if "profile_steps" in ev:
        with meter.split("test"), profile():
            engine.generate(ev.batch_size, ev.profile_steps)
        profile_metrics = meter.drain()
        for key in profile_metrics:
            if key.endswith("/region_ms"):
                profile_metrics[key] /= ev.profile_steps + 1

    tok, judge = load_judge(ev.judge, cfg.device)
    texts = tok.batch_decode(tokens_NL.clamp_max(tok.vocab_size - 1))  # Duo's extra id 50257 decodes as EOS
    with open(run_dir / "samples.jsonl", "w") as f:
        for toks, text in zip(tokens_NL.tolist(), texts):
            f.write(json.dumps({"tokens": toks, "text": text}) + "\n")

    logger.log({"test/gen_ppl": gen_ppl(texts, tok, judge, ev.judge_batch_size), "test/entropy": entropy(tokens_NL),
                **run_metrics, **profile_metrics}, step=0)
    logger.finish()
    mark_done(run_dir)


def cli(argv):
    main(OmegaConf.load(argv[0]))


if __name__ == "__main__":
    cli(sys.argv[1:])
