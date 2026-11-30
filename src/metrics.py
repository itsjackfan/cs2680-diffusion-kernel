"""Project decorators on research_infra.monitoring for `generate(engine, n, steps) -> tokens_NL`.
Dims: N samples, L canvas length."""
from research_infra.monitoring import _decorator, _region, _timed


def samples_per_s(name: str, every=1):
    """perf/<name>/samples_per_s: len(output) / CUDA-synchronized seconds of the call."""
    def measure(fn, args, kwargs):
        with _region(name):
            tokens_NL, s = _timed(fn, args, kwargs)
        return tokens_NL, {f"perf/{name}/samples_per_s": len(tokens_NL) / s}
    return _decorator(every, measure)


def step_ms(name: str, every=1):
    """perf/<name>/step_ms: call latency / (steps + 1), one denoising forward + sampling step."""
    def measure(fn, args, kwargs):
        with _region(name):
            tokens_NL, s = _timed(fn, args, kwargs)
        return tokens_NL, {f"perf/{name}/step_ms": 1e3 * s / (args[2] + 1)}
    return _decorator(every, measure)
