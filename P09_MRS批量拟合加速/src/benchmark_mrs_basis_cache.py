"""Benchmark basis reuse for real amplitudes with fixed frequencies and decay."""

import platform
from time import perf_counter

import numpy as np

from experiment_utils import report, table

t = np.arange(512) / 2000
frequencies = np.array([52.0, 57.0, 130.0])


def basis():
    # Each column is one component. Time is in seconds and frequency is in hertz.
    return np.exp(t[:, None] * (-12 + 2j * np.pi * frequencies))


def samples():
    rng = np.random.default_rng(9)
    for i in range(96):
        truth = rng.uniform(0.1, 1.0, 3)
        noise = 0.3 if i % 5 == 0 else 0.02
        fid = basis() @ truth + noise * (
            rng.normal(size=t.size) + 1j * rng.normal(size=t.size)
        )
        yield i, fid, truth, noise
    # Both paths must reject the same nonfinite input.
    yield 96, np.full(t.size, np.nan), np.zeros(3), 0


def batch(inputs, reuse):
    """Measure in-memory fitting only. Exclude data generation and report writing."""
    results, latency = {}, []
    started = perf_counter()
    cached = None
    build_ms = solve_ms = 0.0
    for key, fid, truth, noise in inputs:
        start = perf_counter()
        if not np.isfinite(fid).all():
            results[key] = None
            continue
        if cached is None or not reuse:
            # Mixed batches would require a cache key for basis version, sampling and model.
            b = basis()
            cached = np.vstack([b.real, b.imag])
        ready = perf_counter()
        # Stack both quadratures to fit real coefficients to complex observations.
        target = np.r_[fid.real, fid.imag]
        coef = np.linalg.lstsq(cached, target, rcond=None)[0]
        residual = np.linalg.norm(cached @ coef - target)
        if not np.isfinite(coef).all() or not np.isfinite(residual):
            raise ArithmeticError(key)
        results[key] = (coef, residual)
        end = perf_counter()
        latency.append(1000 * (end - start))
        build_ms += 1000 * (ready - start)
        solve_ms += 1000 * (end - ready)
    wall = perf_counter() - started
    return results, dict(
        wall_ms=1000 * wall,
        basis_ms=build_ms,
        solve_ms=solve_ms,
        valid_per_s=len(latency) / wall,
        p50_ms=np.median(latency),
        p95_ms=np.percentile(latency, 95),
        valid=len(latency),
        rejected=len(inputs) - len(latency),
    )


def compare_fits(inputs, baseline, cached, trial):
    """Check paired fits outside the timed section, including rejected samples."""
    checks = []
    for key, _, truth, noise in inputs:
        base, fast = baseline[key], cached[key]
        if base is None or fast is None:
            assert base is fast is None and key == 96
            checks.append(dict(trial=trial, id=key, status="nonfinite_input"))
            continue
        np.testing.assert_allclose(
            np.r_[base[0], base[1]], np.r_[fast[0], fast[1]], rtol=1e-10, atol=1e-12
        )
        for j, hz in enumerate(frequencies):
            checks.append(
                dict(
                    trial=trial,
                    id=key,
                    status="ok",
                    hz=hz,
                    noise=noise,
                    truth=truth[j],
                    baseline=base[0][j],
                    cached=fast[0][j],
                    delta=abs(base[0][j] - fast[0][j]),
                    bias=fast[0][j] - truth[j],
                    residual=fast[1],
                    residual_delta=abs(base[1] - fast[1]),
                )
            )
    return checks


def main() -> None:
    inputs = list(samples())
    timings, checks, ratios = [], [], []
    for trial in range(8):
        pair = {}
        # Warm up in trial zero, then alternate execution order to reduce cache bias.
        order = (False, True) if trial % 2 == 0 else (True, False)
        for reuse in order:
            pair[reuse], stats = batch(inputs, reuse)
            timings.append(dict(trial=trial, reuse=reuse, **stats))
        if trial:
            walls = {row["reuse"]: row["wall_ms"] for row in timings[-2:]}
            ratios.append(walls[False] / walls[True])
        checks.extend(compare_fits(inputs, pair[False], pair[True], trial))
    table("timing", timings)
    table("regression", checks)
    report(
        paired_median_speedup=np.median(ratios),
        range=[min(ratios), max(ratios)],
        python=platform.python_version(),
        numpy=np.__version__,
        cpu=platform.processor(),
        batch=97,
        valid=96,
        rejected_id=96,
    )


if __name__ == "__main__":
    main()
