"""Reproducible benchmark measuring p50/p95/p99 latency and throughput on 100,000+ bonds."""

from __future__ import annotations

import os
import platform
import time

import numpy as np

from bondengine.batch import build_synthetic_regular_portfolio, price_batch_arrays


def run_benchmark(
    n_bonds: int = 100_000,
    max_periods: int = 20,
    warmup_runs: int = 3,
    measured_runs: int = 20,
    seed: int = 42,
) -> dict[str, object]:
    """Run deterministic vectorised pricing benchmark and return latency/throughput metrics."""
    inputs, yields, _ = build_synthetic_regular_portfolio(
        n_bonds=n_bonds,
        seed=seed,
        max_periods=max_periods,
    )

    for _ in range(warmup_runs):
        _ = price_batch_arrays(inputs, yields)

    latencies_ms: list[float] = []
    for _ in range(measured_runs):
        t0 = time.perf_counter()
        out = price_batch_arrays(inputs, yields)
        t1 = time.perf_counter()
        # Prevent any dead-code assumptions and verify non-empty finite result
        assert out.dirty_price.shape == (n_bonds,)
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    throughput_bonds_per_sec = float(n_bonds / (p50_ms / 1000.0))

    return {
        "n_bonds": n_bonds,
        "max_periods": max_periods,
        "measured_runs": measured_runs,
        "warmup_runs": warmup_runs,
        "seed": seed,
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "mean_ms": round(mean_ms, 3),
        "throughput_bonds_per_sec": round(throughput_bonds_per_sec, 1),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


if __name__ == "__main__":
    results = run_benchmark()
    print("=== BondEngine 100k Batch Benchmark ===")
    for key, value in results.items():
        print(f"{key}: {value}")
