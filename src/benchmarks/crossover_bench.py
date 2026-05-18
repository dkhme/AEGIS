"""
Empirical Crossover Benchmark.

Sweeps polynomial degrees and measures the effective algorithmic throughput
for the AEGIS batched GEMM vs simulated GPU optimal NTT throughputs.
"""

import sys
import os
import time
import argparse
import math

import jax
import jax.numpy as jnp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scheduler import BucketedBatchGEMMScheduler, apply_dense_dft


def simulate_aegis_throughput(d: int, n_batch: int = 128, n_iters: int = 10) -> float:
    scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)
    polys = [jnp.ones(d, dtype=jnp.float32) for _ in range(n_batch)]
    A_stack, _ = scheduler.schedule(polys, workload_class="4-limb")
    W = jnp.ones((d, d), dtype=jnp.float32)

    apply_dense_dft(A_stack, W).block_until_ready()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        apply_dense_dft(A_stack, W).block_until_ready()
    elapsed = time.perf_counter() - t0

    return (n_batch * n_iters) / elapsed


def model_gpu_throughput(d: int, peak_tops: float = 312e12, bandwidth_gb: float = 2_000) -> float:
    n_batch = 1024
    ops_per_poly = d * math.log2(d) * 2
    total_ops = ops_per_poly * n_batch
    time_compute = total_ops / peak_tops
    bytes_per_poly = d * 4
    time_bw = (bytes_per_poly * n_batch) / (bandwidth_gb * 1e9)
    time_sec = max(time_compute, time_bw)
    return n_batch / time_sec


def run_crossover_sweep(degrees: list[int], n_batch: int = 64, n_iters: int = 5):
    backend = jax.default_backend().upper()
    print(f"Crossover Benchmark")
    print(f"Backend: {backend}  |  Batch size per sweep: {n_batch}  |  Iters: {n_iters}")
    print("=" * 72)
    print(f"{'d':>6}  {'AEGIS sim (ops/s)':>22}  {'GPU sim (ops/s)':>22}")
    print("-" * 72)

    tpu_vals = []
    gpu_vals = []

    for d in degrees:
        aegis_ops = simulate_aegis_throughput(d, n_batch=n_batch, n_iters=n_iters)
        gpu_sim = model_gpu_throughput(d)
        tpu_vals.append(aegis_ops)
        gpu_vals.append(gpu_sim)
        print(f"{d:>6}  {aegis_ops:>22,.1f}  {gpu_sim:>22,.0f}")

    print("-" * 72)
    return tpu_vals, gpu_vals


def plot_crossover(degrees: list[int], tpu_vals: list[float], gpu_vals: list[float]):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed – skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(degrees, tpu_vals, 'o-', label='AEGIS sim', color='steelblue')
    ax.loglog(degrees, gpu_vals, 's--', label='GPU sim', color='tomato')
    ax.set_xlabel('Polynomial degree d')
    ax.set_ylabel('Throughput (ops / sec)')
    ax.set_title('Empirical Throughput Scaling')
    ax.legend()
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), '../../data/crossover_plot.png')
    plt.savefig(out, dpi=150)
    print(f"Plot saved to {os.path.normpath(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AEGIS Crossover Benchmark")
    parser.add_argument("--plot", action="store_true", help="Save a log-log throughput plot")
    parser.add_argument("--n-batch", type=int, default=64, help="Polynomials per batch")
    parser.add_argument("--n-iters", type=int, default=5, help="Timing iterations")
    args = parser.parse_args()

    DEGREES = [2**k for k in range(8, 15)]

    tpu_vals, gpu_vals = run_crossover_sweep(DEGREES, n_batch=args.n_batch, n_iters=args.n_iters)

    if args.plot:
        plot_crossover(DEGREES, tpu_vals, gpu_vals)
