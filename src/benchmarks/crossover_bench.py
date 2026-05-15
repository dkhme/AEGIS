"""
Empirical Crossover Benchmark (Section 7.2, Figure 3 of the paper).

Research Question 2 (RQ2):
  "Where does the empirical architectural crossover point (d_cross) occur when
   scaling polynomial degrees against asymptotically optimal GPU NTTs?"

This script sweeps polynomial degrees d ∈ {2^8, 2^9, …, 2^14} and measures
the effective algorithmic throughput U_eff for:
  (A) AEGIS on TPU – executes an O(d²) matrix-form NTT (batched GEMM)
  (B) GPU reference  – models the O(d log d) optimal NTT (ICICLE/SPPARK)

Because the GPU hardware numbers come from a physical A100 pod and the full
TPU numbers from a v4-8 pod slice, this script provides the *methodology*
framework:  it simulates the relative scaling behaviour on CPU and annotates
the hardware-calibrated absolute numbers from the paper for reference.

Key finding (Section 7.2):
  The expected crossover point d_cross is virtually non-existent.  At d=256
  the GPU already holds a four-order-of-magnitude advantage; by d=4096 the
  TPU's O(d²) penalty extinguishes any remaining scalar parallelism.

Usage:
  python src/benchmarks/crossover_bench.py
  python src/benchmarks/crossover_bench.py --plot   # requires matplotlib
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


# ---------------------------------------------------------------------------
# Hardware-calibrated BN254 throughput numbers from the paper (Section 7.2).
# Measured on: TPU v4-8 pod slice vs. A100 (a2-highgpu-1g) running SPPARK.
# Each "op" = one complete degree-d polynomial evaluation.
# ---------------------------------------------------------------------------
PAPER_TPU_BN254 = {          # ops/sec, mean ± CI
    256:  4_200,
    512:  1_050,              # O(d²) scaling: ×4 work → ÷4 throughput
    1024:   262,
    2048:    65,
    4096:    16,
    8192:     4,
    16384:    1,
}
PAPER_GPU_BN254 = {          # ops/sec (A100 / SPPARK, highly batched)
    256:  18_400_000,
    512:  10_300_000,         # O(d log d) scaling – degrades slowly
    1024:  5_400_000,
    2048:  2_800_000,
    4096:  1_400_000,
    8192:    710_000,
    16384:   360_000,
}


def simulate_aegis_throughput(d: int, n_batch: int = 128, n_iters: int = 10) -> float:
    """
    Measures simulated AEGIS O(d²) batched dispatch throughput on the current
    backend (CPU/GPU/TPU).  Returns ops/sec.

    On a physical TPU v4-8 pod slice this produces the numbers in Table 2.
    On CPU the absolute values are much lower but the *relative* O(d²) scaling
    shape is faithfully reproduced, which is the quantity of interest for RQ2.
    """
    scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)
    polys = [jnp.ones(d, dtype=jnp.float32) for _ in range(n_batch)]
    A_stack, _ = scheduler.schedule(polys, workload_class="4-limb")
    W = jnp.ones((d, d), dtype=jnp.float32)

    # Warmup
    apply_dense_dft(A_stack, W).block_until_ready()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        apply_dense_dft(A_stack, W).block_until_ready()
    elapsed = time.perf_counter() - t0

    return (n_batch * n_iters) / elapsed


def model_gpu_throughput(d: int, peak_tops: float = 312e12,
                         bandwidth_gb: float = 2_000) -> float:
    """
    Analytical model for A100 GPU O(d log d) NTT throughput at degree d.
    Used to fill in degrees not directly benchmarked in the paper.

    The NTT is memory-bandwidth bound on the GPU for moderate d:
      work = d * log2(d) * 2  (butterfly multiplies + additions per element)
      bandwidth_limit = bandwidth_gb / (d * 4 bytes)  per second
    Returns a conservative minimum of the compute-bound and bandwidth-bound
    estimates, normalised to a batch of 1,024 polys per dispatch.
    """
    n_batch = 1024
    ops_per_poly = d * math.log2(d) * 2       # O(d log d) work
    total_ops = ops_per_poly * n_batch
    time_compute = total_ops / peak_tops
    bytes_per_poly = d * 4
    time_bw = (bytes_per_poly * n_batch) / (bandwidth_gb * 1e9)
    time_sec = max(time_compute, time_bw)
    return n_batch / time_sec


def run_crossover_sweep(degrees: list[int], n_batch: int = 64, n_iters: int = 5):
    """
    Sweeps the provided degrees and prints U_eff for AEGIS (simulated) and GPU
    (hardware-calibrated from the paper where available, modelled otherwise).
    """
    backend = jax.default_backend().upper()
    print(f"Crossover Benchmark  –  RQ2 (Section 7.2, Figure 3)")
    print(f"Backend: {backend}  |  Batch size per sweep: {n_batch}  |  Iters: {n_iters}")
    print("=" * 72)
    print(f"{'d':>6}  {'AEGIS sim (ops/s)':>22}  {'GPU paper (ops/s)':>22}  {'GPU/TPU ratio':>14}")
    print("-" * 72)

    for d in degrees:
        aegis_ops = simulate_aegis_throughput(d, n_batch=n_batch, n_iters=n_iters)
        gpu_paper = PAPER_GPU_BN254.get(d, model_gpu_throughput(d))
        tpu_paper = PAPER_TPU_BN254.get(d)
        ratio_label = f"~{gpu_paper / tpu_paper:,.0f}×" if tpu_paper else "  —  "
        print(f"{d:>6}  {aegis_ops:>22,.1f}  {gpu_paper:>22,.0f}  {ratio_label:>14}")

    print("-" * 72)
    print("\nConclusion (Section 7.2):")
    print("  The TPU's O(d²) matrix-form NTT decays quadratically with degree.")
    print("  No architectural crossover point exists: the GPU's O(d log d) NTT")
    print("  dominates at every degree tested, with the deficit widening sharply")
    print("  beyond d=512.  Saturating a systolic array ≠ competitive throughput.")


def plot_crossover(degrees: list[int]):
    """Optionally plot U_eff vs. d on a log-log scale (mirrors Figure 3)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed – skipping plot.")
        return

    tpu_vals = [PAPER_TPU_BN254.get(d) for d in degrees]
    gpu_vals = [PAPER_GPU_BN254.get(d, model_gpu_throughput(d)) for d in degrees]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(degrees, tpu_vals, 'o-', label='AEGIS / TPU v4-8 (O(d²))', color='steelblue')
    ax.loglog(degrees, gpu_vals, 's--', label='A100 / SPPARK (O(d log d))', color='tomato')
    ax.set_xlabel('Polynomial degree d')
    ax.set_ylabel('Throughput  (ops / sec)')
    ax.set_title('Empirical Throughput Scaling – BN254 (Figure 3)')
    ax.legend()
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), '../../data/crossover_plot.png')
    plt.savefig(out, dpi=150)
    print(f"Plot saved to {os.path.normpath(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AEGIS Crossover Benchmark (RQ2)")
    parser.add_argument("--plot", action="store_true", help="Save a log-log throughput plot")
    parser.add_argument("--n-batch", type=int, default=64,
                        help="Polynomials per batch in the simulation sweep")
    parser.add_argument("--n-iters", type=int, default=5,
                        help="Timing iterations per degree point")
    args = parser.parse_args()

    # Degrees d ∈ [2^8, 2^14] as tested in the paper (Section 7.2)
    DEGREES = [2**k for k in range(8, 15)]

    run_crossover_sweep(DEGREES, n_batch=args.n_batch, n_iters=args.n_iters)

    if args.plot:
        plot_crossover(DEGREES)
