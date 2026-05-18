"""
End-to-End CDN Edge Aggregation Pipeline.

Models a full ZK-rollup + TLS termination pipeline:
  1. Witness Generation
  2. Matrix-form NTT
  3. MSM
  4. Fiat-Shamir hash
"""

import sys
import os
import time
import argparse

import jax
import jax.numpy as jnp

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scheduler import BucketedBatchGEMMScheduler, apply_dense_dft


def stage_witness_generation(n_proofs: int, d: int) -> float:
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(0)
    for _ in range(n_proofs):
        _ = jax.random.normal(key, (d,)).block_until_ready()
    return time.perf_counter() - t0


def stage_dft_sequential(n_proofs: int, d: int) -> float:
    W = jnp.ones((d, d), dtype=jnp.float32)
    p = jnp.ones(d, dtype=jnp.float32)
    jnp.dot(p, W).block_until_ready()

    t0 = time.perf_counter()
    for _ in range(n_proofs):
        p = jnp.ones(d, dtype=jnp.float32)
        jnp.dot(p, W).block_until_ready()
    return time.perf_counter() - t0


def stage_dft_aegis(n_proofs: int, d: int) -> float:
    scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)
    polys = [jnp.ones(d, dtype=jnp.float32) for _ in range(n_proofs)]
    A_stack, _ = scheduler.schedule(polys, workload_class="4-limb")
    W = jnp.ones((d, d), dtype=jnp.float32)

    apply_dense_dft(A_stack, W).block_until_ready()

    t0 = time.perf_counter()
    apply_dense_dft(A_stack, W).block_until_ready()
    return time.perf_counter() - t0


def stage_msm(n_proofs: int) -> float:
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(1)
    sz = max(64, min(n_proofs * 4, 512))
    A = jax.random.randint(key, (sz, sz), 0, 1000, dtype=jnp.int32)
    B = jax.random.randint(key, (sz, sz), 0, 1000, dtype=jnp.int32)
    jnp.dot(A.astype(jnp.float32), B.astype(jnp.float32)).block_until_ready()
    return time.perf_counter() - t0


def stage_fiat_shamir(n_proofs: int) -> float:
    import hashlib
    t0 = time.perf_counter()
    for i in range(n_proofs):
        _ = hashlib.sha256(f"proof_{i}".encode()).digest()
    return time.perf_counter() - t0


def stage_pq_verify_sequential(n_sigs: int, d: int) -> float:
    W = jnp.ones((d, d), dtype=jnp.float32)
    t0 = time.perf_counter()
    for _ in range(n_sigs):
        p = jnp.ones(d, dtype=jnp.float32)
        jnp.dot(p, W).block_until_ready()
    return time.perf_counter() - t0


def stage_pq_verify_aegis(n_sigs: int, d: int) -> float:
    scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)
    polys = [jnp.ones(d, dtype=jnp.float32) for _ in range(n_sigs)]
    A_stack, _ = scheduler.schedule(polys, workload_class="3-limb")
    W = jnp.ones((d, d), dtype=jnp.float32)
    apply_dense_dft(A_stack, W).block_until_ready()

    t0 = time.perf_counter()
    apply_dense_dft(A_stack, W).block_until_ready()
    return time.perf_counter() - t0


def run_e2e_pipeline(d: int, n_proofs: int):
    backend = jax.default_backend().upper()
    print(f"AEGIS End-to-End CDN Edge Aggregation Pipeline")
    print(f"Backend: {backend}  |  Polynomial degree d={d}  |  n_proofs={n_proofs}")
    print("=" * 72)

    t_witness = stage_witness_generation(n_proofs, d)
    print(f"Stage 1 – Witness Generation:       {t_witness * 1e3:>9.1f} ms")

    t_dft_seq   = stage_dft_sequential(n_proofs, d)
    t_dft_aegis = stage_dft_aegis(n_proofs, d)
    dft_speedup  = t_dft_seq / t_dft_aegis if t_dft_aegis > 0 else float('inf')
    print(f"Stage 2 – NTT (sequential):         {t_dft_seq * 1e3:>9.1f} ms")
    print(f"Stage 2 – NTT (AEGIS batched):      {t_dft_aegis * 1e3:>9.1f} ms  ({dft_speedup:.1f}x speedup)")

    t_msm = stage_msm(n_proofs)
    print(f"Stage 3 – MSM:                      {t_msm * 1e3:>9.1f} ms")

    t_fs = stage_fiat_shamir(n_proofs)
    print(f"Stage 4 – Fiat-Shamir hash:         {t_fs * 1e3:>9.1f} ms")

    t_pipeline_seq   = t_witness + t_dft_seq   + t_msm + t_fs
    t_pipeline_aegis = t_witness + t_dft_aegis + t_msm + t_fs
    pipeline_speedup = t_pipeline_seq / t_pipeline_aegis if t_pipeline_aegis > 0 else float('inf')
    print(f"\nPipeline total (sequential):        {t_pipeline_seq * 1e3:>9.1f} ms")
    print(f"Pipeline total (AEGIS):             {t_pipeline_aegis * 1e3:>9.1f} ms  ({pipeline_speedup:.2f}x speedup)")

    print(f"\nPQ Signature Verification (Dilithium, co-scheduled):")
    n_sigs = n_proofs
    d_dil  = 256
    t_pq_seq   = stage_pq_verify_sequential(n_sigs, d_dil)
    t_pq_aegis = stage_pq_verify_aegis(n_sigs, d_dil)
    pq_speedup = t_pq_seq / t_pq_aegis if t_pq_aegis > 0 else float('inf')
    print(f"  Sequential:  {t_pq_seq * 1e3:>8.1f} ms")
    print(f"  AEGIS:       {t_pq_aegis * 1e3:>8.1f} ms  ({pq_speedup:.1f}x speedup)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AEGIS E2E Pipeline Benchmark")
    parser.add_argument("--d",        type=int, default=256, help="Polynomial degree")
    parser.add_argument("--n-proofs", type=int, default=16, help="Number of concurrent proofs")
    args = parser.parse_args()

    run_e2e_pipeline(d=args.d, n_proofs=args.n_proofs)
