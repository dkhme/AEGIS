"""
Two-Tier Scheduler: Slice-Level Co-Scheduler.

Maps distinct, precision-homogeneous batched tensors onto independent logical zones on shared TensorCores within a TPU pod slice.
"""

import jax
import jax.numpy as jnp
from concurrent.futures import ThreadPoolExecutor
import threading
import time

from scheduler import BucketedBatchGEMMScheduler, apply_dense_dft


class WorkloadBatch:
    def __init__(self, workload_class: str, A_stack: jnp.ndarray, twiddle: jnp.ndarray):
        self.workload_class = workload_class
        self.A_stack = A_stack
        self.twiddle = twiddle
        self.result: jnp.ndarray | None = None
        self.elapsed_sec: float = 0.0


class SliceLevelCoScheduler:
    def __init__(self, max_workers: int = 2):
        self.max_workers = max_workers
        self._lock = threading.Lock()

    def _dispatch_batch(self, batch: WorkloadBatch) -> WorkloadBatch:
        t0 = time.perf_counter()
        batch.result = apply_dense_dft(batch.A_stack, batch.twiddle).block_until_ready()
        batch.elapsed_sec = time.perf_counter() - t0
        return batch

    def co_schedule(self, batches: list[WorkloadBatch]) -> list[WorkloadBatch]:
        if not batches:
            return batches

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self._dispatch_batch, b) for b in batches]
            completed = [f.result() for f in futures]

        return completed


if __name__ == "__main__":
    print("AEGIS Two-Tier Co-Scheduler – Heterogeneous Mixed-Workload Demo")
    print("=" * 75)

    scheduler = BucketedBatchGEMMScheduler(hardware_tile_size=128)

    # --- Dilithium batch (3-limb, d=256) ---
    d_dilithium = 256
    n_dilithium = 128
    polys_dilithium = [jnp.ones(d_dilithium, dtype=jnp.float32) for _ in range(n_dilithium)]
    A_dil, _ = scheduler.schedule(polys_dilithium, workload_class="3-limb")
    W_dil = jnp.ones((d_dilithium, d_dilithium), dtype=jnp.float32)
    batch_dilithium = WorkloadBatch("3-limb", A_dil, W_dil)

    # --- BN254 batch (4-limb, d=256) ---
    d_bn254 = 256
    n_bn254 = 128
    polys_bn254 = [jnp.ones(d_bn254, dtype=jnp.float32) for _ in range(n_bn254)]
    A_bn, _ = scheduler.schedule(polys_bn254, workload_class="4-limb")
    W_bn = jnp.ones((d_bn254, d_bn254), dtype=jnp.float32)
    batch_bn254 = WorkloadBatch("4-limb", A_bn, W_bn)

    # --- Solo baseline ---
    print("\n[1] Solo dispatch timings:")
    co = SliceLevelCoScheduler(max_workers=1)
    [solo_dil] = co.co_schedule([batch_dilithium])
    [solo_bn]  = co.co_schedule([batch_bn254])
    print(f"    Dilithium solo:  {solo_dil.elapsed_sec * 1e3:.2f} ms")
    print(f"    BN254     solo:  {solo_bn.elapsed_sec * 1e3:.2f} ms")

    batch_dilithium2 = WorkloadBatch("3-limb", A_dil, W_dil)
    batch_bn2542     = WorkloadBatch("4-limb", A_bn,  W_bn)

    # --- Co-scheduled ---
    print("\n[2] Co-scheduled dispatch (concurrent):")
    co2 = SliceLevelCoScheduler(max_workers=2)
    results = co2.co_schedule([batch_dilithium2, batch_bn2542])
    for r in results:
        print(f"    {r.workload_class:10s}: {r.elapsed_sec * 1e3:.2f} ms")
