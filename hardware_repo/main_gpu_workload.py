import time
import jax
import jax.numpy as jnp
import argparse

from src.gpu_math import native_int32_dot
from src.weaver_hardware import HardwareBucketedBatchGEMMScheduler
from src.isolation_hardware import apply_temporal_barrier

def run_gpu_workload(iterations=1000):
    """
    The main execution loop to be run on an NVIDIA GPU (e.g., A100) by a DevOps engineer.
    """
    backend = jax.default_backend().upper()
    print(f"Detected JAX backend: {backend}")
    if backend != 'GPU':
        print("WARNING: Not running on a GPU. Install jax[cuda] and run on a CUDA-enabled machine.")
        
    tile_size = 128
    n_tenants = 8
    poly_degree = 16
    
    # Generate mock 32-bit integer polynomial data (ERNS residues)
    key = jax.random.PRNGKey(42)
    polynomials = [jax.random.randint(key, (poly_degree,), 0, 2**30, dtype=jnp.int32) 
                   for _ in range(n_tenants)]
                   
    # Initialize Scheduler (same Bucketed Batch-GEMM structure; GPU executes natively in int32)
    scheduler = HardwareBucketedBatchGEMMScheduler(tile_size=tile_size)
    A_batch = scheduler.schedule(polynomials)
    
    # Mock Twiddle Factor Matrix (Block Diagonal, 32-bit)
    W_batch = jax.random.randint(key, (tile_size, tile_size), 0, 2**30, dtype=jnp.int32)
    
    # JIT Compile the GPU-native hardware pipeline
    @jax.jit
    def single_dispatch_step(A, W):
        # 1. Native 32-bit integer execution (NO LIMB TAX)
        result = native_int32_dot(A, W)
        # 2. Hardware-enforced temporal flush barrier (scrubs VRAM/L2 Cache residues)
        safe_result = apply_temporal_barrier(result)
        return safe_result
        
    # Move operands to device VRAM
    A_device = jax.device_put(A_batch)
    W_device = jax.device_put(W_batch)
    
    print("Compiling XLA graph for GPU CUDA/Triton backend...")
    # Warmup
    _ = single_dispatch_step(A_device, W_device).block_until_ready()
    
    print(f"Executing {iterations} batched dispatches natively (without multi-limb penalty)...")
    start_time = time.perf_counter()
    
    for _ in range(iterations):
        _ = single_dispatch_step(A_device, W_device).block_until_ready()
        
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    ops_per_sec = (iterations * n_tenants) / total_time
    
    print("\n--- Workload Complete ---")
    print(f"Total Time:          {total_time:.4f} seconds")
    print(f"Hardware Throughput: {ops_per_sec:.2f} ops/sec")
    print("-------------------------")
    print("Expect this GPU throughput to drastically exceed the TPU due to the lack of the 16x Limb Tax.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Aegis GPU Deployment")
    parser.add_argument("--iterations", type=int, default=1000, help="Number of dispatches to run")
    args = parser.parse_args()
    
    run_gpu_workload(iterations=args.iterations)
