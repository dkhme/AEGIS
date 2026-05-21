import time
import jax
import jax.numpy as jnp
import argparse

from src.erns_math import tensorcore_multilimb_dot as bn254_dot
from src.dilithium_math import dilithium_multilimb_dot
from src.weaver_hardware import HardwareBucketedBatchGEMMScheduler
from src.isolation_hardware import apply_temporal_barrier

def run_tpu_workload(iterations=1000, workload="bn254"):
    """
    The main execution loop to be run on a physical TPU VM by a DevOps engineer.
    """
    print(f"Detected JAX backend: {jax.default_backend().upper()}")
    if jax.default_backend() != 'tpu':
        print("WARNING: Not running on a TPU. Performance numbers will reflect CPU/GPU.")
        
    tile_size = 128
    n_tenants = 8
    poly_degree = 16
    
    # Generate mock 32-bit integer polynomial data (e.g. ERNS residues)
    key = jax.random.PRNGKey(0)
    polynomials = [jax.random.randint(key, (poly_degree,), 0, 2**30, dtype=jnp.int32) 
                   for _ in range(n_tenants)]
                   
    # Initialize Scheduler
    scheduler = HardwareBucketedBatchGEMMScheduler(tile_size=tile_size)
    A_stack = scheduler.schedule(polynomials)
    d_max = A_stack.shape[1]
    
    # Mock Twiddle Factor Matrix
    W_matrix = jax.random.randint(key, (d_max, d_max), 0, 2**30, dtype=jnp.int32)
    
    # Select specific multi-limb dot implementation
    dot_impl = dilithium_multilimb_dot if workload == "dilithium" else bn254_dot
    
    # JIT Compile the full hardware pipeline
    @jax.jit
    def single_dispatch_step(A, W):
        # 1. Multi-limb TensorCore cross-product (3-limb or 4-limb)
        result = dot_impl(A, W)
        # 2. Hardware-enforced temporal flush barrier
        safe_result = apply_temporal_barrier(result)
        return safe_result
        
    # Move operands to device HBM
    A_device = jax.device_put(A_stack)
    W_device = jax.device_put(W_matrix)
    
    print(f"Compiling XLA graph for {workload.upper()} and warming up TensorCore...")
    # Warmup and block to ensure compilation is complete
    _ = single_dispatch_step(A_device, W_device).block_until_ready()
    
    print(f"Executing {iterations} batched dispatches...")
    start_time = time.perf_counter()
    
    for _ in range(iterations):
        _ = single_dispatch_step(A_device, W_device).block_until_ready()
        
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    ops_per_sec = (iterations * n_tenants) / total_time
    
    print("\n--- Workload Complete ---")
    print(f"Total Time:       {total_time:.4f} seconds")
    print(f"Hardware Throughput: {ops_per_sec:.2f} ops/sec")
    print("-------------------------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Aegis Hardware Deployment")
    parser.add_argument("--iterations", type=int, default=1000, help="Number of dispatches to run")
    parser.add_argument("--workload", type=str, choices=["bn254", "dilithium"], default="bn254", help="Cryptographic workload to emulate")
    args = parser.parse_args()
    
    run_tpu_workload(iterations=args.iterations, workload=args.workload)
