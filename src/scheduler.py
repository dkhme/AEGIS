import jax
import jax.numpy as jnp
import math
import logging

class BucketedBatchGEMMScheduler:
    """
    Implements the Degree-Bucketed GEMM Scheduling algorithm (Algorithm 1) from the paper.
    Groups polynomials into length-based buckets and stacks them spatially into dense 2D matrices
    of size N x d_max to eliminate the spatial padding waste of block-diagonal stacking.
    """
    def __init__(self, hardware_tile_size=128):
        self.hardware_tile_size = hardware_tile_size
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger("BucketedBatchGEMMScheduler")

    def _next_compatible_shape(self, d):
        """
        Calculates the next compatible shape (power of two).
        """
        if d <= 0:
            return 1
        return 2 ** math.ceil(math.log2(d))

    def _pad_to_bucket(self, p, d_max):
        """
        Pads a polynomial vector to the bucket's maximum dimension.
        """
        p = jnp.asarray(p)
        pad_width = d_max - p.shape[0]
        if pad_width > 0:
            return jnp.pad(p, (0, pad_width), mode='constant')
        return p

    def schedule(self, polynomials, workload_class="4-limb"):
        """
        Schedules a list of polynomials of a uniform workload class into a stacked 2D matrix.
        
        Args:
            polynomials:    A list of 1D numpy/jax arrays representing tenant polynomials.
            workload_class: Precision class identifier used to enforce workload-zone
                            homogeneity, matching the mhlo `precision_zone` annotation
                            emitted by the XLA frontend.  Valid values:
                              "4-limb"  – BN254 (4 u8 limbs per 32-bit ERNS residue,
                                          producing 16 cross-products per pointwise mul)
                              "3-limb"  – Dilithium (3 u8 limbs for 23-bit prime Q)

        Returns:
            A_stack: Dense 2D matrix of size padded_N x d_max.
            d_max:   The bucket dimension (next power of two ≥ max polynomial length).
        """
        if not polynomials:
            return jnp.zeros((0, 0)), 0
            
        N = len(polynomials)
        
        # Determine the bucket max dimension d_max
        max_len = max(len(p) for p in polynomials)
        d_max = self._next_compatible_shape(max_len)
        
        # Enforce mantissa-safe staging limits from Section 6.2 / Property 1
        d_max_limit = 128 if workload_class == "4-limb" else 171
        if d_max > d_max_limit:
            self.logger.warning(
                f"Bucket d_max={d_max} exceeds single-pass mantissa-safe limit "
                f"({d_max_limit} for {workload_class}). This mandates multi-pass "
                f"staging (tile-level VPU re-injection), inducing a severe VPU penalty."
            )
            
        self.logger.info(f"Scheduling {N} {workload_class} polynomials into bucket d_max={d_max}.")
        
        # Initialize the stacked operand tensor A_stack of size N x d_max
        # In actual implementation, we pad N to a multiple of tile size for TensorCore saturation
        padded_N = math.ceil(N / self.hardware_tile_size) * self.hardware_tile_size
        A_stack = jnp.zeros((padded_N, d_max), dtype=jnp.float32)
        
        # Spatial stacking via dynamic_update_slice ensures disjoint addressing (Invariant 1)
        # and avoids spatial padding waste.
        stacked_rows = []
        for i, p in enumerate(polynomials):
            v_i = self._pad_to_bucket(p, d_max)
            # Conceptually: A_stack[i, :] = v_i
            A_stack = jax.lax.dynamic_update_slice(A_stack, v_i[None, :], (i, 0))
            
            # Note: in the actual XLA compiler lowering, we emit custom_call nodes here
            # to attach memory_space and workload_zone annotations to each row i.
            
        return A_stack, d_max

def apply_dense_dft(A_stack, twiddle_matrix):
    """
    Executes the batched 2D dense matrix multiplication mapping the N polynomials 
    to the systolic array concurrently. Output row c_i is strictly v_i * W.
    """
    return jnp.dot(A_stack, twiddle_matrix)
