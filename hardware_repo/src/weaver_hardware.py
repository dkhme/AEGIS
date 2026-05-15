import jax
import jax.numpy as jnp
import math

class HardwareBucketedBatchGEMMScheduler:
    """
    Hardware-deployable Bucketed Batch-GEMM Scheduler.
    This replaces the naive Block-Diagonal Weaver to correctly implement 
    Algorithm 1 from the paper. It stacks polynomials into a dense 2D matrix 
    of size padded_N x d_max to bypass O(N^3) computational inflation.
    """
    def __init__(self, tile_size=128):
        self.tile_size = tile_size

    def _next_compatible_shape(self, d):
        if d <= 0: return 1
        return 2 ** math.ceil(math.log2(d))

    def schedule(self, polynomials_int32):
        """
        Schedules N tenant polynomials into a dense 2D int32 composite tensor.
        """
        N = len(polynomials_int32)
        if N == 0:
            return jnp.zeros((self.tile_size, self.tile_size), dtype=jnp.int32)

        max_len = max(len(p) for p in polynomials_int32)
        d_max = self._next_compatible_shape(max_len)
        
        # Pad N to nearest tile multiple for hardware saturation
        padded_N = math.ceil(N / self.tile_size) * self.tile_size
        A_stack = jnp.zeros((padded_N, d_max), dtype=jnp.int32)
        
        for i, p in enumerate(polynomials_int32):
            pad_width = d_max - p.shape[0]
            v_i = jnp.pad(p, (0, pad_width), mode='constant')
            A_stack = jax.lax.dynamic_update_slice(A_stack, v_i[None, :], (i, 0))
            
        return A_stack
