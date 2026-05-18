import jax
import jax.numpy as jnp

@jax.jit
def native_int32_dot(A_int32, B_int32):
    """
    Executes an exact 32-bit matrix multiplication natively.
    
    Unlike the TPU Matrix Multiply Unit (TensorCore) which requires a 16-way 
    decomposition down to 8-bit limbs, modern NVIDIA GPUs (like the A100) 
    possess native 32-bit integer ALUs within their Streaming Multiprocessors (SMs).
    
    Therefore, the GPU XLA backend can lower this directly into optimized 
    PTX/Triton integer instructions without the "limb tax".
    """
    # Direct 32-bit integer multiplication.
    # On a GPU, this avoids the 16x overhead seen on the TPU.
    return jnp.dot(A_int32, B_int32)
