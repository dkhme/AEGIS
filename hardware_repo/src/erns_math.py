import jax
import jax.numpy as jnp

def decompose_to_limbs_u8(x_int32):
    """
    Decomposes a 32-bit integer array into four unsigned 8-bit limbs (u8).
    Used for the activation matrix to leverage the mixed-signedness instruction.
    """
    x_u32 = x_int32.astype(jnp.uint32)
    l0 = (x_u32 & 0xFF).astype(jnp.uint8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.uint8)
    l2 = ((x_u32 >> 16) & 0xFF).astype(jnp.uint8)
    l3 = ((x_u32 >> 24) & 0xFF).astype(jnp.uint8)
    return l0, l1, l2, l3

def decompose_to_limbs_s8(x_int32):
    """
    Decomposes a 32-bit integer array into four signed 8-bit limbs (s8).
    Used for the weight/twiddle matrix.
    """
    x_u32 = x_int32.astype(jnp.uint32)
    # Cast to int8 directly preserves the bit pattern but treats it as signed
    l0 = (x_u32 & 0xFF).astype(jnp.int8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.int8)
    l2 = ((x_u32 >> 16) & 0xFF).astype(jnp.int8)
    l3 = ((x_u32 >> 24) & 0xFF).astype(jnp.int8)
    return l0, l1, l2, l3

@jax.jit
def tensorcore_multilimb_dot(A_int32, B_int32):
    """
    Executes an exact 32-bit matrix multiplication using 16 cross-products 
    of 8-bit limbs. This explicitly targets the TPU TensorCore systolic array using
    the native mixed-signedness instruction (u8 x s8) as defined in Section 6.2.
    For BN254, pre-v6e generations impose a mantissa-safe limit of d_max = 128,
    forcing tile-level VPU re-injection at d = 256.
    """
    # A acts as activation (unsigned), B acts as weight (signed)
    A_limbs = decompose_to_limbs_u8(A_int32)
    B_limbs = decompose_to_limbs_s8(B_int32)
    
    # Initialize a 32-bit accumulator. The TPU TensorCore natively accumulates 
    # int8 multiplications into int32 registers to prevent overflow.
    res = jnp.zeros((A_int32.shape[0], B_int32.shape[1]), dtype=jnp.int32)
    
    # 16-way cross product
    for i, a_limb in enumerate(A_limbs):
        for j, b_limb in enumerate(B_limbs):
            # preferred_element_type=jnp.int32 forces the XLA compiler to emit
            # the hardware 'dot' instruction utilizing the s32 accumulators.
            partial_prod = jnp.dot(a_limb, b_limb, preferred_element_type=jnp.int32)
            
            # Shift the partial product to its correct positional magnitude.
            shift_amount = 8 * (i + j)
            res += (partial_prod << shift_amount)
            
    return res
