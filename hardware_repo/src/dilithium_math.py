import jax
import jax.numpy as jnp

# Dilithium Prime Q = 8380417
Q = 8380417

def decompose_to_3_limbs_u8(x_int32):
    """
    Decomposes a 23-bit integer array into three unsigned 8-bit limbs (u8).
    Used for the activation matrix.
    """
    x_u32 = x_int32.astype(jnp.uint32)
    l0 = (x_u32 & 0xFF).astype(jnp.uint8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.uint8)
    l2 = ((x_u32 >> 16) & 0x7F).astype(jnp.uint8)
    return l0, l1, l2

def decompose_to_3_limbs_s8(x_int32):
    """
    Decomposes a 23-bit integer array into three signed 8-bit limbs (s8).
    Used for the weight matrix.
    """
    x_u32 = x_int32.astype(jnp.uint32)
    l0 = (x_u32 & 0xFF).astype(jnp.int8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.int8)
    l2 = ((x_u32 >> 16) & 0x7F).astype(jnp.int8)
    return l0, l1, l2

@jax.jit
def mxu_3limb_dot(A_int32, B_int32):
    """
    Executes a matrix multiplication using 3-limb decomposition on TPU MXU.
    Dilithium requires 23 bits of precision, exceeding the 7-bit mantissa of bfloat16.
    Therefore, it is mapped to the int8 pipeline via a 9-way cross-product (u8 x s8).
    """
    A_limbs = decompose_to_3_limbs_u8(A_int32)
    B_limbs = decompose_to_3_limbs_s8(B_int32)
    
    res = jnp.zeros((A_int32.shape[0], B_int32.shape[1]), dtype=jnp.int32)
    
    for i, a_limb in enumerate(A_limbs):
        for j, b_limb in enumerate(B_limbs):
            # natively maps to mixed-signedness dot accumulation in s32 registers
            partial_prod = jnp.dot(a_limb, b_limb, preferred_element_type=jnp.int32)
            shift_amount = 8 * (i + j)
            res += (partial_prod << shift_amount)
            
    return res

@jax.jit
def dilithium_ntt_butterfly(u, v, twiddle):
    """
    A single butterfly operation for the Dilithium NTT.
    """
    t = (v * twiddle) % Q
    return (u + t) % Q, (u - t) % Q
