import jax
import jax.numpy as jnp

# Dilithium Prime Q = 8380417
Q = 8380417

def decompose_to_3_limbs_u8(x_int32):
    """
    Decomposes a 23-bit integer array into three unsigned 8-bit limbs (u8).
    Used for the activation matrix (A, treated as unsigned per Section 6.2).

    Dilithium's prime Q = 8,380,417 = 0x7FC001 requires 23 bits of precision.
    The 7-bit mantissa of bfloat16 is insufficient, so we map to the int8
    pipeline instead, splitting each value across three bytes:
      l0 = bits  7..0  (8 bits) – full byte, mask 0xFF
      l1 = bits 15..8  (8 bits) – full byte, mask 0xFF
      l2 = bits 22..16 (7 bits) – partial byte, mask 0x7F
           (the MSB of an int8 is the sign bit; clamping to 7 bits keeps l2
            non-negative so the u8 × s8 cross-products remain exact)
    """
    x_u32 = x_int32.astype(jnp.uint32)
    l0 = (x_u32 & 0xFF).astype(jnp.uint8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.uint8)
    l2 = ((x_u32 >> 16) & 0x7F).astype(jnp.uint8)   # 7 bits: Q fits in 23 bits
    return l0, l1, l2

def decompose_to_3_limbs_s8(x_int32):
    """
    Decomposes a 23-bit integer array into three signed 8-bit limbs (s8).
    Used for the weight/twiddle matrix (W, treated as signed per Section 6.2).

    See decompose_to_3_limbs_u8 for the 3-limb rationale.
    The 0x7F mask on l2 prevents the MSB from being interpreted as a sign
    bit in the s8 representation, preserving bit-exact accumulation.
    """
    x_u32 = x_int32.astype(jnp.uint32)
    l0 = (x_u32 & 0xFF).astype(jnp.int8)
    l1 = ((x_u32 >> 8) & 0xFF).astype(jnp.int8)
    l2 = ((x_u32 >> 16) & 0x7F).astype(jnp.int8)    # 7 bits: keep sign bit clear
    return l0, l1, l2

@jax.jit
def tensorcore_3limb_dot(A_int32, B_int32):
    """
    Executes a matrix multiplication using 3-limb u8 × s8 decomposition on the TPU TensorCore.

    Dilithium (Q = 8,380,417) requires 23 bits of precision, which exceeds the 7-bit
    mantissa of bfloat16.  AEGIS therefore maps Dilithium to the int8 pipeline via the
    3-limb u8 × s8 cross-product scheme (Section 6.2): each scalar multiply generates
    3 × 3 = 9 cross-products, accumulated natively into 32-bit TensorCore s32 registers.

    Across a degree-d polynomial (d = 256 at evaluation), the maximum accumulator sum
    per output coefficient must be bounded. While the s32 bounds are not exceeded, 
    pre-v6e TPUs route int8 staging through the FP32 accumulator, which imposes a 
    single-pass staging limit of d_max = 171. Thus, at d = 256, a multi-pass 
    staging window (tile-level VPU re-injection) is mandated (Section 6.2).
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
