// Shared helpers for strata-poly Vulkan compute shaders.  nofp64: all math is float32.
// Buffer helpers are macros: GLSL cannot take unsized SSBO arrays as function parameters.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_integer_dot_product : enable

float subgroup_sum(float v) { return subgroupAdd(v); }
float subgroup_max(float v) { return subgroupMax(v); }

// SYCL block_sum_256: warp sums, then the first warp adds the eight of them.
shared float vk_bs_part[8];
float block_sum_256(float v) {
    uint tid = gl_LocalInvocationID.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    v = subgroupAdd(v);
    if (lane == 0u) vk_bs_part[warp] = v;
    barrier();
    float s = (tid < 8u) ? vk_bs_part[tid] : 0.0;
    if (warp == 0u) {
        s = subgroupAdd(s);
        if (lane == 0u) vk_bs_part[0] = s;
    }
    barrier();
    float tot = vk_bs_part[0];
    barrier();
    return tot;
}

int pack4_u8(uint b0, uint b1, uint b2, uint b3) {
    return int(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

#define u8_at(buf, byte_off, i) \
    ((((buf)[(((byte_off) + (i)) >> 2)]) >> (((((byte_off) + (i)) & 3u) * 8u))) & 255u)
#define i8_at(buf, byte_off, i) \
    (int(u8_at(buf, byte_off, i) >= 128u ? int(u8_at(buf, byte_off, i)) - 256 : int(u8_at(buf, byte_off, i))))
#define u16_at(buf, byte_off, i) \
    (((((byte_off) + (i) * 2u) & 2u) != 0u) \
        ? ((buf)[(((byte_off) + (i) * 2u) >> 2)] >> 16) \
        : ((buf)[(((byte_off) + (i) * 2u) >> 2)] & 65535u))
#define f16_at(buf, byte_off, i) (unpackHalf2x16(u16_at(buf, byte_off, i)).x)
#define bf16_at(buf, byte_off, i) (uintBitsToFloat(u16_at(buf, byte_off, i) << 16))

#define store_u8(buf, byte_off, i, v) do { \
    uint a_ = (byte_off) + (i); \
    uint shift_ = (a_ & 3u) * 8u; \
    uint mask_ = 255u << shift_; \
    uint idx_ = a_ >> 2; \
    uint packed_ = ((v) & 255u) << shift_; \
    uint old_ = (buf)[idx_]; \
    uint assumed_; \
    do { \
        assumed_ = old_; \
        old_ = atomicCompSwap((buf)[idx_], assumed_, (assumed_ & ~mask_) | packed_); \
    } while (old_ != assumed_); \
} while (false)

#define store_u16(buf, byte_off, i, v) do { \
    uint a_ = (byte_off) + (i) * 2u; \
    uint idx_ = a_ >> 2; \
    uint packed_hi_ = ((v) & 65535u) << 16; \
    uint packed_lo_ = (v) & 65535u; \
    uint old_ = (buf)[idx_]; \
    uint assumed_; \
    do { \
        assumed_ = old_; \
        uint next_ = ((a_ & 2u) != 0u) ? ((assumed_ & 65535u) | packed_hi_) : ((assumed_ & 0xffff0000u) | packed_lo_); \
        old_ = atomicCompSwap((buf)[idx_], assumed_, next_); \
    } while (old_ != assumed_); \
} while (false)

float f16_bits(uint h) {
    return unpackHalf2x16(h).x;
}
float f16_round(float v) {
    return unpackHalf2x16(packHalf2x16(vec2(clamp(v, -65504.0, 65504.0), 0.0))).x;
}
float q8_1_finite(float v) {
    return abs(v) > 65504.0 ? (v < 0.0 ? -65504.0 : 65504.0) : v;
}
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x * sigmoid(x); }

int iq4nl_value(uint idx) {
    int t[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    return t[idx & 15u];
}

uint row_bytes(int type, int n_in) {
    if (type == 0) return uint(n_in) * 4u;
    if (type == 1 || type == 30) return uint(n_in) * 2u;
    if (type == 8) return uint(n_in / 32) * 34u;
    if (type == 2 || type == 20) return uint(n_in / 32) * 18u;
    if (type == 6) return uint(n_in / 32) * 22u;
    if (type == 12) return uint(n_in / 256) * 144u;
    if (type == 13) return uint(n_in / 256) * 176u;
    if (type == 14) return uint(n_in / 256) * 210u;
    if (type == 10) return uint(n_in / 256) * 84u;
    if (type == 11) return uint(n_in / 256) * 110u;
    if (type == 23) return uint(n_in / 256) * 136u;
    return 0u;
}
