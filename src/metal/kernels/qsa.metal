// Paged attention over gathered KVStore records, with on-GPU dequantization.
//
// Entry points:
//   m1engine_qsa_fp4_paged_attn   (NVFP4 stored bytes)
//   m1engine_qsa_fp16_paged_attn  (FP16 stored bytes)
//
// Buffers:
//   buffer(0): staged K bytes, selected-token major: token t at
//              t * token_stride_bytes, then kv_head * k_bytes_per_head
//   buffer(1): staged V bytes, same layout
//   buffer(2): q, num_queries * q_heads * head_dim floats
//   buffer(3): out, same shape as q; also the softmax accumulator
//              (the kernel zeroes its own elements first)
//   buffer(4): token_indices, num_tokens uints: block-table positions of
//              the staged tokens, in staged order
//   buffer(5): constant M1QsaParams (below)
//
// Parallelization: one threadgroup per (query row, query head). Query
// head h reads KV head h / gqa_group from the staged bytes. Thread lanes
// stride over head_dim elements and own those output elements for the
// whole kernel: each token's score is a threadgroup reduction of the
// per-lane partial dot products, lane 0 broadcasts the running maximum
// and rescale factor through threadgroup memory, and every lane rescales
// its accumulator elements and adds exp(score - max) * V[elem]. No
// dequantized KV copy exists at any point: K and V elements are decoded
// in registers from the staged stored bytes, and the dense-KV
// alternative (all tokens x all heads) is never built -
// only the selected tokens the host staged are read.
//
// Exactness: per-element dequantized values match the host helpers, but
// the dot-product tree-reduction order and FMA contraction in the score
// and the online-softmax rescaling differ from a serial CPU softmax, so
// results are compared with a tolerance, never bit equality.

#include <metal_stdlib>

using namespace metal;

struct M1QsaParams {
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint num_queries;      // total query rows across all dispatches
    uint query_offset;     // first query row of this dispatch
    uint num_tokens;       // staged token count
    uint position0;        // position of query row 0 overall
    uint gqa_group;        // q_heads / kv_heads
    uint nvfp4;            // 1 = NVFP4 bytes, 0 = FP16 bytes
    uint k_bytes_per_head; // stored bytes per (token, kv head), K or V
    uint token_stride_bytes; // kv_heads * k_bytes_per_head
    uint reserved;
    float scale;           // 1 / sqrt(head_dim)
};

// --- Stored-byte decoders (mirror the host KV helpers arithmetically) ---

// UE4M3 scale byte -> decoded scale, half the true UE4M3 value (the
// convention that pairs with the doubled E2M1 table below). Code 0x7F
// is reserved and decodes to zero, exactly as on the host.
inline float m1_qsa_ue4m3_scale(uchar x) {
    if (x == 0 || x == 0x7f) {
        return 0.0f;
    }
    uint exp_field = uint((x >> 3) & 0xfu);
    uint mantissa = uint(x & 0x7u);
    float raw = 0.0f;
    if (exp_field == 0) {
        raw = float(mantissa) * exp2(-9.0f);
    } else {
        raw = (1.0f + float(mantissa) / 8.0f) * exp2(float(exp_field) - 7.0f);
    }
    return raw * 0.5f;
}

// Element `elem` of one NVFP4 head row (64 elements per 36-byte block):
// bytes [0,4) of each block are the four sub-block scales; byte
// 4 + sub*8 + j (j < 8) packs element sub*16+j in its low nibble and
// element sub*16+j+8 in its high nibble.
inline float m1_qsa_nvfp4_elem(const device uchar* head_bytes, uint elem) {
    const int doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                             0, -1, -2, -3, -4, -6, -8, -12};
    uint block = elem / 64;
    uint within = elem % 64;
    uint sub = within / 16;
    uint in_sub = within % 16;
    uint base = block * 36;
    float scale = m1_qsa_ue4m3_scale(head_bytes[base + sub]);
    uchar packed = head_bytes[base + 4 + sub * 8 + (in_sub % 8)];
    uint nibble = (in_sub < 8) ? uint(packed & 0xfu) : uint(packed >> 4);
    return float(doubled[nibble]) * scale;
}

// Element `elem` of one FP16 head row (little-endian half per element).
inline float m1_qsa_fp16_elem(const device uchar* head_bytes, uint elem) {
    ushort h = ushort(uint(head_bytes[2 * elem]) |
                      (uint(head_bytes[2 * elem + 1]) << 8));
    uint sign = uint(h & 0x8000) << 16;
    uint exp_field = uint((h >> 10) & 0x1f);
    uint frac = uint(h & 0x3ff);
    uint bits = 0;
    if (exp_field == 0x1f) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else if (exp_field == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint e = 0;
            while ((frac & 0x400) == 0) {
                frac <<= 1;
                ++e;
            }
            frac &= 0x3ff;
            bits = sign | ((127u - 14u - e) << 23) | (frac << 13);
        }
    } else {
        bits = sign | ((exp_field + 112u) << 23) | (frac << 13);
    }
    return as_type<float>(bits);
}

inline float m1_qsa_decode_elem(const device uchar* head_bytes, uint elem,
                                uint nvfp4) {
    return nvfp4 != 0 ? m1_qsa_nvfp4_elem(head_bytes, elem)
                      : m1_qsa_fp16_elem(head_bytes, elem);
}

// The body lives in a macro because threadgroup storage and barriers are
// only available in kernel scope; the two entry points pin the mode.
#define M1ENGINE_QSA_KERNEL(name, mode)                                     \
    kernel void name(device const uchar* k_data [[buffer(0)]],              \
                     device const uchar* v_data [[buffer(1)]],              \
                     device const float* q [[buffer(2)]],                   \
                     device float* out [[buffer(3)]],                       \
                     device const uint* token_indices [[buffer(4)]],        \
                     constant M1QsaParams& params [[buffer(5)]],            \
                     uint tg_id [[threadgroup_position_in_grid]],           \
                     uint lid [[thread_position_in_threadgroup]],           \
                     uint tg_size [[threads_per_threadgroup]]) {             \
        threadgroup float partials[256];                                    \
        threadgroup float s_score;                                          \
        threadgroup float s_new_max;                                        \
        threadgroup float s_alpha;                                          \
        threadgroup float s_inv;                                            \
        uint q_head = tg_id % params.q_heads;                               \
        uint query_row = params.query_offset +                              \
                         tg_id / params.q_heads;                            \
        uint kv_head = q_head / params.gqa_group;                           \
        uint query_pos = params.position0 + query_row;                      \
        ulong out_base = (ulong(query_row) * params.q_heads + q_head) *     \
                         params.head_dim;                                   \
        device float* acc = out + out_base;                                 \
        const device float* q_ptr = q + out_base;                           \
        if (lid == 0) {                                                     \
            s_score = 0.0f;                                                 \
            s_new_max = 0.0f;                                               \
            s_alpha = 0.0f;                                                 \
            s_inv = 0.0f;                                                   \
        }                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                    \
        for (uint d = lid; d < params.head_dim; d += tg_size) {             \
            acc[d] = 0.0f;                                                  \
        }                                                                   \
        float run_max = -INFINITY;                                          \
        float denom = 0.0f;                                                 \
        ulong head_off = (ulong)kv_head * params.k_bytes_per_head;          \
        for (uint t = 0; t < params.num_tokens; ++t) {                      \
            uint token_index = token_indices[t];                            \
            if (token_index > query_pos) {                                  \
                continue;  /* uniform across the threadgroup */             \
            }                                                               \
            ulong tok_off = (ulong)t * params.token_stride_bytes + head_off;\
            const device uchar* k_head = k_data + tok_off;                  \
            float partial = 0.0f;                                           \
            for (uint d = lid; d < params.head_dim; d += tg_size) {         \
                partial += m1_qsa_decode_elem(k_head, d, mode) * q_ptr[d];  \
            }                                                               \
            partials[lid] = partial;                                        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                \
            for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {    \
                if (lid < stride) {                                         \
                    partials[lid] += partials[lid + stride];                \
                }                                                           \
                threadgroup_barrier(mem_flags::mem_threadgroup);            \
            }                                                               \
            if (lid == 0) {                                                 \
                float score = partials[0] * params.scale;                   \
                s_score = score;                                            \
                float new_max = max(run_max, score);                        \
                float alpha = (denom == 0.0f)                               \
                                  ? 0.0f                                    \
                                  : exp(run_max - new_max);                 \
                s_new_max = new_max;                                        \
                s_alpha = alpha;                                            \
                denom = denom * alpha + exp(score - new_max);               \
                run_max = new_max;                                          \
            }                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                \
            float alpha = s_alpha;                                          \
            float weight = exp(s_score - s_new_max);                        \
            const device uchar* v_head = v_data + tok_off;                  \
            for (uint d = lid; d < params.head_dim; d += tg_size) {         \
                acc[d] = acc[d] * alpha +                                   \
                         weight * m1_qsa_decode_elem(v_head, d, mode);      \
            }                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                \
        }                                                                   \
        if (lid == 0) {                                                     \
            s_inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;                 \
        }                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                    \
        float inv = s_inv;                                                  \
        for (uint d = lid; d < params.head_dim; d += tg_size) {             \
            acc[d] = acc[d] * inv;                                          \
        }                                                                   \
    }

M1ENGINE_QSA_KERNEL(m1engine_qsa_fp4_paged_attn, 1)
M1ENGINE_QSA_KERNEL(m1engine_qsa_fp16_paged_attn, 0)

#undef M1ENGINE_QSA_KERNEL
