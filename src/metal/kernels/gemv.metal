// Fused quantized GEMV: y = W * x with on-the-fly dequantization.
//
// The per-element dequantizers and grid/codebook tables are the ones
// from dequant.metal, included here with its entry kernel suppressed
// (see the guard note there), so this file and the standalone
// dequantizer can never drift apart arithmetically: both call the
// same device functions, in the same order, per element.
//
// Kernel entry points, one specialized kernel per quant type plus a
// generic runtime-dispatched one, all sharing one body:
//   m1engine_gemv_iq2_xxs, m1engine_gemv_iq2_xs, m1engine_gemv_iq2_s,
//   m1engine_gemv_iq3_s, m1engine_gemv_iq4_xs, m1engine_gemv_iq4_nl,
//   m1engine_gemv_q4_k, m1engine_gemv_q5_k, m1engine_gemv_q6_k,
//   m1engine_gemv_q8_0, m1engine_gemv_bf16, m1engine_gemv
// The host dispatch table in gemv.mm selects by QuantType; the type
// is a compile-time constant in the specialized kernels.
//
// Buffers:
//   buffer(0): matrix bytes, whole blocks back to back per row
//   buffer(1): x, `cols` floats
//   buffer(2): y, `rows` floats
//   buffer(3): constant M1GemvParams (below)
//
// Parallelization: one threadgroup computes `rows_per_threadgroup`
// consecutive rows starting at row_offset + threadgroup * that count.
// Within a row, threads stride over columns (thread l takes columns
// l, l + threads_per_threadgroup, ...), each thread accumulating its
// partial sum in a register, then a threadgroup-memory tree reduction
// leaves the row total in thread 0. Threads-per-threadgroup must be a
// power of two in [1, 256] (the host picks it from `cols`); the
// partials array is sized for the 256 maximum. No dequantized matrix
// (or row) is ever materialized: every weight is dequantized in a
// register and consumed immediately.
//
// Exactness: per-element values match the CPU dequantizers up to the
// usual Metal FMA contraction, and the dot-product summation order
// (per-thread partials, then a tree reduction) differs from a serial
// CPU loop, so results are compared with a scaled tolerance, never
// bit equality.

#include <metal_stdlib>

using namespace metal;

#define M1ENGINE_DEQUANT_IMPL_ONLY 1
#include "dequant.metal"
#undef M1ENGINE_DEQUANT_IMPL_ONLY

struct M1GemvParams {
    uint type_id;               // QuantType enum value (generic kernel)
    uint rows;                  // total rows of the matrix
    uint cols;                  // elements per row (x.size())
    uint row_offset;            // first row of this dispatch's range
    uint row_end;               // one past this dispatch's last row
    uint rows_per_threadgroup;  // rows handled by one threadgroup
    uint block_elems;           // values per block for the type
    uint block_bytes;           // bytes per block for the type
    uint row_stride_bytes;      // effective stride (host-resolved)
};

// The body lives in a macro rather than a helper function because
// threadgroup storage and barriers are only available in kernel
// scope; each entry point below is its own kernel with the reduction
// buffer declared directly.
#define M1ENGINE_GEMV_KERNEL(name, type_id)                                \
    kernel void name(device const uchar* mat [[buffer(0)]],                \
                     device const float* x [[buffer(1)]],                  \
                     device float* y [[buffer(2)]],                        \
                     constant M1GemvParams& params [[buffer(3)]],          \
                     uint tg_id [[threadgroup_position_in_grid]],          \
                     uint lid [[thread_position_in_threadgroup]],          \
                     uint tg_size [[threads_per_threadgroup]]) {           \
        threadgroup float partials[256];                                   \
        uint row_base =                                                    \
            params.row_offset + tg_id * params.rows_per_threadgroup;       \
        for (uint r = 0; r < params.rows_per_threadgroup; ++r) {            \
            uint row = row_base + r;                                       \
            if (row >= params.row_end) {                                   \
                break;                                                     \
            }                                                              \
            const device uchar* row_ptr =                                  \
                mat + ulong(row) * ulong(params.row_stride_bytes);         \
            float acc = 0.0f;                                              \
            for (uint col = lid; col < params.cols; col += tg_size) {      \
                uint block = col / params.block_elems;                     \
                uint elem = col % params.block_elems;                      \
                float w = m1engine_dequantize_elem(                        \
                    row_ptr + block * params.block_bytes, type_id, elem);  \
                acc += w * x[col];                                         \
            }                                                              \
            partials[lid] = acc;                                           \
            threadgroup_barrier(mem_flags::mem_threadgroup);                          \
            for (uint stride = tg_size >> 1; stride > 0; stride >>= 1) {   \
                if (lid < stride) {                                        \
                    partials[lid] += partials[lid + stride];               \
                }                                                          \
                threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            }                                                              \
            if (lid == 0) {                                                \
                y[row] = partials[0];                                      \
            }                                                              \
            threadgroup_barrier(mem_flags::mem_threadgroup);                          \
        }                                                                  \
    }

M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq2_xxs, 1)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq2_xs, 2)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq2_s, 3)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq3_s, 4)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq4_xs, 5)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_iq4_nl, 6)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_q4_k, 7)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_q5_k, 8)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_q6_k, 9)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_q8_0, 10)
M1ENGINE_GEMV_KERNEL(m1engine_gemv_bf16, 11)
M1ENGINE_GEMV_KERNEL(m1engine_gemv, params.type_id)

#undef M1ENGINE_GEMV_KERNEL
