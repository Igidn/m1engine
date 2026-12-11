// Fused quantized MoE block: y += w * down(silu(gate * x) * (up * x)).
//
// One dispatch covers one expert for one token; the host zeroes y first
// and each dispatch accumulates its weighted contribution with atomic
// adds. The per-element dequantizers are the ones from dequant.metal,
// included here with its entry kernel suppressed (see the guard note
// there), so the arithmetic matches the standalone dequantizer and the
// CPU reference per element.
//
// Buffers:
//   buffer(0): gate matrix bytes (intermediate x hidden)
//   buffer(1): up matrix bytes (intermediate x hidden)
//   buffer(2): down matrix bytes (hidden x intermediate)
//   buffer(3): x, `hidden` floats for this token (host-set offset)
//   buffer(4): y, `hidden` floats for this token (host-set offset)
//   buffer(5): constant M1MoeParams (below)
//
// Parallelization: one threadgroup handles one tile of
// kMoeIntermediateTile (32) intermediate neurons for one expert. The
// threadgroup has 256 threads: a subgroup of 8 threads per neuron
// computes that neuron's gate and up dot products (splitting the hidden
// dimension 8 ways, then a threadgroup-memory reduction), the subgroup
// leader applies silu(gate) * up into a 32-float threadgroup tile, and
// after a barrier every thread accumulates a strided subset of output
// rows over the tile, atomic-adding w * partial into y. The tile is the
// only activation storage: no intermediate activation ever reaches
// device memory beyond the threadgroup, at any intermediate size.
//
// Type ids are the QuantType enum values and dispatch through
// m1engine_dequantize_elem at runtime, so one kernel serves every
// per-slice quant combination. SiLU is the exact logistic form
// g / (1 + exp(-g)).
//
// Exactness: per-element values match the CPU dequantizers up to the
// usual Metal FMA contraction, and summation order differs from a
// serial CPU loop (8-way subgroup partials, tile-ordered down sums,
// atomic accumulation of experts/tiles), so results are compared with
// a scaled tolerance, never bit equality.

#include <metal_stdlib>

using namespace metal;

#define M1ENGINE_DEQUANT_IMPL_ONLY 1
#include "dequant.metal"
#undef M1ENGINE_DEQUANT_IMPL_ONLY

struct M1MoeParams {
    uint hidden;              // x size, down rows
    uint intermediate;        // gate/up rows, down cols
    uint gate_type;           // QuantType enum value
    uint up_type;
    uint down_type;
    uint gate_block_elems;
    uint gate_block_bytes;
    uint gate_stride_bytes;   // effective stride (host-resolved)
    uint up_block_elems;
    uint up_block_bytes;
    uint up_stride_bytes;
    uint down_block_elems;
    uint down_block_bytes;
    uint down_stride_bytes;
    uint tile_start;          // first neuron of this dispatch's tile range
    uint tile_size;           // neurons per tile (kMoeIntermediateTile)
    float weight;             // renormalized router weight for the expert
};

constant uint kTileNeurons = 32;
constant uint kThreadsPerNeuron = 8;

inline float m1e_silu(float g) {
    return g / (1.0f + metal::exp(-g));
}

kernel void m1engine_moe_fused(device const uchar* gate [[buffer(0)]],
                               device const uchar* up [[buffer(1)]],
                               device const uchar* down [[buffer(2)]],
                               device const float* x [[buffer(3)]],
                               device atomic_float* y [[buffer(4)]],
                               constant M1MoeParams& params [[buffer(5)]],
                               uint tg_id [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]],
                               uint tg_size [[threads_per_threadgroup]]) {
    threadgroup float partials[256];
    threadgroup float tile[kTileNeurons];

    uint tile_base = params.tile_start + tg_id * params.tile_size;
    uint tile_count = 0;
    if (tile_base < params.intermediate) {
        tile_count = min(params.tile_size, params.intermediate - tile_base);
    }
    uint neuron_local = lid / kThreadsPerNeuron;
    uint lane = lid % kThreadsPerNeuron;

    // Gate and up dot products for this threadgroup's neurons. Threads
    // past the last neuron accumulate zero; every thread executes the
    // reduction barriers unconditionally.
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    if (neuron_local < tile_count) {
        uint neuron = tile_base + neuron_local;
        const device uchar* gate_row =
            gate + ulong(neuron) * ulong(params.gate_stride_bytes);
        const device uchar* up_row =
            up + ulong(neuron) * ulong(params.up_stride_bytes);
        for (uint col = lane; col < params.hidden; col += kThreadsPerNeuron) {
            uint gate_block = col / params.gate_block_elems;
            uint gate_elem = col % params.gate_block_elems;
            gate_acc += m1engine_dequantize_elem(
                            gate_row + gate_block * params.gate_block_bytes,
                            params.gate_type, gate_elem) *
                        x[col];
            uint up_block = col / params.up_block_elems;
            uint up_elem = col % params.up_block_elems;
            up_acc += m1engine_dequantize_elem(
                          up_row + up_block * params.up_block_bytes,
                          params.up_type, up_elem) *
                      x[col];
        }
    }
    // Reduce each subgroup of 8 (power-of-two tree in threadgroup
    // memory, confined to the subgroup's own slots).
    partials[lid] = gate_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = kThreadsPerNeuron >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partials[lid] += partials[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float gate_val = partials[lid];
    partials[lid] = up_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = kThreadsPerNeuron >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partials[lid] += partials[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float up_val = partials[lid];
    if (lane == 0 && neuron_local < kTileNeurons) {
        tile[neuron_local] =
            neuron_local < tile_count ? m1e_silu(gate_val) * up_val : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Down projection over the tile: each thread owns a strided subset
    // of output rows and atomic-adds its weighted partial sum.
    for (uint row = lid; row < params.hidden; row += tg_size) {
        const device uchar* down_row =
            down + ulong(row) * ulong(params.down_stride_bytes);
        float acc = 0.0f;
        for (uint j = 0; j < tile_count; ++j) {
            uint col = tile_base + j;
            uint block = col / params.down_block_elems;
            uint elem = col % params.down_block_elems;
            acc += m1engine_dequantize_elem(
                       down_row + block * params.down_block_bytes,
                       params.down_type, elem) *
                   tile[j];
        }
        atomic_fetch_add_explicit(&y[row], params.weight * acc,
                                  memory_order_relaxed);
    }
}
