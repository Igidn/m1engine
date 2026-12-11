#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "m1engine/compute/gemv.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/moe/expert_cache.hpp"

namespace m1engine {

class MetalContext;

// ---------------------------------------------------------------------------
// Fused quantized MoE forward.
//
// For one token and a set of active experts:
//
//     y = sum_i what_i * down_i(silu(gate_i * x) * (up_i * x))
//
// where the caller supplies precomputed router weights `w_i` and the
// forward renormalizes them to sum 1 (what_i = w_i / sum_j w_j; see
// normalize_router_weights). `x` has `hidden_size` elements and `y`
// receives `hidden_size` elements. Each expert's gate and up slices are
// intermediate_size x hidden_size and its down slice is hidden_size x
// intermediate_size, row-major; the three slices of one expert routinely
// carry different quant types, and every slice may carry its own.
//
// The computation is fused: gate/up dot products, the SiLU activation,
// and the down projection run in one kernel dispatch per expert, and the
// intermediate activations live only in one bounded threadgroup tile
// (kMoeIntermediateTile floats, plus one 256-float reduction scratch array
// in the same threadgroup). No activation buffer is allocated in device
// or host memory at any size: there is no per-token scratch budget to
// size, and nothing between the gate/up projections and `y` is ever
// materialized outside registers/threadgroup memory.
//
// All entry points are synchronous: they encode one command batch,
// submit it, and wait for completion before returning, so `y` (a host
// span) holds its final values when the call returns Ok. A MoE object
// is used from a single thread (the graph thread); it is not
// thread-safe. A missing/unresident expert is reported through the
// returned Status (a null slice is InvalidArgument) so the caller can
// prefetch the expert and retry; nothing is encoded in that case.
//
// Validation order and error precedence (nothing is written to `y` and
// no command buffer is encoded when validation fails), for both the
// single-token and batch entry points (the batch validates every token
// before encoding anything):
//   1. unsupported quant type in any gate/up/down slice (checked with
//      quant_is_supported) -> Unsupported, before anything else
//   2. router problems: empty expert list, expert/weight count
//      mismatch, a negative or non-finite router weight, a zero (or
//      non-finite) weight sum, or a duplicate expert id among views
//      that carry one -> InvalidArgument. Duplicate ids are rejected:
//      a top-k selection names each expert at most once, so a repeated
//      id is a caller bug rather than two contributions to accumulate.
//      Views without an expert id are not de-duplicated.
//   3. shape problems: config dimensions are zero at create; a slice
//      with zero rows/cols, dimensions not matching the config, cols
//      not a multiple of the slice type's block value count, a
//      row_stride smaller than one packed row, host `bytes` smaller
//      than the slice extent, or a missing expert slice (null `data`
//      and null native buffer); or `x`/`y` span sizes not matching the
//      config -> InvalidArgument
//   4. a native-buffer slice whose extent runs past the end of its
//      buffer, or whose `data` disagrees with the native offset ->
//      InvalidArgument (resolved before encoding, like shapes)
// ---------------------------------------------------------------------------

// Intermediate neurons processed by one threadgroup tile in the fused
// kernel. The tile (and the whole activation footprint) is bounded by
// this constant regardless of the layer's intermediate size.
inline constexpr std::uint32_t kMoeIntermediateTile = 32;

// Threads per threadgroup in the fused kernel: kMoeIntermediateTile
// neurons, each dot product split across 8 threads.
inline constexpr std::uint32_t kMoeThreadsPerThreadgroup = 256;

// One expert's three quantized slices. `gate` and `up` are
// intermediate_size x hidden_size; `down` is hidden_size x
// intermediate_size. Each slice follows the MatrixView contract in
// gemv.hpp (host bytes wrapped without copying when possible, or a
// native MTLBuffer plus offset read in place).
struct ExpertWeightView {
    MatrixView gate;
    MatrixView up;
    MatrixView down;
    // Optional identity used to reject duplicate experts within one
    // token's expert list. Set through the ExpertSlotView helper (or
    // by hand); views that leave has_expert_id false are never
    // de-duplicated.
    expert_id expert = 0;
    bool has_expert_id = false;
};

// Builds an ExpertWeightView from one resident expert slot: gate/up/down
// slices are taken at the slot's per-slice offsets with the slot's
// per-slice quants and byte counts, sized hidden_size columns by
// intermediate_size rows for gate/up and the transpose for down. The
// returned view borrows the slot's bytes and is valid only while a
// matching lease is held. When `buffer_native` is non-null it must be
// the MTLBuffer backing `slot.bytes` (with its data at
// `buffer_offset`), and the slices are encoded in place in that buffer;
// otherwise they are host views over the slot bytes.
//
// Errors: zero hidden/intermediate size, an empty slot, a slice byte
// count too small for the requested dimensions, or a slice offset
// running past the slot bytes -> InvalidArgument; a slice quant that
// quant_is_supported rejects -> Unsupported.
[[nodiscard]] Result<ExpertWeightView> expert_weight_view_from_slot(
    const ExpertSlotView& slot, std::uint32_t hidden_size,
    std::uint32_t intermediate_size, void* buffer_native = nullptr,
    std::uint64_t buffer_offset = 0);

// Renormalizes router weights in place semantics: writes
// out[i] = in[i] / sum(in) to `out` (in and out may alias). Validation,
// in order: size mismatch or empty -> InvalidArgument; a negative or
// non-finite entry -> InvalidArgument; a zero or non-finite sum ->
// InvalidArgument. On any error nothing is written to `out`.
[[nodiscard]] Status normalize_router_weights(std::span<const float> in,
                                              std::span<float> out);

// Layer dimensions the MoE object was created for. Zero hidden or
// intermediate size is rejected at create with InvalidArgument.
struct MoEConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
};

struct MoEStats {
    std::uint64_t forward_calls = 0;
    std::uint64_t batch_calls = 0;
    // Command batches submitted and awaited successfully.
    std::uint64_t command_batches = 0;
    // Kernel dispatches encoded (one per expert per token).
    std::uint64_t dispatches = 0;
    // Bytes copied into temporary Metal buffers because zero-copy
    // wrapping was unavailable (inputs in, outputs back out).
    std::uint64_t bytes_copied_in = 0;
    std::uint64_t bytes_copied_out = 0;
};

// One token of a moe_forward_batch call: its active experts, their
// (unnormalized) router weights, and its hidden_size input vector.
struct MoETokenInput {
    std::span<const ExpertWeightView> experts;
    std::span<const float> router_weights;
    std::span<const float> x;
};

class MoE {
public:
    // Resolves the fused MoE kernel pipeline against the context's
    // library up front; a missing kernel fails here rather than at
    // first use. `context` is borrowed and must outlive the MoE.
    // Zero config dimensions are InvalidArgument.
    [[nodiscard]] static Result<std::unique_ptr<MoE>> create(
        MetalContext& context, MoEConfig config);

    ~MoE();

    MoE(const MoE&) = delete;
    MoE& operator=(const MoE&) = delete;
    MoE(MoE&&) = delete;
    MoE& operator=(MoE&&) = delete;

    // y (hidden_size) = sum_i what_i * down_i(silu(gate_i * x) *
    // (up_i * x)) over the active experts, with what the router
    // weights renormalized to sum 1. Validation follows the order
    // documented at the top of this header.
    [[nodiscard]] Result<void> forward(
        std::span<const ExpertWeightView> experts,
        std::span<const float> router_weights, std::span<const float> x,
        std::span<float> y);

    // Applies forward() to every token in one command batch; `y` is
    // tokens.size() * hidden_size floats, token-major. Every token is
    // validated before anything is encoded, and the result is
    // identical to calling forward() per token. An empty token list
    // is InvalidArgument.
    [[nodiscard]] Result<void> forward_batch(
        std::span<const MoETokenInput> tokens, std::span<float> y);

    [[nodiscard]] MoEStats stats() const;
    [[nodiscard]] MoEConfig config() const noexcept;

private:
    MoE();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Free-function forms of MoE::forward / MoE::forward_batch.
[[nodiscard]] Result<void> moe_forward(
    MoE& moe, std::span<const ExpertWeightView> experts,
    std::span<const float> router_weights, std::span<const float> x,
    std::span<float> y);

[[nodiscard]] Result<void> moe_forward_batch(
    MoE& moe, std::span<const MoETokenInput> tokens, std::span<float> y);

}  // namespace m1engine
