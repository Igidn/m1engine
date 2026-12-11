#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "m1engine/compute/gemv.hpp"
#include "m1engine/core/status.hpp"

namespace m1engine {

// ---------------------------------------------------------------------------
// HyperConnection collapse and the LM head.
//
// Composition (deliberate): the head runs as two stages, with no fused
// mega-kernel and no intermediate matrix at any size.
//   1. collapse_hc: a small Metal kernel (m1engine_collapse_hc) reduces
//      the 4 hyper-connection residual streams to one hidden vector.
//   2. lm_head: the quantized tiled GEMV (Compute::gemv_tiled) applied to
//      that vector. The shipped head matrix is Q5_K at 248,320 x 2,048
//      (about 350 MB of packed blocks); it is dequantized on the fly in
//      registers by the GEMV kernels and never materialized as floats.
//      The only vocab-sized buffer involved is the caller's logits span
//      (248,320 floats, about 1 MB at full size), which is the required
//      output, not an intermediate. lm_head also accepts any other
//      quant type supported by the GEMV dispatch: the type used is
//      whatever the MatrixView carries, Q5_K being the shipped geometry.
//
// All Metal entry points are synchronous (they submit and wait before
// returning) and are used from a single thread. Validation happens
// before any dispatch is encoded: on error nothing is written to the
// caller's output spans.
//
// Error precedence for lm_head / lm_head_topk (matching the GEMV
// dispatch): unsupported quant type first (Unsupported), then config
// and shape problems, then input finiteness (InvalidArgument).
// ---------------------------------------------------------------------------

// Number of residual streams in a hyper-connection group.
inline constexpr std::uint32_t kNumHyperConnectionStreams = 4;
// Shipped hidden width and vocabulary size.
inline constexpr std::uint32_t kLMHeadHiddenDim = 2048;
inline constexpr std::uint32_t kLMHeadVocab = 248320;

// View over the 4 hyper-connection residual streams for one token.
//
// Ordering contract: `streams` is stream-major, stream 0 first, with
// `hidden_dim` floats per stream, so stream i occupies
// streams[i*hidden_dim .. (i+1)*hidden_dim) and streams.size() must be
// exactly 4*hidden_dim. `weights` holds one mix coefficient per stream
// (stream 0 first); an empty span means uniform weights of 1/4 each.
// Negative weights are allowed: they are ordinary mix coefficients,
// not probabilities, so no sign or sum constraint is imposed; every
// weight must merely be finite.
struct HyperConnection {
    std::span<const float> streams;
    std::uint32_t hidden_dim = kLMHeadHiddenDim;
    std::span<const float> weights;
};

// LM-head configuration. `hidden` and `vocab` describe the shipped
// geometry by default but may be reduced for smaller heads/tests; the
// matrix view and the spans must match them exactly. `gemv` is
// forwarded to Compute::gemv_tiled; a non-zero `tile_rows` overrides
// gemv.tile_rows (0 leaves the GEMV default in effect).
struct LMHeadConfig {
    std::uint32_t hidden = kLMHeadHiddenDim;
    std::uint32_t vocab = kLMHeadVocab;
    std::uint32_t tile_rows = 0;
    GEMVConfig gemv{};
};

// Collapses the 4 streams to one hidden vector:
//   out[d] = sum_i w_i * stream_i[d],  d in [0, hidden_dim).
// Runs the m1engine_collapse_hc kernel (one thread per element,
// grid-stride; no intermediate buffer of any kind).
//
// Validation (before any dispatch; `out` untouched on error):
// hidden_dim > 0, streams.size() == 4*hidden_dim, out.size() ==
// hidden_dim, weights.size() is 0 (uniform 1/4) or exactly 4, and every
// stream value and weight is finite; violations are InvalidArgument.
// A missing collapse kernel reports Unsupported.
[[nodiscard]] Result<void> collapse_hc(MetalContext& context,
                                       const HyperConnection& connection,
                                       std::span<float> out);

// Pure host validation of a HyperConnection view (sizes and finiteness
// of streams and weights), without dispatching. Exposed so composite
// entry points and tests can pre-validate before any work is done.
[[nodiscard]] Status validate_hyper_connection(
    const HyperConnection& connection) noexcept;

// logits[vocab] = head_matrix * hidden[hidden] via the tiled GEMV.
//
// Validation (before any dispatch; `logits` untouched on error):
//   1. unsupported matrix quant type        -> Unsupported
//   2. config.hidden == 0 or config.vocab == 0,
//      matrix.rows != config.vocab, matrix.cols != config.hidden,
//      hidden.size() != config.hidden, logits.size() != config.vocab
//                                           -> InvalidArgument
//   3. any non-finite value in `hidden`     -> InvalidArgument
// Remaining GEMV-level problems (block alignment, extent, GEMVConfig
// rules) are reported by gemv_tiled with its own precedence, still
// before `logits` is written. No dequantized intermediate is allocated
// at any vocab: tiling only partitions dispatches.
[[nodiscard]] Result<void> lm_head(Compute& compute,
                                   const MatrixView& matrix,
                                   std::span<const float> hidden,
                                   std::span<float> logits,
                                   const LMHeadConfig& config = {});

// Selects the k highest logits on the host. Ordering is deterministic:
// descending value, ties broken by LOWER token id first.
// k must be in [1, logits.size()] and both output spans must have size
// k; any non-finite logit is InvalidArgument. On error nothing is
// written to the outputs. Runs in O(vocab + k log k): ids are
// partitioned with nth_element and only the selected k are sorted.
[[nodiscard]] Status topk_logits(std::span<const float> logits, std::size_t k,
                                 std::span<std::uint32_t> out_indices,
                                 std::span<float> out_values);

// lm_head followed by topk_logits. The logits land in a scratch buffer
// of vocab floats owned by this call (about 1 MB at full vocab; the
// required head output size, never a dequantized matrix). k and the
// output spans are validated before any dispatch, so on error neither
// output span is written.
[[nodiscard]] Result<void> lm_head_topk(
    Compute& compute, const MatrixView& matrix,
    std::span<const float> hidden, std::size_t k,
    std::span<std::uint32_t> out_indices, std::span<float> out_values,
    const LMHeadConfig& config = {});

// Same as lm_head_topk but the caller supplies the vocab-float logits
// scratch span (allocation-free). Its size must equal config.vocab.
[[nodiscard]] Result<void> lm_head_topk_with_scratch(
    Compute& compute, const MatrixView& matrix,
    std::span<const float> hidden, std::span<float> logits_scratch,
    std::size_t k, std::span<std::uint32_t> out_indices,
    std::span<float> out_values, const LMHeadConfig& config = {});

// Convenience composition: collapse_hc then lm_head. `collapsed` is
// caller-provided scratch of size connection.hidden_dim (also the
// size config.hidden must have); it is written by the collapse stage
// once validation has passed. `logits` is untouched on error: all
// validation (hyper-connection, matrix quant type and shapes, config)
// happens before the collapse dispatch, and lm_head re-validates the
// collapsed vector before writing any logit.
[[nodiscard]] Result<void> lm_head_from_hc(
    MetalContext& context, Compute& compute,
    const HyperConnection& connection, const MatrixView& matrix,
    std::span<float> collapsed, std::span<float> logits,
    const LMHeadConfig& config = {});

// Convenience composition: collapse_hc then lm_head_topk (the logits
// scratch for the head stage is owned by this call; see lm_head_topk).
// k and the output spans are validated before the collapse dispatch,
// so on error neither output span is written.
[[nodiscard]] Result<void> lm_head_from_hc_topk(
    MetalContext& context, Compute& compute,
    const HyperConnection& connection, const MatrixView& matrix,
    std::span<float> collapsed, std::size_t k,
    std::span<std::uint32_t> out_indices, std::span<float> out_values,
    const LMHeadConfig& config = {});

}  // namespace m1engine
