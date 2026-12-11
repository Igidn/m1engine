// Hyper-connection collapse and LM-head dispatch.
//
// The head is composed, not fused: collapse_hc runs the
// m1engine_collapse_hc kernel over the 4 residual streams, and lm_head
// runs the existing tiled quantized GEMV over the collapsed vector.
// That composition is what keeps the 248,320 x 2,048 Q5_K head (about
// 350 MB of packed blocks) from ever being materialized as floats:
// the GEMV kernels dequantize in registers, and tiling only partitions
// dispatches. The sole vocab-sized allocation anywhere here is the
// logits output itself (about 1 MB at full vocab) or, in the top-k
// convenience entry points, an equally sized caller/callee scratch of
// the same shape.
//
// Buffer strategy mirrors the GEMV dispatch: host spans are wrapped
// zero-copy where possible and copied through a shared buffer
// otherwise; everything is synchronous (submit + wait before return).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/compute/lmhead.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "m1engine/metal/context.hpp"

namespace m1engine {
namespace {

// Must match M1CollapseParams in the collapse kernel source exactly.
struct KernelParams {
    std::uint32_t hidden;
    std::uint32_t stride;
};
static_assert(sizeof(KernelParams) == 8);

constexpr const char* kCollapseKernel = "m1engine_collapse_hc";
constexpr std::uint32_t kCollapseThreads = 256;
// Grid-stride loop: cap the grid so very wide hidden vectors reuse
// threads instead of growing the dispatch without bound.
constexpr std::uint64_t kCollapseMaxGroups = 1024;

[[nodiscard]] bool all_finite(std::span<const float> values) noexcept {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

// Shared head validation, in documented precedence order: unsupported
// quant type first (matching the GEMV dispatch), then config/shape
// problems, then hidden-input finiteness. The caller checks its own
// output span sizes afterwards (still before any dispatch).
[[nodiscard]] Status validate_head(const MatrixView& matrix,
                                   std::span<const float> hidden,
                                   const LMHeadConfig& config) noexcept {
    if (!supported_quant(matrix.type)) {
        return Status::error(StatusCode::Unsupported,
                             "lm_head quant type is not supported");
    }
    if (config.hidden == 0 || config.vocab == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "lm_head config hidden/vocab must be positive");
    }
    if (matrix.rows != config.vocab || matrix.cols != config.hidden) {
        return Status::error(StatusCode::InvalidArgument,
                             "lm_head matrix shape does not match config");
    }
    if (hidden.size() != config.hidden) {
        return Status::error(StatusCode::InvalidArgument,
                             "lm_head hidden size does not match config");
    }
    if (!all_finite(hidden)) {
        return Status::error(StatusCode::InvalidArgument,
                             "lm_head hidden input is not finite");
    }
    return Status::ok();
}

[[nodiscard]] GEMVConfig gemm_config(const LMHeadConfig& config) noexcept {
    GEMVConfig gemv = config.gemv;
    if (config.tile_rows != 0) {
        gemv.tile_rows = config.tile_rows;
    }
    return gemv;
}

[[nodiscard]] Status validate_topk_args(std::size_t vocab, std::size_t k,
                                        std::size_t indices_size,
                                        std::size_t values_size) noexcept {
    if (k == 0 || k > vocab) {
        return Status::error(StatusCode::InvalidArgument,
                             "topk k outside [1, vocab]");
    }
    if (indices_size != k || values_size != k) {
        return Status::error(StatusCode::InvalidArgument,
                             "topk output sizes do not match k");
    }
    return Status::ok();
}

struct WrappedBuffer {
    id<MTLBuffer> buffer = nil;
    bool copied = false;
};

// Same wrapping policy as the GEMV dispatch: zero-copy shared wrap
// first, plain copy fallback (the caller accounts the copy).
[[nodiscard]] bool wrap_input(id<MTLDevice> device, const void* ptr,
                              std::uint64_t bytes, WrappedBuffer& out) {
    if (bytes == 0) {
        out = WrappedBuffer{};
        return true;
    }
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:(void*)ptr
                                                     length:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    if (buffer != nil) {
        out = WrappedBuffer{buffer, false};
        return true;
    }
    buffer = [device newBufferWithBytes:ptr
                                 length:(NSUInteger)bytes
                                options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        return false;
    }
    out = WrappedBuffer{buffer, true};
    return true;
}

[[nodiscard]] bool wrap_output(id<MTLDevice> device, const void* ptr,
                               std::uint64_t bytes, WrappedBuffer& out) {
    if (bytes == 0) {
        out = WrappedBuffer{};
        return true;
    }
    id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:(void*)ptr
                                                     length:(NSUInteger)bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
    if (buffer != nil) {
        out = WrappedBuffer{buffer, false};
        return true;
    }
    buffer = [device newBufferWithLength:(NSUInteger)bytes
                                options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        return false;
    }
    out = WrappedBuffer{buffer, true};
    return true;
}

}  // namespace

Status validate_hyper_connection(const HyperConnection& connection) noexcept {
    if (connection.hidden_dim == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "hyper-connection hidden_dim is zero");
    }
    const std::size_t expected_streams =
        static_cast<std::size_t>(kNumHyperConnectionStreams) *
        static_cast<std::size_t>(connection.hidden_dim);
    if (connection.streams.size() != expected_streams) {
        return Status::error(
            StatusCode::InvalidArgument,
            "hyper-connection streams size is not 4 * hidden_dim");
    }
    if (!connection.weights.empty() &&
        connection.weights.size() != kNumHyperConnectionStreams) {
        return Status::error(StatusCode::InvalidArgument,
                             "hyper-connection weights size is not 0 or 4");
    }
    if (!all_finite(connection.weights)) {
        return Status::error(StatusCode::InvalidArgument,
                             "hyper-connection weights are not finite");
    }
    if (!all_finite(connection.streams)) {
        return Status::error(StatusCode::InvalidArgument,
                             "hyper-connection streams are not finite");
    }
    return Status::ok();
}

Result<void> collapse_hc(MetalContext& context,
                         const HyperConnection& connection,
                         std::span<float> out) {
    if (const Status status = validate_hyper_connection(connection); !status) {
        return Result<void>(status);
    }
    if (out.size() != connection.hidden_dim) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "collapse_hc output size does not match hidden_dim");
    }

    @autoreleasepool {
        auto* device = (__bridge id<MTLDevice>)context.device_native();
        if (device == nil) {
            return Result<void>::error(StatusCode::MetalError,
                                       "collapse_hc has no Metal device");
        }
        auto pipeline = context.pipeline({kCollapseKernel});
        if (!pipeline) {
            return Result<void>::error(pipeline.status());
        }

        float weights[kNumHyperConnectionStreams];
        if (connection.weights.empty()) {
            const float uniform =
                1.0f / static_cast<float>(kNumHyperConnectionStreams);
            for (float& weight : weights) {
                weight = uniform;
            }
        } else {
            std::memcpy(weights, connection.weights.data(),
                        sizeof(weights));
        }
        // Tiny fixed-size buffer: always copy, never wrap the stack.
        id<MTLBuffer> weights_buffer =
            [device newBufferWithBytes:weights
                                length:sizeof(weights)
                               options:MTLResourceStorageModeShared];
        if (weights_buffer == nil) {
            return Result<void>::error(
                StatusCode::OutOfMemory,
                "collapse_hc failed to allocate the weights buffer");
        }

        WrappedBuffer streams_buffer{};
        const std::uint64_t streams_bytes =
            static_cast<std::uint64_t>(connection.streams.size()) *
            sizeof(float);
        if (!wrap_input(device, connection.streams.data(), streams_bytes,
                        streams_buffer)) {
            return Result<void>::error(
                StatusCode::OutOfMemory,
                "collapse_hc failed to allocate the streams buffer");
        }
        WrappedBuffer out_buffer{};
        const std::uint64_t out_bytes =
            static_cast<std::uint64_t>(out.size()) * sizeof(float);
        if (!wrap_output(device, out.data(), out_bytes, out_buffer)) {
            return Result<void>::error(
                StatusCode::OutOfMemory,
                "collapse_hc failed to allocate the output buffer");
        }

        std::uint64_t groups =
            (static_cast<std::uint64_t>(connection.hidden_dim) +
             kCollapseThreads - 1) /
            kCollapseThreads;
        if (groups > kCollapseMaxGroups) {
            groups = kCollapseMaxGroups;
        }
        const KernelParams params{
            connection.hidden_dim,
            static_cast<std::uint32_t>(groups * kCollapseThreads),
        };

        auto batch = context.begin();
        if (!batch) {
            return Result<void>::error(batch.status());
        }
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (encoder == nil) {
            (void)context.submit(*batch);
            (void)context.wait(*batch);
            return Result<void>::error(
                StatusCode::MetalError,
                "collapse_hc failed to create a command encoder");
        }
        [encoder setComputePipelineState:
                      (__bridge id<MTLComputePipelineState>)pipeline->native];
        [encoder setBuffer:streams_buffer.buffer offset:0 atIndex:0];
        [encoder setBuffer:weights_buffer offset:0 atIndex:1];
        [encoder setBuffer:out_buffer.buffer offset:0 atIndex:2];
        [encoder setBytes:&params length:sizeof(params) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kCollapseThreads, 1, 1)];
        [encoder endEncoding];
        encoder = nil;

        if (const Status status = context.submit(*batch); !status) {
            return Result<void>(status);
        }
        if (const Status status = context.wait(*batch); !status) {
            return Result<void>(status);
        }
        if (out_buffer.copied) {
            std::memcpy(out.data(), out_buffer.buffer.contents,
                        static_cast<std::size_t>(out_bytes));
        }
        return Result<void>::ok();
    }
}

Result<void> lm_head(Compute& compute, const MatrixView& matrix,
                     std::span<const float> hidden, std::span<float> logits,
                     const LMHeadConfig& config) {
    if (const Status status = validate_head(matrix, hidden, config); !status) {
        return Result<void>(status);
    }
    if (logits.size() != config.vocab) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head logits size does not match config vocab");
    }
    // Untouched-on-error is inherited: gemv_tiled validates its own
    // inputs (config rules, block alignment, extent) before encoding
    // anything, and lm_head has already validated the rest.
    return compute.gemv_tiled(matrix, hidden, logits, gemm_config(config));
}

Status topk_logits(std::span<const float> logits, std::size_t k,
                   std::span<std::uint32_t> out_indices,
                   std::span<float> out_values) {
    if (logits.empty() ||
        logits.size() >
            static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        return Status::error(StatusCode::InvalidArgument,
                             "topk logits size out of range");
    }
    if (const Status status =
            validate_topk_args(logits.size(), k, out_indices.size(),
                               out_values.size());
        !status) {
        return status;
    }
    if (!all_finite(logits)) {
        return Status::error(StatusCode::InvalidArgument,
                             "topk logits are not finite");
    }

    const std::size_t vocab = logits.size();
    // Deterministic order: descending value, ties by lower id first.
    const auto comes_first = [&logits](std::uint32_t a, std::uint32_t b) {
        const float va = logits[a];
        const float vb = logits[b];
        if (va != vb) {
            return va > vb;
        }
        return a < b;
    };

    std::vector<std::uint32_t> ids;
    try {
        ids.resize(vocab);
    } catch (...) {
        return Status::error(StatusCode::OutOfMemory,
                             "topk failed to allocate the index array");
    }
    std::iota(ids.begin(), ids.end(), std::uint32_t{0});
    if (k < vocab) {
        std::nth_element(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k),
                         ids.end(), comes_first);
    }
    std::sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k),
              comes_first);

    for (std::size_t i = 0; i < k; ++i) {
        out_indices[i] = ids[i];
        out_values[i] = logits[ids[i]];
    }
    return Status::ok();
}

Result<void> lm_head_topk_with_scratch(Compute& compute,
                                       const MatrixView& matrix,
                                       std::span<const float> hidden,
                                       std::span<float> logits_scratch,
                                       std::size_t k,
                                       std::span<std::uint32_t> out_indices,
                                       std::span<float> out_values,
                                       const LMHeadConfig& config) {
    if (const Status status = validate_head(matrix, hidden, config); !status) {
        return Result<void>(status);
    }
    if (logits_scratch.size() != config.vocab) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head_topk logits scratch size does not match config vocab");
    }
    if (const Status status =
            validate_topk_args(config.vocab, k, out_indices.size(),
                               out_values.size());
        !status) {
        return Result<void>(status);
    }
    if (const Result<void> result =
            lm_head(compute, matrix, hidden, logits_scratch, config);
        !result.is_ok()) {
        return result;
    }
    return Result<void>(
        topk_logits(logits_scratch, k, out_indices, out_values));
}

Result<void> lm_head_topk(Compute& compute, const MatrixView& matrix,
                          std::span<const float> hidden, std::size_t k,
                          std::span<std::uint32_t> out_indices,
                          std::span<float> out_values,
                          const LMHeadConfig& config) {
    if (const Status status = validate_head(matrix, hidden, config); !status) {
        return Result<void>(status);
    }
    if (const Status status =
            validate_topk_args(config.vocab, k, out_indices.size(),
                               out_values.size());
        !status) {
        return Result<void>(status);
    }
    std::vector<float> logits;
    try {
        logits.assign(config.vocab, 0.0f);
    } catch (...) {
        return Result<void>::error(
            StatusCode::OutOfMemory,
            "lm_head_topk failed to allocate the logits scratch");
    }
    return lm_head_topk_with_scratch(compute, matrix, hidden, logits, k,
                                     out_indices, out_values, config);
}

Result<void> lm_head_from_hc(MetalContext& context, Compute& compute,
                             const HyperConnection& connection,
                             const MatrixView& matrix,
                             std::span<float> collapsed,
                             std::span<float> logits,
                             const LMHeadConfig& config) {
    // Unsupported quant outranks every InvalidArgument below, matching
    // lm_head precedence; everything is validated before collapsing so
    // `logits` stays untouched on any error.
    if (!supported_quant(matrix.type)) {
        return Result<void>::error(StatusCode::Unsupported,
                                   "lm_head quant type is not supported");
    }
    if (const Status status = validate_hyper_connection(connection); !status) {
        return Result<void>(status);
    }
    if (config.hidden == 0 || config.vocab == 0) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head config hidden/vocab must be positive");
    }
    if (connection.hidden_dim != config.hidden ||
        collapsed.size() != config.hidden ||
        matrix.rows != config.vocab || matrix.cols != config.hidden) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head_from_hc shapes do not match config");
    }
    if (logits.size() != config.vocab) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head_from_hc logits size does not match config vocab");
    }
    if (const Result<void> result = collapse_hc(context, connection, collapsed);
        !result.is_ok()) {
        return result;
    }
    return lm_head(compute, matrix, collapsed, logits, config);
}

Result<void> lm_head_from_hc_topk(MetalContext& context, Compute& compute,
                                  const HyperConnection& connection,
                                  const MatrixView& matrix,
                                  std::span<float> collapsed, std::size_t k,
                                  std::span<std::uint32_t> out_indices,
                                  std::span<float> out_values,
                                  const LMHeadConfig& config) {
    if (!supported_quant(matrix.type)) {
        return Result<void>::error(StatusCode::Unsupported,
                                   "lm_head quant type is not supported");
    }
    if (const Status status = validate_hyper_connection(connection); !status) {
        return Result<void>(status);
    }
    if (config.hidden == 0 || config.vocab == 0) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head config hidden/vocab must be positive");
    }
    if (connection.hidden_dim != config.hidden ||
        collapsed.size() != config.hidden ||
        matrix.rows != config.vocab || matrix.cols != config.hidden) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "lm_head_from_hc_topk shapes do not match config");
    }
    if (const Status status =
            validate_topk_args(config.vocab, k, out_indices.size(),
                               out_values.size());
        !status) {
        return Result<void>(status);
    }
    if (const Result<void> result = collapse_hc(context, connection, collapsed);
        !result.is_ok()) {
        return result;
    }
    return lm_head_topk(compute, matrix, collapsed, k, out_indices, out_values,
                        config);
}

}  // namespace m1engine
