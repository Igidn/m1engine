// Host-side fused MoE dispatch: validation, buffer wrapping, and one
// command batch per call (every token and expert encoded into it).
//
// Buffer strategy mirrors the GEMV dispatch: host spans and host
// matrix bytes are wrapped in shared Metal buffers with
// newBufferWithBytesNoCopy whenever that succeeds, with a plain copy
// into a fresh shared buffer as the fallback (counted in the stats).
// A slice carrying a native MTLBuffer* is encoded in place at its
// offset and never copied. There is no activation buffer anywhere:
// the kernel keeps activations in one bounded threadgroup tile and
// accumulates into the (host-zeroed on device) output buffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/moe/moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "m1engine/metal/context.hpp"
#include "m1engine/quant/blocks.hpp"

namespace m1engine {
namespace {

constexpr const char* kKernelName = "m1engine_moe_fused";

// Must match M1MoeParams in the MoE kernel source exactly.
struct KernelParams {
    std::uint32_t hidden;
    std::uint32_t intermediate;
    std::uint32_t gate_type;
    std::uint32_t up_type;
    std::uint32_t down_type;
    std::uint32_t gate_block_elems;
    std::uint32_t gate_block_bytes;
    std::uint32_t gate_stride_bytes;
    std::uint32_t up_block_elems;
    std::uint32_t up_block_bytes;
    std::uint32_t up_stride_bytes;
    std::uint32_t down_block_elems;
    std::uint32_t down_block_bytes;
    std::uint32_t down_stride_bytes;
    std::uint32_t tile_start;
    std::uint32_t tile_size;
    float weight;
};
static_assert(sizeof(KernelParams) == 68);

struct PreparedSlice {
    std::uint32_t packed_row_bytes = 0;
    std::uint32_t stride_bytes = 0;
    std::uint64_t needed_bytes = 0;
};

struct PreparedExpert {
    PreparedSlice gate;
    PreparedSlice up;
    PreparedSlice down;
};

struct PreparedToken {
    const MoETokenInput* token = nullptr;
    std::vector<float> normalized;
    std::vector<PreparedExpert> experts;
};

// Shape validation for one slice; the unsupported-type check has
// already happened in the caller, so this only reports InvalidArgument.
[[nodiscard]] Status prepare_slice(const MatrixView& matrix,
                                   std::uint32_t expected_rows,
                                   std::uint32_t expected_cols,
                                   PreparedSlice& out) {
    const BlockLayout layout = block_layout(matrix.type);
    if (matrix.rows != expected_rows || matrix.cols != expected_cols) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe slice dimensions do not match the config");
    }
    if (matrix.cols % layout.values != 0) {
        return Status::error(
            StatusCode::InvalidArgument,
            "moe slice cols is not a whole number of blocks");
    }
    const std::uint64_t blocks_per_row = matrix.cols / layout.values;
    const std::uint64_t packed_row =
        blocks_per_row * static_cast<std::uint64_t>(layout.bytes);
    if (packed_row > 0xffffffffull) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe packed row size overflows");
    }
    out.packed_row_bytes = static_cast<std::uint32_t>(packed_row);
    if (matrix.row_stride != 0 && matrix.row_stride < out.packed_row_bytes) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe row_stride is smaller than a packed row");
    }
    out.stride_bytes =
        matrix.row_stride != 0 ? matrix.row_stride : out.packed_row_bytes;
    out.needed_bytes =
        static_cast<std::uint64_t>(matrix.rows - 1) * out.stride_bytes +
        out.packed_row_bytes;
    if (matrix.buffer_native == nullptr && matrix.bytes < out.needed_bytes) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe slice bytes smaller than its extent");
    }
    if (matrix.data == nullptr && matrix.buffer_native == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe expert slice is missing");
    }
    return Status::ok();
}

struct WrappedBuffer {
    id<MTLBuffer> buffer = nil;
    bool copied = false;
};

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

struct SliceBuffer {
    id<MTLBuffer> buffer = nil;
    std::uint64_t offset = 0;
};

struct ExpertBuffers {
    SliceBuffer gate;
    SliceBuffer up;
    SliceBuffer down;
};

struct MoeData {
    MetalContext* context = nullptr;
    PipelineHandle pipeline{};
    MoEConfig config{};
    MoEStats stats{};
};

enum class CallKind { Forward, Batch };

[[nodiscard]] Status execute(MoeData& data,
                             std::span<const MoETokenInput> tokens,
                             std::span<float> y, CallKind kind) {
    @autoreleasepool {
        const std::uint32_t hidden = data.config.hidden_size;
        const std::uint32_t intermediate = data.config.intermediate_size;

        // 1. Unsupported slice quants, before anything is touched.
        for (const MoETokenInput& token : tokens) {
            for (const ExpertWeightView& expert : token.experts) {
                if (!quant_is_supported(expert.gate.type) ||
                    !quant_is_supported(expert.up.type) ||
                    !quant_is_supported(expert.down.type)) {
                    return Status::error(StatusCode::Unsupported,
                                         "moe slice quant type is not supported");
                }
            }
        }
        if (tokens.empty()) {
            return Status::error(StatusCode::InvalidArgument,
                                 "moe token list is empty");
        }

        std::vector<PreparedToken> prepared;
        prepared.reserve(tokens.size());

        // 2. Router weights and 3. shapes, per token.
        for (const MoETokenInput& token : tokens) {
            PreparedToken prep{};
            prep.token = &token;
            if (token.experts.empty()) {
                return Status::error(StatusCode::InvalidArgument,
                                     "moe expert list is empty");
            }
            if (token.router_weights.size() != token.experts.size()) {
                return Status::error(StatusCode::InvalidArgument,
                                     "moe router weight count does not match experts");
            }
            prep.normalized.resize(token.router_weights.size());
            if (const Status status = normalize_router_weights(
                    token.router_weights, prep.normalized);
                !status) {
                return status;
            }
            for (std::size_t i = 0; i < token.experts.size(); ++i) {
                if (!token.experts[i].has_expert_id) {
                    continue;
                }
                for (std::size_t j = i + 1; j < token.experts.size(); ++j) {
                    if (token.experts[j].has_expert_id &&
                        token.experts[j].expert == token.experts[i].expert) {
                        return Status::error(StatusCode::InvalidArgument,
                                             "moe duplicate expert id");
                    }
                }
            }
            if (token.x.size() != hidden) {
                return Status::error(StatusCode::InvalidArgument,
                                     "moe x size does not match hidden size");
            }
            prep.experts.reserve(token.experts.size());
            for (const ExpertWeightView& expert : token.experts) {
                PreparedExpert slice_prep{};
                if (const Status status = prepare_slice(
                        expert.gate, intermediate, hidden, slice_prep.gate);
                    !status) {
                    return status;
                }
                if (const Status status = prepare_slice(
                        expert.up, intermediate, hidden, slice_prep.up);
                    !status) {
                    return status;
                }
                if (const Status status = prepare_slice(
                        expert.down, hidden, intermediate, slice_prep.down);
                    !status) {
                    return status;
                }
                prep.experts.push_back(slice_prep);
            }
            prepared.push_back(std::move(prep));
        }
        if (y.size() != tokens.size() * static_cast<std::size_t>(hidden)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "moe y size does not match the token count");
        }

        auto* device = (__bridge id<MTLDevice>)data.context->device_native();
        if (device == nil) {
            return Status::error(StatusCode::MetalError,
                                 "moe has no Metal device");
        }
        if (!data.pipeline.native) {
            return Status::error(StatusCode::Unsupported,
                                 "moe kernel is not available");
        }

        // Wrap one input buffer per token and one output buffer for
        // the whole call; slices get one wrapped (or native) buffer
        // each. Native extents are validated here, still before any
        // encoding.
        std::vector<WrappedBuffer> x_buffers;
        x_buffers.reserve(tokens.size());
        const std::uint64_t x_bytes =
            static_cast<std::uint64_t>(hidden) * sizeof(float);
        for (const MoETokenInput& token : tokens) {
            WrappedBuffer wrapped{};
            if (!wrap_input(device, token.x.data(), x_bytes, wrapped)) {
                return Status::error(StatusCode::OutOfMemory,
                                     "moe failed to allocate an input buffer");
            }
            if (wrapped.copied) {
                data.stats.bytes_copied_in += x_bytes;
            }
            x_buffers.push_back(wrapped);
        }

        WrappedBuffer y_buffer{};
        const std::uint64_t y_bytes =
            static_cast<std::uint64_t>(y.size()) * sizeof(float);
        if (!wrap_output(device, y.data(), y_bytes, y_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "moe failed to allocate the output buffer");
        }

        std::vector<std::vector<ExpertBuffers>> expert_buffers(
            prepared.size());
        for (std::size_t t = 0; t < prepared.size(); ++t) {
            expert_buffers[t].reserve(prepared[t].experts.size());
            const MoETokenInput& token = tokens[t];
            for (std::size_t e = 0; e < token.experts.size(); ++e) {
                const MatrixView* slices[] = {&token.experts[e].gate,
                                              &token.experts[e].up,
                                              &token.experts[e].down};
                const PreparedSlice* slice_preps[] = {
                    &prepared[t].experts[e].gate, &prepared[t].experts[e].up,
                    &prepared[t].experts[e].down};
                SliceBuffer resolved[3]{};
                for (int s = 0; s < 3; ++s) {
                    const MatrixView& slice = *slices[s];
                    const PreparedSlice& prep = *slice_preps[s];
                    if (slice.buffer_native != nullptr) {
                        id<MTLBuffer> buffer =
                            (__bridge id<MTLBuffer>)slice.buffer_native;
                        if (buffer == nil) {
                            return Status::error(StatusCode::MetalError,
                                                 "moe native slice buffer is invalid");
                        }
                        const std::uint64_t length = buffer.length;
                        if (slice.buffer_offset > length ||
                            prep.needed_bytes > length - slice.buffer_offset) {
                            return Status::error(
                                StatusCode::InvalidArgument,
                                "moe slice extent exceeds its native buffer");
                        }
                        if (slice.data != nullptr &&
                            buffer.contents != nullptr &&
                            slice.data !=
                                static_cast<const std::byte*>(buffer.contents) +
                                    slice.buffer_offset) {
                            return Status::error(
                                StatusCode::InvalidArgument,
                                "moe slice data does not match its native buffer offset");
                        }
                        resolved[s] = SliceBuffer{buffer, slice.buffer_offset};
                    } else {
                        WrappedBuffer wrapped{};
                        if (!wrap_input(device, slice.data, prep.needed_bytes,
                                        wrapped)) {
                            return Status::error(
                                StatusCode::OutOfMemory,
                                "moe failed to allocate a slice buffer");
                        }
                        if (wrapped.copied) {
                            data.stats.bytes_copied_in += prep.needed_bytes;
                        }
                        resolved[s] = SliceBuffer{wrapped.buffer, 0};
                    }
                }
                expert_buffers[t].push_back(
                    ExpertBuffers{resolved[0], resolved[1], resolved[2]});
            }
        }

        // Validation is complete; count the call only now.
        if (kind == CallKind::Forward) {
            ++data.stats.forward_calls;
        } else {
            ++data.stats.batch_calls;
        }

        auto batch = data.context->begin();
        if (!batch) {
            return batch.status();
        }
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)batch->native;

        // The kernel accumulates with atomics; zero the output first.
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        if (blit == nil) {
            (void)data.context->submit(*batch);
            (void)data.context->wait(*batch);
            return Status::error(StatusCode::MetalError,
                                 "moe failed to create a blit encoder");
        }
        [blit fillBuffer:y_buffer.buffer
                   range:NSMakeRange(0, (NSUInteger)y_bytes)
                   value:0];
        [blit endEncoding];
        blit = nil;

        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (encoder == nil) {
            (void)data.context->submit(*batch);
            (void)data.context->wait(*batch);
            return Status::error(StatusCode::MetalError,
                                 "moe failed to create a command encoder");
        }

        const std::uint64_t groups64 =
            (static_cast<std::uint64_t>(intermediate) + kMoeIntermediateTile - 1) /
            kMoeIntermediateTile;
        auto* pipeline_state =
            (__bridge id<MTLComputePipelineState>)data.pipeline.native;

        for (std::size_t t = 0; t < prepared.size(); ++t) {
            const MoETokenInput& token = tokens[t];
            const std::uint64_t y_offset =
                static_cast<std::uint64_t>(t) * hidden * sizeof(float);
            for (std::size_t e = 0; e < token.experts.size(); ++e) {
                const ExpertWeightView& expert = token.experts[e];
                const PreparedExpert& prep = prepared[t].experts[e];
                const ExpertBuffers& buffers = expert_buffers[t][e];
                const KernelParams params{
                    hidden,
                    intermediate,
                    static_cast<std::uint32_t>(expert.gate.type),
                    static_cast<std::uint32_t>(expert.up.type),
                    static_cast<std::uint32_t>(expert.down.type),
                    block_layout(expert.gate.type).values,
                    block_layout(expert.gate.type).bytes,
                    prep.gate.stride_bytes,
                    block_layout(expert.up.type).values,
                    block_layout(expert.up.type).bytes,
                    prep.up.stride_bytes,
                    block_layout(expert.down.type).values,
                    block_layout(expert.down.type).bytes,
                    prep.down.stride_bytes,
                    0,
                    kMoeIntermediateTile,
                    prepared[t].normalized[e],
                };
                [encoder setComputePipelineState:pipeline_state];
                [encoder setBuffer:buffers.gate.buffer
                            offset:(NSUInteger)buffers.gate.offset
                           atIndex:0];
                [encoder setBuffer:buffers.up.buffer
                            offset:(NSUInteger)buffers.up.offset
                           atIndex:1];
                [encoder setBuffer:buffers.down.buffer
                            offset:(NSUInteger)buffers.down.offset
                           atIndex:2];
                [encoder setBuffer:x_buffers[t].buffer offset:0 atIndex:3];
                [encoder setBuffer:y_buffer.buffer
                            offset:(NSUInteger)y_offset
                           atIndex:4];
                [encoder setBytes:&params length:sizeof(params) atIndex:5];
                [encoder dispatchThreadgroups:MTLSizeMake(
                                              (NSUInteger)groups64, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(
                                                kMoeThreadsPerThreadgroup, 1, 1)];
                ++data.stats.dispatches;
            }
        }
        [encoder endEncoding];
        encoder = nil;

        if (const Status status = data.context->submit(*batch); !status) {
            return status;
        }
        if (const Status status = data.context->wait(*batch); !status) {
            return status;
        }
        ++data.stats.command_batches;

        if (y_buffer.copied) {
            std::memcpy(y.data(), y_buffer.buffer.contents,
                        static_cast<std::size_t>(y_bytes));
            data.stats.bytes_copied_out += y_bytes;
        }
        return Status::ok();
    }
}

}  // namespace

struct MoE::Impl : MoeData {};

Status normalize_router_weights(std::span<const float> in,
                                std::span<float> out) {
    if (in.size() != out.size()) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe router weight spans differ in size");
    }
    if (in.empty()) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe router weights are empty");
    }
    double sum = 0.0;
    for (const float weight : in) {
        if (!std::isfinite(weight) || weight < 0.0f) {
            return Status::error(StatusCode::InvalidArgument,
                                 "moe router weight is negative or non-finite");
        }
        sum += static_cast<double>(weight);
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return Status::error(StatusCode::InvalidArgument,
                             "moe router weights sum to zero");
    }
    // `in` and `out` may alias: each entry is read once before the
    // matching write, and the sum is already final.
    for (std::size_t i = 0; i < in.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(in[i]) / sum);
    }
    return Status::ok();
}

Result<ExpertWeightView> expert_weight_view_from_slot(
    const ExpertSlotView& slot, std::uint32_t hidden_size,
    std::uint32_t intermediate_size, void* buffer_native,
    std::uint64_t buffer_offset) {
    using ResultView = Result<ExpertWeightView>;
    if (hidden_size == 0 || intermediate_size == 0) {
        return ResultView::error(StatusCode::InvalidArgument,
                                 "moe slot view needs non-zero dimensions");
    }
    if (slot.bytes.empty()) {
        return ResultView::error(StatusCode::InvalidArgument,
                                 "moe expert slot is empty");
    }
    if (!quant_is_supported(slot.gate_quant) ||
        !quant_is_supported(slot.up_quant) ||
        !quant_is_supported(slot.down_quant)) {
        return ResultView::error(StatusCode::Unsupported,
                                 "moe expert slot quant is not supported");
    }

    struct SliceSpec {
        QuantType type;
        std::uint32_t rows;
        std::uint32_t cols;
        std::uint64_t offset;
        std::uint64_t bytes;
    };
    const SliceSpec specs[] = {
        {slot.gate_quant, intermediate_size, hidden_size, slot.gate_offset,
         slot.gate_bytes},
        {slot.up_quant, intermediate_size, hidden_size, slot.up_offset,
         slot.up_bytes},
        {slot.down_quant, hidden_size, intermediate_size, slot.down_offset,
         slot.down_bytes},
    };

    MatrixView views[3]{};
    for (int s = 0; s < 3; ++s) {
        const SliceSpec& spec = specs[s];
        const BlockLayout layout = block_layout(spec.type);
        if (spec.cols % layout.values != 0) {
            return ResultView::error(
                StatusCode::InvalidArgument,
                "moe expert slot slice cols is not a whole number of blocks");
        }
        const std::uint64_t packed_row =
            static_cast<std::uint64_t>(spec.cols / layout.values) *
            layout.bytes;
        const std::uint64_t needed =
            static_cast<std::uint64_t>(spec.rows) * packed_row;
        if (spec.bytes < needed) {
            return ResultView::error(
                StatusCode::InvalidArgument,
                "moe expert slot slice is smaller than its extent");
        }
        if (spec.offset > slot.bytes.size() ||
            needed > slot.bytes.size() - spec.offset) {
            return ResultView::error(
                StatusCode::InvalidArgument,
                "moe expert slot slice runs past the slot bytes");
        }
        MatrixView view{};
        view.data = slot.bytes.data() + spec.offset;
        view.bytes = spec.bytes;
        view.rows = spec.rows;
        view.cols = spec.cols;
        view.type = spec.type;
        view.row_stride = 0;
        if (buffer_native != nullptr) {
            view.buffer_native = buffer_native;
            view.buffer_offset = buffer_offset + spec.offset;
        }
        views[s] = view;
    }

    ExpertWeightView expert{};
    expert.gate = views[0];
    expert.up = views[1];
    expert.down = views[2];
    expert.expert = slot.key.expert;
    expert.has_expert_id = true;
    return ResultView::ok(expert);
}

MoE::MoE() = default;

MoE::~MoE() = default;

Result<std::unique_ptr<MoE>> MoE::create(MetalContext& context,
                                         MoEConfig config) {
    @autoreleasepool {
        if (context.device_native() == nullptr) {
            return Result<std::unique_ptr<MoE>>::error(
                StatusCode::MetalError, "moe requires a Metal device");
        }
        if (config.hidden_size == 0 || config.intermediate_size == 0) {
            return Result<std::unique_ptr<MoE>>::error(
                StatusCode::InvalidArgument,
                "moe config dimensions must be non-zero");
        }
        auto pipeline = context.pipeline({kKernelName});
        if (!pipeline) {
            return Result<std::unique_ptr<MoE>>::error(pipeline.status());
        }
        auto moe = std::unique_ptr<MoE>(new MoE());
        moe->impl_ = std::make_unique<Impl>();
        moe->impl_->context = &context;
        moe->impl_->pipeline = *pipeline;
        moe->impl_->config = config;
        return Result<std::unique_ptr<MoE>>::ok(std::move(moe));
    }
}

Result<void> MoE::forward(std::span<const ExpertWeightView> experts,
                          std::span<const float> router_weights,
                          std::span<const float> x, std::span<float> y) {
    const MoETokenInput token{experts, router_weights, x};
    const MoETokenInput tokens[] = {token};
    return Result<void>(execute(*impl_, tokens, y, CallKind::Forward));
}

Result<void> MoE::forward_batch(std::span<const MoETokenInput> tokens,
                                std::span<float> y) {
    return Result<void>(execute(*impl_, tokens, y, CallKind::Batch));
}

MoEStats MoE::stats() const {
    return impl_ != nullptr ? impl_->stats : MoEStats{};
}

MoEConfig MoE::config() const noexcept {
    return impl_ != nullptr ? impl_->config : MoEConfig{};
}

Result<void> moe_forward(MoE& moe,
                         std::span<const ExpertWeightView> experts,
                         std::span<const float> router_weights,
                         std::span<const float> x, std::span<float> y) {
    return moe.forward(experts, router_weights, x, y);
}

Result<void> moe_forward_batch(MoE& moe,
                               std::span<const MoETokenInput> tokens,
                               std::span<float> y) {
    return moe.forward_batch(tokens, y);
}

}  // namespace m1engine
