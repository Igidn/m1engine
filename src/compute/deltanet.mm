// Host-side DeltaNet dispatch.
//
// Buffer strategy: every buffer the step path touches is allocated
// once by deltanet_create as a shared Metal buffer owned by the
// DeltaNetState -- the recurrent state, the conv history, the raw
// input / beta / alpha / conv-weight scratch, the post-conv q/k/v
// scratch, the delta scratch, and the output scratch. deltanet_step
// therefore allocates nothing: it copies the host spans into that
// scratch, encodes the conv kernel and then the recurrence kernel
// into one command batch, submits, waits, and copies the output
// scratch back. Snapshot, restore, and reset operate directly on the
// shared state and conv buffers, which is safe because every step is
// synchronous (no GPU work is ever in flight between calls).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/compute/deltanet.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "m1engine/metal/context.hpp"

namespace m1engine {
namespace {

constexpr const char* kConvKernel = "m1engine_deltanet_conv";
constexpr const char* kStepKernel = "m1engine_deltanet_step";
constexpr std::uint32_t kThreadsPerGroup = 256;
// Caps documented in the header.
constexpr std::uint64_t kMaxStateFloats = 1ull << 28;
constexpr std::uint64_t kMaxConvFloats = 1ull << 28;

// Must match M1DeltanetConvParams in the kernel source exactly.
struct ConvParams {
    std::uint32_t layer;
    std::uint32_t heads;
    std::uint32_t key_dim;
    std::uint32_t value_dim;
    std::uint32_t conv_kernel;
    std::uint32_t q_channels;
    std::uint32_t k_channels;
    std::uint32_t v_channels;
    std::uint32_t total_channels;
};
static_assert(sizeof(ConvParams) == 36);

// Must match M1DeltanetStepParams in the kernel source exactly.
struct StepParams {
    std::uint32_t layer;
    std::uint32_t heads;
    std::uint32_t key_dim;
    std::uint32_t value_dim;
};
static_assert(sizeof(StepParams) == 16);

[[nodiscard]] bool checked_mul(std::uint64_t a, std::uint64_t b,
                               std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] Status validate_config(const DeltaNetConfig& config) {
    const auto bad = [](const char* message) {
        return Status::error(StatusCode::InvalidArgument, message);
    };
    if (config.layers < 1 || config.layers > 256) {
        return bad("deltanet layers outside [1, 256]");
    }
    if (config.heads < 1 || config.heads > 256) {
        return bad("deltanet heads outside [1, 256]");
    }
    if (config.key_dim < 1 || config.key_dim > 1024) {
        return bad("deltanet key_dim outside [1, 1024]");
    }
    if (config.value_dim < 1 || config.value_dim > 1024) {
        return bad("deltanet value_dim outside [1, 1024]");
    }
    if (config.conv_kernel < 1 || config.conv_kernel > 32) {
        return bad("deltanet conv_kernel outside [1, 32]");
    }
    std::uint64_t state_floats = 0;
    if (!checked_mul(config.layers, config.heads, state_floats) ||
        !checked_mul(state_floats, config.key_dim, state_floats) ||
        !checked_mul(state_floats, config.value_dim, state_floats)) {
        return bad("deltanet state size overflows");
    }
    if (state_floats > kMaxStateFloats) {
        return bad("deltanet state exceeds the 2^28 element cap");
    }
    std::uint64_t conv_floats = 0;
    if (!checked_mul(config.conv_channels(), config.conv_kernel - 1,
                     conv_floats) ||
        !checked_mul(conv_floats, config.layers, conv_floats)) {
        return bad("deltanet conv state size overflows");
    }
    if (conv_floats > kMaxConvFloats) {
        return bad("deltanet conv state exceeds the 2^28 element cap");
    }
    return Status::ok();
}

[[nodiscard]] bool all_finite(std::span<const float> values) noexcept {
    for (const float value : values) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

}  // namespace

struct DeltaNetState::Impl {
    MetalContext* context = nullptr;
    DeltaNetConfig config{};
    PipelineHandle conv_pipeline{};
    PipelineHandle step_pipeline{};

    id<MTLBuffer> state_buffer = nil;
    id<MTLBuffer> conv_buffer = nil;
    // Per-step scratch, sized for one layer, allocated once.
    id<MTLBuffer> raw_q_buffer = nil;
    id<MTLBuffer> raw_k_buffer = nil;
    id<MTLBuffer> raw_v_buffer = nil;
    id<MTLBuffer> beta_buffer = nil;
    id<MTLBuffer> alpha_buffer = nil;
    id<MTLBuffer> conv_weights_buffer = nil;
    id<MTLBuffer> conv_q_buffer = nil;
    id<MTLBuffer> conv_k_buffer = nil;
    id<MTLBuffer> conv_v_buffer = nil;
    id<MTLBuffer> delta_buffer = nil;
    id<MTLBuffer> out_buffer = nil;

    std::uint64_t steps = 0;
};

DeltaNetState::DeltaNetState() = default;
DeltaNetState::~DeltaNetState() = default;

const DeltaNetConfig& DeltaNetState::config() const noexcept {
    return config_;
}

std::uint64_t DeltaNetState::state_bytes() const noexcept {
    return config_.state_bytes();
}

std::uint64_t DeltaNetState::conv_state_bytes() const noexcept {
    return config_.conv_state_bytes();
}

std::uint64_t DeltaNetState::snapshot_bytes() const noexcept {
    return config_.snapshot_bytes();
}

std::uint64_t DeltaNetState::steps() const noexcept {
    return impl_ != nullptr ? impl_->steps : 0;
}

Result<std::unique_ptr<DeltaNetState>> deltanet_create(
    MetalContext& context, DeltaNetConfig config) {
    @autoreleasepool {
        if (context.device_native() == nullptr) {
            return Result<std::unique_ptr<DeltaNetState>>::error(
                StatusCode::MetalError, "deltanet requires a Metal device");
        }
        if (const Status status = validate_config(config); !status) {
            return Result<std::unique_ptr<DeltaNetState>>::error(status);
        }
        auto conv_pipeline = context.pipeline({kConvKernel});
        if (!conv_pipeline) {
            return Result<std::unique_ptr<DeltaNetState>>::error(
                conv_pipeline.status());
        }
        auto step_pipeline = context.pipeline({kStepKernel});
        if (!step_pipeline) {
            return Result<std::unique_ptr<DeltaNetState>>::error(
                step_pipeline.status());
        }

        auto state = std::unique_ptr<DeltaNetState>(new DeltaNetState());
        state->config_ = config;
        state->impl_ = std::make_unique<DeltaNetState::Impl>();
        DeltaNetState::Impl& impl = *state->impl_;
        impl.context = &context;
        impl.config = config;
        impl.conv_pipeline = *conv_pipeline;
        impl.step_pipeline = *step_pipeline;

        auto* device = (__bridge id<MTLDevice>)context.device_native();
        const std::uint64_t q_elems =
            static_cast<std::uint64_t>(config.heads) * config.key_dim;
        const std::uint64_t v_elems =
            static_cast<std::uint64_t>(config.heads) * config.value_dim;
        const std::uint64_t conv_weight_elems =
            config.conv_channels() * config.conv_kernel;

        const auto allocate = [&](std::uint64_t bytes) -> id<MTLBuffer> {
            // A zero-length extent (conv history at kernel 1) still
            // gets a token buffer so bindings are always non-nil.
            const std::uint64_t length = bytes != 0 ? bytes : sizeof(float);
            return [device newBufferWithLength:(NSUInteger)length
                                        options:MTLResourceStorageModeShared];
        };
        const auto allocate_zeroed = [&](std::uint64_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> buffer = allocate(bytes);
            if (buffer != nil) {
                std::memset(buffer.contents, 0,
                            static_cast<std::size_t>(buffer.length));
            }
            return buffer;
        };

        impl.state_buffer = allocate_zeroed(config.state_bytes());
        impl.conv_buffer = allocate_zeroed(config.conv_state_bytes());
        impl.raw_q_buffer = allocate(q_elems * sizeof(float));
        impl.raw_k_buffer = allocate(q_elems * sizeof(float));
        impl.raw_v_buffer = allocate(v_elems * sizeof(float));
        impl.beta_buffer = allocate(
            static_cast<std::uint64_t>(config.heads) * sizeof(float));
        impl.alpha_buffer = allocate(
            static_cast<std::uint64_t>(config.heads) * sizeof(float));
        impl.conv_weights_buffer =
            allocate(conv_weight_elems * sizeof(float));
        impl.conv_q_buffer = allocate(q_elems * sizeof(float));
        impl.conv_k_buffer = allocate(q_elems * sizeof(float));
        impl.conv_v_buffer = allocate(v_elems * sizeof(float));
        impl.delta_buffer = allocate(v_elems * sizeof(float));
        impl.out_buffer = allocate(v_elems * sizeof(float));

        if (impl.state_buffer == nil || impl.conv_buffer == nil ||
            impl.raw_q_buffer == nil || impl.raw_k_buffer == nil ||
            impl.raw_v_buffer == nil || impl.beta_buffer == nil ||
            impl.alpha_buffer == nil || impl.conv_weights_buffer == nil ||
            impl.conv_q_buffer == nil || impl.conv_k_buffer == nil ||
            impl.conv_v_buffer == nil || impl.delta_buffer == nil ||
            impl.out_buffer == nil) {
            return Result<std::unique_ptr<DeltaNetState>>::error(
                StatusCode::OutOfMemory,
                "deltanet failed to allocate a state buffer");
        }
        return Result<std::unique_ptr<DeltaNetState>>::ok(std::move(state));
    }
}

Status deltanet_step(DeltaNetState& state, std::uint32_t layer,
                     std::span<const float> q, std::span<const float> k,
                     std::span<const float> v,
                     std::span<const float> beta,
                     std::span<const float> alpha,
                     std::span<const float> conv_weights,
                     std::span<float> out) {
    if (state.impl_ == nullptr || state.impl_->context == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet step on an invalid state");
    }
    const DeltaNetConfig& config = state.impl_->config;
    const auto bad = [](const char* message) {
        return Status::error(StatusCode::InvalidArgument, message);
    };
    if (layer >= config.layers) {
        return bad("deltanet layer out of range");
    }
    const std::uint64_t q_elems =
        static_cast<std::uint64_t>(config.heads) * config.key_dim;
    const std::uint64_t v_elems =
        static_cast<std::uint64_t>(config.heads) * config.value_dim;
    if (q.size() != q_elems || k.size() != q_elems) {
        return bad("deltanet q/k size does not match heads*key_dim");
    }
    if (v.size() != v_elems || out.size() != v_elems) {
        return bad("deltanet v/out size does not match heads*value_dim");
    }
    if (beta.size() != config.heads || alpha.size() != config.heads) {
        return bad("deltanet beta/alpha size does not match heads");
    }
    const std::uint64_t conv_weight_elems =
        config.conv_channels() * config.conv_kernel;
    if (conv_weights.size() != conv_weight_elems) {
        return bad("deltanet conv_weights size does not match the config");
    }
    for (const float value : beta) {
        if (!std::isfinite(value) || !(value > 0.0f) || value > 1.0f) {
            return bad("deltanet beta outside (0, 1] or non-finite");
        }
    }
    for (const float value : alpha) {
        if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
            return bad("deltanet alpha outside [0, 1] or non-finite");
        }
    }
    if (!all_finite(q) || !all_finite(k) || !all_finite(v) ||
        !all_finite(conv_weights)) {
        return bad("deltanet non-finite input value");
    }

    DeltaNetState::Impl& impl = *state.impl_;
    @autoreleasepool {
        const auto copy_in = [](id<MTLBuffer> buffer,
                                std::span<const float> values) {
            std::memcpy(buffer.contents, values.data(),
                        values.size() * sizeof(float));
        };
        copy_in(impl.raw_q_buffer, q);
        copy_in(impl.raw_k_buffer, k);
        copy_in(impl.raw_v_buffer, v);
        copy_in(impl.beta_buffer, beta);
        copy_in(impl.alpha_buffer, alpha);
        copy_in(impl.conv_weights_buffer, conv_weights);

        auto batch = impl.context->begin();
        if (!batch) {
            return batch.status();
        }
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (encoder == nil) {
            (void)impl.context->submit(*batch);
            (void)impl.context->wait(*batch);
            return Status::error(StatusCode::MetalError,
                                 "deltanet failed to create a command encoder");
        }

        // 1. Depthwise conv over raw q/k/v into the post-conv scratch,
        //    updating the conv history in place.
        const std::uint64_t total_channels = config.conv_channels();
        const ConvParams conv_params{
            layer,
            config.heads,
            config.key_dim,
            config.value_dim,
            config.conv_kernel,
            static_cast<std::uint32_t>(q_elems),
            static_cast<std::uint32_t>(q_elems),
            static_cast<std::uint32_t>(v_elems),
            static_cast<std::uint32_t>(total_channels),
        };
        const std::uint64_t conv_groups =
            (total_channels + kThreadsPerGroup - 1) / kThreadsPerGroup;
        [encoder setComputePipelineState:
                      (__bridge id<MTLComputePipelineState>)
                          impl.conv_pipeline.native];
        [encoder setBuffer:impl.conv_buffer offset:0 atIndex:0];
        [encoder setBuffer:impl.raw_q_buffer offset:0 atIndex:1];
        [encoder setBuffer:impl.raw_k_buffer offset:0 atIndex:2];
        [encoder setBuffer:impl.raw_v_buffer offset:0 atIndex:3];
        [encoder setBuffer:impl.conv_weights_buffer offset:0 atIndex:4];
        [encoder setBuffer:impl.conv_q_buffer offset:0 atIndex:5];
        [encoder setBuffer:impl.conv_k_buffer offset:0 atIndex:6];
        [encoder setBuffer:impl.conv_v_buffer offset:0 atIndex:7];
        [encoder setBytes:&conv_params length:sizeof(conv_params) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)conv_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kThreadsPerGroup, 1, 1)];

        // 2. Recurrence step for every head of the layer.
        const StepParams step_params{layer, config.heads, config.key_dim,
                                     config.value_dim};
        [encoder setComputePipelineState:
                      (__bridge id<MTLComputePipelineState>)
                          impl.step_pipeline.native];
        [encoder setBuffer:impl.state_buffer offset:0 atIndex:0];
        [encoder setBuffer:impl.conv_q_buffer offset:0 atIndex:1];
        [encoder setBuffer:impl.conv_k_buffer offset:0 atIndex:2];
        [encoder setBuffer:impl.conv_v_buffer offset:0 atIndex:3];
        [encoder setBuffer:impl.beta_buffer offset:0 atIndex:4];
        [encoder setBuffer:impl.alpha_buffer offset:0 atIndex:5];
        [encoder setBuffer:impl.delta_buffer offset:0 atIndex:6];
        [encoder setBuffer:impl.out_buffer offset:0 atIndex:7];
        [encoder setBytes:&step_params length:sizeof(step_params) atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(config.heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kThreadsPerGroup, 1, 1)];
        [encoder endEncoding];
        encoder = nil;

        if (const Status status = impl.context->submit(*batch); !status) {
            return status;
        }
        if (const Status status = impl.context->wait(*batch); !status) {
            return status;
        }

        std::memcpy(out.data(), impl.out_buffer.contents,
                    static_cast<std::size_t>(v_elems * sizeof(float)));
        ++impl.steps;
        return Status::ok();
    }
}

Status deltanet_snapshot(const DeltaNetState& state,
                         std::span<std::byte> out) {
    if (state.impl_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet snapshot on an invalid state");
    }
    const DeltaNetConfig& config = state.impl_->config;
    if (out.size() != config.snapshot_bytes()) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet snapshot buffer has the wrong size");
    }
    const DeltaNetState::Impl& impl = *state.impl_;
    std::byte* dst = out.data();
    if (config.state_bytes() != 0) {
        std::memcpy(dst, impl.state_buffer.contents,
                    static_cast<std::size_t>(config.state_bytes()));
        dst += config.state_bytes();
    }
    if (config.conv_state_bytes() != 0) {
        std::memcpy(dst, impl.conv_buffer.contents,
                    static_cast<std::size_t>(config.conv_state_bytes()));
    }
    return Status::ok();
}

Status deltanet_restore(DeltaNetState& state,
                        std::span<const std::byte> in) {
    if (state.impl_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet restore on an invalid state");
    }
    const DeltaNetConfig& config = state.impl_->config;
    if (in.size() != config.snapshot_bytes()) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet restore buffer has the wrong size");
    }
    DeltaNetState::Impl& impl = *state.impl_;
    const std::byte* src = in.data();
    if (config.state_bytes() != 0) {
        std::memcpy(impl.state_buffer.contents, src,
                    static_cast<std::size_t>(config.state_bytes()));
        src += config.state_bytes();
    }
    if (config.conv_state_bytes() != 0) {
        std::memcpy(impl.conv_buffer.contents, src,
                    static_cast<std::size_t>(config.conv_state_bytes()));
    }
    return Status::ok();
}

Status deltanet_reset(DeltaNetState& state) {
    if (state.impl_ == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "deltanet reset on an invalid state");
    }
    const DeltaNetConfig& config = state.impl_->config;
    DeltaNetState::Impl& impl = *state.impl_;
    if (config.state_bytes() != 0) {
        std::memset(impl.state_buffer.contents, 0,
                    static_cast<std::size_t>(config.state_bytes()));
    }
    if (config.conv_state_bytes() != 0) {
        std::memset(impl.conv_buffer.contents, 0,
                    static_cast<std::size_t>(config.conv_state_bytes()));
    }
    return Status::ok();
}

}  // namespace m1engine
