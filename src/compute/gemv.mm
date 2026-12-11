// Host-side GEMV dispatch: validation, buffer wrapping, and encoding
// one command batch per call (all matrices of a batch included).
//
// Buffer strategy: host float spans and host matrix bytes are wrapped
// in shared Metal buffers with newBufferWithBytesNoCopy whenever that
// succeeds, so a call performs no copy of the matrix at all on the
// target hardware; the fallback is a plain copy into a fresh shared
// buffer (counted in the stats). A MatrixView carrying a native
// MTLBuffer* (for example an arena carve) is encoded in place at its
// offset and never copied. There is deliberately no scratch or
// intermediate buffer anywhere: the kernels dequantize in registers.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/compute/gemv.hpp"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#include "m1engine/metal/context.hpp"
#include "m1engine/quant/blocks.hpp"

namespace m1engine {
namespace {

// Must match M1GemvParams in the GEMV kernel source exactly.
struct KernelParams {
    std::uint32_t type_id;
    std::uint32_t rows;
    std::uint32_t cols;
    std::uint32_t row_offset;
    std::uint32_t row_end;
    std::uint32_t rows_per_threadgroup;
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
    std::uint32_t row_stride_bytes;
};
static_assert(sizeof(KernelParams) == 36);

struct Prepared {
    BlockLayout layout{};
    std::uint32_t packed_row_bytes = 0;
    std::uint32_t stride_bytes = 0;
    std::uint64_t needed_bytes = 0;
    const char* kernel_name = "";
};

constexpr const char* kGenericKernel = "m1engine_gemv";
constexpr std::uint32_t kDefaultTileRows = 8192;
// Upper bound on threadgroups in one dispatch, regardless of the
// configured tile size. Metal's dispatchThreadgroups grid width is
// limited to 32767 threadgroups, so stay one below it.
constexpr std::uint64_t kMaxGroupsPerDispatch = 32767;

[[nodiscard]] const char* kernel_name_for(QuantType type) noexcept {
    switch (type) {
        case QuantType::IQ2_XXS: return "m1engine_gemv_iq2_xxs";
        case QuantType::IQ2_XS:  return "m1engine_gemv_iq2_xs";
        case QuantType::IQ2_S:   return "m1engine_gemv_iq2_s";
        case QuantType::IQ3_S:   return "m1engine_gemv_iq3_s";
        case QuantType::IQ4_XS:  return "m1engine_gemv_iq4_xs";
        case QuantType::IQ4_NL:  return "m1engine_gemv_iq4_nl";
        case QuantType::Q4_K:    return "m1engine_gemv_q4_k";
        case QuantType::Q5_K:    return "m1engine_gemv_q5_k";
        case QuantType::Q6_K:    return "m1engine_gemv_q6_k";
        case QuantType::Q8_0:    return "m1engine_gemv_q8_0";
        case QuantType::BF16:    return "m1engine_gemv_bf16";
        default:                 return kGenericKernel;
    }
}

constexpr QuantType kAllTypes[] = {
    QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S,
    QuantType::IQ3_S,   QuantType::IQ4_XS, QuantType::IQ4_NL,
    QuantType::Q4_K,    QuantType::Q5_K,   QuantType::Q6_K,
    QuantType::Q8_0,    QuantType::BF16,
};

// Shape validation for one matrix; the unsupported-type check has
// already happened in the caller, so this only reports InvalidArgument.
[[nodiscard]] Status prepare(const MatrixView& matrix, Prepared& out) {
    out.layout = block_layout(matrix.type);
    if (matrix.rows == 0 || matrix.cols == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv matrix has zero rows or cols");
    }
    if (matrix.cols % out.layout.values != 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv cols is not a whole number of blocks");
    }
    const std::uint64_t blocks_per_row = matrix.cols / out.layout.values;
    const std::uint64_t packed_row =
        blocks_per_row * static_cast<std::uint64_t>(out.layout.bytes);
    if (packed_row > 0xffffffffull) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv packed row size overflows");
    }
    out.packed_row_bytes = static_cast<std::uint32_t>(packed_row);
    if (matrix.row_stride != 0 && matrix.row_stride < out.packed_row_bytes) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv row_stride is smaller than a packed row");
    }
    out.stride_bytes = matrix.row_stride != 0 ? matrix.row_stride
                                              : out.packed_row_bytes;
    // The extent must cover every row except that the final row needs
    // only its packed bytes, not its padding.
    out.needed_bytes =
        static_cast<std::uint64_t>(matrix.rows - 1) * out.stride_bytes +
        out.packed_row_bytes;
    // For a native-buffer view the buffer length is authoritative
    // (checked against the extent when the buffer is resolved), so
    // `bytes` may be 0 or smaller there; host views must cover the
    // extent with `bytes` itself.
    if (matrix.buffer_native == nullptr && matrix.bytes < out.needed_bytes) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv matrix bytes smaller than its extent");
    }
    if (matrix.data == nullptr && matrix.buffer_native == nullptr) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv matrix has no data");
    }
    out.kernel_name = kernel_name_for(matrix.type);
    return Status::ok();
}

[[nodiscard]] Status validate_config(const GEMVConfig& config) {
    if (config.split_k != 1) {
        return Status::error(StatusCode::Unsupported,
                             "gemv split_k other than 1 is not supported");
    }
    if (config.rows_per_threadgroup == 0 ||
        config.rows_per_threadgroup > 256) {
        return Status::error(StatusCode::InvalidArgument,
                             "gemv rows_per_threadgroup outside [1, 256]");
    }
    return Status::ok();
}

// Largest power of two not exceeding min(256, cols); cols >= 1.
[[nodiscard]] std::uint32_t threads_per_row(std::uint32_t cols) noexcept {
    std::uint32_t limit = std::min<std::uint32_t>(256, cols);
    std::uint32_t threads = 1;
    while (threads * 2 <= limit) {
        threads *= 2;
    }
    return threads;
}

struct WrappedBuffer {
    id<MTLBuffer> buffer = nil;
    // True when the bytes live in a fresh copy owned by the wrapper
    // (input side), or when GPU results must be copied back to the
    // host span after completion (output side).
    bool copied = false;
};

// Zero-copy wrap when possible, copying wrap otherwise. The returned
// buffer is a strong local reference under ARC and stays alive until
// the command batch completes.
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

struct ComputeData {
    MetalContext* context = nullptr;
    std::unordered_map<std::string, PipelineHandle> pipelines;
    ComputeStats stats{};
};

enum class CallKind { Gemv, Batch, Tiled };

[[nodiscard]] Status execute(ComputeData& data,
                             std::span<const MatrixView> matrices,
                             std::span<const float> x,
                             std::span<float> y,
                             const GEMVConfig& config,
                             CallKind kind) {
    @autoreleasepool {
        // 1. Unsupported types, before anything is touched.
        for (const MatrixView& matrix : matrices) {
            if (!quant_is_supported(matrix.type)) {
                return Status::error(StatusCode::Unsupported,
                                     "gemv quant type is not supported");
            }
        }
        // 2. Config.
        if (const Status status = validate_config(config); !status) {
            return status;
        }
        // 3. Shapes.
        std::vector<Prepared> prepared;
        prepared.reserve(matrices.size());
        std::uint64_t total_rows = 0;
        for (const MatrixView& matrix : matrices) {
            Prepared prep{};
            if (const Status status = prepare(matrix, prep); !status) {
                return status;
            }
            if (x.size() != matrix.cols) {
                return Status::error(StatusCode::InvalidArgument,
                                     "gemv x size does not match matrix cols");
            }
            total_rows += matrix.rows;
            prepared.push_back(prep);
        }
        if (y.size() != total_rows) {
            return Status::error(StatusCode::InvalidArgument,
                                 "gemv y size does not match matrix rows");
        }

        auto* device = (__bridge id<MTLDevice>)data.context->device_native();
        if (device == nil) {
            return Status::error(StatusCode::MetalError,
                                 "gemv has no Metal device");
        }

        // Wrap one input and one output for the whole call; matrices
        // get one wrapped (or native) buffer each.
        WrappedBuffer x_buffer{};
        const std::uint64_t x_bytes =
            static_cast<std::uint64_t>(x.size()) * sizeof(float);
        if (!wrap_input(device, x.data(), x_bytes, x_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "gemv failed to allocate the input buffer");
        }
        if (x_buffer.copied) {
            data.stats.bytes_copied_in += x_bytes;
        }

        WrappedBuffer y_buffer{};
        const std::uint64_t y_bytes =
            static_cast<std::uint64_t>(y.size()) * sizeof(float);
        if (!wrap_output(device, y.data(), y_bytes, y_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "gemv failed to allocate the output buffer");
        }

        struct MatBuffer {
            id<MTLBuffer> buffer = nil;
            std::uint64_t offset = 0;
        };
        std::vector<MatBuffer> mat_buffers;
        mat_buffers.reserve(matrices.size());
        for (std::size_t i = 0; i < matrices.size(); ++i) {
            const MatrixView& matrix = matrices[i];
            const Prepared& prep = prepared[i];
            MatBuffer slot{};
            if (matrix.buffer_native != nullptr) {
                id<MTLBuffer> buffer =
                    (__bridge id<MTLBuffer>)matrix.buffer_native;
                if (buffer == nil) {
                    return Status::error(StatusCode::MetalError,
                                         "gemv native matrix buffer is invalid");
                }
                const std::uint64_t length = buffer.length;
                if (matrix.buffer_offset > length ||
                    prep.needed_bytes > length - matrix.buffer_offset) {
                    return Status::error(
                        StatusCode::InvalidArgument,
                        "gemv matrix extent exceeds its native buffer");
                }
                if (matrix.data != nullptr && buffer.contents != nullptr &&
                    matrix.data !=
                        static_cast<const std::byte*>(buffer.contents) +
                            matrix.buffer_offset) {
                    return Status::error(
                        StatusCode::InvalidArgument,
                        "gemv data does not match its native buffer offset");
                }
                slot = MatBuffer{buffer, matrix.buffer_offset};
            } else {
                WrappedBuffer wrapped{};
                // Wrap (and, on the copy fallback, copy) only the
                // extent the kernel reads, never any padding the
                // caller included in `bytes` beyond it.
                const std::uint64_t wrap_bytes = prep.needed_bytes;
                if (!wrap_input(device, matrix.data, wrap_bytes, wrapped)) {
                    return Status::error(
                        StatusCode::OutOfMemory,
                        "gemv failed to allocate a matrix buffer");
                }
                if (wrapped.copied) {
                    data.stats.bytes_copied_in += wrap_bytes;
                }
                slot = MatBuffer{wrapped.buffer, 0};
            }
            mat_buffers.push_back(slot);
        }

        // Every pipeline this call needs was resolved at create();
        // verify anyway, before encoding anything, so a missing
        // kernel reports Unsupported with `y` still untouched.
        for (const Prepared& prep : prepared) {
            const auto it = data.pipelines.find(prep.kernel_name);
            if (it == data.pipelines.end() || !it->second.native) {
                return Status::error(StatusCode::Unsupported,
                                     "gemv kernel is not available");
            }
        }

        // Validation is complete; count the call only now.
        switch (kind) {
            case CallKind::Gemv:  ++data.stats.gemv_calls;  break;
            case CallKind::Batch: ++data.stats.batch_calls; break;
            case CallKind::Tiled: ++data.stats.tiled_calls; break;
        }

        auto batch = data.context->begin();
        if (!batch) {
            return batch.status();
        }
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder =
            [command computeCommandEncoder];
        if (encoder == nil) {
            (void)data.context->submit(*batch);
            (void)data.context->wait(*batch);
            return Status::error(StatusCode::MetalError,
                                 "gemv failed to create a command encoder");
        }

        std::uint64_t tile_rows =
            config.tile_rows != 0 ? config.tile_rows : kDefaultTileRows;
        const std::uint64_t max_tile =
            kMaxGroupsPerDispatch * config.rows_per_threadgroup;
        if (tile_rows > max_tile) {
            tile_rows = max_tile;
        }

        std::uint32_t segment_row = 0;
        for (std::size_t i = 0; i < matrices.size(); ++i) {
            const MatrixView& matrix = matrices[i];
            const Prepared& prep = prepared[i];
            // Presence was verified for every matrix before encoding
            // began, so this lookup cannot fail here.
            const auto pipeline_it = data.pipelines.find(prep.kernel_name);
            const std::uint32_t threads = threads_per_row(matrix.cols);
            for (std::uint64_t chunk = 0; chunk < matrix.rows;) {
                const std::uint64_t remaining = matrix.rows - chunk;
                const std::uint32_t chunk_rows = static_cast<std::uint32_t>(
                    std::min<std::uint64_t>(tile_rows, remaining));
                const std::uint64_t groups64 =
                    (static_cast<std::uint64_t>(chunk_rows) +
                     config.rows_per_threadgroup - 1) /
                    config.rows_per_threadgroup;
                const KernelParams params{
                    static_cast<std::uint32_t>(matrix.type),
                    matrix.rows,
                    matrix.cols,
                    static_cast<std::uint32_t>(chunk),
                    static_cast<std::uint32_t>(chunk + chunk_rows),
                    config.rows_per_threadgroup,
                    prep.layout.values,
                    prep.layout.bytes,
                    prep.stride_bytes,
                };
                [encoder setComputePipelineState:
                              (__bridge id<MTLComputePipelineState>)
                                  pipeline_it->second.native];
                [encoder setBuffer:mat_buffers[i].buffer
                            offset:(NSUInteger)mat_buffers[i].offset
                           atIndex:0];
                [encoder setBuffer:x_buffer.buffer offset:0 atIndex:1];
                [encoder setBuffer:y_buffer.buffer
                            offset:(NSUInteger)(static_cast<std::uint64_t>(
                                        segment_row) *
                                    sizeof(float))
                           atIndex:2];
                [encoder setBytes:&params
                           length:sizeof(params)
                          atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake(
                                              (NSUInteger)groups64, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                ++data.stats.dispatches;
                chunk += chunk_rows;
            }
            segment_row += matrix.rows;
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

struct Compute::Impl : ComputeData {};

bool supported_quant(QuantType type) noexcept {
    return quant_is_supported(type);
}

Compute::Compute() = default;

Compute::~Compute() = default;

Result<std::unique_ptr<Compute>> Compute::create(MetalContext& context) {
    @autoreleasepool {
        if (context.device_native() == nullptr) {
            return Result<std::unique_ptr<Compute>>::error(
                StatusCode::MetalError, "gemv requires a Metal device");
        }
        auto compute = std::unique_ptr<Compute>(new Compute());
        compute->impl_ = std::make_unique<Impl>();
        compute->impl_->context = &context;
        // Resolve the generic kernel and every specialized kernel up
        // front so a broken metallib fails at creation, not mid-run.
        std::vector<std::string> names{kGenericKernel};
        for (const QuantType type : kAllTypes) {
            names.emplace_back(kernel_name_for(type));
        }
        for (const std::string& name : names) {
            auto pipeline = context.pipeline({name});
            if (!pipeline) {
                return Result<std::unique_ptr<Compute>>::error(
                    pipeline.status());
            }
            compute->impl_->pipelines[name] = *pipeline;
        }
        return Result<std::unique_ptr<Compute>>::ok(std::move(compute));
    }
}

Result<void> Compute::gemv(const MatrixView& matrix,
                           std::span<const float> x,
                           std::span<float> y) {
    const MatrixView mats[] = {matrix};
    const Status status =
        execute(*impl_, mats, x, y, GEMVConfig{}, CallKind::Gemv);
    return Result<void>(status);
}

Result<void> Compute::gemv_batch(std::span<const MatrixView> matrices,
                                 std::span<const float> x,
                                 std::span<float> y) {
    // Keep the documented precedence (unsupported type first) even
    // for a batch whose size is itself invalid.
    for (const MatrixView& matrix : matrices) {
        if (!quant_is_supported(matrix.type)) {
            return Result<void>::error(StatusCode::Unsupported,
                                       "gemv quant type is not supported");
        }
    }
    if (matrices.empty() || matrices.size() > 8) {
        return Result<void>::error(
            StatusCode::InvalidArgument,
            "gemv_batch expects between 1 and 8 matrices");
    }
    const Status status =
        execute(*impl_, matrices, x, y, GEMVConfig{}, CallKind::Batch);
    return Result<void>(status);
}

Result<void> Compute::gemv_tiled(const MatrixView& matrix,
                                 std::span<const float> x,
                                 std::span<float> y,
                                 GEMVConfig config) {
    const MatrixView mats[] = {matrix};
    const Status status = execute(*impl_, mats, x, y, config, CallKind::Tiled);
    return Result<void>(status);
}

ComputeStats Compute::stats() const {
    return impl_ != nullptr ? impl_->stats : ComputeStats{};
}

}  // namespace m1engine
