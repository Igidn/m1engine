// Host indexer and synchronous paged-attention dispatch.
//
// The indexer is plain host C++ (deterministic float scoring, see the
// header contract). The attention path validates everything and gathers
// every selected block through KVStore::get BEFORE encoding anything, so
// a swapped/missing block fails with the store's typed status and the
// output span untouched. Gathered raw stored bytes are staged into
// contiguous buffers (the stand-in for a device-side gather ring at this
// stage); the kernel dequantizes per element and runs an online softmax.
// No dense [tokens x heads x dim] KV buffer is built anywhere.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/attention/qsa.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "m1engine/metal/context.hpp"

namespace m1engine {
namespace {

constexpr const char* kKernelFp4 = "m1engine_qsa_fp4_paged_attn";
constexpr const char* kKernelFp16 = "m1engine_qsa_fp16_paged_attn";
// Upper bound on threadgroups in one dispatch (grid width limit stays
// comfortably below the hardware cap); larger query chunks are split
// into several dispatches inside the one command batch.
constexpr std::uint64_t kMaxGroupsPerDispatch = 32767;

// Must match M1QsaParams in the kernel source exactly.
struct KernelParams {
    std::uint32_t q_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t num_queries;
    std::uint32_t query_offset;
    std::uint32_t num_tokens;
    std::uint32_t position0;
    std::uint32_t gqa_group;
    std::uint32_t nvfp4;
    std::uint32_t k_bytes_per_head;
    std::uint32_t token_stride_bytes;
    std::uint32_t reserved;
    float scale;
};
static_assert(sizeof(KernelParams) == 52);

[[nodiscard]] Status invalid(const char* message) noexcept {
    return Status::error(StatusCode::InvalidArgument, message);
}

// Complete groups among the first min(n_tokens, position+1) tokens.
[[nodiscard]] std::uint32_t complete_groups(std::uint32_t n_tokens,
                                            std::uint32_t position,
                                            std::uint32_t group_size) noexcept {
    const std::uint64_t available =
        std::min<std::uint64_t>(n_tokens, static_cast<std::uint64_t>(position) + 1);
    return static_cast<std::uint32_t>(available / group_size);
}

// --- Indexer core -----------------------------------------------------------

[[nodiscard]] Result<QSAIndex> build_index_impl(const QSAConfig& config,
                                                std::span<const float> index_q,
                                                std::span<const float> keys,
                                                std::uint32_t n_tokens,
                                                std::uint32_t position,
                                                bool pooled) {
    try {
        if (const Status status = qsa_validate_config(config); !status) {
            return Result<QSAIndex>::error(status);
        }
        const std::uint64_t q_elems = static_cast<std::uint64_t>(config.index_q_heads) *
                                      config.index_dim;
        if (index_q.size() != q_elems) {
            return Result<QSAIndex>::error(StatusCode::InvalidArgument,
                                           "qsa index_q size mismatch");
        }
        const std::uint32_t complete =
            complete_groups(n_tokens, position, config.group_size);
        const std::uint64_t expected_keys =
            static_cast<std::uint64_t>(pooled ? complete : n_tokens) *
            config.index_dim;
        if (keys.size() != expected_keys) {
            return Result<QSAIndex>::error(StatusCode::InvalidArgument,
                                           "qsa indexer key size mismatch");
        }

        const float sqrt_dim = std::sqrt(static_cast<float>(config.index_dim));
        std::vector<float> scores(complete);
        std::vector<float> pooled_key(config.index_dim);
        for (std::uint32_t g = 0; g < complete; ++g) {
            if (pooled) {
                const float* row = keys.data() +
                                   static_cast<std::size_t>(g) * config.index_dim;
                std::copy(row, row + config.index_dim, pooled_key.begin());
            } else {
                std::fill(pooled_key.begin(), pooled_key.end(), 0.0f);
                for (std::uint32_t i = 0; i < config.group_size; ++i) {
                    const float* row =
                        keys.data() +
                        (static_cast<std::size_t>(g) * config.group_size + i) *
                            config.index_dim;
                    for (std::uint32_t d = 0; d < config.index_dim; ++d) {
                        pooled_key[d] += row[d];
                    }
                }
                const float inv_group = 1.0f / static_cast<float>(config.group_size);
                for (float& v : pooled_key) {
                    v *= inv_group;
                }
            }
            float score_sum = 0.0f;
            for (std::uint32_t h = 0; h < config.index_q_heads; ++h) {
                const float* q_row =
                    index_q.data() +
                    static_cast<std::size_t>(h) * config.index_dim;
                float dot = 0.0f;
                for (std::uint32_t d = 0; d < config.index_dim; ++d) {
                    dot += q_row[d] * pooled_key[d];
                }
                score_sum += dot / sqrt_dim;
            }
            scores[g] = score_sum / static_cast<float>(config.index_q_heads);
        }

        std::vector<std::uint32_t> ranked(complete);
        for (std::uint32_t g = 0; g < complete; ++g) {
            ranked[g] = g;
        }
        std::sort(ranked.begin(), ranked.end(),
                  [&scores](std::uint32_t a, std::uint32_t b) {
                      const float sa = scores[a];
                      const float sb = scores[b];
                      const bool fa = std::isfinite(sa);
                      const bool fb = std::isfinite(sb);
                      if (fa != fb) {
                          return fa;  // finite scores rank first
                      }
                      if (fa && sa != sb) {
                          return sa > sb;  // descending score
                      }
                      return a < b;  // ties (incl. non-finite): lower id
                  });
        const std::uint32_t take = std::min(config.top_groups, complete);
        ranked.resize(take);
        std::sort(ranked.begin(), ranked.end());  // stable ascending order

        QSAIndex index;
        index.selected_groups = std::move(ranked);
        index.group_scores = std::move(scores);
        index.n_tokens = n_tokens;
        index.position = position;
        index.group_size = config.group_size;
        return Result<QSAIndex>::ok(std::move(index));
    } catch (const std::bad_alloc&) {
        return Result<QSAIndex>::error(StatusCode::OutOfMemory,
                                       "out of memory in qsa index build");
    } catch (...) {
        return Result<QSAIndex>::error(StatusCode::Internal,
                                       "unexpected failure in qsa index build");
    }
}

[[nodiscard]] Result<std::vector<std::uint32_t>> select_blocks_impl(
    const QSAIndex& index, std::uint32_t group_size, std::uint32_t n_tokens,
    std::uint32_t position) {
    try {
        if (group_size == 0 || index.group_size == 0 ||
            group_size != index.group_size) {
            return Result<std::vector<std::uint32_t>>::error(
                StatusCode::InvalidArgument, "qsa select_blocks group size mismatch");
        }
        for (std::size_t i = 0; i < index.selected_groups.size(); ++i) {
            const std::uint64_t g = index.selected_groups[i];
            if (i > 0 && g <= index.selected_groups[i - 1]) {
                return Result<std::vector<std::uint32_t>>::error(
                    StatusCode::InvalidArgument,
                    "qsa selected groups are not strictly ascending");
            }
            const std::uint64_t first = g * group_size;
            const std::uint64_t last = first + group_size - 1;
            if (last >= n_tokens || last > position) {
                return Result<std::vector<std::uint32_t>>::error(
                    StatusCode::InvalidArgument,
                    "qsa selected group is not complete at this position");
            }
        }
        const std::uint64_t complete =
            complete_groups(n_tokens, position, group_size);
        const std::uint64_t tail_start = complete * group_size;
        const std::uint64_t limit =
            std::min<std::uint64_t>(n_tokens, static_cast<std::uint64_t>(position) + 1);
        std::vector<std::uint32_t> tokens;
        tokens.reserve(index.selected_groups.size() * group_size +
                       static_cast<std::size_t>(limit - tail_start));
        for (const std::uint32_t g : index.selected_groups) {
            const std::uint64_t first = static_cast<std::uint64_t>(g) * group_size;
            for (std::uint32_t i = 0; i < group_size; ++i) {
                tokens.push_back(static_cast<std::uint32_t>(first + i));
            }
        }
        for (std::uint64_t t = tail_start; t < limit; ++t) {
            tokens.push_back(static_cast<std::uint32_t>(t));
        }
        return Result<std::vector<std::uint32_t>>::ok(std::move(tokens));
    } catch (const std::bad_alloc&) {
        return Result<std::vector<std::uint32_t>>::error(
            StatusCode::OutOfMemory, "out of memory in qsa select_blocks");
    } catch (...) {
        return Result<std::vector<std::uint32_t>>::error(
            StatusCode::Internal, "unexpected failure in qsa select_blocks");
    }
}

// --- Attention core ---------------------------------------------------------

struct QSAData {
    MetalContext* context = nullptr;
    std::unordered_map<std::string, void*> pipelines;  // name -> MTLComputePipelineState*
    QSAStats stats{};
};

enum class CallKind { Attention, Decode, Prefill };

struct WrappedBuffer {
    id<MTLBuffer> buffer = nil;
    bool copied = false;
};

// Zero-copy wrap when possible, copying wrap otherwise (same strategy as
// the GEMV dispatch).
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

// True when the two byte ranges overlap at all. Empty ranges (null or
// zero-length spans) never overlap. The kernel zeroes its output
// accumulator before reading q, so any q/out overlap would corrupt
// scoring; callers must reject it before gather/encoding.
[[nodiscard]] bool spans_overlap(const void* a_ptr, std::size_t a_bytes,
                                 const void* b_ptr,
                                 std::size_t b_bytes) noexcept {
    if (a_ptr == nullptr || b_ptr == nullptr || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a_ptr);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b_ptr);
    const auto a_end = a_begin + static_cast<std::uintptr_t>(a_bytes);
    const auto b_end = b_begin + static_cast<std::uintptr_t>(b_bytes);
    return a_begin < b_end && b_begin < a_end;
}

// Decode is exactly one query row. Checked at both decode entry points
// (and again in execute, which they funnel through) before any
// gather/encoding, so `out` stays untouched on failure.
[[nodiscard]] Status validate_decode_single_row(
    const QSAConfig& config, std::span<const float> q) noexcept {
    const std::uint64_t row_elems =
        static_cast<std::uint64_t>(config.q_heads) * config.head_dim;
    if (row_elems == 0 || q.size() != row_elems) {
        return invalid("qsa decode requires exactly one query row");
    }
    return Status::ok();
}

// Largest power of two not exceeding min(256, head_dim); head_dim >= 1.
[[nodiscard]] std::uint32_t threads_per_head(std::uint32_t head_dim) noexcept {
    std::uint32_t limit = std::min<std::uint32_t>(256, head_dim);
    std::uint32_t threads = 1;
    while (threads * 2 <= limit) {
        threads *= 2;
    }
    return threads;
}

[[nodiscard]] Status execute(QSAData& data, KVStore& store, layer_id layer,
                             std::span<const KVBlockId> block_table,
                             std::span<const float> q, std::span<float> out,
                             const QSAConfig& config,
                             std::span<const std::uint32_t> token_indices,
                             std::uint32_t position0, CallKind kind) {
    // 1. Config.
    if (const Status status = qsa_validate_config(config); !status) {
        return status;
    }
    // 2. Config/store agreement (mode, KV heads, head dim).
    const KVConfig& kv = store.config();
    if (kv.kv_heads != config.kv_heads || kv.head_dim != config.head_dim ||
        kv.nvfp4 != config.nvfp4) {
        return invalid("qsa config disagrees with kv store geometry or mode");
    }
    // 3. Shapes.
    const std::uint64_t row_elems =
        static_cast<std::uint64_t>(config.q_heads) * config.head_dim;
    if (q.empty() || q.size() % row_elems != 0) {
        return invalid("qsa q size is not a whole number of query rows");
    }
    if (out.size() != q.size()) {
        return invalid("qsa out size does not match q size");
    }
    // Reject any q/out overlap before gather/encoding: the kernel
    // zeroes the output accumulator before its token loop reads q, so
    // aliased spans would silently score against zeros.
    if (spans_overlap(q.data(), q.size() * sizeof(float), out.data(),
                      out.size() * sizeof(float))) {
        return invalid("qsa q and out spans must not overlap");
    }
    const std::uint64_t num_queries64 = q.size() / row_elems;
    if (num_queries64 > std::numeric_limits<std::uint32_t>::max()) {
        return invalid("qsa query row count overflows");
    }
    if (kind == CallKind::Decode && num_queries64 != 1) {
        return invalid("qsa decode requires exactly one query row");
    }
    const auto num_queries = static_cast<std::uint32_t>(num_queries64);
    const std::uint64_t last_pos64 =
        static_cast<std::uint64_t>(position0) + num_queries - 1;
    if (last_pos64 > std::numeric_limits<std::uint32_t>::max()) {
        return invalid("qsa query positions overflow");
    }

    std::vector<std::uint32_t> effective;
    std::vector<std::byte> staged_k;
    std::vector<std::byte> staged_v;
    const std::uint32_t bytes_per_head =
        config.nvfp4 ? (config.head_dim / kNvfp4BlockElems) * kNvfp4BlockBytes
                     : config.head_dim * 2;
    const std::uint32_t token_stride = config.kv_heads * bytes_per_head;
    try {
        if (token_indices.empty()) {
            effective.resize(block_table.size());
            for (std::uint32_t i = 0; i < block_table.size(); ++i) {
                effective[i] = i;
            }
        } else {
            effective.assign(token_indices.begin(), token_indices.end());
            for (std::size_t i = 0; i < effective.size(); ++i) {
                if (i > 0 && effective[i] <= effective[i - 1]) {
                    return invalid("qsa token_indices are not strictly ascending");
                }
                if (effective[i] >= block_table.size()) {
                    return invalid("qsa token index outside the block table");
                }
                if (effective[i] > last_pos64) {
                    return invalid("qsa token index after the last query position");
                }
            }
        }
        // 4. Gather every selected block before encoding anything. A
        // store error (NotFound for unknown/zero ids, InvalidArgument
        // for swapped/freed/wrong-layer blocks) aborts the call with
        // `out` still untouched.
        staged_k.resize(effective.size() * token_stride);
        staged_v.resize(effective.size() * token_stride);
        for (std::size_t t = 0; t < effective.size(); ++t) {
            auto view = store.get(layer, block_table[effective[t]]);
            if (!view) {
                return view.status();
            }
            if (view->k.size() != token_stride || view->v.size() != token_stride) {
                return invalid("qsa kv view size disagrees with the store mode");
            }
            std::memcpy(staged_k.data() + t * token_stride, view->k.data(),
                        token_stride);
            std::memcpy(staged_v.data() + t * token_stride, view->v.data(),
                        token_stride);
        }
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfMemory,
                             "out of memory in qsa gather");
    } catch (...) {
        return Status::error(StatusCode::Internal,
                             "unexpected failure in qsa gather");
    }

    switch (kind) {
        case CallKind::Attention: ++data.stats.attention_calls; break;
        case CallKind::Decode:    ++data.stats.decode_calls;    break;
        case CallKind::Prefill:   ++data.stats.prefill_calls;   break;
    }
    if (effective.empty()) {
        std::fill(out.begin(), out.end(), 0.0f);
        return Status::ok();
    }

    @autoreleasepool {
        auto* device = (__bridge id<MTLDevice>)data.context->device_native();
        if (device == nil) {
            return Status::error(StatusCode::MetalError,
                                 "qsa has no Metal device");
        }
        const char* kernel_name = config.nvfp4 ? kKernelFp4 : kKernelFp16;
        const auto pipeline_it = data.pipelines.find(kernel_name);
        if (pipeline_it == data.pipelines.end() || pipeline_it->second == nullptr) {
            return Status::error(StatusCode::Unsupported,
                                 "qsa kernel is not available");
        }

        const std::uint64_t q_bytes = q.size() * sizeof(float);
        WrappedBuffer q_buffer{};
        if (!wrap_input(device, q.data(), q_bytes, q_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "qsa failed to allocate the q buffer");
        }
        if (q_buffer.copied) {
            data.stats.bytes_copied_in += q_bytes;
        }
        WrappedBuffer out_buffer{};
        if (!wrap_output(device, out.data(), q_bytes, out_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "qsa failed to allocate the out buffer");
        }
        const bool out_needs_copyback = out_buffer.copied;
        WrappedBuffer k_buffer{};
        if (!wrap_input(device, staged_k.data(), staged_k.size(), k_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "qsa failed to allocate the staged k buffer");
        }
        if (k_buffer.copied) {
            data.stats.bytes_copied_in += staged_k.size();
        }
        WrappedBuffer v_buffer{};
        if (!wrap_input(device, staged_v.data(), staged_v.size(), v_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "qsa failed to allocate the staged v buffer");
        }
        if (v_buffer.copied) {
            data.stats.bytes_copied_in += staged_v.size();
        }
        WrappedBuffer tok_buffer{};
        const std::uint64_t tok_bytes =
            static_cast<std::uint64_t>(effective.size()) * sizeof(std::uint32_t);
        if (!wrap_input(device, effective.data(), tok_bytes, tok_buffer)) {
            return Status::error(StatusCode::OutOfMemory,
                                 "qsa failed to allocate the token buffer");
        }
        if (tok_buffer.copied) {
            data.stats.bytes_copied_in += tok_bytes;
        }

        auto batch = data.context->begin();
        if (!batch) {
            return batch.status();
        }
        id<MTLCommandBuffer> command =
            (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (encoder == nil) {
            (void)data.context->submit(*batch);
            (void)data.context->wait(*batch);
            return Status::error(StatusCode::MetalError,
                                 "qsa failed to create a command encoder");
        }
        [encoder setComputePipelineState:
                      (__bridge id<MTLComputePipelineState>)pipeline_it->second];
        [encoder setBuffer:k_buffer.buffer offset:0 atIndex:0];
        [encoder setBuffer:v_buffer.buffer offset:0 atIndex:1];
        [encoder setBuffer:q_buffer.buffer offset:0 atIndex:2];
        [encoder setBuffer:out_buffer.buffer offset:0 atIndex:3];
        [encoder setBuffer:tok_buffer.buffer offset:0 atIndex:4];

        const float scale = 1.0f / std::sqrt(static_cast<float>(config.head_dim));
        const std::uint32_t threads = threads_per_head(config.head_dim);
        const std::uint64_t rows_per_dispatch = std::max<std::uint64_t>(
            1, kMaxGroupsPerDispatch / config.q_heads);
        for (std::uint32_t row0 = 0; row0 < num_queries;) {
            const std::uint32_t chunk = static_cast<std::uint32_t>(std::min<std::uint64_t>(
                rows_per_dispatch, num_queries - row0));
            const KernelParams params{
                config.q_heads,
                config.kv_heads,
                config.head_dim,
                num_queries,
                row0,
                static_cast<std::uint32_t>(effective.size()),
                position0,
                qsa_gqa_group(config),
                config.nvfp4 ? 1u : 0u,
                bytes_per_head,
                token_stride,
                0u,
                scale,
            };
            const std::uint64_t groups64 =
                static_cast<std::uint64_t>(chunk) * config.q_heads;
            [encoder setBytes:&params length:sizeof(params) atIndex:5];
            [encoder dispatchThreadgroups:MTLSizeMake((NSUInteger)groups64, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            ++data.stats.dispatches;
            row0 += chunk;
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
        if (out_needs_copyback) {
            std::memcpy(out.data(), out_buffer.buffer.contents,
                        static_cast<std::size_t>(q_bytes));
            data.stats.bytes_copied_out += q_bytes;
        }
        return Status::ok();
    }
}

}  // namespace

struct QSA::Impl : QSAData {};

Status qsa_validate_config(const QSAConfig& config) {
    if (config.q_heads == 0 || config.kv_heads == 0 || config.head_dim == 0) {
        return invalid("qsa q_heads/kv_heads/head_dim must be nonzero");
    }
    if (config.q_heads % config.kv_heads != 0) {
        return invalid("qsa q_heads must be divisible by kv_heads");
    }
    if (config.index_q_heads == 0 || config.index_dim == 0) {
        return invalid("qsa index_q_heads/index_dim must be nonzero");
    }
    if (config.index_kv_heads != 1) {
        return invalid("qsa indexer is compressed MQA: index_kv_heads must be 1");
    }
    if (config.group_size == 0) {
        return invalid("qsa group_size must be nonzero");
    }
    if (config.nvfp4 && config.head_dim % kNvfp4BlockElems != 0) {
        return invalid("qsa head_dim must be a multiple of 64 in nvfp4 mode");
    }
    return Status::ok();
}

std::uint32_t qsa_gqa_group(const QSAConfig& config) noexcept {
    return config.kv_heads != 0 ? config.q_heads / config.kv_heads : 0;
}

Result<QSAIndex> qsa_build_index(const QSAConfig& config,
                                 std::span<const float> index_q,
                                 std::span<const float> index_k,
                                 std::uint32_t n_tokens, std::uint32_t position) {
    return build_index_impl(config, index_q, index_k, n_tokens, position, false);
}

Result<QSAIndex> qsa_build_index_pooled(const QSAConfig& config,
                                        std::span<const float> index_q,
                                        std::span<const float> pooled_k,
                                        std::uint32_t n_tokens,
                                        std::uint32_t position) {
    return build_index_impl(config, index_q, pooled_k, n_tokens, position, true);
}

Result<QSAIndex> qsa_build_index(std::span<const float> index_q,
                                 std::span<const float> index_k,
                                 std::uint32_t n_tokens, std::uint32_t position) {
    return qsa_build_index(QSAConfig{}, index_q, index_k, n_tokens, position);
}

Result<QSAIndex> qsa_build_index_pooled(std::span<const float> index_q,
                                        std::span<const float> pooled_k,
                                        std::uint32_t n_tokens,
                                        std::uint32_t position) {
    return qsa_build_index_pooled(QSAConfig{}, index_q, pooled_k, n_tokens, position);
}

Result<std::vector<std::uint32_t>> qsa_select_blocks(const QSAIndex& index,
                                                     const QSAConfig& config,
                                                     std::uint32_t n_tokens,
                                                     std::uint32_t position) {
    return select_blocks_impl(index, config.group_size, n_tokens, position);
}

Result<std::vector<std::uint32_t>> qsa_select_blocks(const QSAIndex& index,
                                                     std::uint32_t n_tokens,
                                                     std::uint32_t position) {
    return select_blocks_impl(index, index.group_size, n_tokens, position);
}

Status qsa_select_blocks(const QSAIndex& index, const QSAConfig& config,
                         std::uint32_t n_tokens, std::uint32_t position,
                         std::vector<std::uint32_t>& out) {
    auto selected = qsa_select_blocks(index, config, n_tokens, position);
    if (!selected) {
        return selected.status();
    }
    out = std::move(*selected);
    return Status::ok();
}

QSA::QSA() = default;

QSA::~QSA() = default;

Result<std::unique_ptr<QSA>> QSA::create(MetalContext& context) {
    return create(context, QSAConfig{});
}

Result<std::unique_ptr<QSA>> QSA::create(MetalContext& context, QSAConfig config) {
    @autoreleasepool {
        if (const Status status = qsa_validate_config(config); !status) {
            return Result<std::unique_ptr<QSA>>::error(status);
        }
        if (context.device_native() == nullptr) {
            return Result<std::unique_ptr<QSA>>::error(StatusCode::MetalError,
                                                       "qsa requires a Metal device");
        }
        auto qsa = std::unique_ptr<QSA>(new QSA());
        qsa->config_ = config;
        qsa->impl_ = std::make_unique<Impl>();
        qsa->impl_->context = &context;
        for (const char* name : {kKernelFp4, kKernelFp16}) {
            auto pipeline = context.pipeline({name});
            if (!pipeline) {
                return Result<std::unique_ptr<QSA>>::error(pipeline.status());
            }
            qsa->impl_->pipelines[name] = pipeline->native;
        }
        return Result<std::unique_ptr<QSA>>::ok(std::move(qsa));
    }
}

Result<void> qsa_attention(QSA& qsa, KVStore& store, const QSARequest& request,
                           const QSAConfig& config) {
    const Status status = execute(*qsa.impl_, store, request.layer,
                                  request.block_table, request.q, request.out,
                                  config, request.token_indices, request.position,
                                  CallKind::Attention);
    return Result<void>(status);
}

Result<void> qsa_decode(QSA& qsa, KVStore& store, layer_id layer,
                        std::span<const KVBlockId> block_table,
                        std::span<const float> q, std::span<float> out,
                        const QSAConfig& config,
                        std::span<const std::uint32_t> token_indices,
                        std::uint32_t position) {
    if (const Status status = validate_decode_single_row(config, q); !status) {
        return Result<void>(status);
    }
    const Status status = execute(*qsa.impl_, store, layer, block_table, q, out,
                                  config, token_indices, position, CallKind::Decode);
    return Result<void>(status);
}

Result<void> qsa_prefill(QSA& qsa, KVStore& store, layer_id layer,
                         std::span<const KVBlockId> block_table,
                         std::span<const float> q, std::span<float> out,
                         const QSAConfig& config,
                         std::span<const std::uint32_t> token_indices,
                         std::uint32_t position0) {
    const Status status = execute(*qsa.impl_, store, layer, block_table, q, out,
                                  config, token_indices, position0, CallKind::Prefill);
    return Result<void>(status);
}

Result<void> QSA::attention(KVStore& store, const QSARequest& request) {
    return qsa_attention(*this, store, request, config_);
}

Result<void> QSA::decode(KVStore& store, layer_id layer,
                         std::span<const KVBlockId> block_table,
                         std::span<const float> q, std::span<float> out,
                         std::span<const std::uint32_t> token_indices,
                         std::uint32_t position) {
    if (const Status status = validate_decode_single_row(config_, q); !status) {
        return Result<void>(status);
    }
    return qsa_decode(*this, store, layer, block_table, q, out, config_,
                      token_indices, position);
}

Result<void> QSA::prefill(KVStore& store, layer_id layer,
                          std::span<const KVBlockId> block_table,
                          std::span<const float> q, std::span<float> out,
                          std::span<const std::uint32_t> token_indices,
                          std::uint32_t position0) {
    return qsa_prefill(*this, store, layer, block_table, q, out, config_,
                       token_indices, position0);
}

QSAStats QSA::stats() const {
    return impl_ != nullptr ? impl_->stats : QSAStats{};
}

}  // namespace m1engine
