#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"

namespace m1engine {

class MetalContext;

// ---------------------------------------------------------------------------
// Quantized GEMV dispatch.
//
// Computes y = W * x for a quantized matrix W (rows x cols, row-major,
// `cols` floats per row) without ever materializing a dequantized FP32
// copy of W: the Metal kernel dequantizes each element on the fly from
// the block codecs in the metallib and accumulates the dot product in
// registers. There is no intermediate matrix buffer at any size; the
// "tiled" entry point only partitions the row range into separate
// dispatches inside one command buffer, which is what a very tall
// matrix (for example a 248,320-row LM head) needs anyway.
//
// All entry points are synchronous: they encode one command batch,
// submit it, and wait for completion before returning, so `y` (a host
// span) holds its final values when the call returns Ok. A Compute is
// used from a single thread (the graph thread); it is not thread-safe.
//
// The synchronous host-span interface is deliberate for this stage:
// there is no encode-into-a-caller-owned-batch entry point and no
// device-resident activation path yet, so fused multi-kernel graphs
// cannot be expressed through Compute today. Callers that need that
// must wait for a later compute revision rather than encode around
// this API.
//
// Validation order and error precedence (nothing is written to `y` and
// no command buffer is encoded when validation fails):
//   1. unsupported quant type (QuantType::Unknown or out of enum)
//        -> Unsupported, before any buffer is touched
//   2. GEMVConfig problems: split_k != 1 -> Unsupported;
//      rows_per_threadgroup outside [1, 256] -> InvalidArgument
//   3. shape problems: zero rows/cols, cols not a multiple of the
//      type's block value count, row_stride smaller than one packed
//      row, `bytes` smaller than the matrix extent, null data with no
//      native buffer, x/y span sizes not matching cols/rows
//        -> InvalidArgument
//
// `supported_quant` covers the eleven shipped quant types, IQ4_NL
// included; GEMV over a PLE-style IQ4_NL matrix is well-defined even
// though lookup tables normally do not need a GEMV.
// ---------------------------------------------------------------------------

// True for every quant type the GEMV dispatch accepts.
[[nodiscard]] bool supported_quant(QuantType type) noexcept;

// One quantized matrix, row-major. `data` points at the first block of
// row 0 and `bytes` is the extent of the backing storage from `data`;
// it must cover at least (rows-1)*row_stride + packed_row_bytes (the
// last row does not need its padding), and may be larger (for example
// a page-padded expert slice); only the covered extent is ever read.
// `row_stride` is in bytes; 0 means rows are packed back to back at
// the type's packed row size. A padded stride lets the same view
// describe arena/expert slices whose rows are not contiguous.
//
// When `buffer_native` is non-null it is an opaque MTLBuffer* and the
// matrix is read in place from `buffer_offset` inside that buffer with
// no copy; `data` must then be null or point at that same location
// (shared-memory contents plus offset), as with an arena carve, and
// `bytes` is advisory only (0 is fine): the buffer's own length is
// checked against the matrix extent instead. When `buffer_native` is
// null, `data` must point to host-readable storage covering `bytes`;
// the implementation wraps it without copying when the allocator
// allows and copies the needed extent through a temporary shared
// buffer otherwise (counted in ComputeStats::bytes_copied_in).
struct MatrixView {
    const void* data = nullptr;
    std::uint64_t bytes = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    QuantType type = QuantType::Unknown;
    std::uint32_t row_stride = 0;  // bytes; 0 = packed rows
    void* buffer_native = nullptr; // opaque MTLBuffer*, borrowed
    std::uint64_t buffer_offset = 0;
};

struct GEMVConfig {
    // Rows one threadgroup computes sequentially. Higher values reuse
    // the loaded activation vector across rows at the cost of fewer,
    // longer-running threadgroups.
    std::uint32_t rows_per_threadgroup = 4;
    // Column splits. Only 1 is implemented; any other value reports
    // Unsupported rather than silently running unsplit.
    std::uint32_t split_k = 1;
    // Reserved: accepted and recorded, currently without effect. The
    // memory-bound GEMV kernels use a threadgroup reduction, not
    // simdgroup matrix units.
    bool use_simdgroup_matrix = true;
    // Rows per dispatch in gemv_tiled; 0 selects an internal default
    // (bounded so one dispatch stays well inside Metal grid limits).
    // Values above that bound are clamped internally. Tiling changes
    // only dispatch partitioning, never result layout.
    std::uint32_t tile_rows = 0;
};

struct ComputeStats {
    std::uint64_t gemv_calls = 0;
    std::uint64_t batch_calls = 0;
    std::uint64_t tiled_calls = 0;
    // Command batches submitted and awaited successfully.
    std::uint64_t command_batches = 0;
    // Encoder dispatches encoded across all calls.
    std::uint64_t dispatches = 0;
    // Bytes copied into temporary Metal buffers because zero-copy
    // wrapping was unavailable (inputs in, outputs back out).
    std::uint64_t bytes_copied_in = 0;
    std::uint64_t bytes_copied_out = 0;
};

class Compute {
public:
    // Resolves every GEMV pipeline (one specialized kernel per quant
    // type, plus the generic runtime-dispatched kernel) against the
    // context's library; a missing kernel fails here rather than at
    // first use. `context` is borrowed and must outlive the Compute.
    [[nodiscard]] static Result<std::unique_ptr<Compute>> create(MetalContext& context);

    ~Compute();

    Compute(const Compute&) = delete;
    Compute& operator=(const Compute&) = delete;
    Compute(Compute&&) = delete;
    Compute& operator=(Compute&&) = delete;

    // y (rows) = W * x (cols). x.size() must equal W.cols and
    // y.size() must equal W.rows.
    [[nodiscard]] Result<void> gemv(const MatrixView& matrix,
                                    std::span<const float> x,
                                    std::span<float> y);

    // Applies 1..8 matrices to the same input vector in ONE command
    // batch. Every matrix must have cols == x.size(); outputs are
    // concatenated into y in matrix order, so y.size() must equal the
    // sum of the matrices' rows. This is the shape needed to run a
    // handful of expert/shared projections for one token without a
    // command buffer per matrix. Zero or more than eight matrices is
    // InvalidArgument.
    [[nodiscard]] Result<void> gemv_batch(std::span<const MatrixView> matrices,
                                          std::span<const float> x,
                                          std::span<float> y);

    // gemv with an explicit config: row tiling and rows-per-
    // threadgroup partitioning. The result is identical to gemv();
    // the config only changes how the work is partitioned, and no
    // dequantized intermediate is allocated at any tile size.
    [[nodiscard]] Result<void> gemv_tiled(const MatrixView& matrix,
                                          std::span<const float> x,
                                          std::span<float> y,
                                          GEMVConfig config);

    [[nodiscard]] ComputeStats stats() const;

private:
    Compute();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace m1engine
