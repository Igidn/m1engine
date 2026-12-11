// Checks for the quantized GEMV dispatch: CPU-vs-Metal tolerance on
// small matrices for every quant type, a full LM-head-shaped matrix
// (248,320 rows x 2,048 cols) per type, batched calls in one command
// batch, the tiled path, padded row strides, arena-native (zero-copy)
// matrix views, and the validation/error contract.
// Objective-C++ because MetalContext and the arena's native buffer
// handle are ObjC++-side types, as in the quant and memory tests.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "m1engine/compute/gemv.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"
#include "m1engine/quant/blocks.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::printf("FAIL (line %d): %s\n", line, expression);
        ++failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

using namespace m1engine;

constexpr QuantType kAllTypes[] = {
    QuantType::IQ2_XXS, QuantType::IQ2_XS, QuantType::IQ2_S,
    QuantType::IQ3_S,   QuantType::IQ4_XS, QuantType::IQ4_NL,
    QuantType::Q4_K,    QuantType::Q5_K,   QuantType::Q6_K,
    QuantType::Q8_0,    QuantType::BF16,
};

// Deterministic xorshift32 byte/value source for synthetic data.
struct Rng {
    std::uint32_t state;
    explicit Rng(std::uint32_t seed) : state(seed != 0 ? seed : 0x9e3779b9u) {}
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    std::uint8_t byte() { return static_cast<std::uint8_t>(next() & 0xffu); }
    float unit_half() {  // in [-0.5, 0.5)
        return (static_cast<float>(next() >> 8) * (1.0f / 16777216.0f) - 0.5f);
    }
};

void put_u16_le(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

std::uint32_t seed_for(QuantType type, std::uint32_t salt) {
    return 0x1234567u + static_cast<std::uint32_t>(type) * 0x9e3779b9u +
           salt * 0x85ebca6bu;
}

// Synthetic quantized matrix with sane scales: random payload bytes,
// but every block scale is pinned to a small finite FP16 value
// (0.5, and 0.25 for the Q4_K/Q5_K minimum) so dot products stay
// finite. BF16 elements are generated as in-range floats instead.
std::vector<std::uint8_t> make_matrix(QuantType type, std::uint32_t rows,
                                      std::uint32_t cols,
                                      std::uint32_t row_stride,
                                      std::uint32_t salt) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t blocks_per_row = cols / layout.values;
    const std::uint32_t packed = blocks_per_row * layout.bytes;
    const std::uint32_t stride = row_stride != 0 ? row_stride : packed;
    std::vector<std::uint8_t> bytes(
        static_cast<std::size_t>(rows) * stride);
    Rng rng(seed_for(type, salt));
    if (type == QuantType::BF16) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            std::uint8_t* row_ptr = bytes.data() + static_cast<std::size_t>(r) * stride;
            for (std::uint32_t c = 0; c < cols; ++c) {
                const float v = rng.unit_half() * 2.0f;
                std::uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof(bits));
                put_u16_le(row_ptr + 2 * c,
                           static_cast<std::uint16_t>(bits >> 16));
            }
        }
        return bytes;
    }
    for (std::uint8_t& b : bytes) {
        b = rng.byte();
    }
    const std::uint32_t scale_off = type == QuantType::Q6_K ? 208 : 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row_ptr = bytes.data() + static_cast<std::size_t>(r) * stride;
        for (std::uint32_t blk = 0; blk < blocks_per_row; ++blk) {
            std::uint8_t* block_ptr = row_ptr + blk * layout.bytes;
            put_u16_le(block_ptr + scale_off, 0x3800);  // d = 0.5
            if (type == QuantType::Q4_K || type == QuantType::Q5_K) {
                put_u16_le(block_ptr + 2, 0x3400);  // dmin = 0.25
            }
        }
    }
    return bytes;
}

std::vector<float> make_x(std::uint32_t cols, std::uint32_t seed) {
    Rng rng(seed | 1u);
    std::vector<float> x(cols);
    for (float& v : x) {
        v = rng.unit_half();
    }
    return x;
}

MatrixView view_of(const std::vector<std::uint8_t>& bytes, QuantType type,
                   std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t row_stride = 0) {
    MatrixView view{};
    view.data = bytes.data();
    view.bytes = bytes.size();
    view.rows = rows;
    view.cols = cols;
    view.type = type;
    view.row_stride = row_stride;
    return view;
}

struct Expected {
    std::vector<float> y;
    std::vector<double> abs_scale;  // per-row sum |w*x| for tolerances
};

// CPU reference: dequantize one row at a time (never a full FP32
// matrix) and accumulate in double.
Expected cpu_reference(QuantType type, const std::uint8_t* data,
                       std::uint32_t rows, std::uint32_t cols,
                       std::uint32_t row_stride,
                       const std::vector<float>& x) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t packed = (cols / layout.values) * layout.bytes;
    const std::uint32_t stride = row_stride != 0 ? row_stride : packed;
    Expected expected;
    expected.y.assign(rows, 0.0f);
    expected.abs_scale.assign(rows, 0.0);
    std::vector<float> row_values(cols);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const Status status =
            dequantize_row_cpu(type, data + static_cast<std::size_t>(r) * stride,
                               packed, row_values.data(), cols);
        CHECK(status.is_ok());
        double sum = 0.0;
        double abs_sum = 0.0;
        for (std::uint32_t c = 0; c < cols; ++c) {
            const double product =
                static_cast<double>(row_values[c]) * x[c];
            sum += product;
            abs_sum += std::fabs(product);
        }
        expected.y[r] = static_cast<float>(sum);
        expected.abs_scale[r] = abs_sum;
    }
    return expected;
}

// Compares a finished y against the reference slice starting at
// `offset` in `expected`. Tolerance is scaled by the row's sum of
// |w*x|, which bounds both the dequant FMA-contraction difference
// and the different summation order (serial CPU vs tree reduction).
bool matches(const std::vector<float>& got, const Expected& expected,
             std::size_t offset, const char* label) {
    for (std::size_t i = 0; i < expected.y.size(); ++i) {
        const double want = expected.y[i];
        const double tol = 1e-4 + 1e-4 * expected.abs_scale[i];
        const double diff = std::fabs(static_cast<double>(got[offset + i]) - want);
        if (!(diff <= tol) || !std::isfinite(got[offset + i])) {
            std::printf("%s row %zu: got %.9g want %.9g (diff %.3g tol %.3g)\n",
                        label, offset + i, static_cast<double>(got[offset + i]),
                        want, diff, tol);
            return false;
        }
    }
    return true;
}

bool all_sentinel(const std::vector<float>& y, float sentinel) {
    for (const float v : y) {
        if (v != sentinel) {
            return false;
        }
    }
    return true;
}

constexpr float kSentinel = 12345.0f;

void test_supported_and_errors(Compute& compute) {
    for (const QuantType type : kAllTypes) {
        CHECK(supported_quant(type));
    }
    CHECK(!supported_quant(QuantType::Unknown));
    CHECK(!supported_quant(static_cast<QuantType>(99)));

    const auto bytes = make_matrix(QuantType::Q4_K, 4, 256, 0, 1);
    const auto x = make_x(256, 7);
    std::vector<float> y(4, kSentinel);
    const auto valid = view_of(bytes, QuantType::Q4_K, 4, 256);

    // Unsupported types report Unsupported and touch nothing.
    {
        MatrixView bad = valid;
        bad.type = QuantType::Unknown;
        CHECK(compute.gemv(bad, x, y).status().code == StatusCode::Unsupported);
        CHECK(all_sentinel(y, kSentinel));
        bad.type = static_cast<QuantType>(99);
        CHECK(compute.gemv(bad, x, y).status().code == StatusCode::Unsupported);
        GEMVConfig split{};
        split.split_k = 2;
        CHECK(compute.gemv_tiled(valid, x, y, split).status().code ==
              StatusCode::Unsupported);
        CHECK(all_sentinel(y, kSentinel));
    }
    // Bad configs.
    {
        GEMVConfig config{};
        config.rows_per_threadgroup = 0;
        CHECK(compute.gemv_tiled(valid, x, y, config).status().code ==
              StatusCode::InvalidArgument);
        config.rows_per_threadgroup = 257;
        CHECK(compute.gemv_tiled(valid, x, y, config).status().code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel(y, kSentinel));
    }
    // Shape problems.
    {
        MatrixView bad = valid;
        bad.data = nullptr;
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);

        bad = valid;
        bad.rows = 0;
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);

        bad = valid;
        bad.cols = 255;  // not a whole number of Q4_K blocks
        std::vector<float> x255(255, 0.0f);
        CHECK(compute.gemv(bad, x255, y).status().code ==
              StatusCode::InvalidArgument);

        bad = valid;
        bad.bytes -= 1;  // extent too small
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);

        bad = valid;
        bad.row_stride = 100;  // smaller than one packed Q4_K row (144)
        bad.bytes = 4 * 256;
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);

        std::vector<float> short_x(255, 0.0f);
        CHECK(compute.gemv(valid, short_x, y).status().code ==
              StatusCode::InvalidArgument);
        std::vector<float> short_y(3, kSentinel);
        CHECK(compute.gemv(valid, x, short_y).status().code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel(y, kSentinel));
    }
    // Batch contract: 1..8 matrices, validated as a whole first.
    {
        std::vector<MatrixView> none;
        CHECK(compute.gemv_batch(none, x, y).status().code ==
              StatusCode::InvalidArgument);
        std::vector<MatrixView> nine(9, valid);
        std::vector<float> big_y(36, kSentinel);
        CHECK(compute.gemv_batch(nine, x, big_y).status().code ==
              StatusCode::InvalidArgument);
        // Unsupported type outranks the batch-size error.
        nine[4].type = QuantType::Unknown;
        CHECK(compute.gemv_batch(nine, x, big_y).status().code ==
              StatusCode::Unsupported);
        CHECK(all_sentinel(big_y, kSentinel));

        MatrixView bad = valid;
        bad.type = QuantType::Unknown;
        const MatrixView mats[] = {valid, bad, valid};
        std::vector<float> y12(12, kSentinel);
        CHECK(compute.gemv_batch(mats, x, y12).status().code ==
              StatusCode::Unsupported);
        CHECK(all_sentinel(y12, kSentinel));
    }
}

void test_small_all_types(Compute& compute) {
    for (const QuantType type : kAllTypes) {
        constexpr std::uint32_t kRows = 64;
        constexpr std::uint32_t kCols = 256;
        const auto bytes = make_matrix(type, kRows, kCols, 0, 3);
        const auto x = make_x(kCols, seed_for(type, 11));
        const Expected expected =
            cpu_reference(type, bytes.data(), kRows, kCols, 0, x);
        const MatrixView view = view_of(bytes, type, kRows, kCols);
        std::vector<float> y(kRows, kSentinel);

        CHECK(compute.gemv(view, x, y).is_ok());
        CHECK(matches(y, expected, 0, quant_name(type)));

        GEMVConfig config{};
        config.rows_per_threadgroup = 1;
        config.tile_rows = 7;  // odd tile exercises partial tiles
        std::fill(y.begin(), y.end(), kSentinel);
        const std::uint64_t dispatches_before = compute.stats().dispatches;
        CHECK(compute.gemv_tiled(view, x, y, config).is_ok());
        // 64 rows at 7 rows per dispatch really is tiled: 10 dispatches.
        CHECK(compute.stats().dispatches == dispatches_before + 10);
        CHECK(matches(y, expected, 0, quant_name(type)));

        config.rows_per_threadgroup = 16;
        config.tile_rows = 64;
        config.use_simdgroup_matrix = false;
        std::fill(y.begin(), y.end(), kSentinel);
        const std::uint64_t dispatches_before2 = compute.stats().dispatches;
        CHECK(compute.gemv_tiled(view, x, y, config).is_ok());
        CHECK(compute.stats().dispatches == dispatches_before2 + 1);
        CHECK(matches(y, expected, 0, quant_name(type)));
    }
}

void test_row_stride(Compute& compute) {
    const QuantType types[] = {QuantType::Q4_K, QuantType::Q8_0,
                               QuantType::BF16, QuantType::IQ2_S};
    for (const QuantType type : types) {
        constexpr std::uint32_t kRows = 33;
        constexpr std::uint32_t kCols = 256;
        const BlockLayout layout = block_layout(type);
        const std::uint32_t packed =
            (kCols / layout.values) * layout.bytes;
        const std::uint32_t stride = packed + 64;
        const auto bytes = make_matrix(type, kRows, kCols, stride, 5);
        const auto x = make_x(kCols, seed_for(type, 13));
        const Expected expected =
            cpu_reference(type, bytes.data(), kRows, kCols, stride, x);
        std::vector<float> y(kRows, kSentinel);

        const MatrixView view = view_of(bytes, type, kRows, kCols, stride);
        CHECK(compute.gemv(view, x, y).is_ok());
        CHECK(matches(y, expected, 0, quant_name(type)));

        // The last row does not need its padding bytes in `bytes`.
        MatrixView trimmed = view;
        trimmed.bytes =
            static_cast<std::uint64_t>(kRows - 1) * stride + packed;
        std::fill(y.begin(), y.end(), kSentinel);
        CHECK(compute.gemv(trimmed, x, y).is_ok());
        CHECK(matches(y, expected, 0, quant_name(type)));
    }
}

void test_batch(Compute& compute) {
    constexpr std::uint32_t kCols = 512;
    const auto x = make_x(kCols, 99);
    for (std::uint32_t count = 1; count <= 8; ++count) {
        std::vector<std::vector<std::uint8_t>> storage;
        std::vector<MatrixView> mats;
        std::vector<Expected> expecteds;
        std::uint32_t total_rows = 0;
        for (std::uint32_t i = 0; i < count; ++i) {
            const QuantType type = kAllTypes[(count + i) % 11];
            const std::uint32_t rows = 17 + i * 13;
            storage.push_back(make_matrix(type, rows, kCols, 0, 21 + i));
            mats.push_back(view_of(storage.back(), type, rows, kCols));
            expecteds.push_back(cpu_reference(type, storage.back().data(),
                                              rows, kCols, 0, x));
            total_rows += rows;
        }
        std::vector<float> y(total_rows, kSentinel);
        const ComputeStats before = compute.stats();
        CHECK(compute.gemv_batch(mats, x, y).is_ok());
        const ComputeStats after = compute.stats();
        // One command batch for the whole call, one dispatch per
        // (small) matrix.
        CHECK(after.command_batches == before.command_batches + 1);
        CHECK(after.batch_calls == before.batch_calls + 1);
        CHECK(after.dispatches == before.dispatches + count);
        std::size_t offset = 0;
        for (const Expected& expected : expecteds) {
            CHECK(matches(y, expected, offset, "batch"));
            offset += expected.y.size();
        }
    }
}

void test_native_arena_buffer(Compute& compute, MetalContext& context) {
    @autoreleasepool {
        ArenaConfig config{};
        config.total_bytes = 4ull << 20;
        auto created = Arena::create(context, config);
        CHECK(created.has_value());
        if (!created) {
            return;
        }
        auto arena = std::move(*created);

        constexpr QuantType kType = QuantType::Q5_K;
        constexpr std::uint32_t kRows = 48;
        constexpr std::uint32_t kCols = 256;
        const auto bytes = make_matrix(kType, kRows, kCols, 0, 31);
        const auto x = make_x(kCols, seed_for(kType, 17));
        const Expected expected =
            cpu_reference(kType, bytes.data(), kRows, kCols, 0, x);

        auto region = arena->allocate(RegionKind::Backbone,
                                      4096 + bytes.size(), 4096);
        CHECK(region.has_value());
        if (!region) {
            return;
        }
        std::byte* matrix_ptr = region->bytes.data() + 4096;
        std::memcpy(matrix_ptr, bytes.data(), bytes.size());

        void* native = arena->buffer_native(RegionKind::Backbone);
        auto* buffer = (__bridge id<MTLBuffer>)native;
        CHECK(buffer != nil);
        const std::uint64_t offset = static_cast<std::uint64_t>(
            matrix_ptr - static_cast<std::byte*>(buffer.contents));

        MatrixView view{};
        view.data = matrix_ptr;
        view.bytes = bytes.size();
        view.rows = kRows;
        view.cols = kCols;
        view.type = kType;
        view.buffer_native = native;
        view.buffer_offset = offset;

        std::vector<float> y(kRows, kSentinel);
        CHECK(compute.gemv(view, x, y).is_ok());
        CHECK(matches(y, expected, 0, "native"));

        // A native view may omit `data` and `bytes` entirely; the
        // buffer length is authoritative then.
        MatrixView native_only = view;
        native_only.data = nullptr;
        native_only.bytes = 0;
        std::fill(y.begin(), y.end(), kSentinel);
        CHECK(compute.gemv(native_only, x, y).is_ok());
        CHECK(matches(y, expected, 0, "native")); 

        // A data pointer that disagrees with the native offset is
        // rejected before encoding.
        MatrixView bad = view;
        bad.buffer_offset = 0;
        std::fill(y.begin(), y.end(), kSentinel);
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel(y, kSentinel));

        // An extent running past the end of the native buffer too.
        bad = view;
        bad.data = nullptr;
        bad.buffer_offset = buffer.length - 8;
        CHECK(compute.gemv(bad, x, y).status().code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel(y, kSentinel));
    }
}

// Boundary shapes the main sweeps do not hit: the narrowest legal
// column count per type (one block, so threadgroups below 256 wide
// and, for BF16, a single thread), a one-row matrix, a tile size
// that is not a multiple of rows_per_threadgroup, a tile at the
// Metal dispatch-group cap, an unaligned host subspan, and repeated
// calls producing bit-identical output.
void test_edges(Compute& compute) {
    for (const QuantType type : kAllTypes) {
        const std::uint32_t cols = block_values(type);
        for (const std::uint32_t rows : {1u, 5u}) {
            const auto bytes = make_matrix(type, rows, cols, 0, 61);
            const auto x = make_x(cols, seed_for(type, 67));
            const Expected expected =
                cpu_reference(type, bytes.data(), rows, cols, 0, x);
            const MatrixView view = view_of(bytes, type, rows, cols);
            std::vector<float> y(rows, kSentinel);
            CHECK(compute.gemv(view, x, y).is_ok());
            CHECK(matches(y, expected, 0, quant_name(type)));

            GEMVConfig config{};
            config.rows_per_threadgroup = 256;
            config.tile_rows = 1;
            std::fill(y.begin(), y.end(), kSentinel);
            CHECK(compute.gemv_tiled(view, x, y, config).is_ok());
            CHECK(matches(y, expected, 0, quant_name(type)));
        }
    }

    // Tile size not a multiple of rows_per_threadgroup (mid-matrix
    // chunks end mid-threadgroup).
    {
        constexpr std::uint32_t kRows = 100;
        constexpr std::uint32_t kCols = 256;
        const auto bytes = make_matrix(QuantType::Q4_K, kRows, kCols, 0, 71);
        const auto x = make_x(kCols, seed_for(QuantType::Q4_K, 73));
        const Expected expected = cpu_reference(
            QuantType::Q4_K, bytes.data(), kRows, kCols, 0, x);
        const MatrixView view = view_of(bytes, QuantType::Q4_K, kRows, kCols);
        std::vector<float> y(kRows, kSentinel);
        GEMVConfig config{};
        config.rows_per_threadgroup = 4;
        config.tile_rows = 10;
        const std::uint64_t dispatches_before = compute.stats().dispatches;
        const std::uint64_t tiled_before = compute.stats().tiled_calls;
        CHECK(compute.gemv_tiled(view, x, y, config).is_ok());
        CHECK(compute.stats().dispatches == dispatches_before + 10);
        CHECK(compute.stats().tiled_calls == tiled_before + 1);
        CHECK(matches(y, expected, 0, "tile-remainder"));

        // Repeated calls are deterministic, bit for bit.
        std::vector<float> again(kRows, kSentinel);
        CHECK(compute.gemv(view, x, again).is_ok());
        CHECK(std::memcmp(y.data(), again.data(),
                          kRows * sizeof(float)) == 0);
    }

    // A tile larger than the dispatch-group cap is split into
    // cap-sized dispatches instead of exceeding Metal's grid limit.
    {
        constexpr std::uint32_t kRows = 40000;
        constexpr std::uint32_t kCols = 256;
        const auto bytes = make_matrix(QuantType::Q8_0, kRows, kCols, 0, 79);
        const auto x = make_x(kCols, seed_for(QuantType::Q8_0, 83));
        const Expected expected = cpu_reference(
            QuantType::Q8_0, bytes.data(), kRows, kCols, 0, x);
        const MatrixView view = view_of(bytes, QuantType::Q8_0, kRows, kCols);
        std::vector<float> y(kRows, kSentinel);
        GEMVConfig config{};
        config.rows_per_threadgroup = 1;
        config.tile_rows = 40000;
        const std::uint64_t dispatches_before = compute.stats().dispatches;
        CHECK(compute.gemv_tiled(view, x, y, config).is_ok());
        CHECK(compute.stats().dispatches == dispatches_before + 2);
        CHECK(matches(y, expected, 0, "dispatch-cap"));
    }

    // Host matrix at an unaligned offset inside a larger allocation.
    {
        constexpr std::uint32_t kRows = 16;
        constexpr std::uint32_t kCols = 256;
        const auto raw = make_matrix(QuantType::Q4_K, kRows, kCols, 0, 89);
        std::vector<std::uint8_t> storage(3, 0xabu);
        storage.insert(storage.end(), raw.begin(), raw.end());
        const auto x = make_x(kCols, seed_for(QuantType::Q4_K, 97));
        const Expected expected = cpu_reference(
            QuantType::Q4_K, raw.data(), kRows, kCols, 0, x);
        MatrixView view{};
        view.data = storage.data() + 3;
        view.bytes = raw.size();
        view.rows = kRows;
        view.cols = kCols;
        view.type = QuantType::Q4_K;
        std::vector<float> y(kRows, kSentinel);
        CHECK(compute.gemv(view, x, y).is_ok());
        CHECK(matches(y, expected, 0, "unaligned"));
    }
}

// The full LM-head shape for every type: 248,320 output rows over a
// 2,048-wide input. The reference is computed row by row on the CPU;
// the GPU version must agree within the scaled tolerance on every
// row. Q5_K (the shipped LM head type) runs through the tiled entry
// point with small tiles as well.
void test_large(Compute& compute) {
    constexpr std::uint32_t kRows = 248320;
    constexpr std::uint32_t kCols = 2048;
    for (const QuantType type : kAllTypes) {
        const auto started = std::chrono::steady_clock::now();
        std::printf("large %s ...\n", quant_name(type));
        std::fflush(stdout);
        const auto bytes = make_matrix(type, kRows, kCols, 0, 41);
        const auto x = make_x(kCols, seed_for(type, 43));
        const Expected expected =
            cpu_reference(type, bytes.data(), kRows, kCols, 0, x);
        const MatrixView view = view_of(bytes, type, kRows, kCols);
        std::vector<float> y(kRows, kSentinel);

        const ComputeStats before = compute.stats();
        Result<void> result;
        if (type == QuantType::Q5_K) {
            GEMVConfig config{};
            config.tile_rows = 1024;
            result = compute.gemv_tiled(view, x, y, config);
        } else {
            result = compute.gemv(view, x, y);
        }
        CHECK(result.is_ok());
        CHECK(matches(y, expected, 0, quant_name(type)));
        if (type == QuantType::Q5_K) {
            // The tiled LM-head run copies nothing: no matrix-sized
            // (350 MB class) intermediate is created on either side.
            const ComputeStats after = compute.stats();
            CHECK(after.bytes_copied_in == before.bytes_copied_in);
            CHECK(after.bytes_copied_out == before.bytes_copied_out);
            // 248,320 rows at 1,024 rows per dispatch is 243 dispatches
            // in the single tiled command batch.
            CHECK(after.dispatches == before.dispatches + 243);
            CHECK(after.command_batches == before.command_batches + 1);
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          started)
                .count();
        std::printf("large %s done in %.1fs\n", quant_name(type), seconds);
        std::fflush(stdout);
    }
}

}  // namespace

int main() {
    auto created = MetalContext::create();
    CHECK(created.has_value());
    if (!created) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created);

    auto compute_created = Compute::create(*context);
    CHECK(compute_created.has_value());
    if (!compute_created) {
        std::printf("compute create failed: %d\n",
                    static_cast<int>(compute_created.status().code));
        return 1;
    }
    auto compute = std::move(*compute_created);

    test_supported_and_errors(*compute);
    test_small_all_types(*compute);
    test_row_stride(*compute);
    test_batch(*compute);
    test_native_arena_buffer(*compute, *context);
    test_edges(*compute);
    test_large(*compute);

    if (failures == 0) {
        std::printf("all gemv checks passed\n");
        return 0;
    }
    std::printf("%d gemv check(s) failed\n", failures);
    return 1;
}
