// Checks for the hyper-connection collapse and the tiled LM head:
// collapse against a CPU reference (distinct per-stream values pin the
// stream-major ordering), lm_head against CPU dequantization for Q5_K
// (the shipped head type) and a BF16 variant, tiled-vs-untiled
// agreement, deterministic host top-k with tie-breaking, the HC+head
// composition, and the validation/error contract (nothing written on
// error).
// Objective-C++ because MetalContext is an ObjC++-side type, as in the
// GEMV test.
//
// Full-geometry bound (deliberate): the real head is 248,320 x 2,048
// Q5_K, about 350 MB of packed blocks, which this test must not
// allocate. Instead the shipped defaults are asserted as constants
// and the head itself runs at reduced vocab/hidden; the no-
// intermediate tiling claim is proven by the small case together with
// the tiled GEMV design (dispatch partitioning only).
//
// Negative hyper-connection weights are exercised as valid input:
// they are mix coefficients, not probabilities (see the collapse
// contract), so a negative weight must compute, not be rejected.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "m1engine/compute/gemv.hpp"
#include "m1engine/compute/lmhead.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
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

constexpr float kSentinelF = 12345.0f;
constexpr std::uint32_t kSentinelId = 0xffffffffu;

bool all_sentinel(const std::vector<float>& y, float sentinel) {
    for (const float v : y) {
        if (v != sentinel) {
            return false;
        }
    }
    return true;
}

bool all_sentinel_ids(const std::vector<std::uint32_t>& ids,
                      std::uint32_t sentinel) {
    for (const std::uint32_t v : ids) {
        if (v != sentinel) {
            return false;
        }
    }
    return true;
}

// Deterministic xorshift32 source, same style as the GEMV test.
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

// Synthetic matrix bytes with pinned scales (d = 0.5, dmin = 0.25 for
// the K types) so dot products stay finite; BF16 rows hold in-range
// floats. Same construction family as the GEMV test.
std::vector<std::uint8_t> make_matrix(QuantType type, std::uint32_t rows,
                                      std::uint32_t cols, std::uint32_t salt) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t blocks_per_row = cols / layout.values;
    const std::uint32_t packed = blocks_per_row * layout.bytes;
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * packed);
    Rng rng(0x51ab3u + static_cast<std::uint32_t>(type) * 0x9e3779b9u +
            salt * 0x85ebca6bu);
    if (type == QuantType::BF16) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            std::uint8_t* row_ptr =
                bytes.data() + static_cast<std::size_t>(r) * packed;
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
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row_ptr =
            bytes.data() + static_cast<std::size_t>(r) * packed;
        for (std::uint32_t blk = 0; blk < blocks_per_row; ++blk) {
            std::uint8_t* block_ptr = row_ptr + blk * layout.bytes;
            put_u16_le(block_ptr, 0x3800);  // d = 0.5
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
                   std::uint32_t rows, std::uint32_t cols) {
    MatrixView view{};
    view.data = bytes.data();
    view.bytes = bytes.size();
    view.rows = rows;
    view.cols = cols;
    view.type = type;
    return view;
}

// CPU reference logits: dequantize one row at a time, accumulate in
// double, and report per-row sum |w*x| for scaled tolerances.
struct Expected {
    std::vector<float> y;
    std::vector<double> abs_scale;
};

Expected cpu_reference(QuantType type, const std::uint8_t* data,
                       std::uint32_t rows, std::uint32_t cols,
                       const std::vector<float>& x) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t packed = (cols / layout.values) * layout.bytes;
    Expected expected;
    expected.y.assign(rows, 0.0f);
    expected.abs_scale.assign(rows, 0.0);
    std::vector<float> row_values(cols);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const Status status =
            dequantize_row_cpu(type, data + static_cast<std::size_t>(r) * packed,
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

bool matches(const std::vector<float>& got, const Expected& expected,
             const char* label) {
    for (std::size_t i = 0; i < expected.y.size(); ++i) {
        const double want = expected.y[i];
        const double tol = 1e-4 + 1e-4 * expected.abs_scale[i];
        const double diff =
            std::fabs(static_cast<double>(got[i]) - want);
        if (!(diff <= tol) || !std::isfinite(got[i])) {
            std::printf("%s row %zu: got %.9g want %.9g (diff %.3g tol %.3g)\n",
                        label, i, static_cast<double>(got[i]), want, diff, tol);
            return false;
        }
    }
    return true;
}

// Full-sort reference for the documented top-k order: descending
// value, ties by lower token id first.
std::vector<std::uint32_t> reference_order(const std::vector<float>& logits) {
    std::vector<std::uint32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), std::uint32_t{0});
    std::sort(ids.begin(), ids.end(),
              [&logits](std::uint32_t a, std::uint32_t b) {
                  if (logits[a] != logits[b]) {
                      return logits[a] > logits[b];
                  }
                  return a < b;
              });
    return ids;
}

LMHeadConfig small_config(std::uint32_t hidden, std::uint32_t vocab) {
    LMHeadConfig config{};
    config.hidden = hidden;
    config.vocab = vocab;
    return config;
}

void test_defaults() {
    const LMHeadConfig config{};
    CHECK(config.hidden == 2048);
    CHECK(config.vocab == 248320);
    CHECK(config.tile_rows == 0);
    CHECK(kLMHeadHiddenDim == 2048);
    CHECK(kLMHeadVocab == 248320);
    CHECK(kNumHyperConnectionStreams == 4);
    const HyperConnection connection{};
    CHECK(connection.hidden_dim == 2048);
    CHECK(connection.weights.empty());
}

void test_collapse(MetalContext& context) {
    constexpr std::uint32_t kHidden = 2048;
    // Distinct, exactly representable per-stream values so the
    // stream-major ordering (stream 0 first) is pinned exactly.
    std::vector<float> streams(4 * kHidden);
    for (std::uint32_t s = 0; s < 4; ++s) {
        for (std::uint32_t d = 0; d < kHidden; ++d) {
            streams[s * kHidden + d] =
                static_cast<float>(s * 100) + static_cast<float>(d % 7);
        }
    }
    const float weights[] = {0.5f, 0.25f, -0.125f, 0.375f};
    HyperConnection connection{};
    connection.streams = streams;
    connection.hidden_dim = kHidden;
    connection.weights = weights;

    std::vector<float> out(kHidden, kSentinelF);
    CHECK(collapse_hc(context, connection, out).is_ok());
    bool ok = true;
    for (std::uint32_t d = 0; d < kHidden; ++d) {
        double want = 0.0;
        for (std::uint32_t s = 0; s < 4; ++s) {
            want += static_cast<double>(weights[s]) *
                    static_cast<double>(streams[s * kHidden + d]);
        }
        if (std::fabs(static_cast<double>(out[d]) - want) > 1e-3) {
            std::printf("collapse d=%u got %.9g want %.9g\n", d,
                        static_cast<double>(out[d]), want);
            ok = false;
            break;
        }
    }
    CHECK(ok);

    // Empty weights mean uniform 1/4.
    HyperConnection uniform = connection;
    uniform.weights = {};
    std::fill(out.begin(), out.end(), kSentinelF);
    CHECK(collapse_hc(context, uniform, out).is_ok());
    ok = true;
    for (std::uint32_t d = 0; d < kHidden; ++d) {
        const double want =
            0.25 * (static_cast<double>(streams[d]) +
                    static_cast<double>(streams[kHidden + d]) +
                    static_cast<double>(streams[2 * kHidden + d]) +
                    static_cast<double>(streams[3 * kHidden + d]));
        if (std::fabs(static_cast<double>(out[d]) - want) > 1e-3) {
            ok = false;
            break;
        }
    }
    CHECK(ok);

    // Error cases: InvalidArgument and `out` untouched throughout.
    std::fill(out.begin(), out.end(), kSentinelF);
    {
        HyperConnection bad = connection;
        bad.hidden_dim = 0;
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
    }
    {
        HyperConnection bad = connection;
        bad.streams = std::span<const float>(streams.data(),
                                             streams.size() - 1);
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
    }
    {
        const float two[] = {0.5f, 0.5f};
        HyperConnection bad = connection;
        bad.weights = two;
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
    }
    {
        float nan_weights[] = {0.5f, 0.25f,
                               std::numeric_limits<float>::quiet_NaN(), 0.25f};
        HyperConnection bad = connection;
        bad.weights = nan_weights;
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
        nan_weights[2] = std::numeric_limits<float>::infinity();
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
    }
    {
        std::vector<float> nan_streams = streams;
        nan_streams[123] = std::numeric_limits<float>::quiet_NaN();
        HyperConnection bad = connection;
        bad.streams = nan_streams;
        CHECK(collapse_hc(context, bad, out).status().code ==
              StatusCode::InvalidArgument);
    }
    {
        std::vector<float> short_out(kHidden - 1, kSentinelF);
        CHECK(collapse_hc(context, connection, short_out).status().code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel(short_out, kSentinelF));
    }
    CHECK(all_sentinel(out, kSentinelF));
}

void test_lm_head_values(Compute& compute) {
    constexpr std::uint32_t kHidden = 256;
    constexpr std::uint32_t kVocab = 1024;
    const LMHeadConfig config = small_config(kHidden, kVocab);
    const auto hidden = make_x(kHidden, 4242);

    for (const QuantType type : {QuantType::Q5_K, QuantType::BF16,
                                 QuantType::Q4_K}) {
        const auto bytes = make_matrix(type, kVocab, kHidden, 7);
        const Expected expected =
            cpu_reference(type, bytes.data(), kVocab, kHidden, hidden);
        const MatrixView view = view_of(bytes, type, kVocab, kHidden);
        std::vector<float> logits(kVocab, kSentinelF);

        CHECK(lm_head(compute, view, hidden, logits, config).is_ok());
        CHECK(matches(logits, expected, quant_name(type)));

        // Tiled vs untiled: explicit small tiles partition dispatches
        // only, so results must agree essentially exactly and the
        // top-k selection must be identical.
        LMHeadConfig tiled_config = config;
        tiled_config.tile_rows = 17;
        std::vector<float> tiled_logits(kVocab, kSentinelF);
        const std::uint64_t dispatches_before = compute.stats().dispatches;
        CHECK(lm_head(compute, view, hidden, tiled_logits, tiled_config)
                  .is_ok());
        // 1024 rows at 17 per dispatch = 61 dispatches.
        CHECK(compute.stats().dispatches == dispatches_before + 61);
        double max_diff = 0.0;
        for (std::uint32_t i = 0; i < kVocab; ++i) {
            max_diff = std::max(
                max_diff,
                std::fabs(static_cast<double>(tiled_logits[i]) -
                          static_cast<double>(logits[i])));
        }
        CHECK(max_diff == 0.0);
        CHECK(matches(tiled_logits, expected, quant_name(type)));

        const std::vector<std::uint32_t> order =
            reference_order(logits);
        std::vector<std::uint32_t> idx_a(8), idx_b(8);
        std::vector<float> val_a(8), val_b(8);
        CHECK(topk_logits(logits, 8, idx_a, val_a).is_ok());
        CHECK(topk_logits(tiled_logits, 8, idx_b, val_b).is_ok());
        CHECK(idx_a == idx_b);
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(idx_a[i] == order[i]);
            CHECK(val_a[i] == logits[order[i]]);
        }
    }
}

void test_topk_logits() {
    // Engineered ties: five equal maxima must come out lowest-id first.
    {
        const std::vector<float> logits = {5.0f, 5.0f, 5.0f, 1.0f, 5.0f,
                                           -2.0f, 5.0f};
        std::vector<std::uint32_t> idx(7);
        std::vector<float> val(7);
        CHECK(topk_logits(logits, 7, idx, val).is_ok());
        const std::uint32_t want[] = {0, 1, 2, 4, 6, 3, 5};
        for (std::size_t i = 0; i < 7; ++i) {
            CHECK(idx[i] == want[i]);
            CHECK(val[i] == logits[want[i]]);
        }
        std::vector<std::uint32_t> idx3(3);
        std::vector<float> val3(3);
        CHECK(topk_logits(logits, 3, idx3, val3).is_ok());
        CHECK(idx3[0] == 0 && idx3[1] == 1 && idx3[2] == 2);
    }

    // Random logits with duplicated values, k in {1, 8, 64} and
    // k == vocab, each against the full-sort reference.
    constexpr std::size_t kVocab = 512;
    std::vector<float> logits(kVocab);
    Rng rng(777);
    for (float& v : logits) {
        // Quantize to a coarse grid to force many ties.
        v = std::floor(rng.unit_half() * 16.0f) * 0.25f;
    }
    const std::vector<std::uint32_t> order = reference_order(logits);
    for (const std::size_t k : {std::size_t{1}, std::size_t{8},
                                std::size_t{64}, kVocab}) {
        std::vector<std::uint32_t> idx(k, kSentinelId);
        std::vector<float> val(k, kSentinelF);
        CHECK(topk_logits(logits, k, idx, val).is_ok());
        for (std::size_t i = 0; i < k; ++i) {
            CHECK(idx[i] == order[i]);
            CHECK(val[i] == logits[order[i]]);
        }
    }

    // Rejections leave both outputs untouched.
    {
        std::vector<std::uint32_t> idx(4, kSentinelId);
        std::vector<float> val(4, kSentinelF);
        CHECK(topk_logits(logits, 0, idx, val).code ==
              StatusCode::InvalidArgument);
        CHECK(topk_logits(logits, kVocab + 1, idx, val).code ==
              StatusCode::InvalidArgument);
        std::vector<std::uint32_t> short_idx(3, kSentinelId);
        CHECK(topk_logits(logits, 4, short_idx, val).code ==
              StatusCode::InvalidArgument);
        std::vector<float> nan_logits = logits;
        nan_logits[10] = std::numeric_limits<float>::quiet_NaN();
        CHECK(topk_logits(nan_logits, 4, idx, val).code ==
              StatusCode::InvalidArgument);
        CHECK(all_sentinel_ids(idx, kSentinelId));
        CHECK(all_sentinel(val, kSentinelF));
    }
}

void test_lm_head_topk_and_composition(MetalContext& context,
                                       Compute& compute) {
    constexpr std::uint32_t kHidden = 256;
    constexpr std::uint32_t kVocab = 1024;
    const LMHeadConfig config = small_config(kHidden, kVocab);
    const QuantType type = QuantType::Q5_K;
    const auto bytes = make_matrix(type, kVocab, kHidden, 13);
    const MatrixView view = view_of(bytes, type, kVocab, kHidden);
    const auto hidden = make_x(kHidden, 9090);
    const Expected expected =
        cpu_reference(type, bytes.data(), kVocab, kHidden, hidden);

    std::vector<float> logits(kVocab, kSentinelF);
    CHECK(lm_head(compute, view, hidden, logits, config).is_ok());
    const std::vector<std::uint32_t> order = reference_order(logits);

    // lm_head_topk (owned scratch) and the caller-scratch variant
    // agree with the reference order of the direct logits.
    for (const std::size_t k : {std::size_t{1}, std::size_t{8},
                                std::size_t{64}}) {
        std::vector<std::uint32_t> idx(k);
        std::vector<float> val(k);
        CHECK(lm_head_topk(compute, view, hidden, k, idx, val, config).is_ok());
        for (std::size_t i = 0; i < k; ++i) {
            CHECK(idx[i] == order[i]);
            CHECK(val[i] == logits[order[i]]);
        }

        std::vector<float> scratch(kVocab, kSentinelF);
        std::fill(idx.begin(), idx.end(), kSentinelId);
        std::fill(val.begin(), val.end(), kSentinelF);
        CHECK(lm_head_topk_with_scratch(compute, view, hidden, scratch, k,
                                        idx, val, config)
                  .is_ok());
        for (std::size_t i = 0; i < k; ++i) {
            CHECK(idx[i] == order[i]);
            CHECK(val[i] == logits[order[i]]);
        }
        CHECK(matches(scratch, expected, "scratch"));
    }

    // Composition: collapse then head equals the same head applied to
    // the CPU-collapsed vector, and the top-k form agrees.
    std::vector<float> streams(4 * kHidden);
    Rng rng(31337);
    for (float& v : streams) {
        v = rng.unit_half() * 3.0f;
    }
    const float weights[] = {0.4f, -0.1f, 0.3f, 0.4f};
    HyperConnection connection{};
    connection.streams = streams;
    connection.hidden_dim = kHidden;
    connection.weights = weights;
    std::vector<float> collapsed_cpu(kHidden);
    for (std::uint32_t d = 0; d < kHidden; ++d) {
        double acc = 0.0;
        for (std::uint32_t s = 0; s < 4; ++s) {
            acc += static_cast<double>(weights[s]) *
                   static_cast<double>(streams[s * kHidden + d]);
        }
        collapsed_cpu[d] = static_cast<float>(acc);
    }
    const Expected hc_expected = cpu_reference(
        type, bytes.data(), kVocab, kHidden, collapsed_cpu);

    std::vector<float> scratch(kHidden, kSentinelF);
    std::vector<float> hc_logits(kVocab, kSentinelF);
    CHECK(lm_head_from_hc(context, compute, connection, view, scratch,
                          hc_logits, config)
              .is_ok());
    CHECK(matches(hc_logits, hc_expected, "from_hc"));
    // The collapsed scratch holds the GPU collapse of the streams.
    for (std::uint32_t d = 0; d < kHidden; ++d) {
        CHECK(std::fabs(static_cast<double>(scratch[d]) -
                        static_cast<double>(collapsed_cpu[d])) <= 1e-4);
    }

    const std::vector<std::uint32_t> hc_order = reference_order(hc_logits);
    std::vector<std::uint32_t> idx(16);
    std::vector<float> val(16);
    CHECK(lm_head_from_hc_topk(context, compute, connection, view, scratch,
                               16, idx, val, config)
              .is_ok());
    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(idx[i] == hc_order[i]);
        CHECK(val[i] == hc_logits[hc_order[i]]);
    }

    // k == vocab through the composed path returns the full ordering.
    std::vector<std::uint32_t> all_idx(kVocab);
    std::vector<float> all_val(kVocab);
    CHECK(lm_head_from_hc_topk(context, compute, connection, view, scratch,
                               kVocab, all_idx, all_val, config)
              .is_ok());
    for (std::uint32_t i = 0; i < kVocab; ++i) {
        CHECK(all_idx[i] == hc_order[i]);
    }
}

void test_errors(Compute& compute) {
    constexpr std::uint32_t kHidden = 256;
    constexpr std::uint32_t kVocab = 1024;
    const LMHeadConfig config = small_config(kHidden, kVocab);
    const auto bytes = make_matrix(QuantType::Q5_K, kVocab, kHidden, 21);
    const MatrixView view = view_of(bytes, QuantType::Q5_K, kVocab, kHidden);
    const auto hidden = make_x(kHidden, 5150);
    std::vector<float> logits(kVocab, kSentinelF);

    // Unsupported quant outranks shape problems and touches nothing.
    {
        MatrixView bad = view;
        bad.type = QuantType::Unknown;
        bad.rows = 7;  // also wrong shape: Unsupported must win
        CHECK(lm_head(compute, bad, hidden, logits, config).status().code ==
              StatusCode::Unsupported);
        bad.type = static_cast<QuantType>(99);
        CHECK(lm_head(compute, bad, hidden, logits, config).status().code ==
              StatusCode::Unsupported);
        CHECK(all_sentinel(logits, kSentinelF));
    }
    // Shape mismatches.
    {
        MatrixView bad = view;
        bad.rows = kVocab - 1;
        CHECK(lm_head(compute, bad, hidden, logits, config).status().code ==
              StatusCode::InvalidArgument);

        bad = view;
        bad.cols = 512;
        CHECK(lm_head(compute, bad, hidden, logits, config).status().code ==
              StatusCode::InvalidArgument);

        std::vector<float> short_hidden(kHidden - 1, 0.0f);
        CHECK(lm_head(compute, view, short_hidden, logits, config)
                  .status().code == StatusCode::InvalidArgument);

        std::vector<float> short_logits(kVocab - 1, kSentinelF);
        CHECK(lm_head(compute, view, hidden, short_logits, config)
                  .status().code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(short_logits, kSentinelF));

        LMHeadConfig bad_config = config;
        bad_config.vocab = 0;
        CHECK(lm_head(compute, view, hidden, logits, bad_config)
                  .status().code == StatusCode::InvalidArgument);
        bad_config = config;
        bad_config.hidden = 0;
        CHECK(lm_head(compute, view, hidden, logits, bad_config)
                  .status().code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(logits, kSentinelF));
    }
    // Non-finite hidden input: InvalidArgument, logits untouched.
    {
        std::vector<float> bad_hidden = hidden;
        bad_hidden[3] = std::numeric_limits<float>::quiet_NaN();
        CHECK(lm_head(compute, view, bad_hidden, logits, config)
                  .status().code == StatusCode::InvalidArgument);
        bad_hidden = hidden;
        bad_hidden[3] = std::numeric_limits<float>::infinity();
        CHECK(lm_head(compute, view, bad_hidden, logits, config)
                  .status().code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(logits, kSentinelF));
    }
    // Top-k entry points: bad k rejected before any dispatch/output.
    {
        std::vector<std::uint32_t> idx(4, kSentinelId);
        std::vector<float> val(4, kSentinelF);
        CHECK(lm_head_topk(compute, view, hidden, 0, idx, val, config)
                  .status().code == StatusCode::InvalidArgument);
        CHECK(lm_head_topk(compute, view, hidden, kVocab + 1, idx, val,
                           config)
                  .status().code == StatusCode::InvalidArgument);
        std::vector<std::uint32_t> short_idx(3, kSentinelId);
        CHECK(lm_head_topk(compute, view, hidden, 4, short_idx, val, config)
                  .status().code == StatusCode::InvalidArgument);
        std::vector<float> scratch(kVocab - 1, kSentinelF);
        CHECK(lm_head_topk_with_scratch(compute, view, hidden, scratch, 4,
                                        idx, val, config)
                  .status().code == StatusCode::InvalidArgument);
        // Unsupported still outranks a bad k.
        MatrixView bad = view;
        bad.type = QuantType::Unknown;
        CHECK(lm_head_topk(compute, bad, hidden, 0, idx, val, config)
                  .status().code == StatusCode::Unsupported);
        CHECK(all_sentinel_ids(idx, kSentinelId));
        CHECK(all_sentinel(val, kSentinelF));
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

    test_defaults();
    test_collapse(*context);
    test_lm_head_values(*compute);
    test_topk_logits();
    test_lm_head_topk_and_composition(*context, *compute);
    test_errors(*compute);

    if (failures == 0) {
        std::printf("all lmhead checks passed\n");
        return 0;
    }
    std::printf("%d lmhead check(s) failed\n", failures);
    return 1;
}
