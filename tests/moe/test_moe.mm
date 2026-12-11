// Checks for the fused quantized MoE forward: CPU-vs-Metal tolerance
// against a dequantizing reference for 1, 3, and 8 active experts with
// distinct per-slice quants, router-weight renormalization, the
// validation/error contract, moe_forward_batch equivalence with the
// per-token loop, and the ExpertSlotView-to-view helper (host and
// arena-native buffers).
// Objective-C++ because MetalContext and the arena's native buffer
// handle are ObjC++-side types, as in the GEMV test.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

#include "m1engine/compute/gemv.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"
#include "m1engine/moe/expert_cache.hpp"
#include "m1engine/moe/moe.hpp"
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

constexpr std::uint32_t kHidden = 256;
constexpr std::uint32_t kIntermediate = 256;
constexpr float kSentinel = 12345.0f;

// The activation tile is the only intermediate storage the kernel
// uses; pin its bound so a kernel change cannot quietly grow it.
static_assert(kMoeIntermediateTile == 32, "fused tile bound changed");
static_assert(kMoeThreadsPerThreadgroup == 256, "threadgroup size changed");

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
    float unit_half() {
        return (static_cast<float>(next() >> 8) * (1.0f / 16777216.0f) - 0.5f);
    }
};

void put_u16_le(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

// Same synthetic block construction as the GEMV test: random payload
// bytes with pinned small scales so dot products stay finite.
std::vector<std::uint8_t> make_matrix(QuantType type, std::uint32_t rows,
                                      std::uint32_t cols,
                                      std::uint32_t salt) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t packed = (cols / layout.values) * layout.bytes;
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows) * packed);
    Rng rng(0x1234567u + static_cast<std::uint32_t>(type) * 0x9e3779b9u +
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
    const std::uint32_t scale_off = type == QuantType::Q6_K ? 208 : 0;
    const std::uint32_t blocks_per_row = cols / layout.values;
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::uint8_t* row_ptr =
            bytes.data() + static_cast<std::size_t>(r) * packed;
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
                   std::uint32_t rows, std::uint32_t cols) {
    MatrixView view{};
    view.data = bytes.data();
    view.bytes = bytes.size();
    view.rows = rows;
    view.cols = cols;
    view.type = type;
    return view;
}

struct ExpertStorage {
    std::vector<std::uint8_t> gate_bytes;
    std::vector<std::uint8_t> up_bytes;
    std::vector<std::uint8_t> down_bytes;
    ExpertWeightView view{};
};

ExpertStorage make_expert(std::uint32_t index, QuantType gate_type,
                          QuantType up_type, QuantType down_type) {
    ExpertStorage storage{};
    const std::uint32_t salt = 100 + index * 17;
    storage.gate_bytes = make_matrix(gate_type, kIntermediate, kHidden, salt);
    storage.up_bytes = make_matrix(up_type, kIntermediate, kHidden, salt + 1);
    storage.down_bytes = make_matrix(down_type, kHidden, kIntermediate, salt + 2);
    storage.view.gate = view_of(storage.gate_bytes, gate_type, kIntermediate, kHidden);
    storage.view.up = view_of(storage.up_bytes, up_type, kIntermediate, kHidden);
    storage.view.down = view_of(storage.down_bytes, down_type, kHidden, kIntermediate);
    storage.view.expert = static_cast<expert_id>(index);
    storage.view.has_expert_id = true;
    return storage;
}

std::vector<float> dequantize_matrix(QuantType type,
                                     const std::vector<std::uint8_t>& bytes,
                                     std::uint32_t rows, std::uint32_t cols) {
    const BlockLayout layout = block_layout(type);
    const std::uint32_t packed = (cols / layout.values) * layout.bytes;
    std::vector<float> values(static_cast<std::size_t>(rows) * cols);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const Status status = dequantize_row_cpu(
            type, bytes.data() + static_cast<std::size_t>(r) * packed, packed,
            values.data() + static_cast<std::size_t>(r) * cols, cols);
        CHECK(status.is_ok());
    }
    return values;
}

struct Reference {
    std::vector<float> y;
    std::vector<double> abs_scale;
};

// CPU reference: dequantize each slice to host floats (test-only) and
// run the gated expert math in double.
Reference cpu_reference(const std::vector<ExpertStorage>& experts,
                        std::span<const std::uint32_t> expert_indices,
                        std::span<const float> weights,
                        const std::vector<float>& x) {
    Reference reference{};
    reference.y.assign(kHidden, 0.0f);
    reference.abs_scale.assign(kHidden, 0.0);
    std::vector<double> acc(kHidden, 0.0);
    double weight_sum = 0.0;
    for (const float w : weights) {
        weight_sum += w;
    }
    for (std::size_t i = 0; i < expert_indices.size(); ++i) {
        const ExpertStorage& expert = experts[expert_indices[i]];
        const double normalized =
            static_cast<double>(weights[i]) / weight_sum;
        const std::vector<float> gate = dequantize_matrix(
            expert.view.gate.type, expert.gate_bytes, kIntermediate, kHidden);
        const std::vector<float> up = dequantize_matrix(
            expert.view.up.type, expert.up_bytes, kIntermediate, kHidden);
        const std::vector<float> down = dequantize_matrix(
            expert.view.down.type, expert.down_bytes, kHidden, kIntermediate);
        std::vector<double> act(kIntermediate, 0.0);
        for (std::uint32_t n = 0; n < kIntermediate; ++n) {
            double g = 0.0;
            double u = 0.0;
            for (std::uint32_t c = 0; c < kHidden; ++c) {
                const std::size_t idx =
                    static_cast<std::size_t>(n) * kHidden + c;
                g += static_cast<double>(gate[idx]) * x[c];
                u += static_cast<double>(up[idx]) * x[c];
            }
            const double silu = g / (1.0 + std::exp(-g));
            act[n] = silu * u;
        }
        for (std::uint32_t r = 0; r < kHidden; ++r) {
            double sum = 0.0;
            double abs_sum = 0.0;
            for (std::uint32_t n = 0; n < kIntermediate; ++n) {
                const double term =
                    static_cast<double>(down[static_cast<std::size_t>(r) *
                                                 kIntermediate +
                                             n]) *
                    act[n];
                sum += term;
                abs_sum += std::fabs(term);
            }
            acc[r] += normalized * sum;
            reference.abs_scale[r] += normalized * abs_sum;
        }
    }
    for (std::uint32_t r = 0; r < kHidden; ++r) {
        reference.y[r] = static_cast<float>(acc[r]);
    }
    return reference;
}

bool matches(const std::vector<float>& got, std::size_t offset,
             const Reference& reference, const char* label) {
    for (std::size_t i = 0; i < reference.y.size(); ++i) {
        const double want = reference.y[i];
        const double tol = 1e-3 + 2e-4 * reference.abs_scale[i];
        const double diff =
            std::fabs(static_cast<double>(got[offset + i]) - want);
        if (!(diff <= tol) || !std::isfinite(got[offset + i])) {
            std::printf("%s row %zu: got %.9g want %.9g (diff %.3g tol %.3g)\n",
                        label, offset + i, static_cast<double>(got[offset + i]),
                        want, diff, tol);
            return false;
        }
    }
    return true;
}

bool all_sentinel(const std::vector<float>& y) {
    for (const float v : y) {
        if (v != kSentinel) {
            return false;
        }
    }
    return true;
}

std::vector<ExpertWeightView> views_of(
    const std::vector<ExpertStorage>& experts,
    std::span<const std::uint32_t> indices) {
    std::vector<ExpertWeightView> views;
    views.reserve(indices.size());
    for (const std::uint32_t index : indices) {
        views.push_back(experts[index].view);
    }
    return views;
}

std::vector<ExpertWeightView> views_of(
    const std::vector<ExpertStorage>& experts,
    std::initializer_list<std::uint32_t> indices) {
    return views_of(experts, std::span<const std::uint32_t>(indices));
}

void test_normalize_helper() {
    const float in[] = {2.0f, 1.0f, 1.0f};
    float out[3] = {0.0f, 0.0f, 0.0f};
    CHECK(normalize_router_weights(in, out).is_ok());
    CHECK(std::fabs(out[0] - 0.5f) < 1e-7f);
    CHECK(std::fabs(out[1] - 0.25f) < 1e-7f);
    CHECK(std::fabs(out[2] - 0.25f) < 1e-7f);

    // Scaling every weight leaves the normalized values unchanged.
    const float scaled[] = {14.0f, 7.0f, 7.0f};
    float out2[3] = {0.0f, 0.0f, 0.0f};
    CHECK(normalize_router_weights(scaled, out2).is_ok());
    for (int i = 0; i < 3; ++i) {
        CHECK(std::fabs(out2[i] - out[i]) < 1e-7f);
    }

    // Aliasing in place works.
    float inplace[] = {1.0f, 3.0f};
    CHECK(normalize_router_weights(inplace, inplace).is_ok());
    CHECK(std::fabs(inplace[0] - 0.25f) < 1e-7f);
    CHECK(std::fabs(inplace[1] - 0.75f) < 1e-7f);

    const float negative[] = {1.0f, -1.0f};
    float untouched[2] = {9.0f, 9.0f};
    CHECK(normalize_router_weights(negative, untouched).code ==
          StatusCode::InvalidArgument);
    CHECK(untouched[0] == 9.0f && untouched[1] == 9.0f);

    const float zeros[] = {0.0f, 0.0f};
    CHECK(normalize_router_weights(zeros, untouched).code ==
          StatusCode::InvalidArgument);

    const float nan_weight[] = {1.0f, static_cast<float>(std::nan(""))};
    CHECK(normalize_router_weights(nan_weight, untouched).code ==
          StatusCode::InvalidArgument);

    float short_out[1] = {0.0f};
    CHECK(normalize_router_weights(in, short_out).code ==
          StatusCode::InvalidArgument);
}

void test_errors(MoE& moe, const std::vector<ExpertStorage>& experts) {
    const std::vector<float> x = make_x(kHidden, 5);
    std::vector<float> y(kHidden, kSentinel);
    const std::vector<ExpertWeightView> one = views_of(experts, {0});
    const std::vector<ExpertWeightView> three = views_of(experts, {0, 1, 2});
    const float w_one[] = {1.0f};
    const float w_three[] = {1.0f, 2.0f, 3.0f};

    const StatusCode ia = StatusCode::InvalidArgument;

    // Empty expert list.
    CHECK(moe_forward(moe, {}, {}, x, y).status().code == ia);
    CHECK(all_sentinel(y));
    // Count mismatch.
    CHECK(moe_forward(moe, three, w_one, x, y).status().code == ia);
    CHECK(all_sentinel(y));
    // Zero-sum weights.
    const float zeros[] = {0.0f, 0.0f, 0.0f};
    CHECK(moe_forward(moe, three, zeros, x, y).status().code == ia);
    CHECK(all_sentinel(y));
    // Negative weight.
    const float negative[] = {1.0f, -0.5f, 1.0f};
    CHECK(moe_forward(moe, three, negative, x, y).status().code == ia);
    CHECK(all_sentinel(y));
    // Duplicate expert id.
    {
        std::vector<ExpertWeightView> dup = three;
        dup[2] = dup[0];
        CHECK(moe_forward(moe, dup, w_three, x, y).status().code == ia);
        CHECK(all_sentinel(y));
    }
    // Unsupported slice quant (and it outranks the count mismatch).
    {
        std::vector<ExpertWeightView> bad = three;
        bad[1].up.type = QuantType::Unknown;
        CHECK(moe_forward(moe, bad, w_three, x, y).status().code ==
              StatusCode::Unsupported);
        CHECK(moe_forward(moe, bad, w_one, x, y).status().code ==
              StatusCode::Unsupported);
        bad[1].up.type = static_cast<QuantType>(99);
        CHECK(moe_forward(moe, bad, w_three, x, y).status().code ==
              StatusCode::Unsupported);
        CHECK(all_sentinel(y));
    }
    // Missing expert slice.
    {
        std::vector<ExpertWeightView> bad = one;
        bad[0].gate.data = nullptr;
        bad[0].gate.bytes = 0;
        CHECK(moe_forward(moe, bad, w_one, x, y).status().code == ia);
        CHECK(all_sentinel(y));
    }
    // Dimension mismatch on a slice, and a wrong-size x.
    {
        std::vector<ExpertWeightView> bad = one;
        bad[0].down.rows = kHidden - 1;
        CHECK(moe_forward(moe, bad, w_one, x, y).status().code == ia);
        const std::vector<float> short_x(kHidden - 1, 0.0f);
        CHECK(moe_forward(moe, one, w_one, short_x, y).status().code == ia);
        CHECK(all_sentinel(y));
    }
    // Batch validates every token before encoding anything.
    {
        const float bad_weights[] = {0.0f};
        const MoETokenInput tokens[] = {
            {three, w_three, x},
            {one, bad_weights, x},
        };
        std::vector<float> batch_y(2 * kHidden, kSentinel);
        CHECK(moe_forward_batch(moe, tokens, batch_y).status().code == ia);
        CHECK(all_sentinel(batch_y));
    }
}

void test_forward_counts(MoE& moe,
                         const std::vector<ExpertStorage>& experts) {
    const std::vector<float> x = make_x(kHidden, 42);
    const std::vector<std::vector<std::uint32_t>> index_sets = {
        {0}, {0, 1, 2}, {0, 1, 2, 3, 4, 5, 6, 7}};
    const std::vector<float> weights8 = {0.3f, 1.1f, 0.7f, 2.0f,
                                         0.05f, 1.7f, 0.9f, 1.3f};
    for (const auto& indices : index_sets) {
        const std::vector<ExpertWeightView> views = views_of(experts, indices);
        const std::span<const float> weights(
            weights8.data(), indices.size());
        const Reference expected = cpu_reference(experts, indices, weights, x);
        std::vector<float> y(kHidden, kSentinel);
        const MoEStats before = moe.stats();
        CHECK(moe_forward(moe, views, weights, x, y).is_ok());
        const MoEStats after = moe.stats();
        CHECK(after.forward_calls == before.forward_calls + 1);
        // One dispatch per expert; tiles are threadgroups within it.
        CHECK(after.dispatches == before.dispatches + indices.size());
        CHECK(matches(y, 0, expected, "forward-count"));

        // Scaling all router weights by 7 changes nothing.
        std::vector<float> scaled(weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i) {
            scaled[i] = weights[i] * 7.0f;
        }
        std::vector<float> y_scaled(kHidden, kSentinel);
        CHECK(moe_forward(moe, views, scaled, x, y_scaled).is_ok());
        for (std::uint32_t r = 0; r < kHidden; ++r) {
            const double tol = 1e-3 + 2e-4 * expected.abs_scale[r];
            CHECK(std::fabs(static_cast<double>(y_scaled[r]) - y[r]) <= tol);
        }
    }
}

void test_batch(MoE& moe, const std::vector<ExpertStorage>& experts) {
    struct TokenCase {
        std::vector<std::uint32_t> indices;
        std::vector<float> weights;
        std::vector<float> x;
    };
    std::vector<TokenCase> cases;
    cases.push_back({{0, 2, 4}, {1.0f, 2.0f, 0.5f}, make_x(kHidden, 11)});
    cases.push_back({{1, 3, 5, 7}, {0.25f, 0.5f, 1.0f, 2.0f},
                     make_x(kHidden, 12)});
    cases.push_back({{6}, {3.0f}, make_x(kHidden, 13)});

    std::vector<std::vector<ExpertWeightView>> view_sets;
    std::vector<MoETokenInput> tokens;
    for (const TokenCase& token_case : cases) {
        view_sets.push_back(views_of(experts, token_case.indices));
    }
    for (std::size_t i = 0; i < cases.size(); ++i) {
        tokens.push_back(
            {view_sets[i], cases[i].weights, cases[i].x});
    }

    std::vector<float> batch_y(cases.size() * kHidden, kSentinel);
    const MoEStats before = moe.stats();
    CHECK(moe_forward_batch(moe, tokens, batch_y).is_ok());
    const MoEStats after = moe.stats();
    CHECK(after.batch_calls == before.batch_calls + 1);
    CHECK(after.command_batches == before.command_batches + 1);

    // Identical to the per-token loop, and to the CPU reference.
    for (std::size_t t = 0; t < cases.size(); ++t) {
        std::vector<float> single(kHidden, kSentinel);
        CHECK(moe_forward(moe, view_sets[t], cases[t].weights, cases[t].x,
                          single)
                  .is_ok());
        const Reference expected = cpu_reference(
            experts, cases[t].indices, cases[t].weights, cases[t].x);
        CHECK(matches(batch_y, t * kHidden, expected, "batch-vs-cpu"));
        for (std::uint32_t r = 0; r < kHidden; ++r) {
            const double tol = 1e-3 + 2e-4 * expected.abs_scale[r];
            CHECK(std::fabs(static_cast<double>(batch_y[t * kHidden + r]) -
                            single[r]) <= tol);
        }
    }
}

// Concatenates one expert's slices in gate/up/down order, the layout
// the slot helper expects.
std::vector<std::uint8_t> concat_expert(const ExpertStorage& expert) {
    std::vector<std::uint8_t> bytes;
    bytes.insert(bytes.end(), expert.gate_bytes.begin(), expert.gate_bytes.end());
    bytes.insert(bytes.end(), expert.up_bytes.begin(), expert.up_bytes.end());
    bytes.insert(bytes.end(), expert.down_bytes.begin(), expert.down_bytes.end());
    return bytes;
}

ExpertSlotView make_slot(const std::vector<std::uint8_t>& bytes,
                         const ExpertStorage& expert,
                         std::uint32_t expert_index) {
    ExpertSlotView slot{};
    slot.key.layer = 3;
    slot.key.expert = static_cast<expert_id>(expert_index);
    slot.quant = expert.view.gate.type;
    slot.gate_quant = expert.view.gate.type;
    slot.up_quant = expert.view.up.type;
    slot.down_quant = expert.view.down.type;
    slot.gate_bytes = expert.gate_bytes.size();
    slot.up_bytes = expert.up_bytes.size();
    slot.down_bytes = expert.down_bytes.size();
    slot.unpadded_bytes = bytes.size();
    slot.gate_offset = 0;
    slot.up_offset = slot.gate_bytes;
    slot.down_offset = slot.gate_bytes + slot.up_bytes;
    slot.bytes = {reinterpret_cast<const std::byte*>(bytes.data()),
                  bytes.size()};
    return slot;
}

void test_slot_helper(MoE& moe, const std::vector<ExpertStorage>& experts,
                      MetalContext& context) {
    const std::vector<uint8_t> bytes = concat_expert(experts[2]);
    const ExpertSlotView slot = make_slot(bytes, experts[2], 42);

    auto built = expert_weight_view_from_slot(slot, kHidden, kIntermediate);
    CHECK(built.has_value());
    if (!built) {
        return;
    }
    const ExpertWeightView& view = *built;
    CHECK(view.gate.rows == kIntermediate && view.gate.cols == kHidden);
    CHECK(view.up.rows == kIntermediate && view.up.cols == kHidden);
    CHECK(view.down.rows == kHidden && view.down.cols == kIntermediate);
    CHECK(view.gate.type == experts[2].view.gate.type);
    CHECK(view.up.type == experts[2].view.up.type);
    CHECK(view.down.type == experts[2].view.down.type);
    CHECK(view.gate.data == bytes.data());
    CHECK(view.up.data == bytes.data() + experts[2].gate_bytes.size());
    CHECK(view.down.data ==
          bytes.data() + experts[2].gate_bytes.size() +
              experts[2].up_bytes.size());
    CHECK(view.has_expert_id && view.expert == 42);

    // The helper-built view runs and matches the CPU reference.
    const std::vector<float> x = make_x(kHidden, 77);
    const float w[] = {1.0f};
    const std::uint32_t indices[] = {2};
    const Reference expected = cpu_reference(experts, indices, w, x);
    std::vector<float> y(kHidden, kSentinel);
    const ExpertWeightView views[] = {view};
    CHECK(moe_forward(moe, views, w, x, y).is_ok());
    CHECK(matches(y, 0, expected, "slot-host"));

    // Error paths: truncated slot bytes, unsupported slice quant.
    {
        ExpertSlotView truncated = slot;
        truncated.bytes = truncated.bytes.first(16);
        CHECK(expert_weight_view_from_slot(truncated, kHidden, kIntermediate)
                  .status()
                  .code == StatusCode::InvalidArgument);
        ExpertSlotView bad_quant = slot;
        bad_quant.down_quant = QuantType::Unknown;
        CHECK(expert_weight_view_from_slot(bad_quant, kHidden, kIntermediate)
                  .status()
                  .code == StatusCode::Unsupported);
    }

    // Native-buffer form: same bytes carved from the arena, slices
    // encoded in place.
    @autoreleasepool {
        ArenaConfig config{};
        config.total_bytes = 4ull << 20;
        auto created_arena = Arena::create(context, config);
        CHECK(created_arena.has_value());
        if (!created_arena) {
            return;
        }
        auto arena = std::move(*created_arena);
        auto region = arena->allocate(RegionKind::ExpertLru, 4096 + bytes.size(),
                                      4096);
        CHECK(region.has_value());
        if (!region) {
            return;
        }
        std::byte* ptr = region->bytes.data() + 4096;
        std::memcpy(ptr, bytes.data(), bytes.size());
        void* native = arena->buffer_native(RegionKind::ExpertLru);
        auto* buffer = (__bridge id<MTLBuffer>)native;
        CHECK(buffer != nil);
        const std::uint64_t base_offset = static_cast<std::uint64_t>(
            ptr - static_cast<std::byte*>(buffer.contents));

        ExpertSlotView native_slot = slot;
        native_slot.bytes = {reinterpret_cast<const std::byte*>(ptr),
                             bytes.size()};
        auto native_built = expert_weight_view_from_slot(
            native_slot, kHidden, kIntermediate, native, base_offset);
        CHECK(native_built.has_value());
        if (!native_built) {
            return;
        }
        const ExpertWeightView native_views[] = {*native_built};
        std::vector<float> native_y(kHidden, kSentinel);
        CHECK(moe_forward(moe, native_views, w, x, native_y).is_ok());
        CHECK(matches(native_y, 0, expected, "slot-native"));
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

    MoEConfig config{};
    config.hidden_size = kHidden;
    config.intermediate_size = kIntermediate;
    auto moe_created = MoE::create(*context, config);
    CHECK(moe_created.has_value());
    if (!moe_created) {
        std::printf("moe create failed: %d\n",
                    static_cast<int>(moe_created.status().code));
        return 1;
    }
    auto moe = std::move(*moe_created);

    // Zero-dimension configs are rejected at create.
    {
        MoEConfig bad{};
        bad.hidden_size = 0;
        bad.intermediate_size = kIntermediate;
        CHECK(MoE::create(*context, bad).status().code ==
              StatusCode::InvalidArgument);
    }

    // Eight experts with distinct per-slice quants; the first uses the
    // Q4_K / Q5_K / Q8_0 mix.
    const QuantType rotations[][3] = {
        {QuantType::Q4_K, QuantType::Q5_K, QuantType::Q8_0},
        {QuantType::Q5_K, QuantType::Q8_0, QuantType::Q4_K},
        {QuantType::Q6_K, QuantType::Q4_K, QuantType::Q5_K},
        {QuantType::Q8_0, QuantType::Q6_K, QuantType::BF16},
        {QuantType::IQ4_XS, QuantType::IQ2_S, QuantType::Q8_0},
        {QuantType::IQ3_S, QuantType::IQ4_NL, QuantType::Q6_K},
        {QuantType::BF16, QuantType::Q4_K, QuantType::IQ4_XS},
        {QuantType::Q4_K, QuantType::BF16, QuantType::Q5_K},
    };
    std::vector<ExpertStorage> experts;
    for (std::uint32_t i = 0; i < 8; ++i) {
        experts.push_back(make_expert(i, rotations[i][0], rotations[i][1],
                                      rotations[i][2]));
    }

    test_normalize_helper();
    test_errors(*moe, experts);
    test_forward_counts(*moe, experts);
    test_batch(*moe, experts);
    test_slot_helper(*moe, experts, *context);

    if (failures == 0) {
        std::printf("all moe checks passed\n");
        return 0;
    }
    std::printf("%d moe check(s) failed\n", failures);
    return 1;
}
