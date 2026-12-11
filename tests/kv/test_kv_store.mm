// Checks for the paged KV store: NVFP4/FP16 record round-trips, block
// tables, SSD swap-out/swap-in through the pager, hot-pool overflow, and a
// 100K-token metadata scenario. Objective-C++ because Arena::create needs
// a MetalContext, whose header is ObjC++-only (as in tests/mem).
//
// Scale notes: arenas are 16 MiB (KvHot ~0.94 MiB) and hot pools are a few
// hundred KiB, so the production geometry is exercised at reduced
// capacity. The 100K-token scenario issues 100K per-layer records
// (10 layers x 10K tokens), each append + swap_out, then frees them all.

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "m1engine/io/manifest.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/kv/kv_store.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"

namespace {

using namespace m1engine;

[[noreturn]] void fail_here(const char* expr, const char* section, int line) {
    std::fprintf(stderr, "FAIL [%s] line %d: %s\n", section, line, expr);
    std::exit(1);
}

#define CHECK(section, cond)                          \
    do {                                              \
        if (!(cond)) {                                \
            fail_here(#cond, section, __LINE__);      \
        }                                             \
    } while (0)

std::uint32_t splitmix32(std::uint32_t x) noexcept {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

// Deterministic pseudo-random row in [-1, 1]; `salt` distinguishes K/V and
// individual blocks so spot checks can regenerate expected contents.
float pattern_value(std::uint32_t layer, std::uint32_t token, std::uint32_t salt,
                    std::size_t index) noexcept {
    const std::uint32_t seed = splitmix32(layer * 1000003u ^ token * 9176u ^
                                          salt * 131071u ^
                                          static_cast<std::uint32_t>(index) * 2654435761u);
    return static_cast<float>(seed >> 8) / static_cast<float>(1u << 24) * 2.0f - 1.0f;
}

void fill_row(std::uint32_t layer, std::uint32_t token, std::uint32_t salt,
              std::vector<float>& row) {
    for (std::size_t i = 0; i < row.size(); ++i) {
        row[i] = pattern_value(layer, token, salt, i);
    }
}

double max_abs_err(std::span<const float> a, std::span<const float> b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i] - b[i])));
    }
    return worst;
}

bool same_float_bits(float a, float b) noexcept {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

void append_pattern(KVStore& store, layer_id layer, KVBlockId id, std::uint32_t token) {
    std::vector<float> k(512);
    std::vector<float> v(512);
    fill_row(layer, token, 1, k);
    fill_row(layer, token, 2, v);
    CHECK("append", store.append(layer, id, k, v).is_ok());
}

// Dequantizes a resident page and compares it against the pattern rows.
void check_page_matches_pattern(KVStore& store, layer_id layer, KVBlockId id,
                                std::uint32_t token, bool nvfp4) {
    const char* s = "page-compare";
    auto view = store.get(layer, id);
    CHECK(s, view.has_value());
    std::vector<float> expected_k(512);
    std::vector<float> expected_v(512);
    fill_row(layer, token, 1, expected_k);
    fill_row(layer, token, 2, expected_v);
    std::vector<float> got_k(512);
    std::vector<float> got_v(512);
    if (nvfp4) {
        CHECK(s, kv_dequantize_nvfp4_row(view->k, got_k).is_ok());
        CHECK(s, kv_dequantize_nvfp4_row(view->v, got_v).is_ok());
        // NVFP4 loss is bounded well under this for unit-range inputs.
        CHECK(s, max_abs_err(expected_k, got_k) < 0.25);
        CHECK(s, max_abs_err(expected_v, got_v) < 0.25);
    } else {
        CHECK(s, kv_dequantize_fp16_row(view->k, got_k).is_ok());
        CHECK(s, kv_dequantize_fp16_row(view->v, got_v).is_ok());
        for (std::size_t i = 0; i < got_k.size(); ++i) {
            CHECK(s, same_float_bits(
                         got_k[i], kv_half_to_float(kv_float_to_half(expected_k[i]))));
            CHECK(s, same_float_bits(
                         got_v[i], kv_half_to_float(kv_float_to_half(expected_v[i]))));
        }
    }
}

std::string minimal_manifest_json(const char* kv_heads_field) {
    // Smallest schema-valid manifest: no tensors/experts, zero-size files.
    // Architecture fields are null except kv_heads when given (used by the
    // mismatch test); the store must not fail on absent arch fields.
    std::string json = R"({
  "version": 1,
  "page_size": 4096,
  "files": {
    "core_resident.bin": {"bytes": 0},
    "experts_4k.bin": {"bytes": 0},
    "expert_index.bin": {"bytes": 0},
    "engram_ple.bin": {"bytes": 0}
  },
  "expert_record": {
    "size": 24,
    "format": "<QIHHHHI",
    "quant_type": "engine enum value of the gate slice quant",
    "quant_by_name": {"Unknown": 0, "IQ2_XXS": 1, "IQ2_XS": 2, "IQ2_S": 3, "IQ3_S": 4,
      "IQ4_XS": 5, "IQ4_NL": 6, "Q4_K": 7, "Q5_K": 8, "Q6_K": 9, "Q8_0": 10, "BF16": 11}
  },
  "tensors": [],
  "experts": [],
  "ple": {"tensor": "", "rows": 0, "row_bytes": 72, "rows_per_page": 56, "pages": 0, "bytes": 0},
  "totals": {
    "bytes_by_class": {"Resident": 0, "Mtp": 0, "Expert": 0, "Ple": 0, "Rope": 0, "Other": 0},
    "bytes_by_file": {"core_resident.bin": 0, "experts_4k.bin": 0, "expert_index.bin": 0,
      "engram_ple.bin": 0},
    "tensor_count": 0
  },
  "architecture": {"block_count": null, "expert_count": null, "active_experts": null,
    "q_heads": null, "kv_heads": )";
    json += kv_heads_field;
    json += R"(, "head_dim": null, "qsa_layers": null, "deltanet_layers": null,
    "vocab_size": null, "split_count": null}
}
)";
    return json;
}

struct Fixture {
    std::filesystem::path dir;
    Manifest manifest;
    std::unique_ptr<Arena> arena;
    std::unique_ptr<Pager> pager;
    // Declared last so the store (which borrows arena + pager storage) is
    // destroyed first.
    std::unique_ptr<KVStore> store;

    [[nodiscard]] Result<KVBlockId> alloc(layer_id layer, seq_id seq, std::uint32_t token) {
        return store->alloc(layer, seq, token);
    }
};

Fixture make_fixture(MetalContext& context, const std::filesystem::path& root, int counter,
                     const KVConfig& config, const char* kv_heads_field = "null") {
    const char* s = "fixture";
    Fixture fx;
    fx.dir = root / ("bundle_" + std::to_string(counter));
    std::filesystem::create_directories(fx.dir);
    {
        std::ofstream out(fx.dir / "manifest.json", std::ios::binary);
        out << minimal_manifest_json(kv_heads_field);
    }
    auto loaded = Manifest::load(fx.dir);
    CHECK(s, loaded.has_value());
    fx.manifest = std::move(*loaded);

    ArenaConfig arena_config{};
    arena_config.total_bytes = 16ull << 20;
    auto arena = Arena::create(context, arena_config);
    CHECK(s, arena.has_value());
    fx.arena = std::move(*arena);

    PagerConfig pager_config{};
    pager_config.depth = 4;
    pager_config.max_inflight_bytes = 64ull << 10;
    auto pager = Pager::create(pager_config);
    CHECK(s, pager.has_value());
    fx.pager = std::move(*pager);

    auto store = KVStore::create(fx.manifest, *fx.arena, *fx.pager, config);
    CHECK(s, store.has_value());
    fx.store = std::move(*store);
    return fx;
}

void test_quant_helpers() {
    const char* s = "helpers";
    // FP16 known values.
    CHECK(s, kv_float_to_half(1.0f) == 0x3C00);
    CHECK(s, kv_float_to_half(0.0f) == 0x0000);
    CHECK(s, kv_float_to_half(-0.0f) == 0x8000);
    CHECK(s, std::signbit(kv_half_to_float(0x8000)));
    CHECK(s, kv_float_to_half(65504.0f) == 0x7BFF);
    CHECK(s, kv_float_to_half(65520.0f) == 0x7C00);  // rounds up to infinity
    CHECK(s, kv_float_to_half(std::numeric_limits<float>::infinity()) == 0x7C00);
    CHECK(s, kv_float_to_half(-std::numeric_limits<float>::infinity()) ==
                  0xFC00);
    const std::uint16_t nan_half =
        kv_float_to_half(std::numeric_limits<float>::quiet_NaN());
    CHECK(s, ((nan_half >> 10) & 0x1F) == 0x1F && (nan_half & 0x3FF) != 0);
    CHECK(s, std::isnan(kv_half_to_float(nan_half)));
    // FP16 subnormals: 2^-24 is the smallest, 2^-25 ties to (even) zero,
    // 3*2^-25 ties to 2 (even), 2^-14 is the smallest normal.
    CHECK(s, kv_float_to_half(std::ldexp(1.0f, -24)) == 0x0001);
    CHECK(s, kv_float_to_half(std::ldexp(1.0f, -25)) == 0x0000);
    CHECK(s, kv_float_to_half(3.0f * std::ldexp(1.0f, -25)) == 0x0002);
    CHECK(s, kv_float_to_half(std::ldexp(1.0f, -14)) == 0x0400);
    // Tiny magnitudes far below the 2^-25 rounding threshold must give
    // signed zero (regression: shift >= 32 UB in the subnormal path).
    CHECK(s, kv_float_to_half(1e-10f) == 0x0000);
    CHECK(s, kv_float_to_half(-1e-10f) == 0x8000);
    CHECK(s, kv_float_to_half(1e-20f) == 0x0000);
    CHECK(s, kv_float_to_half(1e-30f) == 0x0000);
    CHECK(s, kv_float_to_half(-1e-30f) == 0x8000);
    // Boundary at 2^-25 (half of the smallest subnormal 2^-24): exact tie
    // rounds to even zero; one float ulp above rounds to the smallest
    // subnormal; quotients in [2^-25, 2^-24) round to nearest, ties even.
    const float half_min_sub = std::ldexp(1.0f, -25);
    CHECK(s, kv_float_to_half(std::nextafterf(half_min_sub, INFINITY)) == 0x0001);
    CHECK(s, kv_float_to_half(std::nextafterf(half_min_sub, -INFINITY)) == 0x0000);
    CHECK(s, kv_float_to_half(std::nextafterf(-half_min_sub, INFINITY)) == 0x8000);
    CHECK(s, kv_float_to_half(std::nextafterf(-half_min_sub, -INFINITY)) == 0x8001);
    CHECK(s, kv_float_to_half(1.5f * half_min_sub) == 0x0001);  // 0.75 units
    CHECK(s, kv_float_to_half(5.0f * half_min_sub) == 0x0002);  // 2.5 tie -> even
    CHECK(s, kv_float_to_half(7.0f * half_min_sub) == 0x0004);  // 3.5 tie -> even
    CHECK(s, kv_float_to_half(3.0f * std::ldexp(1.0f, -24)) == 0x0003);
    CHECK(s, kv_half_to_float(0x0001) == std::ldexp(1.0f, -24));
    CHECK(s, kv_half_to_float(0x7BFF) == 65504.0f);
    const double small_err =
        std::fabs(static_cast<double>(kv_half_to_float(kv_float_to_half(1e-4f))) - 1e-4);
    CHECK(s, small_err < 1e-7);
    // Value round-trip (float -> half -> float -> half is stable).
    for (const float v : {-12.5f, -0.1f, 0.0f, 0.333f, 42.0f, 1e30f}) {
        const std::uint16_t h = kv_float_to_half(v);
        CHECK(s, kv_float_to_half(kv_half_to_float(h)) == h);
    }
    std::printf("PASS: fp16 helpers\n");

    // NVFP4 known block: sub-blocks of 6.0 / -3.0 / 0.0 / 3.0.
    std::vector<float> in(64);
    for (int i = 0; i < 16; ++i) in[i] = 6.0f;
    for (int i = 16; i < 32; ++i) in[i] = -3.0f;
    for (int i = 32; i < 48; ++i) in[i] = 0.0f;
    for (int i = 48; i < 64; ++i) in[i] = 3.0f;
    std::vector<std::byte> packed(36);
    CHECK(s, kv_quantize_nvfp4_row(in, packed).is_ok());
    CHECK(s, static_cast<std::uint8_t>(packed[0]) == 0x38);  // UE4M3(6/6 = 1.0)
    CHECK(s, static_cast<std::uint8_t>(packed[1]) == 0x30);  // UE4M3(3/6 = 0.5)
    CHECK(s, static_cast<std::uint8_t>(packed[2]) == 0x00);
    CHECK(s, static_cast<std::uint8_t>(packed[3]) == 0x30);
    CHECK(s, static_cast<std::uint8_t>(packed[4]) == 0x77);  // 6.0 -> E2M1 idx 7
    CHECK(s, static_cast<std::uint8_t>(packed[12]) == 0xFF);  // -3.0 -> idx 15
    CHECK(s, static_cast<std::uint8_t>(packed[20]) == 0x00);
    CHECK(s, static_cast<std::uint8_t>(packed[28]) == 0x77);  // 3.0 -> idx 7 (12 * 0.25)
    std::vector<float> roundtrip(64);
    CHECK(s, kv_dequantize_nvfp4_row(packed, roundtrip).is_ok());
    for (int i = 0; i < 64; ++i) {
        CHECK(s, roundtrip[i] == in[i]);
    }
    // Nibble order within a sub-block: element j low, element j+8 high.
    std::vector<float> sparse(64, 0.0f);
    sparse[0] = 6.0f;
    sparse[8] = -6.0f;  // same sub-block, amax still 6
    std::vector<std::byte> packed2(36);
    CHECK(s, kv_quantize_nvfp4_row(sparse, packed2).is_ok());
    CHECK(s, static_cast<std::uint8_t>(packed2[4]) == 0xF7);  // lo idx7, hi idx15
    CHECK(s, kv_dequantize_nvfp4_row(packed2, roundtrip).is_ok());
    CHECK(s, roundtrip[0] == 6.0f && roundtrip[8] == -6.0f);

    // Size validation.
    std::vector<std::byte> short_bytes(10);
    CHECK(s, kv_dequantize_nvfp4_row(short_bytes, roundtrip).code ==
                  StatusCode::InvalidArgument);
    std::vector<float> odd(63);
    CHECK(s, kv_quantize_nvfp4_row(odd, packed).code ==
                  StatusCode::InvalidArgument);
    CHECK(s, kv_quantize_fp16_row(in, short_bytes).code ==
                  StatusCode::InvalidArgument);
    CHECK(s, kv_dequantize_fp16_row(short_bytes, roundtrip).code ==
                  StatusCode::InvalidArgument);
    std::printf("PASS: nvfp4 helpers\n");
}

void test_nvfp4_store(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "nvfp4-store";
    KVConfig config{};
    config.hot_pool_bytes = 512u << 10;
    config.swap_bytes = 4u << 20;
    Fixture fx = make_fixture(context, root, 1, config);

    CHECK(s, fx.store->record_bytes() == 576);
    CHECK(s, fx.store->k_bytes() == 288 && fx.store->v_bytes() == 288);
    CHECK(s, fx.store->swap_page_bytes() == 4096);

    auto a0 = fx.alloc(0, 7, 0);
    auto a1 = fx.alloc(0, 7, 1);
    auto a2 = fx.alloc(0, 7, 2);
    auto b0 = fx.alloc(3, 7, 0);
    auto b1 = fx.alloc(3, 7, 1);
    CHECK(s, a0 && a1 && a2 && b0 && b1);
    CHECK(s, a0->value != 0 && a1->value != a0->value);
    CHECK(s, !fx.alloc(0, 7, 2));  // replayed index
    CHECK(s, fx.alloc(0, 7, 9).status().code == StatusCode::InvalidArgument);
    CHECK(s, fx.alloc(10, 7, 0).status().code == StatusCode::InvalidArgument);  // layer range

    append_pattern(*fx.store, 0, *a0, 0);
    append_pattern(*fx.store, 0, *a1, 1);
    append_pattern(*fx.store, 0, *a2, 2);
    append_pattern(*fx.store, 3, *b0, 100);
    append_pattern(*fx.store, 3, *b1, 101);
    check_page_matches_pattern(*fx.store, 0, *a1, 1, true);
    check_page_matches_pattern(*fx.store, 3, *b1, 101, true);

    // Wrong layer / unknown id / bad append sizes.
    CHECK(s, !fx.store->get(1, *a1));
    CHECK(s, fx.store->get(1, *a1).status().code == StatusCode::InvalidArgument);
    CHECK(s, fx.store->get(0, KVBlockId{999999}).status().code == StatusCode::NotFound);
    std::vector<float> short_row(10, 0.0f);
    std::vector<float> full_row(512, 0.0f);
    CHECK(s, !fx.store->append(0, *a1, short_row, full_row));
    CHECK(s, !fx.store->append(1, *a1, full_row, full_row));

    // Block tables in token order.
    const auto table0 = fx.store->block_table(0, 7);
    CHECK(s, table0.size() == 3 && table0[0] == *a0 && table0[1] == *a1 &&
                  table0[2] == *a2);
    CHECK(s, fx.store->block_table(3, 7).size() == 2);
    CHECK(s, fx.store->block_table(9, 12345).empty());

    // Swap round-trip for a1: byte-identical contents, pager cross-check.
    std::vector<std::byte> saved_k;
    std::vector<std::byte> saved_v;
    {
        auto view = fx.store->get(0, *a1);
        CHECK(s, view.has_value());
        saved_k.assign(view->k.begin(), view->k.end());
        saved_v.assign(view->v.begin(), view->v.end());
    }
    CHECK(s, !fx.store->swap_offset(0, *a1));  // no swap copy yet
    CHECK(s, fx.store->swap_out(0, *a1).is_ok());
    CHECK(s, fx.store->swap_out(0, *a1).is_ok());  // idempotent
    CHECK(s, !fx.store->get(0, *a1));              // swapped: not readable
    CHECK(s, fx.store->get(0, *a1).status().code == StatusCode::InvalidArgument);
    CHECK(s, !fx.store->append(0, *a1, full_row, full_row));
    auto offset = fx.store->swap_offset(0, *a1);
    CHECK(s, offset.has_value() && *offset % 4096 == 0);
    CHECK(s, fx.store->swap_in(0, *offset + 4096).status().code == StatusCode::NotFound);
    CHECK(s, fx.store->swap_in(1, *offset).status().code == StatusCode::InvalidArgument);

    const auto pager_before = fx.pager->stats().bytes_out;
    const auto kv_before = fx.store->stats().swap_bytes_read;
    auto back = fx.store->swap_in(0, *offset);
    CHECK(s, back.has_value() && *back == *a1);  // original id restored
    CHECK(s, fx.pager->stats().bytes_out - pager_before == 4096);
    CHECK(s, fx.store->stats().swap_bytes_read - kv_before == 4096);
    {
        auto view = fx.store->get(0, *a1);
        CHECK(s, view.has_value());
        CHECK(s, std::memcmp(view->k.data(), saved_k.data(), saved_k.size()) == 0);
        CHECK(s, std::memcmp(view->v.data(), saved_v.data(), saved_v.size()) == 0);
    }
    // swap_in while resident: Ok no-op, same id, no extra pager traffic.
    const auto pager_mid = fx.pager->stats().bytes_out;
    auto again = fx.store->swap_in(0, *offset);
    CHECK(s, again.has_value() && *again == *a1);
    CHECK(s, fx.pager->stats().bytes_out == pager_mid);

    // Appending after swap_in invalidates the retained copy; the next
    // swap_out must rewrite it (bytes_written grows by a page).
    const auto written_before = fx.store->stats().swap_bytes_written;
    append_pattern(*fx.store, 0, *a1, 555);
    CHECK(s, fx.store->swap_out(0, *a1).is_ok());
    CHECK(s, fx.store->stats().swap_bytes_written == written_before + 4096);
    auto back2 = fx.store->swap_in(0, *offset);
    CHECK(s, back2.has_value());
    check_page_matches_pattern(*fx.store, 0, *a1, 555, true);

    // Free: tombstone in the table, idempotent, contents gone.
    fx.store->free(*a1);
    fx.store->free(*a1);
    fx.store->free(KVBlockId{});
    fx.store->free(KVBlockId{424242});
    CHECK(s, !fx.store->get(0, *a1));
    CHECK(s, fx.store->block_table(0, 7).size() == 3);
    CHECK(s, fx.store->block_table(0, 7)[1].value == 0);
    CHECK(s, fx.store->swap_in(0, *offset).status().code == StatusCode::NotFound);

    const KVStats stats = fx.store->stats();
    CHECK(s, stats.allocs == 5);
    CHECK(s, stats.resident_blocks == 4);
    CHECK(s, stats.swapped_blocks == 0);
    std::printf("PASS: nvfp4 store (allocs=%llu swap_outs=%llu swap_ins=%llu)\n",
                static_cast<unsigned long long>(stats.allocs),
                static_cast<unsigned long long>(stats.swap_outs),
                static_cast<unsigned long long>(stats.swap_ins));
}

void test_fp16_store(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "fp16-store";
    KVConfig config{};
    config.nvfp4 = false;
    config.hot_pool_bytes = 512u << 10;
    config.swap_bytes = 2u << 20;
    Fixture fx = make_fixture(context, root, 2, config);
    CHECK(s, fx.store->record_bytes() == 2048);
    CHECK(s, fx.store->k_bytes() == 1024 && fx.store->v_bytes() == 1024);

    auto id = fx.alloc(2, 3, 0);
    CHECK(s, id.has_value());
    std::vector<float> k(512);
    std::vector<float> v(512);
    fill_row(2, 0, 1, k);
    fill_row(2, 0, 2, v);
    // Extremes that must survive the FP16 round-trip exactly (as
    // float->half->float).
    k[0] = 65504.0f;
    k[1] = -0.0f;
    k[2] = std::ldexp(1.0f, -24);  // smallest FP16 subnormal
    k[3] = 1e-4f;
    k[4] = std::numeric_limits<float>::infinity();
    k[5] = -1234.5f;
    k[6] = 1e-10f;   // tiny: must store as +0
    k[7] = -1e-10f;  // tiny: must store as -0
    k[8] = std::nextafterf(std::ldexp(1.0f, -25), INFINITY);  // -> smallest subnormal
    k[9] = std::ldexp(1.0f, -25);  // exact tie -> +0
    v[0] = -65504.0f;
    v[1] = std::ldexp(1.0f, -14);
    CHECK(s, fx.store->append(2, *id, k, v).is_ok());

    auto view = fx.store->get(2, *id);
    CHECK(s, view.has_value());
    std::vector<float> got_k(512);
    std::vector<float> got_v(512);
    CHECK(s, kv_dequantize_fp16_row(view->k, got_k).is_ok());
    CHECK(s, kv_dequantize_fp16_row(view->v, got_v).is_ok());
    for (std::size_t i = 0; i < 512; ++i) {
        CHECK(s, same_float_bits(got_k[i], kv_half_to_float(kv_float_to_half(k[i]))));
        CHECK(s, same_float_bits(got_v[i], kv_half_to_float(kv_float_to_half(v[i]))));
    }
    CHECK(s, got_k[0] == 65504.0f);
    CHECK(s, std::signbit(got_k[1]) && got_k[1] == 0.0f);
    CHECK(s, got_k[6] == 0.0f && !std::signbit(got_k[6]));       // 1e-10 -> +0
    CHECK(s, got_k[7] == 0.0f && std::signbit(got_k[7]));        // -1e-10 -> -0
    CHECK(s, got_k[8] == std::ldexp(1.0f, -24));                 // just above tie
    CHECK(s, got_k[9] == 0.0f && !std::signbit(got_k[9]));       // exact tie -> +0
    CHECK(s, std::isinf(got_k[4]));

    // Swap round-trip is byte-identical in FP16 mode too.
    std::vector<std::byte> saved(view->k.begin(), view->k.end());
    CHECK(s, fx.store->swap_out(2, *id).is_ok());
    auto offset = fx.store->swap_offset(2, *id);
    CHECK(s, offset.has_value());
    auto back = fx.store->swap_in(2, *offset);
    CHECK(s, back.has_value() && *back == *id);
    auto view2 = fx.store->get(2, *id);
    CHECK(s, view2.has_value());
    CHECK(s, std::memcmp(view2->k.data(), saved.data(), saved.size()) == 0);
    std::printf("PASS: fp16 store (bit-exact incl. extremes, swap round-trip)\n");
}

void test_overflow(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "overflow";
    KVConfig config{};
    config.hot_pool_bytes = 64u << 10;  // (65536/576)/10 = 11 slots per layer
    config.swap_bytes = 1u << 20;
    Fixture fx = make_fixture(context, root, 3, config);
    CHECK(s, fx.store->stats().hot_slots_total == 110);

    std::vector<KVBlockId> ids;
    for (std::uint32_t token = 0; token < 11; ++token) {
        auto id = fx.alloc(0, 5, token);
        CHECK(s, id.has_value());
        append_pattern(*fx.store, 0, *id, token);
        ids.push_back(*id);
    }
    CHECK(s, fx.alloc(0, 5, 11).status().code == StatusCode::OutOfMemory);
    // Another layer still has its own partition.
    auto other = fx.alloc(1, 5, 0);
    CHECK(s, other.has_value());
    fx.store->free(*other);

    CHECK(s, fx.store->swap_out(0, ids[0]).is_ok());
    auto id11 = fx.alloc(0, 5, 11);
    CHECK(s, id11.has_value());
    ids.push_back(*id11);  // hot partition full again

    auto offset0 = fx.store->swap_offset(0, ids[0]);
    CHECK(s, offset0.has_value());
    // Failed swap_in (hot full) must issue no pager read at all: pager
    // bytes_out and KV swap_bytes_read both stay unchanged.
    const auto pager_bytes_before = fx.pager->stats().bytes_out;
    const auto kv_read_before = fx.store->stats().swap_bytes_read;
    CHECK(s, fx.store->swap_in(0, *offset0).status().code == StatusCode::OutOfMemory);
    CHECK(s, fx.pager->stats().bytes_out == pager_bytes_before);
    CHECK(s, fx.store->stats().swap_bytes_read == kv_read_before);
    CHECK(s, !fx.store->get(0, ids[0]));  // still swapped after failed swap_in

    CHECK(s, fx.store->swap_out(0, ids[1]).is_ok());
    auto back0 = fx.store->swap_in(0, *offset0);
    CHECK(s, back0.has_value() && *back0 == ids[0]);
    check_page_matches_pattern(*fx.store, 0, ids[0], 0, true);

    for (const KVBlockId id : ids) {
        fx.store->free(id);
    }
    const KVStats stats = fx.store->stats();
    CHECK(s, stats.resident_blocks == 0 && stats.swapped_blocks == 0);
    CHECK(s, stats.hot_slots_used == 0 && stats.swap_slots_used == 0);
    std::printf("PASS: hot-pool overflow (swap_out frees a slot, swap_in needs one)\n");
}

void test_swap_edges(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "swap-edges";
    KVConfig config{};
    config.hot_pool_bytes = 512u << 10;
    config.swap_bytes = 8192;  // exactly two swap pages
    Fixture fx = make_fixture(context, root, 8, config);

    auto a = fx.alloc(0, 11, 0);
    auto b = fx.alloc(0, 11, 1);
    CHECK(s, a.has_value() && b.has_value());
    append_pattern(*fx.store, 0, *a, 0);
    append_pattern(*fx.store, 0, *b, 1);
    CHECK(s, fx.store->swap_out(0, *a).is_ok());
    auto offset_a = fx.store->swap_offset(0, *a);
    CHECK(s, offset_a.has_value());
    CHECK(s, fx.store->swap_out(0, *b).is_ok());
    auto offset_b = fx.store->swap_offset(0, *b);
    CHECK(s, offset_b.has_value() && *offset_b != *offset_a);
    CHECK(s, fx.store->stats().swap_slots_used == 2);

    // Swap exhaustion: third swap_out fails OutOfMemory, block stays
    // resident and readable.
    auto c = fx.alloc(0, 11, 2);
    CHECK(s, c.has_value());
    append_pattern(*fx.store, 0, *c, 2);
    CHECK(s, fx.store->swap_out(0, *c).code == StatusCode::OutOfMemory);
    check_page_matches_pattern(*fx.store, 0, *c, 2, true);
    CHECK(s, fx.store->stats().swap_slots_used == 2);
    CHECK(s, fx.store->stats().resident_blocks == 1);
    CHECK(s, fx.store->stats().swapped_blocks == 2);

    // Freeing a swapped block returns its slot; the next swap_out
    // reuses it (same offset) and its contents round-trip.
    fx.store->free(*a);
    CHECK(s, fx.store->stats().swap_slots_used == 1);
    CHECK(s, fx.store->swap_out(0, *c).is_ok());
    auto offset_c = fx.store->swap_offset(0, *c);
    CHECK(s, offset_c.has_value() && *offset_c == *offset_a);
    CHECK(s, fx.store->stats().swap_slots_used == 2);
    auto back_c = fx.store->swap_in(0, *offset_c);
    CHECK(s, back_c.has_value() && *back_c == *c);
    check_page_matches_pattern(*fx.store, 0, *c, 2, true);

    // Clean-copy no-write: swap_out right after swap_in (no append)
    // issues no write, so swap_bytes_written is unchanged.
    const auto written_before = fx.store->stats().swap_bytes_written;
    CHECK(s, fx.store->swap_out(0, *c).is_ok());
    CHECK(s, fx.store->stats().swap_bytes_written == written_before);

    fx.store->free(*b);
    fx.store->free(*c);
    const KVStats stats = fx.store->stats();
    CHECK(s, stats.resident_blocks == 0 && stats.swapped_blocks == 0);
    CHECK(s, stats.swap_slots_used == 0 && stats.hot_slots_used == 0);
    std::printf("PASS: swap edges (exhaustion, slot reuse, clean-copy no-write)\n");
}

void test_create_errors(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "create-errors";
    // Reuse one arena/pager/manifest per attempt; invalid configs must be
    // rejected before the arena carve or swap-file creation matters.
    Fixture fx = make_fixture(context, root, 4, KVConfig{.hot_pool_bytes = 256u << 10,
                                                         .swap_bytes = 1u << 20});
    KVStore* store = fx.store.get();
    (void)store;
    const Manifest& manifest = fx.manifest;

    auto expect_create_error = [&](const char* what, const KVConfig& config,
                                   StatusCode code) {
        auto created = KVStore::create(manifest, *fx.arena, *fx.pager, config);
        CHECK(s, !created.has_value());
        CHECK(s, created.status().code == code);
        std::printf("PASS: create rejects %s (%s)\n", what,
                    created.status().message.data());
    };

    KVConfig bad_dim{};
    bad_dim.head_dim = 250;  // NVFP4 needs a multiple of 64
    bad_dim.hot_pool_bytes = 256u << 10;
    bad_dim.swap_bytes = 1u << 20;
    expect_create_error("head_dim % 64 != 0", bad_dim, StatusCode::InvalidArgument);

    KVConfig bad_swap{};
    bad_swap.swap_bytes = 4097;  // not a 4 KiB multiple
    bad_swap.hot_pool_bytes = 256u << 10;
    expect_create_error("unaligned swap_bytes", bad_swap, StatusCode::InvalidArgument);

    KVConfig tiny_hot{};
    tiny_hot.hot_pool_bytes = 100;  // not even one slot per layer
    tiny_hot.swap_bytes = 1u << 20;
    expect_create_error("hot pool below one slot per layer", tiny_hot,
                        StatusCode::InvalidArgument);

    KVConfig zero_layers{};
    zero_layers.qsa_layers = 0;
    zero_layers.hot_pool_bytes = 256u << 10;
    zero_layers.swap_bytes = 1u << 20;
    expect_create_error("zero layers", zero_layers, StatusCode::InvalidArgument);

    // KvHot capacity of the 16 MiB arena is ~0.94 MiB; 8 MiB cannot carve.
    KVConfig too_big{};
    too_big.hot_pool_bytes = 8u << 20;
    too_big.swap_bytes = 1u << 20;
    expect_create_error("hot pool over arena KvHot capacity", too_big,
                        StatusCode::OutOfMemory);

    // Architecture mismatch: manifest states kv_heads=4, config says 2.
    Fixture arch_fx = make_fixture(context, root, 5,
                                   KVConfig{.hot_pool_bytes = 256u << 10,
                                            .swap_bytes = 1u << 20},
                                   "2");
    // The fixture above used kv_heads=2 (matching); now attempt 3 heads
    // against the same (kv_heads=2) manifest... arch_fx manifest states 2,
    // so a 3-head config must be rejected, and a 2-head config accepted
    // (done by make_fixture itself).
    KVConfig mismatch{};
    mismatch.kv_heads = 3;
    mismatch.hot_pool_bytes = 256u << 10;
    mismatch.swap_bytes = 1u << 20;
    auto created = KVStore::create(arch_fx.manifest, *arch_fx.arena, *arch_fx.pager, mismatch);
    CHECK(s, !created.has_value());
    CHECK(s, created.status().code == StatusCode::InvalidArgument);
    std::printf("PASS: create rejects architecture mismatch\n");
}

void test_cycles(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "cycles";
    KVConfig config{};
    config.hot_pool_bytes = 256u << 10;
    config.swap_bytes = 2u << 20;
    Fixture fx = make_fixture(context, root, 6, config);
    for (std::uint32_t i = 0; i < 1000; ++i) {
        auto id = fx.alloc(4, 99, i);
        CHECK(s, id.has_value());
        append_pattern(*fx.store, 4, *id, i);
        if (i % 3 == 0) {
            CHECK(s, fx.store->swap_out(4, *id).is_ok());
            auto offset = fx.store->swap_offset(4, *id);
            CHECK(s, offset.has_value());
            auto back = fx.store->swap_in(4, *offset);
            CHECK(s, back.has_value() && *back == *id);
        }
        fx.store->free(*id);
        const KVStats stats = fx.store->stats();
        CHECK(s, stats.resident_blocks == 0 && stats.swapped_blocks == 0);
        CHECK(s, stats.hot_slots_used == 0 && stats.swap_slots_used == 0);
    }
    CHECK(s, fx.store->block_table(4, 99).size() == 1000);
    std::printf("PASS: 1000 alloc/append/swap/free cycles\n");
}

void test_big_metadata(MetalContext& context, const std::filesystem::path& root) {
    const char* s = "big-metadata";
    KVConfig config{};
    config.hot_pool_bytes = 256u << 10;     // 45 slots/layer; loop swaps out immediately
    config.swap_bytes = 512u << 20;         // 131072 swap pages >= 100K records
    Fixture fx = make_fixture(context, root, 7, config);

    constexpr std::uint32_t kTokensPerLayer = 10000;
    constexpr std::uint32_t kLayers = 10;
    struct Spot {
        layer_id layer;
        std::uint32_t token;
        KVBlockId id;
        std::vector<std::byte> k;
        std::vector<std::byte> v;
    };
    std::vector<Spot> spots;

    const auto start = std::chrono::steady_clock::now();
    std::vector<float> krow(512);
    std::vector<float> vrow(512);
    for (std::uint32_t token = 0; token < kTokensPerLayer; ++token) {
        for (layer_id layer = 0; layer < kLayers; ++layer) {
            auto id = fx.alloc(layer, 42, token);
            CHECK(s, id.has_value());
            fill_row(layer, token, 1, krow);
            fill_row(layer, token, 2, vrow);
            CHECK(s, fx.store->append(layer, *id, krow, vrow).is_ok());
            const bool spot = (token == 0 && layer == 0) || (token == 5000 && layer == 5) ||
                              (token == kTokensPerLayer - 1 && layer == kLayers - 1);
            if (spot) {
                auto view = fx.store->get(layer, *id);
                CHECK(s, view.has_value());
                spots.push_back(Spot{layer, token, *id, {view->k.begin(), view->k.end()},
                                     {view->v.begin(), view->v.end()}});
            }
            CHECK(s, fx.store->swap_out(layer, *id).is_ok());
        }
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();

    KVStats stats = fx.store->stats();
    CHECK(s, stats.allocs == 100000);
    CHECK(s, stats.resident_blocks == 0);
    CHECK(s, stats.swapped_blocks == 100000);
    CHECK(s, stats.swap_slots_used == 100000);
    CHECK(s, stats.hot_slots_used == 0);
    for (layer_id layer = 0; layer < kLayers; ++layer) {
        CHECK(s, fx.store->block_table(layer, 42).size() == kTokensPerLayer);
    }

    // Spot-check swap_in byte equality at the first/middle/last records.
    CHECK(s, spots.size() == 3);
    for (const Spot& spot : spots) {
        auto offset = fx.store->swap_offset(spot.layer, spot.id);
        CHECK(s, offset.has_value());
        auto back = fx.store->swap_in(spot.layer, *offset);
        CHECK(s, back.has_value() && *back == spot.id);
        auto view = fx.store->get(spot.layer, spot.id);
        CHECK(s, view.has_value());
        CHECK(s, std::memcmp(view->k.data(), spot.k.data(), spot.k.size()) == 0);
        CHECK(s, std::memcmp(view->v.data(), spot.v.data(), spot.v.size()) == 0);
        CHECK(s, fx.store->swap_out(spot.layer, spot.id).is_ok());
    }

    // Sampled content verification across the whole table: swap in a
    // rotating sample (>= 100 blocks spread over layers/tokens), verify
    // contents against the regenerated pattern, then swap back out with
    // the clean copy (no rewrite).
    {
        std::size_t sampled = 0;
        const auto sample_one = [&](layer_id layer, std::uint32_t token) {
            const KVBlockId id = fx.store->block_table(layer, 42)[token];
            CHECK(s, id.value != 0);
            auto offset = fx.store->swap_offset(layer, id);
            CHECK(s, offset.has_value());
            auto back = fx.store->swap_in(layer, *offset);
            CHECK(s, back.has_value() && *back == id);
            check_page_matches_pattern(*fx.store, layer, id, token, true);
            CHECK(s, fx.store->swap_out(layer, id).is_ok());
            ++sampled;
        };
        for (std::uint32_t token = 0; token < kTokensPerLayer; token += 97) {
            sample_one(0, token);
        }
        for (layer_id layer = 1; layer < kLayers; ++layer) {
            for (std::uint32_t token = 0; token < kTokensPerLayer; token += 997) {
                sample_one(layer, token);
            }
        }
        CHECK(s, sampled >= 100);
        std::printf("PASS: sampled %zu of 100000 blocks verified on swap_in\n", sampled);
    }

    // Free everything; all counters return to zero.
    for (layer_id layer = 0; layer < kLayers; ++layer) {
        const std::vector<KVBlockId> ids(fx.store->block_table(layer, 42).begin(),
                                         fx.store->block_table(layer, 42).end());
        for (const KVBlockId id : ids) {
            fx.store->free(id);
        }
        std::size_t tombstones = 0;
        for (const KVBlockId id : fx.store->block_table(layer, 42)) {
            tombstones += id.value == 0 ? 1 : 0;
        }
        CHECK(s, tombstones == kTokensPerLayer);
    }
    stats = fx.store->stats();
    CHECK(s, stats.resident_blocks == 0 && stats.swapped_blocks == 0);
    CHECK(s, stats.hot_slots_used == 0 && stats.swap_slots_used == 0);
    std::printf("PASS: 100K tokens across 10 layers in %lld ms (swap_outs=%llu)\n",
                static_cast<long long>(elapsed),
                static_cast<unsigned long long>(stats.swap_outs));
}

}  // namespace

int main() {
    auto created_context = MetalContext::create();
    if (!created_context) {
        std::fprintf(stderr, "FAIL [setup]: MetalContext unavailable\n");
        return 1;
    }
    auto context = std::move(*created_context);

    std::error_code ec;
    const std::filesystem::path root =
        std::filesystem::temp_directory_path(ec) /
        ("m1engine_kv_test_" + std::to_string(static_cast<long long>(::getpid())));
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);

    test_quant_helpers();
    test_nvfp4_store(*context, root);
    test_fp16_store(*context, root);
    test_swap_edges(*context, root);
    test_overflow(*context, root);
    test_create_errors(*context, root);
    test_cycles(*context, root);
    test_big_metadata(*context, root);

    std::filesystem::remove_all(root, ec);
    std::printf("PASS: all kv store tests\n");
    return 0;
}
