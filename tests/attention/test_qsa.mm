// Checks for the QSA indexer and paged attention: exact indexer scoring
// and selection on synthetic scores (caps, ties, causality, tail, 100K
// tokens), and Metal attention against a dense FP32 CPU reference in
// NVFP4 and FP16 store modes (decode, prefill with causal masking,
// sparse selections, and the typed error contract). Objective-C++
// because Arena::create needs a MetalContext, as in the kv/compute
// tests.

#include <algorithm>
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

#include "m1engine/attention/qsa.hpp"
#include "m1engine/io/manifest.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/kv/kv_store.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"

namespace {

using namespace m1engine;

int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::printf("FAIL (line %d): %s\n", line, expression);
        ++failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

constexpr float kSentinel = 12345.0f;

bool all_sentinel(std::span<const float> values) {
    for (const float v : values) {
        if (v != kSentinel) {
            return false;
        }
    }
    return true;
}

bool vec_eq(const std::vector<std::uint32_t>& got,
            std::span<const std::uint32_t> want) {
    return got.size() == want.size() &&
           std::equal(got.begin(), got.end(), want.begin());
}

std::uint32_t splitmix32(std::uint32_t x) noexcept {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

float pattern_value(std::uint32_t token, std::uint32_t salt,
                    std::size_t index) noexcept {
    const std::uint32_t seed =
        splitmix32(token * 9176u ^ salt * 131071u ^
                   static_cast<std::uint32_t>(index) * 2654435761u);
    return static_cast<float>(seed >> 8) / static_cast<float>(1u << 24) * 1.6f -
           0.8f;
}

// ---------------------------------------------------------------------------
// Indexer tests
// ---------------------------------------------------------------------------

// Small indexer geometry whose scores are computable by hand:
// index_dim 4, both index query heads are e1 = [1,0,0,0], so for a
// pooled key [a,0,0,0] the score is a / sqrt(4) = a/2 per head, hence
// a/2 overall. Raw per-token keys with first element 2*desired make the
// pooled first element 2*desired and the group score exactly desired.
QSAConfig idx_config(std::uint32_t top_groups) {
    QSAConfig config{};
    config.q_heads = 4;
    config.kv_heads = 1;
    config.head_dim = 64;
    config.index_q_heads = 2;
    config.index_kv_heads = 1;
    config.index_dim = 4;
    config.group_size = 4;
    config.top_groups = top_groups;
    config.nvfp4 = true;
    return config;
}

std::vector<float> idx_query() {
    std::vector<float> q(2 * 4, 0.0f);
    q[0] = 1.0f;  // head 0 = e1
    q[4] = 1.0f;  // head 1 = e1
    return q;
}

std::vector<float> raw_keys(std::uint32_t n_tokens,
                            std::span<const float> group_desired) {
    std::vector<float> keys(static_cast<std::size_t>(n_tokens) * 4, 0.0f);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const std::uint32_t g = t / 4;
        const float desired =
            g < group_desired.size() ? group_desired[g] : 99.0f;
        keys[static_cast<std::size_t>(t) * 4] = 2.0f * desired;
    }
    return keys;
}

void test_config_validation() {
    CHECK(qsa_validate_config(QSAConfig{}).is_ok());
    CHECK(qsa_gqa_group(QSAConfig{}) == 8);

    QSAConfig bad = idx_config(4);
    bad.q_heads = 3;  // 3 % 1 == 0 for kv 1; make it fail via kv 2
    bad.kv_heads = 2;
    CHECK(qsa_validate_config(bad).code == StatusCode::InvalidArgument);

    bad = idx_config(4);
    bad.index_kv_heads = 2;  // compressed MQA has one shared key head
    CHECK(qsa_validate_config(bad).code == StatusCode::InvalidArgument);

    bad = idx_config(4);
    bad.group_size = 0;
    CHECK(qsa_validate_config(bad).code == StatusCode::InvalidArgument);

    bad = idx_config(4);
    bad.index_dim = 0;
    CHECK(qsa_validate_config(bad).code == StatusCode::InvalidArgument);

    bad = idx_config(4);
    bad.head_dim = 250;  // NVFP4 needs a multiple of 64
    CHECK(qsa_validate_config(bad).code == StatusCode::InvalidArgument);
    bad.nvfp4 = false;  // FP16 mode has no such rule
    CHECK(qsa_validate_config(bad).is_ok());

    bad = idx_config(0);  // top_groups 0 is legal (empty selection)
    CHECK(qsa_validate_config(bad).is_ok());
    std::printf("PASS: qsa config validation\n");
}

void test_indexer_exact() {
    const QSAConfig config = idx_config(2);
    const auto query = idx_query();
    const float desired[] = {3.0f, 1.0f, 2.0f};
    const auto keys = raw_keys(12, desired);

    auto index = qsa_build_index(config, query, keys, 12, 11);
    CHECK(index.has_value());
    if (!index) {
        return;
    }
    CHECK(index->group_scores.size() == 3);
    CHECK(index->group_scores[0] == 3.0f);
    CHECK(index->group_scores[1] == 1.0f);
    CHECK(index->group_scores[2] == 2.0f);
    // Top 2 by score are groups 0 (3) and 2 (2), stored ascending.
    const std::uint32_t want_groups[] = {0, 2};
    CHECK(vec_eq(index->selected_groups, want_groups));

    auto tokens = qsa_select_blocks(*index, config, 12, 11);
    CHECK(tokens.has_value());
    const std::uint32_t want_tokens[] = {0, 1, 2, 3, 8, 9, 10, 11};
    CHECK(tokens && vec_eq(*tokens, want_tokens));

    // Out-parameter form agrees and leaves `out` untouched on failure.
    std::vector<std::uint32_t> out{77};
    CHECK(qsa_select_blocks(*index, config, 12, 11, out).is_ok());
    CHECK(vec_eq(out, want_tokens));
    QSAConfig wrong_group = config;
    wrong_group.group_size = 2;
    CHECK(qsa_select_blocks(*index, wrong_group, 12, 11, out).code ==
          StatusCode::InvalidArgument);
    CHECK(vec_eq(out, want_tokens));

    // Mean pooling: tokens in a group with different keys pool before
    // scoring. Group 0 token first elements {8,0,0,0} pool to 2 -> score
    // 1; group 1 all 4 -> pooled 4 -> score 2, so group 1 wins top-1.
    std::vector<float> mixed(8 * 4, 0.0f);
    mixed[0] = 8.0f;
    for (std::uint32_t t = 4; t < 8; ++t) {
        mixed[static_cast<std::size_t>(t) * 4] = 4.0f;
    }
    auto mixed_index = qsa_build_index(idx_config(1), query, mixed, 8, 7);
    CHECK(mixed_index.has_value());
    CHECK(mixed_index && mixed_index->group_scores[0] == 1.0f);
    CHECK(mixed_index && mixed_index->group_scores[1] == 2.0f);
    const std::uint32_t want_one[] = {1};
    CHECK(mixed_index && vec_eq(mixed_index->selected_groups, want_one));
    std::printf("PASS: indexer exact scores and pooling\n");
}

void test_indexer_ties_caps_nonfinite() {
    const auto query = idx_query();

    // Ties: equal scores keep the lower group ids.
    const float tied[] = {2.0f, 2.0f, 2.0f, 2.0f};
    auto tie_index =
        qsa_build_index(idx_config(2), query, raw_keys(16, tied), 16, 15);
    CHECK(tie_index.has_value());
    const std::uint32_t want_tie[] = {0, 1};
    CHECK(tie_index && vec_eq(tie_index->selected_groups, want_tie));

    // Partial tie at the cap boundary: scores {5,1,5,1}, top 3 keeps
    // both 5s and the lower-id 1.
    const float partial[] = {5.0f, 1.0f, 5.0f, 1.0f};
    auto partial_index =
        qsa_build_index(idx_config(3), query, raw_keys(16, partial), 16, 15);
    const std::uint32_t want_partial[] = {0, 1, 2};
    CHECK(partial_index && vec_eq(partial_index->selected_groups, want_partial));

    // Cap: 600 complete groups, default top 512, scores rising with the
    // group id, so groups 88..599 survive.
    std::vector<float> rising(600);
    for (std::uint32_t g = 0; g < 600; ++g) {
        rising[g] = static_cast<float>(g);
    }
    QSAConfig cap_config = idx_config(512);
    auto cap_index =
        qsa_build_index(cap_config, query, raw_keys(2400, rising), 2400, 2399);
    CHECK(cap_index.has_value());
    CHECK(cap_index && cap_index->selected_groups.size() == 512);
    bool contiguous = cap_index.has_value();
    if (cap_index) {
        for (std::uint32_t i = 0; i < 512; ++i) {
            contiguous = contiguous &&
                         cap_index->selected_groups[i] == 88 + i;
        }
    }
    CHECK(contiguous);

    // NaN scores sort after every finite score (but remain selectable
    // when the cap reaches them).
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float with_nan[] = {2.0f, nan, 1.0f, -5.0f};
    auto nan_index =
        qsa_build_index(idx_config(2), query, raw_keys(16, with_nan), 16, 15);
    CHECK(nan_index && std::isnan(nan_index->group_scores[1]));
    const std::uint32_t want_nan[] = {0, 2};
    CHECK(nan_index && vec_eq(nan_index->selected_groups, want_nan));
    auto nan_all =
        qsa_build_index(idx_config(4), query, raw_keys(16, with_nan), 16, 15);
    const std::uint32_t want_all[] = {0, 1, 2, 3};
    CHECK(nan_all && vec_eq(nan_all->selected_groups, want_all));

    // +Infinity is non-finite too and sorts last, below finite -5.
    const float inf = std::numeric_limits<float>::infinity();
    const float with_inf[] = {1.0f, inf, 2.0f};
    auto inf_index =
        qsa_build_index(idx_config(1), query, raw_keys(12, with_inf), 12, 11);
    const std::uint32_t want_inf[] = {2};
    CHECK(inf_index && vec_eq(inf_index->selected_groups, want_inf));
    std::printf("PASS: indexer ties, 512 cap, non-finite policy\n");
}

void test_indexer_causality_tail() {
    const auto query = idx_query();

    // Position 5 of 16: only group 0 is complete. Group 1 (tokens 4-7)
    // has by far the best pooled score but is partial at position 5, so
    // it is excluded from the scored selection; its tokens up to the
    // position arrive via the tail instead.
    const float desired[] = {1.0f, 100.0f, 1.0f, 1.0f};
    auto index =
        qsa_build_index(idx_config(4), query, raw_keys(16, desired), 16, 5);
    CHECK(index.has_value());
    CHECK(index && index->group_scores.size() == 1);
    const std::uint32_t want_group[] = {0};
    CHECK(index && vec_eq(index->selected_groups, want_group));
    auto tokens = index ? qsa_select_blocks(*index, idx_config(4), 16, 5)
                        : Result<std::vector<std::uint32_t>>{};
    const std::uint32_t want_tokens[] = {0, 1, 2, 3, 4, 5};
    CHECK(tokens.has_value() && vec_eq(*tokens, want_tokens));

    // Unaligned token count: 14 tokens, position 13. Complete groups are
    // 0..2 (tokens 0..11); tail adds 12 and 13.
    const float rising[] = {1.0f, 2.0f, 3.0f};
    auto tail_index =
        qsa_build_index(idx_config(1), query, raw_keys(14, rising), 14, 13);
    CHECK(tail_index && tail_index->group_scores.size() == 3);
    auto tail_tokens =
        tail_index ? qsa_select_blocks(*tail_index, 14, 13)
                   : Result<std::vector<std::uint32_t>>{};
    const std::uint32_t want_tail[] = {8, 9, 10, 11, 12, 13};
    CHECK(tail_tokens.has_value() && vec_eq(*tail_tokens, want_tail));

    // Fewer tokens than one group: no complete groups, tail is everything.
    auto tiny = qsa_build_index(idx_config(4), query, raw_keys(3, rising), 3, 2);
    CHECK(tiny && tiny->selected_groups.empty() && tiny->group_scores.empty());
    auto tiny_tokens =
        tiny ? qsa_select_blocks(*tiny, 3, 2) : Result<std::vector<std::uint32_t>>{};
    const std::uint32_t want_tiny[] = {0, 1, 2};
    CHECK(tiny_tokens.has_value() && vec_eq(*tiny_tokens, want_tiny));

    // Position 0: no complete group, tail is token 0 alone.
    auto pos0 = qsa_build_index(idx_config(4), query, raw_keys(8, rising), 8, 0);
    auto pos0_tokens =
        pos0 ? qsa_select_blocks(*pos0, 8, 0) : Result<std::vector<std::uint32_t>>{};
    const std::uint32_t want_pos0[] = {0};
    CHECK(pos0 && pos0_tokens.has_value() && vec_eq(*pos0_tokens, want_pos0));

    // top_groups 0: scored selection empty, tail still emitted.
    auto none = qsa_build_index(idx_config(0), query, raw_keys(8, rising), 8, 7);
    CHECK(none && none->selected_groups.empty());
    auto none_tokens =
        none ? qsa_select_blocks(*none, 8, 7) : Result<std::vector<std::uint32_t>>{};
    CHECK(none_tokens.has_value() && none_tokens->empty());

    // Zero tokens at all.
    auto empty = qsa_build_index(idx_config(4), query, {}, 0, 0);
    CHECK(empty && empty->selected_groups.empty());
    auto empty_tokens = empty
                            ? qsa_select_blocks(*empty, 0, 0)
                            : Result<std::vector<std::uint32_t>>{};
    CHECK(empty_tokens.has_value() && empty_tokens->empty());
    std::printf("PASS: indexer causality, tail, and edge counts\n");
}

void test_indexer_pooled_and_errors() {
    const QSAConfig config = idx_config(2);
    const auto query = idx_query();
    const float desired[] = {3.0f, 1.0f, 2.0f};

    // Pooled keys supplied directly: complete groups at position 11 of
    // 12 tokens is 3 rows, first element 2*desired (same scores as raw).
    std::vector<float> pooled(3 * 4, 0.0f);
    for (std::uint32_t g = 0; g < 3; ++g) {
        pooled[g * 4] = 2.0f * desired[g];
    }
    auto pooled_index = qsa_build_index_pooled(config, query, pooled, 12, 11);
    const std::uint32_t want_groups[] = {0, 2};
    CHECK(pooled_index && vec_eq(pooled_index->selected_groups, want_groups));
    CHECK(pooled_index && pooled_index->group_scores[0] == 3.0f);

    // Size mismatches are InvalidArgument.
    std::vector<float> short_pooled(2 * 4, 0.0f);
    CHECK(qsa_build_index_pooled(config, query, short_pooled, 12, 11).status().code ==
          StatusCode::InvalidArgument);
    CHECK(qsa_build_index(config, query, pooled, 8, 7).status().code ==
          StatusCode::InvalidArgument);  // 12 floats != 8 tokens x 4
    std::vector<float> short_q(4, 1.0f);
    CHECK(qsa_build_index(config, short_q, raw_keys(12, desired), 12, 11)
              .status()
              .code == StatusCode::InvalidArgument);

    // Select-blocks validation: an index built for one (n_tokens,
    // position) reused where a selected group is not complete.
    QSAIndex manual;
    manual.group_size = 4;
    manual.selected_groups = {3};
    CHECK(qsa_select_blocks(manual, 16, 7).status().code ==
          StatusCode::InvalidArgument);  // group 3 needs position >= 15
    manual.selected_groups = {1, 1};
    CHECK(qsa_select_blocks(manual, 16, 15).status().code ==
          StatusCode::InvalidArgument);  // not strictly ascending
    manual.selected_groups = {3};
    CHECK(qsa_select_blocks(manual, 12, 15).status().code ==
          StatusCode::InvalidArgument);  // group 3 beyond 12 tokens
    std::printf("PASS: indexer pooled form and errors\n");
}

void test_indexer_100k() {
    constexpr std::uint32_t kTokens = 100000;
    constexpr std::uint32_t kGroups = kTokens / 4;  // 25,000 complete groups
    const QSAConfig config{};                       // default geometry/cap
    const auto started = std::chrono::steady_clock::now();

    // Pooled keys generated by formula (no per-token dense KV involved):
    // first element varies pseudo-randomly per group, the rest are small
    // deterministic values.
    std::vector<float> index_q(
        static_cast<std::size_t>(config.index_q_heads) * config.index_dim, 0.0f);
    for (std::uint32_t h = 0; h < config.index_q_heads; ++h) {
        index_q[static_cast<std::size_t>(h) * config.index_dim] = 1.0f;
    }
    std::vector<float> pooled(
        static_cast<std::size_t>(kGroups) * config.index_dim, 0.0f);
    for (std::uint32_t g = 0; g < kGroups; ++g) {
        float* row = pooled.data() + static_cast<std::size_t>(g) * config.index_dim;
        row[0] = static_cast<float>(splitmix32(g * 2654435761u) % 10007u);
        row[1] = static_cast<float>(static_cast<std::int32_t>(g) % 17 - 8);
    }

    auto index =
        qsa_build_index_pooled(config, index_q, pooled, kTokens, kTokens - 1);
    CHECK(index.has_value());
    CHECK(index && index->selected_groups.size() == 512);
    CHECK(index && index->group_scores.size() == kGroups);
    bool ascending = index.has_value();
    if (index) {
        for (std::size_t i = 1; i < index->selected_groups.size(); ++i) {
            ascending = ascending &&
                        index->selected_groups[i] > index->selected_groups[i - 1];
        }
    }
    CHECK(ascending);

    auto tokens = index ? qsa_select_blocks(*index, config, kTokens, kTokens - 1)
                        : Result<std::vector<std::uint32_t>>{};
    CHECK(tokens.has_value());
    // 512 groups x 4 tokens, no tail (100000 % 4 == 0 at the last token).
    CHECK(tokens && tokens->size() == 2048);
    bool bounded = tokens.has_value();
    if (tokens) {
        for (std::size_t i = 0; i < tokens->size(); ++i) {
            bounded = bounded && (*tokens)[i] < kTokens;
            if (i > 0) {
                bounded = bounded && (*tokens)[i] > (*tokens)[i - 1];
            }
        }
    }
    CHECK(bounded);

    // One token earlier: the last group is partial, so only its first
    // three tokens arrive via the tail and counted tokens drop by one
    // group worth from the complete set.
    // The pooled span for the earlier position holds one fewer group.
    auto early = qsa_build_index_pooled(
        config, index_q,
        std::span<const float>(pooled.data(),
                               static_cast<std::size_t>(kGroups - 1) *
                                   config.index_dim),
        kTokens, kTokens - 2);
    CHECK(early && early->group_scores.size() == kGroups - 1);
    auto early_tokens =
        early ? qsa_select_blocks(*early, config, kTokens, kTokens - 2)
              : Result<std::vector<std::uint32_t>>{};
    CHECK(early_tokens.has_value());
    CHECK(early_tokens && early_tokens->size() >= 3);
    if (early_tokens && early_tokens->size() >= 3) {
        const std::size_t n = early_tokens->size();
        CHECK((*early_tokens)[n - 3] == kTokens - 4);
        CHECK((*early_tokens)[n - 2] == kTokens - 3);
        CHECK((*early_tokens)[n - 1] == kTokens - 2);
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
            .count();
    std::printf("PASS: 100K-token indexer metadata in %.3fs\n", seconds);
    CHECK(seconds < 10.0);
}

// ---------------------------------------------------------------------------
// Attention tests
// ---------------------------------------------------------------------------

std::string minimal_manifest_json() {
    return R"({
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
    "q_heads": null, "kv_heads": null, "head_dim": null, "qsa_layers": null,
    "deltanet_layers": null, "vocab_size": null, "split_count": null}
}
)";
}

struct Fixture {
    std::filesystem::path dir;
    Manifest manifest;
    std::unique_ptr<Arena> arena;
    std::unique_ptr<Pager> pager;
    std::unique_ptr<KVStore> store;  // last: borrows arena + pager
};

Fixture make_fixture(MetalContext& context, const std::filesystem::path& root,
                     int counter, const KVConfig& config) {
    Fixture fx;
    fx.dir = root / ("bundle_" + std::to_string(counter));
    std::filesystem::create_directories(fx.dir);
    {
        std::ofstream out(fx.dir / "manifest.json", std::ios::binary);
        out << minimal_manifest_json();
    }
    auto loaded = Manifest::load(fx.dir);
    CHECK(loaded.has_value());
    fx.manifest = std::move(*loaded);

    ArenaConfig arena_config{};
    arena_config.total_bytes = 16ull << 20;
    auto arena = Arena::create(context, arena_config);
    CHECK(arena.has_value());
    fx.arena = std::move(*arena);

    PagerConfig pager_config{};
    pager_config.depth = 4;
    pager_config.max_inflight_bytes = 64ull << 10;
    auto pager = Pager::create(pager_config);
    CHECK(pager.has_value());
    fx.pager = std::move(*pager);

    auto store = KVStore::create(fx.manifest, *fx.arena, *fx.pager, config);
    CHECK(store.has_value());
    fx.store = std::move(*store);
    return fx;
}

void fill_tokens(Fixture& fx, layer_id layer, std::uint32_t n_tokens,
                 std::uint32_t kv_heads, std::uint32_t head_dim) {
    const std::size_t row = static_cast<std::size_t>(kv_heads) * head_dim;
    std::vector<float> k(row);
    std::vector<float> v(row);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
        auto id = fx.store->alloc(layer, 7, t);
        CHECK(id.has_value());
        if (!id) {
            return;
        }
        for (std::size_t i = 0; i < row; ++i) {
            k[i] = pattern_value(t, 1, i);
            v[i] = pattern_value(t, 2, i);
        }
        CHECK(fx.store->append(layer, *id, k, v).is_ok());
    }
}

std::vector<float> make_q(std::uint32_t num_queries, const QSAConfig& config,
                          std::uint32_t salt) {
    std::vector<float> q(static_cast<std::size_t>(num_queries) * config.q_heads *
                         config.head_dim);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = pattern_value(1000 + salt, salt, i);
    }
    return q;
}

// Dense FP32 CPU reference over dequantized store views, with GQA head
// mapping, scale 1/sqrt(head_dim), causal masking, and a stable softmax.
// `tokens` are block-table positions in attend order.
std::vector<float> reference_attention(KVStore& store, layer_id layer,
                                       std::span<const KVBlockId> table,
                                       std::span<const float> q,
                                       const QSAConfig& config,
                                       std::span<const std::uint32_t> tokens,
                                       std::uint32_t position0) {
    const std::uint32_t num_queries =
        static_cast<std::uint32_t>(q.size() / (config.q_heads * config.head_dim));
    const std::uint32_t row_floats = config.kv_heads * config.head_dim;
    // Dequantize every token in the table once (test-scale only).
    std::vector<std::vector<float>> dk(table.size());
    std::vector<std::vector<float>> dv(table.size());
    for (std::size_t t = 0; t < table.size(); ++t) {
        auto view = store.get(layer, table[t]);
        CHECK(view.has_value());
        dk[t].assign(row_floats, 0.0f);
        dv[t].assign(row_floats, 0.0f);
        if (view) {
            const Status ks = config.nvfp4
                                  ? kv_dequantize_nvfp4_row(view->k, dk[t])
                                  : kv_dequantize_fp16_row(view->k, dk[t]);
            const Status vs = config.nvfp4
                                  ? kv_dequantize_nvfp4_row(view->v, dv[t])
                                  : kv_dequantize_fp16_row(view->v, dv[t]);
            CHECK(ks.is_ok() && vs.is_ok());
        }
    }
    std::vector<float> out(q.size(), 0.0f);
    const double scale =
        1.0 / std::sqrt(static_cast<double>(config.head_dim));
    std::vector<double> scores(tokens.size());
    for (std::uint32_t r = 0; r < num_queries; ++r) {
        const std::uint32_t query_pos = position0 + r;
        for (std::uint32_t h = 0; h < config.q_heads; ++h) {
            const std::uint32_t kv_head = h / qsa_gqa_group(config);
            const float* q_ptr =
                q.data() +
                (static_cast<std::size_t>(r) * config.q_heads + h) *
                    config.head_dim;
            double peak = -std::numeric_limits<double>::infinity();
            for (std::size_t ti = 0; ti < tokens.size(); ++ti) {
                const std::uint32_t t = tokens[ti];
                if (t > query_pos) {
                    scores[ti] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                double dot = 0.0;
                const float* k_ptr =
                    dk[t].data() + static_cast<std::size_t>(kv_head) *
                                       config.head_dim;
                for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                    dot += static_cast<double>(q_ptr[d]) * k_ptr[d];
                }
                scores[ti] = dot * scale;
                peak = std::max(peak, scores[ti]);
            }
            float* out_ptr =
                out.data() +
                (static_cast<std::size_t>(r) * config.q_heads + h) *
                    config.head_dim;
            if (!std::isfinite(peak)) {
                continue;  // no attendable token: zeros stay
            }
            double denom = 0.0;
            for (std::size_t ti = 0; ti < tokens.size(); ++ti) {
                if (tokens[ti] > query_pos) {
                    continue;
                }
                const double w = std::exp(scores[ti] - peak);
                denom += w;
                const float* v_ptr =
                    dv[tokens[ti]].data() +
                    static_cast<std::size_t>(kv_head) * config.head_dim;
                for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                    out_ptr[d] = static_cast<float>(
                        out_ptr[d] + w * static_cast<double>(v_ptr[d]));
                }
            }
            for (std::uint32_t d = 0; d < config.head_dim; ++d) {
                out_ptr[d] = static_cast<float>(out_ptr[d] / denom);
            }
        }
    }
    return out;
}

double max_abs_diff(std::span<const float> a, std::span<const float> b) {
    double worst = 0.0;
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i] - b[i])));
    }
    return worst;
}

void check_matches(std::span<const float> got, std::span<const float> want,
                   const char* label) {
    const double diff = max_abs_diff(got, want);
    if (!(diff <= 2e-3) || got.size() != want.size()) {
        std::printf("%s: max diff %.3g (sizes %zu vs %zu)\n", label, diff,
                    got.size(), want.size());
    }
    CHECK(got.size() == want.size());
    CHECK(diff <= 2e-3);
}

void test_attention_mode(MetalContext& context,
                         const std::filesystem::path& root, int counter,
                         bool nvfp4) {
    constexpr layer_id kLayer = 0;
    constexpr std::uint32_t kTokens = 10;
    KVConfig kv{};
    kv.qsa_layers = 1;
    kv.kv_heads = 1;
    kv.head_dim = 64;
    kv.hot_pool_bytes = 256u << 10;
    kv.swap_bytes = 4u << 20;
    kv.nvfp4 = nvfp4;
    Fixture fx = make_fixture(context, root, counter, kv);
    fill_tokens(fx, kLayer, kTokens, kv.kv_heads, kv.head_dim);

    QSAConfig config{};
    config.q_heads = 4;
    config.kv_heads = 1;
    config.head_dim = 64;
    config.nvfp4 = nvfp4;
    auto qsa_created = QSA::create(context, config);
    CHECK(qsa_created.has_value());
    if (!qsa_created) {
        return;
    }
    auto qsa = std::move(*qsa_created);
    // Copy the table: store mutations may invalidate the store's span.
    const std::vector<KVBlockId> table(fx.store->block_table(kLayer, 7).begin(),
                                       fx.store->block_table(kLayer, 7).end());
    CHECK(table.size() == kTokens);
    const char* mode = nvfp4 ? "nvfp4" : "fp16";

    // Single attended token: the output must be that token's V row for
    // the serving KV head, whatever the query (softmax weight 1).
    {
        const auto q = make_q(1, config, 10);
        std::vector<float> out(q.size(), kSentinel);
        const std::uint32_t tokens[] = {3};
        auto result = qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config,
                                 tokens, 9);
        CHECK(result.is_ok());
        const auto want =
            reference_attention(*fx.store, kLayer, table, q, config, tokens, 9);
        check_matches(out, want, "decode single token");
    }
    // Decode: single query at the last position, sparse selection.
    {
        const auto q = make_q(1, config, 11);
        std::vector<float> out(q.size(), kSentinel);
        const std::uint32_t tokens[] = {0, 2, 5, 9};
        auto result = qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config,
                                 tokens, 9);
        CHECK(result.is_ok());
        const auto want =
            reference_attention(*fx.store, kLayer, table, q, config, tokens, 9);
        check_matches(out, want, "decode sparse");
    }
    // Decode over the whole table (empty token_indices), via the
    // config-free member entry point.
    {
        const auto q = make_q(1, config, 12);
        std::vector<float> out(q.size(), kSentinel);
        auto result = qsa->decode(*fx.store, kLayer, table, q, out, {}, 9);
        CHECK(result.is_ok());
        std::vector<std::uint32_t> all(kTokens);
        for (std::uint32_t t = 0; t < kTokens; ++t) {
            all[t] = t;
        }
        const auto want = reference_attention(*fx.store, kLayer, table, q,
                                              config, all, 9);
        check_matches(out, want, "decode all");
    }
    // Prefill: three rows at positions 7, 8, 9 over all tokens; the
    // causal mask differs per row.
    {
        const auto q = make_q(3, config, 13);
        std::vector<float> out(q.size(), kSentinel);
        auto result = qsa_prefill(*qsa, *fx.store, kLayer, table, q, out, config,
                                  {}, 7);
        CHECK(result.is_ok());
        std::vector<std::uint32_t> all(kTokens);
        for (std::uint32_t t = 0; t < kTokens; ++t) {
            all[t] = t;
        }
        const auto want =
            reference_attention(*fx.store, kLayer, table, q, config, all, 7);
        check_matches(out, want, "prefill causal");
        // Rows must actually differ (later rows see more tokens).
        const std::size_t row = static_cast<std::size_t>(config.q_heads) *
                                config.head_dim;
        CHECK(max_abs_diff(std::span<const float>(out.data(), row),
                           std::span<const float>(out.data() + row, row)) > 1e-4);
    }
    // Prefill with a future token in the selection: rows at 7 and 8 mask
    // token 9 out; the row at 9 attends it.
    {
        const auto q = make_q(3, config, 14);
        std::vector<float> out(q.size(), kSentinel);
        const std::uint32_t tokens[] = {0, 9};
        auto result = qsa_prefill(*qsa, *fx.store, kLayer, table, q, out, config,
                                  tokens, 7);
        CHECK(result.is_ok());
        const auto want =
            reference_attention(*fx.store, kLayer, table, q, config, tokens, 7);
        check_matches(out, want, "prefill future token");
    }
    // Indexer -> select_blocks -> attention integration: top group 1
    // (tokens 4..7) plus tail 8..9 at position 9.
    {
        const QSAConfig icfg = idx_config(1);
        const float desired[] = {1.0f, 5.0f, 2.0f};
        // At position 9 of 10 tokens only groups 0..1 are complete;
        // group 1 (score 5) wins the single slot.
        auto built = qsa_build_index(icfg, idx_query(), raw_keys(kTokens, desired),
                                     kTokens, 9);
        CHECK(built.has_value());
        auto selected =
            built ? qsa_select_blocks(*built, icfg, kTokens, 9)
                  : Result<std::vector<std::uint32_t>>{};
        CHECK(selected.has_value());
        const std::uint32_t want_sel[] = {4, 5, 6, 7, 8, 9};
        CHECK(selected && vec_eq(*selected, want_sel));
        if (selected) {
            const auto q = make_q(1, config, 15);
            std::vector<float> out(q.size(), kSentinel);
            auto result = qsa_decode(*qsa, *fx.store, kLayer, table, q, out,
                                     config, *selected, 9);
            CHECK(result.is_ok());
            const auto want = reference_attention(*fx.store, kLayer, table, q,
                                                  config, *selected, 9);
            check_matches(out, want, "indexer-selected decode");
        }
    }

    // ---- Error contract: `out` stays at the sentinel throughout. ----
    const auto q = make_q(1, config, 21);
    std::vector<float> out(q.size(), kSentinel);
    const std::uint32_t good_tokens[] = {1, 3};

    {
        std::vector<float> short_q(q.size() - 1, 0.0f);
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, short_q, out, config,
                         good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        std::vector<float> short_out(q.size() - 1, kSentinel);
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, short_out, config,
                         good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        const std::uint32_t unsorted[] = {3, 1};
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config, unsorted,
                         9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        const std::uint32_t outside[] = {10};
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config, outside,
                         20)
                  .status()
                  .code == StatusCode::InvalidArgument);
        const std::uint32_t future[] = {9};
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config, future, 5)
                  .status()
                  .code == StatusCode::InvalidArgument);
        QSAConfig flipped = config;
        flipped.nvfp4 = !nvfp4;
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, flipped,
                         good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        QSAConfig wrong_kv = config;
        wrong_kv.kv_heads = 2;  // 4 % 2 == 0, but the store has 1 KV head
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, wrong_kv,
                         good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
    }
    {
        std::vector<KVBlockId> bad_table = table;
        bad_table[1] = KVBlockId{999999};
        const std::uint32_t tokens[] = {1};
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, bad_table, q, out, config,
                         tokens, 9)
                  .status()
                  .code == StatusCode::NotFound);
        bad_table[1] = KVBlockId{};  // tombstone
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, bad_table, q, out, config,
                         tokens, 9)
                  .status()
                  .code == StatusCode::NotFound);
    }
    {
        CHECK(fx.store->swap_out(kLayer, table[1]).is_ok());
        const std::uint32_t tokens[] = {1};
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config, tokens,
                         9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        auto offset = fx.store->swap_offset(kLayer, table[1]);
        CHECK(offset.has_value());
        if (offset) {
            CHECK(fx.store->swap_in(kLayer, *offset).has_value());
        }
    }
    {
        // q/out aliasing is InvalidArgument (the kernel zeroes the
        // output accumulator before reading q), with the shared buffer
        // left at the sentinel. Exact aliasing via decode and via
        // attention, plus a partially-overlapping decode.
        const std::size_t row_elems = static_cast<std::size_t>(config.q_heads) *
                                      config.head_dim;
        std::vector<float> aliased(row_elems, kSentinel);
        const std::span<const float> alias_q(aliased.data(), row_elems);
        const std::span<float> alias_out(aliased.data(), row_elems);
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, alias_q, alias_out,
                         config, good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(aliased));
        QSARequest alias_req{};
        alias_req.layer = kLayer;
        alias_req.block_table = table;
        alias_req.q = alias_q;
        alias_req.out = alias_out;
        alias_req.token_indices = good_tokens;
        alias_req.position = 9;
        CHECK(qsa_attention(*qsa, *fx.store, alias_req, config)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(aliased));
        // Partial overlap: equal sizes, out shifted by one element.
        std::vector<float> shifted(row_elems + 1, kSentinel);
        const std::span<const float> shift_q(shifted.data(), row_elems);
        const std::span<float> shift_out(shifted.data() + 1, row_elems);
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, shift_q, shift_out,
                         config, good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(shifted));
        // Same rejection through the config-free member decode.
        CHECK(qsa->decode(*fx.store, kLayer, table, alias_q, alias_out,
                          good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(aliased));
    }
    {
        // Decode is exactly one query row: a multi-row q is
        // InvalidArgument with `out` untouched, via both the free
        // function and the member entry point.
        const auto multi_q = make_q(2, config, 24);
        std::vector<float> multi_out(multi_q.size(), kSentinel);
        CHECK(qsa_decode(*qsa, *fx.store, kLayer, table, multi_q, multi_out,
                         config, good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(multi_out));
        CHECK(qsa->decode(*fx.store, kLayer, table, multi_q, multi_out,
                          good_tokens, 9)
                  .status()
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(multi_out));
    }
    CHECK(all_sentinel(out));

    // Empty table + empty selection: Ok with a zero-filled output.
    {
        std::vector<float> empty_out(q.size(), kSentinel);
        const std::span<const KVBlockId> no_table{};
        auto result = qsa_decode(*qsa, *fx.store, kLayer, no_table, q, empty_out,
                                 config, {}, 0);
        CHECK(result.is_ok());
        bool zeros = true;
        for (const float v : empty_out) {
            zeros = zeros && v == 0.0f;
        }
        CHECK(zeros);
    }
    std::printf("PASS: attention %s mode (decode/prefill/errors)\n", mode);
}

void test_default_geometry_smoke(MetalContext& context,
                                 const std::filesystem::path& root) {
    constexpr layer_id kLayer = 0;
    constexpr std::uint32_t kTokens = 5;
    KVConfig kv{};
    kv.qsa_layers = 1;
    kv.kv_heads = 2;
    kv.head_dim = 256;
    kv.hot_pool_bytes = 256u << 10;
    kv.swap_bytes = 4u << 20;
    kv.nvfp4 = true;
    Fixture fx = make_fixture(context, root, 99, kv);
    fill_tokens(fx, kLayer, kTokens, kv.kv_heads, kv.head_dim);

    const QSAConfig config{};  // 16 q / 2 kv / 256, NVFP4
    auto qsa_created = QSA::create(context);
    CHECK(qsa_created.has_value());
    if (!qsa_created) {
        return;
    }
    auto qsa = std::move(*qsa_created);
    const std::vector<KVBlockId> table(fx.store->block_table(kLayer, 7).begin(),
                                       fx.store->block_table(kLayer, 7).end());
    const auto q = make_q(1, config, 31);
    std::vector<float> out(q.size(), kSentinel);
    auto result = qsa_decode(*qsa, *fx.store, kLayer, table, q, out, config, {}, 4);
    CHECK(result.is_ok());
    std::vector<std::uint32_t> all(kTokens);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
        all[t] = t;
    }
    const auto want =
        reference_attention(*fx.store, kLayer, table, q, config, all, 4);
    check_matches(out, want, "default geometry smoke");
    std::printf("PASS: default geometry smoke (16 q / 2 kv / 256)\n");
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
        ("m1engine_qsa_test_" + std::to_string(static_cast<long long>(::getpid())));
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);

    test_config_validation();
    test_indexer_exact();
    test_indexer_ties_caps_nonfinite();
    test_indexer_causality_tail();
    test_indexer_pooled_and_errors();
    test_indexer_100k();
    test_attention_mode(*context, root, 1, true);
    test_attention_mode(*context, root, 2, false);
    test_default_geometry_smoke(*context, root);

    std::filesystem::remove_all(root, ec);
    if (failures == 0) {
        std::printf("all qsa checks passed\n");
        return 0;
    }
    std::printf("%d qsa check(s) failed\n", failures);
    return 1;
}
