// Checks for the expert cache: hit/miss correctness against a synthetic
// bundle, LRU eviction order, pinning, OOM behaviour, prefetch dedupe,
// and concurrent acquire/release.
//
// Objective-C++ because Arena::create needs a MetalContext (an
// ObjC++-only header); see tests/mem/CMakeLists.txt for the same pattern.

#import <Foundation/Foundation.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/io/manifest.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"
#include "m1engine/moe/expert_cache.hpp"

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

constexpr std::uint32_t kLayers = 4;
constexpr std::uint32_t kExpertsPerLayer = 8;
constexpr std::uint64_t kPage = 4096;

std::uint64_t align_up(std::uint64_t v) { return (v + kPage - 1) & ~(kPage - 1); }

struct Spec {
    std::uint64_t gate = 2000;
    std::uint64_t up = 3000;
    std::uint64_t down = 2000;
    const char* gate_quant = "IQ2_XXS";
    const char* up_quant = "IQ2_S";
    const char* down_quant = "Q8_0";
};

Spec spec_for(std::uint32_t layer, std::uint32_t expert) {
    Spec spec;
    switch (layer % 4) {
        case 0: spec = Spec{2000, 3000, 2000, "IQ2_XXS", "IQ2_S", "Q8_0"}; break;
        case 1: spec = Spec{2000, 3000, 2000, "IQ2_XS", "IQ3_S", "Q4_K"}; break;
        case 2: spec = Spec{2000, 3000, 2000, "Q8_0", "Q5_K", "BF16"}; break;
        default: spec = Spec{2000, 3000, 2000, "IQ4_XS", "IQ2_XS", "IQ3_S"}; break;
    }
    if (layer == 0 && expert == 7) {
        // One deliberately large record (32 KiB padded) for the oversize
        // paths; uniform sizes everywhere else keep capacity arithmetic
        // in the tests exact.
        spec = Spec{10000, 12000, 8000, spec.gate_quant, spec.up_quant, spec.down_quant};
    }
    return spec;
}

std::uint64_t unpadded_for(std::uint32_t layer, std::uint32_t expert) {
    const Spec s = spec_for(layer, expert);
    return s.gate + s.up + s.down;
}

std::uint64_t padded_for(std::uint32_t layer, std::uint32_t expert) {
    return align_up(unpadded_for(layer, expert));
}

std::uint64_t offset_for(std::uint32_t layer, std::uint32_t expert) {
    std::uint64_t offset = 0;
    for (std::uint32_t l = 0; l < layer; ++l) {
        for (std::uint32_t e = 0; e < kExpertsPerLayer; ++e) {
            offset += padded_for(l, e);
        }
    }
    for (std::uint32_t e = 0; e < expert; ++e) {
        offset += padded_for(layer, e);
    }
    return offset;
}

std::uint32_t global_of(ExpertKey key) {
    return key.layer * kExpertsPerLayer + key.expert;
}

std::byte pattern_byte(std::uint32_t global_id, std::uint64_t index) noexcept {
    std::uint32_t v = static_cast<std::uint32_t>((global_id + 1) * 2654435761u) ^
                      static_cast<std::uint32_t>(index * 131u) ^
                      static_cast<std::uint32_t>(global_id * 17u) ^
                      static_cast<std::uint32_t>(index >> 3);
    v ^= v >> 16;
    v ^= v >> 8;
    return static_cast<std::byte>(v);
}

bool slot_matches(const ExpertSlotView& slot) {
    const std::uint32_t global_id = global_of(slot.key);
    if (slot.bytes.size() != padded_for(slot.key.layer, slot.key.expert)) {
        return false;
    }
    for (std::size_t i = 0; i < slot.bytes.size(); ++i) {
        if (slot.bytes[i] != pattern_byte(global_id, i)) {
            return false;
        }
    }
    return true;
}

std::string build_manifest_json(std::uint64_t experts_bytes) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": 1,\n";
    out << "  \"page_size\": 4096,\n";
    out << "  \"files\": {\n";
    out << "    \"core_resident.bin\": {\"bytes\": 4096},\n";
    out << "    \"experts_4k.bin\": {\"bytes\": " << experts_bytes << "},\n";
    out << "    \"expert_index.bin\": {\"bytes\": "
        << (std::uint64_t(kLayers) * kExpertsPerLayer * 24) << "},\n";
    out << "    \"engram_ple.bin\": {\"bytes\": 0}\n";
    out << "  },\n";
    out << "  \"expert_record\": {\n";
    out << "    \"size\": 24,\n";
    out << "    \"format\": \"<QIHHHHI\",\n";
    out << "    \"fields\": ["
           "{\"name\": \"offset\", \"type\": \"u64\", \"offset\": 0, \"bytes\": 8}, "
           "{\"name\": \"bytes\", \"type\": \"u32\", \"offset\": 8, \"bytes\": 4}, "
           "{\"name\": \"quant_type\", \"type\": \"u16\", \"offset\": 12, \"bytes\": 2}, "
           "{\"name\": \"flags\", \"type\": \"u16\", \"offset\": 14, \"bytes\": 2}, "
           "{\"name\": \"layer\", \"type\": \"u16\", \"offset\": 16, \"bytes\": 2}, "
           "{\"name\": \"expert\", \"type\": \"u16\", \"offset\": 18, \"bytes\": 2}, "
           "{\"name\": \"reserved\", \"type\": \"u32\", \"offset\": 20, \"bytes\": 4}],\n";
    out << "    \"quant_type\": \"engine enum value of the gate slice quant\",\n";
    out << "    \"quant_by_name\": {\"Unknown\": 0, \"IQ2_XXS\": 1, \"IQ2_XS\": 2, \"IQ2_S\": 3, "
           "\"IQ3_S\": 4, \"IQ4_XS\": 5, \"IQ4_NL\": 6, \"Q4_K\": 7, \"Q5_K\": 8, \"Q6_K\": 9, "
           "\"Q8_0\": 10, \"BF16\": 11}\n";
    out << "  },\n";
    out << "  \"tensors\": [\n";
    out << "    {\"name\": \"token_embd.weight\", \"class\": \"Resident\", \"quant\": \"Q8_0\", "
           "\"shape\": [16, 32], \"file\": \"core_resident.bin\", \"offset\": 0, "
           "\"bytes\": 544, \"layer\": null}\n";
    out << "  ],\n";
    out << "  \"experts\": [\n";
    bool first = true;
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        for (std::uint32_t expert = 0; expert < kExpertsPerLayer; ++expert) {
            const Spec s = spec_for(layer, expert);
            if (!first) {
                out << ",\n";
            }
            first = false;
            out << "    {\"layer\": " << layer << ", \"expert\": " << expert
                << ", \"global_id\": " << (layer * kExpertsPerLayer + expert)
                << ", \"offset\": " << offset_for(layer, expert)
                << ", \"bytes\": " << padded_for(layer, expert)
                << ", \"quant\": \"" << s.gate_quant << "\", \"flags\": 0"
                << ", \"gate_quant\": \"" << s.gate_quant << "\", \"up_quant\": \""
                << s.up_quant << "\", \"down_quant\": \"" << s.down_quant
                << "\", \"gate_bytes\": " << s.gate
                << ", \"up_bytes\": " << s.up << ", \"down_bytes\": " << s.down
                << ", \"unpadded_bytes\": " << unpadded_for(layer, expert) << "}";
        }
    }
    out << "\n  ],\n";
    out << "  \"ple\": {\"tensor\": \"per_layer_token_embd.weight\", \"rows\": 0, "
           "\"row_bytes\": 72, \"rows_per_page\": 56, \"pages\": 0, \"bytes\": 0},\n";
    out << "  \"totals\": {\n";
    out << "    \"bytes_by_class\": {\"Resident\": 544, \"Mtp\": 0, \"Expert\": 0, "
           "\"Ple\": 0, \"Rope\": 0, \"Other\": 0},\n";
    out << "    \"bytes_by_file\": {\"core_resident.bin\": 4096, \"experts_4k.bin\": "
        << experts_bytes
        << ", \"expert_index.bin\": " << (std::uint64_t(kLayers) * kExpertsPerLayer * 24)
        << ", \"engram_ple.bin\": 0},\n";
    out << "    \"tensor_count\": 1\n";
    out << "  },\n";
    out << "  \"architecture\": {\"block_count\": 41, \"expert_count\": "
        << kExpertsPerLayer
        << ", \"active_experts\": 2, \"q_heads\": 16, \"kv_heads\": 2, \"head_dim\": 256, "
           "\"qsa_layers\": 10, \"deltanet_layers\": 30, \"vocab_size\": 248320, "
           "\"split_count\": 2}\n";
    out << "}\n";
    return out.str();
}

std::filesystem::path make_bundle(const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "bundle";
    std::filesystem::create_directories(dir);

    std::uint64_t experts_bytes = 0;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExpertsPerLayer; ++e) {
            experts_bytes += padded_for(l, e);
        }
    }
    {
        std::ofstream out(dir / "manifest.json", std::ios::binary);
        out << build_manifest_json(experts_bytes);
        CHECK(out.good());
    }
    {
        std::ofstream out(dir / "experts_4k.bin", std::ios::binary);
        std::vector<std::byte> record;
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t e = 0; e < kExpertsPerLayer; ++e) {
                const std::uint32_t global_id = l * kExpertsPerLayer + e;
                record.assign(static_cast<std::size_t>(padded_for(l, e)), std::byte{0});
                for (std::size_t i = 0; i < record.size(); ++i) {
                    record[i] = pattern_byte(global_id, i);
                }
                out.write(reinterpret_cast<const char*>(record.data()),
                          static_cast<std::streamsize>(record.size()));
            }
        }
        CHECK(out.good());
    }
    return dir;
}

// Same manifest as the main bundle, but experts_4k.bin is truncated to
// a single 4 KiB page so reads past it fail short (IoError).
std::filesystem::path make_truncated_bundle(const std::filesystem::path& root) {
    const std::filesystem::path dir = root / "truncated";
    std::filesystem::create_directories(dir);
    std::uint64_t experts_bytes = 0;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExpertsPerLayer; ++e) {
            experts_bytes += padded_for(l, e);
        }
    }
    {
        std::ofstream out(dir / "manifest.json", std::ios::binary);
        out << build_manifest_json(experts_bytes);
        CHECK(out.good());
    }
    {
        std::ofstream out(dir / "experts_4k.bin", std::ios::binary);
        std::vector<std::byte> page(4096);
        for (std::size_t i = 0; i < page.size(); ++i) {
            page[i] = pattern_byte(0, i);
        }
        out.write(reinterpret_cast<const char*>(page.data()),
                  static_cast<std::streamsize>(page.size()));
        CHECK(out.good());
    }
    return dir;
}

// One small arena + pager + cache stack. Declaration order is chosen so
// destruction runs cache first, then pager, then arena.
struct Env {
    std::unique_ptr<Arena> arena;
    std::unique_ptr<Pager> pager;
    std::unique_ptr<ExpertCache> cache;
    Manifest manifest;
    std::uint64_t used_after_create = 0;
};

std::unique_ptr<Env> make_env(MetalContext& context, const std::filesystem::path& bundle,
                              std::uint64_t capacity_bytes) {
    auto env = std::make_unique<Env>();

    ArenaConfig arena_config{};
    arena_config.total_bytes = 4ull << 20;  // scaled-down; ExpertLru stays >> capacity
    auto arena = Arena::create(context, arena_config);
    CHECK(arena.has_value());
    if (!arena) {
        return env;
    }
    env->arena = std::move(*arena);

    PagerConfig pager_config{};
    pager_config.depth = 8;
    pager_config.max_inflight_bytes = 4ull << 20;
    auto pager = Pager::create(pager_config);
    CHECK(pager.has_value());
    if (!pager) {
        return env;
    }
    env->pager = std::move(*pager);

    auto manifest = Manifest::load(bundle);
    CHECK(manifest.has_value());
    if (!manifest) {
        return env;
    }
    env->manifest = std::move(*manifest);

    ExpertCacheConfig config{};
    config.capacity_bytes = capacity_bytes;
    auto cache = ExpertCache::create(env->manifest, *env->arena, *env->pager, config);
    CHECK(cache.has_value());
    if (!cache) {
        return env;
    }
    env->cache = std::move(*cache);
    env->used_after_create = env->arena->used();
    return env;
}

bool acquire_release(Env& env, ExpertKey key) {
    auto lease = env.cache->acquire(key, 5000);
    CHECK(lease.has_value());
    if (!lease) {
        return false;
    }
    CHECK(slot_matches(lease->slot));
    lease->release();
    CHECK(!lease->active());
    return true;
}

void expect_cache_matches_pager(Env& env) {
    const ExpertCacheStats stats = env.cache->stats();
    const PagerStats pager_stats = env.pager->stats();
    CHECK(stats.reads_submitted == pager_stats.submitted);
    CHECK(stats.bytes_read == pager_stats.bytes_out);
}

void test_basic(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 64ull << 10);
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }

    const ExpertKey key{0, 0};
    auto lease = env->cache->acquire(key, 5000);
    CHECK(lease.has_value());
    if (!lease) {
        return;
    }
    const ExpertSlotView& slot = lease->slot;
    CHECK(slot.key.layer == 0 && slot.key.expert == 0);
    CHECK(slot.quant == QuantType::IQ2_XXS);  // gate slice quant
    CHECK(slot.gate_quant == QuantType::IQ2_XXS);
    CHECK(slot.up_quant == QuantType::IQ2_S);
    CHECK(slot.down_quant == QuantType::Q8_0);
    CHECK(slot.quant == slot.gate_quant);
    CHECK(slot.gate_bytes == 2000 && slot.up_bytes == 3000 && slot.down_bytes == 2000);
    CHECK(slot.unpadded_bytes == 7000);
    CHECK(slot.gate_offset == 0 && slot.up_offset == 2000 && slot.down_offset == 5000);
    CHECK(slot.bytes.size() == 8192);
    CHECK(reinterpret_cast<std::uintptr_t>(slot.bytes.data()) % kPage == 0);
    CHECK(slot_matches(slot));

    ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.misses == 1 && stats.hits == 0);
    CHECK(stats.misses_by_layer[0] == 1 && stats.hits_by_layer[0] == 0);
    CHECK(stats.reads_submitted == 1 && stats.prefetches_submitted == 0);
    CHECK(stats.bytes_read == 8192);
    CHECK(stats.resident_entries == 1 && stats.resident_bytes == 8192);
    CHECK(stats.outstanding_leases == 1);
    expect_cache_matches_pager(*env);

    // Move semantics: the moved-from lease releases nothing.
    ExpertLease moved = std::move(*lease);
    CHECK(!lease->active());
    lease->release();  // idempotent no-op on a moved-from lease
    CHECK(env->cache->stats().outstanding_leases == 1);
    moved.release();
    moved.release();  // idempotent
    CHECK(env->cache->stats().outstanding_leases == 0);

    // Second acquire is a hit: no new pager read.
    CHECK(acquire_release(*env, key));
    stats = env->cache->stats();
    CHECK(stats.hits == 1 && stats.misses == 1);
    CHECK(stats.hits_by_layer[0] == 1);
    CHECK(env->pager->stats().submitted == 1);

    // Unknown keys are NotFound.
    auto bad_layer = env->cache->acquire(ExpertKey{9, 0}, 0);
    CHECK(!bad_layer && bad_layer.status().code == StatusCode::NotFound);
    auto bad_expert = env->cache->acquire(ExpertKey{0, 8}, 0);
    CHECK(!bad_expert && bad_expert.status().code == StatusCode::NotFound);

    // The arena is carved once at create; cache work does not grow it,
    // and neither does destroying the cache.
    CHECK(env->arena->used() == env->used_after_create);
    env->cache.reset();
    CHECK(env->arena->used() == env->used_after_create);
    std::printf("PASS: basic hit/miss, slot view, lease move/release\n");
}

void test_lru_and_pin(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 24ull << 10);  // holds three 8 KiB experts
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    const ExpertKey a{0, 0};
    const ExpertKey b{0, 1};
    const ExpertKey c{0, 2};
    const ExpertKey d{0, 3};
    const ExpertKey e{0, 4};
    const ExpertKey f{0, 5};

    CHECK(acquire_release(*env, a));
    CHECK(acquire_release(*env, b));
    CHECK(acquire_release(*env, c));
    CHECK(acquire_release(*env, a));  // hit: a becomes most-recently-used

    // Loading d must evict b (the LRU entry), not a or c.
    CHECK(acquire_release(*env, d));
    ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.evictions == 1);
    CHECK(stats.resident_entries == 3 && stats.resident_bytes == 24576);
    CHECK(env->cache->is_resident(a) && env->cache->is_resident(c) && env->cache->is_resident(d));
    CHECK(!env->cache->is_resident(b));

    // Pinned c survives pressure: loading e evicts a instead.
    env->cache->pin(c);
    CHECK(env->cache->stats().pinned_entries == 1);
    CHECK(acquire_release(*env, e));
    stats = env->cache->stats();
    CHECK(stats.evictions == 2);
    CHECK(env->cache->is_resident(c) && env->cache->is_resident(d) && env->cache->is_resident(e));
    CHECK(!env->cache->is_resident(a));

    // After unpin, c is evictable again and is the LRU victim here.
    env->cache->unpin(c);
    CHECK(env->cache->stats().pinned_entries == 0);
    CHECK(acquire_release(*env, f));
    stats = env->cache->stats();
    CHECK(stats.evictions == 3);
    CHECK(!env->cache->is_resident(c));
    CHECK(env->cache->is_resident(d) && env->cache->is_resident(e) && env->cache->is_resident(f));

    CHECK(stats.hits == 1 && stats.misses == 6);
    CHECK(stats.reads_submitted == 6);
    expect_cache_matches_pager(*env);
    CHECK(env->arena->used() == env->used_after_create);
    std::printf("PASS: LRU order, pin-never-evict, unpin re-enables eviction\n");
}

void test_pin_before_load(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 16ull << 10);  // holds two experts
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    const ExpertKey p{1, 0};
    const ExpertKey q{1, 1};
    const ExpertKey r{1, 2};
    const ExpertKey s{1, 3};

    // Pinning a non-resident key is remembered for when it loads.
    env->cache->pin(p);
    CHECK(env->cache->stats().pinned_entries == 0);  // not resident yet
    CHECK(acquire_release(*env, p));
    CHECK(env->cache->stats().pinned_entries == 1);
    CHECK(acquire_release(*env, q));

    // Loading r skips pinned p (the LRU entry) and evicts q.
    CHECK(acquire_release(*env, r));
    CHECK(env->cache->is_resident(p) && env->cache->is_resident(r));
    CHECK(!env->cache->is_resident(q));

    env->cache->unpin(p);
    CHECK(acquire_release(*env, s));
    CHECK(!env->cache->is_resident(p));  // LRU once unpinned
    expect_cache_matches_pager(*env);
    std::printf("PASS: pin before load is remembered\n");
}

void test_oom_and_oversize(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 16ull << 10);  // holds two experts
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }

    // Zero capacity is InvalidArgument, and a 32 KiB expert can never fit
    // a 16 KiB cache.
    ExpertCacheConfig zero{};
    zero.capacity_bytes = 0;
    auto zero_cache = ExpertCache::create(env->manifest, *env->arena, *env->pager, zero);
    CHECK(!zero_cache && zero_cache.status().code == StatusCode::InvalidArgument);

    const ExpertKey big{0, 7};  // 32 KiB padded record
    auto oversized = env->cache->acquire(big, 1000);
    CHECK(!oversized && oversized.status().code == StatusCode::OutOfMemory);
    CHECK(env->pager->stats().submitted == 0);

    // Prefetch skips the oversized key instead of failing the batch.
    const ExpertKey small{2, 0};
    const ExpertKey batch[2] = {big, small};
    CHECK(env->cache->prefetch(batch).is_ok());
    // reads_submitted is counted by the feeder thread once it submits;
    // the joining acquire below makes it deterministic.
    CHECK(acquire_release(*env, small));  // joins/completes the prefetched read
    CHECK(env->cache->stats().reads_submitted == 1);
    CHECK(env->pager->stats().submitted == 1);

    // While both resident entries are leased there is nothing evictable.
    auto env2 = make_env(context, bundle, 16ull << 10);
    CHECK(env2->cache != nullptr);
    if (!env2->cache) {
        return;
    }
    auto lease_a = env2->cache->acquire(ExpertKey{0, 0}, 5000);
    auto lease_b = env2->cache->acquire(ExpertKey{0, 1}, 5000);
    CHECK(lease_a.has_value() && lease_b.has_value());
    if (!lease_a || !lease_b) {
        return;
    }
    auto blocked = env2->cache->acquire(ExpertKey{0, 2}, 1000);
    CHECK(!blocked && blocked.status().code == StatusCode::OutOfMemory);
    CHECK(env2->cache->stats().outstanding_leases == 2);

    lease_a->release();
    lease_b->release();
    CHECK(env2->cache->stats().outstanding_leases == 0);
    // Now the LRU entry (0,0) is evictable and the acquire succeeds.
    CHECK(acquire_release(*env2, ExpertKey{0, 2}));
    CHECK(!env2->cache->is_resident(ExpertKey{0, 0}));
    CHECK(env2->cache->is_resident(ExpertKey{0, 1}));
    CHECK(env2->cache->is_resident(ExpertKey{0, 2}));
    expect_cache_matches_pager(*env2);
    std::printf("PASS: leased/pinned pressure is OutOfMemory; oversize handling\n");
}

void test_prefetch_dedupe(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 64ull << 10);
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    const ExpertKey k{3, 0};
    const ExpertKey k2{3, 1};

    const ExpertKey batch1[2] = {k, k};
    CHECK(env->cache->prefetch(batch1).is_ok());
    const ExpertKey batch2[3] = {k, k2, k2};
    CHECK(env->cache->prefetch(batch2).is_ok());
    const ExpertKey batch3[1] = {ExpertKey{9, 9}};  // invalid keys are skipped
    CHECK(env->cache->prefetch(batch3).is_ok());

    // Acquiring after prefetch joins the in-flight reads (or hits the
    // resident entries): exactly one pager read per key, ever.
    CHECK(acquire_release(*env, k));
    CHECK(acquire_release(*env, k2));

    const ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.prefetches_submitted == 2);
    CHECK(stats.reads_submitted == 2);
    CHECK(stats.bytes_read == 16384);
    CHECK(stats.hits == 2 && stats.misses == 0);
    CHECK(stats.hits_by_layer[3] == 2);
    CHECK(stats.resident_entries == 2 && stats.resident_bytes == 16384);
    expect_cache_matches_pager(*env);
    CHECK(env->pager->stats().submitted == 2);
    CHECK(env->pager->stats().bytes_out == 16384);
    std::printf("PASS: prefetch dedupe issues exactly one read per key\n");
}

void test_shared_pager(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 64ull << 10);
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }

    // Regression: while the cache is alive on the shared pager, a
    // foreign (KV-style) submit+wait read with its own low tag must be
    // delivered intact through wait(), never stolen or discarded.
    const ExpertKey cache_key{2, 0};
    const ExpertKey batch[1] = {cache_key};
    CHECK(env->cache->prefetch(batch).is_ok());

    auto foreign_file = env->pager->open((bundle / "experts_4k.bin").string());
    CHECK(foreign_file.has_value());
    if (!foreign_file) {
        return;
    }
    using AlignedBuffer = std::unique_ptr<void, decltype(&std::free)>;
    AlignedBuffer buffer(std::aligned_alloc(4096, 8192), &std::free);
    CHECK(buffer != nullptr);
    if (!buffer) {
        return;
    }
    const ExpertKey foreign_key{1, 2};
    ReadOp op;
    op.fd = foreign_file->fd();
    op.offset = offset_for(foreign_key.layer, foreign_key.expert);
    op.bytes = 8192;
    op.dst = buffer.get();
    op.tag = 4242;  // foreign tag, far below the cache's namespaced range
    const ReadOp ops[1] = {op};
    CHECK(env->pager->submit(ops).is_ok());

    bool got_foreign = false;
    for (int attempt = 0; attempt < 100 && !got_foreign; ++attempt) {
        ReadResult out[8];
        auto results = env->pager->wait(out, 1000);
        CHECK(results.has_value());
        if (!results) {
            break;
        }
        for (const ReadResult& result : *results) {
            CHECK(result.tag == 4242);
            CHECK(result.status.is_ok());
            CHECK(result.bytes == 8192);
            const auto* bytes = static_cast<const std::byte*>(buffer.get());
            bool matches = true;
            for (std::size_t i = 0; i < 8192; ++i) {
                if (bytes[i] != pattern_byte(global_of(foreign_key), i)) {
                    matches = false;
                }
            }
            CHECK(matches);
            got_foreign = true;
        }
    }
    CHECK(got_foreign);

    // The prefetched expert was consumed by the cache handler and never
    // reached wait(); acquiring it joins/completes that single read.
    CHECK(acquire_release(*env, cache_key));
    CHECK(env->pager->drain().is_ok());
    ExpertCacheStats stats = env->cache->stats();
    PagerStats pager_stats = env->pager->stats();
    CHECK(stats.reads_submitted == 1);
    CHECK(stats.bytes_read == 8192);
    CHECK(pager_stats.submitted == 2);
    CHECK(pager_stats.completed == 2);
    CHECK(pager_stats.bytes_out == 16384);

    // A second cache on the same pager now coexists: the handler list
    // API allows both registrations, with disjoint tag ranges from the
    // process-wide allocator. Both acquire correct bytes.
    ArenaConfig arena2_config{};
    arena2_config.total_bytes = 4ull << 20;
    auto arena2_created = Arena::create(context, arena2_config);
    CHECK(arena2_created.has_value());
    if (!arena2_created) {
        return;
    }
    auto arena2 = std::move(*arena2_created);
    ExpertCacheConfig config2{};
    config2.capacity_bytes = 16ull << 10;
    auto cache2 = ExpertCache::create(env->manifest, *arena2, *env->pager, config2);
    CHECK(cache2.has_value());
    if (!cache2) {
        return;
    }
    auto lease2 = (*cache2)->acquire(ExpertKey{0, 3}, 5000);
    CHECK(lease2.has_value());
    if (lease2) {
        CHECK(slot_matches(lease2->slot));
    }
    CHECK(acquire_release(*env, ExpertKey{2, 1}));

    // A foreign wait() read still arrives intact with both caches live.
    const ExpertKey foreign2_key{3, 3};
    ReadOp op2;
    op2.fd = foreign_file->fd();
    op2.offset = offset_for(foreign2_key.layer, foreign2_key.expert);
    op2.bytes = 8192;
    op2.dst = buffer.get();
    op2.tag = 999;
    const ReadOp ops2[1] = {op2};
    CHECK(env->pager->submit(ops2).is_ok());
    bool got_foreign2 = false;
    for (int attempt = 0; attempt < 100 && !got_foreign2; ++attempt) {
        ReadResult out[8];
        auto results = env->pager->wait(out, 1000);
        CHECK(results.has_value());
        if (!results) {
            break;
        }
        for (const ReadResult& result : *results) {
            CHECK(result.tag == 999);
            CHECK(result.status.is_ok());
            CHECK(result.bytes == 8192);
            const auto* bytes = static_cast<const std::byte*>(buffer.get());
            bool matches = true;
            for (std::size_t i = 0; i < 8192; ++i) {
                if (bytes[i] != pattern_byte(global_of(foreign2_key), i)) {
                    matches = false;
                }
            }
            CHECK(matches);
            got_foreign2 = true;
        }
    }
    CHECK(got_foreign2);

    CHECK(env->pager->drain().is_ok());
    stats = env->cache->stats();
    const ExpertCacheStats stats2 = (*cache2)->stats();
    pager_stats = env->pager->stats();
    CHECK(stats.reads_submitted == 2);   // prefetch {2,0} + acquire {2,1}
    CHECK(stats.bytes_read == 16384);
    CHECK(stats2.reads_submitted == 1);  // acquire {0,3}
    CHECK(stats2.bytes_read == 8192);
    // 2 cache-1 reads + 1 cache-2 read + 2 foreign reads, all routed.
    CHECK(pager_stats.submitted == 5);
    CHECK(pager_stats.completed == 5);
    CHECK(pager_stats.bytes_out == 5 * 8192);
    std::printf("PASS: shared pager demux (foreign read intact, two caches coexist)\n");
}

void test_prefetch_feeder_and_destructor(MetalContext& context,
                                         const std::filesystem::path& bundle) {
    // More keys than the cache's outstanding-read throttle (16): the
    // excess stay queued inside the cache and the feeder thread submits
    // them as completions free capacity.
    auto env = make_env(context, bundle, 256ull << 10);
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    std::vector<ExpertKey> keys;
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        for (std::uint32_t expert = 0; expert < kExpertsPerLayer; ++expert) {
            if (layer == 0 && expert == 7) {
                continue;  // the 32 KiB record
            }
            keys.push_back(ExpertKey{static_cast<layer_id>(layer),
                                     static_cast<expert_id>(expert)});
        }
    }
    CHECK(keys.size() == 31);
    CHECK(env->cache->prefetch(keys).is_ok());
    // Acquires of the last and first keys join queued/in-flight loads.
    CHECK(acquire_release(*env, keys.back()));
    CHECK(acquire_release(*env, keys.front()));
    for (const ExpertKey key : keys) {
        CHECK(acquire_release(*env, key));
    }
    const ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.reads_submitted == 31);
    CHECK(stats.prefetches_submitted == 31);
    CHECK(stats.misses == 0);
    CHECK(stats.resident_entries == 31);
    CHECK(stats.resident_bytes == 31 * 8192);
    expect_cache_matches_pager(*env);

    // Destroying the cache right after a prefetch drains the in-flight
    // reads through the still-registered handler instead of hanging.
    auto env2 = make_env(context, bundle, 64ull << 10);
    CHECK(env2->cache != nullptr);
    if (!env2->cache) {
        return;
    }
    const std::array<ExpertKey, 8> batch = {
        ExpertKey{0, 0}, ExpertKey{0, 1}, ExpertKey{0, 2}, ExpertKey{0, 3},
        ExpertKey{0, 4}, ExpertKey{0, 5}, ExpertKey{1, 0}, ExpertKey{1, 1},
    };
    CHECK(env2->cache->prefetch(batch).is_ok());
    env2->cache.reset();
    CHECK(env2->pager->drain().is_ok());
    const PagerStats stats2 = env2->pager->stats();
    CHECK(stats2.submitted == 8);
    CHECK(stats2.completed == 8);
    CHECK(stats2.bytes_out == 8 * 8192);
    std::printf("PASS: feeder submits queued prefetches; destructor drains\n");
}

void test_read_failure(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 64ull << 10);
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    // The experts file ends after 4 KiB: an 8 KiB record reads short.
    auto first = env->cache->acquire(ExpertKey{0, 0}, 5000);
    CHECK(!first && first.status().code == StatusCode::IoError);
    CHECK(!env->cache->is_resident(ExpertKey{0, 0}));
    ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.reads_submitted == 1);
    CHECK(stats.misses == 1);
    CHECK(stats.bytes_read == 4096);  // partial read accounted
    CHECK(stats.resident_entries == 0);

    // A failed entry is not stuck: the next acquire retries the read.
    auto second = env->cache->acquire(ExpertKey{0, 0}, 5000);
    CHECK(!second && second.status().code == StatusCode::IoError);
    stats = env->cache->stats();
    CHECK(stats.reads_submitted == 2);
    CHECK(stats.misses == 2);
    CHECK(env->pager->stats().submitted == 2);

    // A record entirely past EOF fails the same way, with zero bytes.
    auto past_eof = env->cache->acquire(ExpertKey{0, 1}, 5000);
    CHECK(!past_eof && past_eof.status().code == StatusCode::IoError);
    CHECK(env->cache->stats().reads_submitted == 3);
    std::printf("PASS: short read is IoError, entry not resident, retry works\n");
}

void test_concurrent(MetalContext& context, const std::filesystem::path& bundle) {
    auto env = make_env(context, bundle, 64ull << 10);  // holds all seven keys below
    CHECK(env->cache != nullptr);
    if (!env->cache) {
        return;
    }
    const std::array<ExpertKey, 7> keys = {
        ExpertKey{0, 0}, ExpertKey{0, 1}, ExpertKey{0, 2}, ExpertKey{0, 3},
        ExpertKey{0, 4}, ExpertKey{0, 5}, ExpertKey{1, 0},
    };

    constexpr int kThreads = 4;
    constexpr int kIterations = 250;
    std::atomic<std::uint64_t> successes{0};
    std::atomic<std::uint64_t> bad{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            for (int i = 0; i < kIterations; ++i) {
                const ExpertKey key =
                    keys[static_cast<std::size_t>(t + i) % keys.size()];
                auto lease = env->cache->acquire(key, 10000);
                if (!lease || !slot_matches(lease->slot)) {
                    bad.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                successes.fetch_add(1, std::memory_order_relaxed);
                // Lease destructs at the end of the iteration.
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    CHECK(bad.load() == 0);
    CHECK(successes.load() == std::uint64_t(kThreads * kIterations));
    const ExpertCacheStats stats = env->cache->stats();
    CHECK(stats.outstanding_leases == 0);
    CHECK(stats.hits + stats.misses == std::uint64_t(kThreads * kIterations));
    CHECK(stats.misses == 7);  // one initiating load per distinct key
    CHECK(stats.reads_submitted == 7);
    CHECK(stats.resident_entries == 7);
    CHECK(stats.resident_bytes == 7 * 8192);
    CHECK(stats.evictions == 0);
    expect_cache_matches_pager(*env);
    CHECK(env->arena->used() == env->used_after_create);
    std::printf("PASS: concurrent acquire/release stress (%llu acquires)\n",
                static_cast<unsigned long long>(successes.load()));
}

void test_tag_range_exhaustion_and_churn(MetalContext& context,
                                         const std::filesystem::path& bundle) {
    // Four simultaneously live caches consume the entire process-wide
    // tag-range space (four 2^60 blocks above 2^62); a fifth create
    // must fail cleanly with Unsupported -- never wrap the counter or
    // hand out base 0 / a reused live range.
    PagerConfig pager_config{};
    pager_config.depth = 8;
    pager_config.max_inflight_bytes = 4ull << 20;
    auto pager_created = Pager::create(pager_config);
    CHECK(pager_created.has_value());
    if (!pager_created) {
        return;
    }
    auto pager = std::move(*pager_created);
    auto manifest_loaded = Manifest::load(bundle);
    CHECK(manifest_loaded.has_value());
    if (!manifest_loaded) {
        return;
    }
    Manifest manifest = std::move(*manifest_loaded);

    struct LiveCache {
        std::unique_ptr<Arena> arena;
        std::unique_ptr<ExpertCache> cache;
    };
    std::vector<LiveCache> live;
    const auto make_live = [&](LiveCache& out) {
        ArenaConfig arena_config{};
        arena_config.total_bytes = 4ull << 20;
        auto arena_created = Arena::create(context, arena_config);
        CHECK(arena_created.has_value());
        if (!arena_created) {
            return false;
        }
        out.arena = std::move(*arena_created);
        ExpertCacheConfig config{};
        config.capacity_bytes = 16ull << 10;
        auto cache_created =
            ExpertCache::create(manifest, *out.arena, *pager, config);
        CHECK(cache_created.has_value());
        if (!cache_created) {
            return false;
        }
        out.cache = std::move(*cache_created);
        return true;
    };

    for (int i = 0; i < 4; ++i) {
        live.push_back(LiveCache{});
        CHECK(make_live(live.back()));
    }

    // Fifth simultaneously live cache: clean Unsupported, and nothing
    // registered (the four live caches below still work).
    {
        LiveCache fifth;
        ArenaConfig arena_config{};
        arena_config.total_bytes = 4ull << 20;
        auto arena_created = Arena::create(context, arena_config);
        CHECK(arena_created.has_value());
        if (arena_created) {
            fifth.arena = std::move(*arena_created);
            ExpertCacheConfig config{};
            config.capacity_bytes = 16ull << 10;
            auto fifth_created =
                ExpertCache::create(manifest, *fifth.arena, *pager, config);
            CHECK(!fifth_created);
            CHECK(fifth_created.status().code == StatusCode::Unsupported);
        }
    }

    for (std::size_t i = 0; i < live.size(); ++i) {
        const ExpertKey key{static_cast<layer_id>(i), static_cast<expert_id>(i)};
        auto lease = live[i].cache->acquire(key, 5000);
        CHECK(lease.has_value());
        if (lease) {
            CHECK(slot_matches(lease->slot));
        }
    }

    // Destroying one live cache recycles its range: a new create
    // succeeds and acquires correctly.
    live.pop_back();
    live.push_back(LiveCache{});
    CHECK(make_live(live.back()));
    {
        auto lease = live.back().cache->acquire(ExpertKey{1, 1}, 5000);
        CHECK(lease.has_value());
        if (lease) {
            CHECK(slot_matches(lease->slot));
        }
    }

    // Sequential churn on the same pager: recycling keeps working
    // indefinitely (each iteration destroys its cache before the next).
    live.clear();
    for (int i = 0; i < 10; ++i) {
        LiveCache temp;
        CHECK(make_live(temp));
        if (!temp.cache) {
            continue;
        }
        const ExpertKey key{static_cast<layer_id>(i % 4),
                            static_cast<expert_id>(i % 8)};
        auto lease = temp.cache->acquire(key, 5000);
        CHECK(lease.has_value());
        if (lease) {
            CHECK(slot_matches(lease->slot));
        }
    }
    std::printf("PASS: tag-range exhaustion is Unsupported; recycling survives churn\n");
}

}  // namespace

int main() {
    std::error_code ec;
    const std::filesystem::path root =
        std::filesystem::temp_directory_path(ec) /
        ("m1engine_expert_cache_test_" + std::to_string(static_cast<long long>(::getpid())));
    CHECK(!ec);
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);
    const std::filesystem::path bundle = make_bundle(root);
    const std::filesystem::path truncated_bundle = make_truncated_bundle(root);

    auto created_context = MetalContext::create();
    CHECK(created_context.has_value());
    if (!created_context) {
        std::printf("device: <unavailable>\n");
        std::filesystem::remove_all(root, ec);
        return 1;
    }
    auto context = std::move(*created_context);

    test_basic(*context, bundle);
    test_lru_and_pin(*context, bundle);
    test_pin_before_load(*context, bundle);
    test_oom_and_oversize(*context, bundle);
    test_prefetch_dedupe(*context, bundle);
    test_shared_pager(*context, bundle);
    test_prefetch_feeder_and_destructor(*context, bundle);
    test_read_failure(*context, truncated_bundle);
    test_concurrent(*context, bundle);
    test_tag_range_exhaustion_and_churn(*context, bundle);

    std::filesystem::remove_all(root, ec);
    if (failures == 0) {
        std::printf("PASS: all expert cache tests\n");
        return 0;
    }
    std::printf("%d expert cache check(s) failed\n", failures);
    return 1;
}
