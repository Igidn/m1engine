// Checks for the Metal arena allocator: budget validation, per-region
// capacities, aligned bump carving, out-of-memory behaviour, the exact
// seven budget regions at the default 5,398 MiB total, and GPU visibility
// of a carved region through the common noop kernel.
// Objective-C++ because MetalContext (which the arena borrows its device
// from) is an ObjC++-only header.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"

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

constexpr std::array<RegionKind, kNumRegionKinds> kAllKinds = {
    RegionKind::Backbone,   RegionKind::Mtp,     RegionKind::Recurrent,
    RegionKind::KvHot,      RegionKind::Staging, RegionKind::ExpertMeta,
    RegionKind::ExpertLru,
};

// Region budget sizes in MiB; together they must sum to the arena ceiling.
constexpr std::array<std::uint64_t, kNumRegionKinds> kBudgetMiB = {
    1514, 487, 216, 320, 128, 64, 2669,
};

bool aligned(const void* ptr, std::uint64_t alignment) {
    return reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

// Runs the noop kernel (+0.0f per element) over `count` floats at `offset`
// in `buffer` and returns true when the contents survive unchanged.
bool dispatch_noop(m1engine::MetalContext& context, id<MTLBuffer> buffer,
                   std::uint64_t offset, std::uint32_t count) {
    @autoreleasepool {
        auto pipeline = context.pipeline({"m1engine_common_noop"});
        if (!pipeline) {
            return false;
        }
        auto batch = context.begin();
        if (!batch) {
            return false;
        }
        id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)batch->native;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (encoder == nil) {
            return false;
        }
        [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline->native];
        [encoder setBuffer:buffer offset:offset atIndex:0];
        [encoder setBytes:&count length:sizeof(count) atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(count, 1, 1)];
        [encoder endEncoding];
        encoder = nil;
        if (!context.submit(*batch) || !context.wait(*batch)) {
            return false;
        }
        return true;
    }
}

void test_budget_constants_and_check() {
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < kNumRegionKinds; ++i) {
        CHECK(region_budget_bytes(kAllKinds[i]) == (kBudgetMiB[i] << 20));
        total += region_budget_bytes(kAllKinds[i]);
    }
    CHECK(total == MemoryBudget::kArenaBytes);

    ArenaConfig config{};
    CHECK(check_budget(config).is_ok());

    config = ArenaConfig{};
    config.total_bytes = 0;
    CHECK(check_budget(config).code == StatusCode::InvalidArgument);

    config = ArenaConfig{};
    config.alignment = 0;
    CHECK(check_budget(config).code == StatusCode::InvalidArgument);

    config = ArenaConfig{};
    config.alignment = 4097;  // not a power of two
    CHECK(check_budget(config).code == StatusCode::InvalidArgument);

    config = ArenaConfig{};
    config.alignment = 2048;  // below the 4 KiB floor
    CHECK(check_budget(config).code == StatusCode::InvalidArgument);

    config = ArenaConfig{};
    config.total_bytes = MemoryBudget::kArenaBytes + 4096;
    CHECK(check_budget(config).code == StatusCode::OutOfMemory);

    config = ArenaConfig{};
    config.total_bytes = MemoryBudget::kArenaBytes;
    CHECK(check_budget(config).is_ok());

    // A total that would leave less than the minimum reserve of the
    // implied system memory is rejected.
    config = ArenaConfig{};
    config.total_bytes = MemoryBudget::kArenaBytes + MemoryBudget::kMacReserveBytes -
                         MemoryBudget::kMinReserveBytes + 4096;
    CHECK(check_budget(config).code == StatusCode::OutOfMemory);

    // Overflow-shaped values are handled, not UB.
    config = ArenaConfig{};
    config.total_bytes = std::numeric_limits<std::uint64_t>::max();
    CHECK(check_budget(config).code == StatusCode::InvalidArgument);

    config = ArenaConfig{};
    config.alignment = 1ull << 63;
    CHECK(check_budget(config).code == StatusCode::OutOfMemory);
}

void test_small_arena(MetalContext& context) {
    ArenaConfig config{};
    config.total_bytes = 4ull << 20;
    auto created = Arena::create(context, config);
    CHECK(created.has_value());
    if (!created) {
        return;
    }
    auto arena = std::move(*created);

    CHECK(arena->total_bytes() == (4ull << 20));
    std::uint64_t capacity_sum = 0;
    for (const RegionKind kind : kAllKinds) {
        CHECK(arena->reserved(kind) == arena->capacity(kind));
        CHECK(arena->reserved(kind) % 4096 == 0);
        CHECK(arena->buffer_native(kind) != nullptr);
        capacity_sum += arena->reserved(kind);
    }
    CHECK(capacity_sum == arena->total_bytes());
    CHECK(arena->reserved(RegionKind::Backbone) > 0);
    // Exact scaled capacities for a 4 MiB arena (proportional to the
    // budget sizes, floored to 4 KiB, ExpertLru absorbing the remainder).
    constexpr std::array<std::uint64_t, kNumRegionKinds> kSmallCapacities = {
        1175552, 376832, 163840, 245760, 98304, 49152, 2084864,
    };
    for (std::size_t i = 0; i < kNumRegionKinds; ++i) {
        CHECK(arena->reserved(kAllKinds[i]) == kSmallCapacities[i]);
    }

    // Invalid carves leave the arena untouched.
    CHECK(arena->used() == 0);
    CHECK(arena->allocate(RegionKind::Backbone, 0).status().code ==
          StatusCode::InvalidArgument);
    CHECK(arena->allocate(RegionKind::Backbone, 64, 4097).status().code ==
          StatusCode::InvalidArgument);
    CHECK(arena->allocate(RegionKind::Backbone, 64, 2048).status().code ==
          StatusCode::InvalidArgument);
    CHECK(arena->allocate(RegionKind::Backbone, 64, 0).status().code ==
          StatusCode::InvalidArgument);
    CHECK(arena->allocate(static_cast<RegionKind>(99), 64).status().code ==
          StatusCode::InvalidArgument);
    CHECK(arena->used() == 0);

    // Aligned bump carving within a region.
    auto first = arena->allocate(RegionKind::Backbone, 100);
    CHECK(first.has_value());
    if (!first) {
        return;
    }
    CHECK(first->kind == RegionKind::Backbone);
    CHECK(first->bytes.size() == 100);
    CHECK(aligned(first->bytes.data(), 4096));
    CHECK(arena->used() == 100);
    CHECK(arena->high_water() == 100);

    auto second = arena->allocate(RegionKind::Backbone, 5000);
    CHECK(second.has_value());
    if (!second) {
        return;
    }
    const auto first_offset =
        reinterpret_cast<std::uintptr_t>(second->bytes.data()) -
        reinterpret_cast<std::uintptr_t>(first->bytes.data());
    CHECK(first_offset == 4096);
    CHECK(arena->used() == 4096 + 5000);

    // Writes through one carve survive later carves.
    std::memcpy(first->bytes.data(), "arena-test", 10);
    auto third = arena->allocate(RegionKind::Mtp, 8192, 8192);
    CHECK(third.has_value());
    if (third) {
        CHECK(aligned(third->bytes.data(), 8192));
        CHECK(arena->used() == 4096 + 5000 + 8192);
        std::memset(third->bytes.data(), 0xAB, third->bytes.size());
        CHECK(std::memcmp(first->bytes.data(), "arena-test", 10) == 0);
    }

    // A large alignment on a later carve must align the pointer itself,
    // even when the buffer base is aligned only to the config base.
    auto small_mtp = arena->allocate(RegionKind::Mtp, 8);
    CHECK(small_mtp.has_value());
    auto big_align = arena->allocate(RegionKind::Mtp, 4096, 256ull << 10);
    CHECK(big_align.has_value());
    if (big_align) {
        CHECK(big_align->bytes.size() == 4096);
        CHECK(aligned(big_align->bytes.data(), 256ull << 10));
    }

    // GPU sees the shared region buffer at a non-zero carved offset.
    auto dummy = arena->allocate(RegionKind::ExpertMeta, 64);
    CHECK(dummy.has_value());
    auto scratch = arena->allocate(RegionKind::ExpertMeta, 64 * sizeof(float));
    CHECK(scratch.has_value());
    if (scratch) {
        auto* values = reinterpret_cast<float*>(scratch->bytes.data());
        for (int i = 0; i < 64; ++i) {
            values[i] = 1.5f;
        }
        auto* buffer = (__bridge id<MTLBuffer>)arena->buffer_native(RegionKind::ExpertMeta);
        const std::uint64_t offset =
            reinterpret_cast<std::uintptr_t>(scratch->bytes.data()) -
            reinterpret_cast<std::uintptr_t>(buffer.contents);
        CHECK(offset > 0);
        CHECK(dispatch_noop(context, buffer, offset, 64));
        bool intact = true;
        for (int i = 0; i < 64; ++i) {
            intact = intact && std::fabs(values[i] - 1.5f) == 0.0f;
        }
        CHECK(intact);
    }

    // Over-allocation fails with OutOfMemory and changes nothing; an
    // exact-capacity carve then succeeds and saturates the region.
    const std::uint64_t used_before = arena->used();
    const std::uint64_t staging_capacity = arena->capacity(RegionKind::Staging);
    CHECK(staging_capacity > 0);
    CHECK(arena->allocate(RegionKind::Staging, staging_capacity + 4096).status().code ==
          StatusCode::OutOfMemory);
    CHECK(arena->used() == used_before);
    auto fill = arena->allocate(RegionKind::Staging, staging_capacity);
    CHECK(fill.has_value());
    if (fill) {
        CHECK(fill->bytes.size() == staging_capacity);
        fill->bytes.front() = std::byte{0x11};
        fill->bytes.back() = std::byte{0x22};
        CHECK(fill->bytes.front() == std::byte{0x11});
        CHECK(fill->bytes.back() == std::byte{0x22});
    }
    CHECK(arena->allocate(RegionKind::Staging, 4096).status().code ==
          StatusCode::OutOfMemory);
    CHECK(arena->high_water() == arena->used());
}

void test_large_base_alignment(MetalContext& context) {
    ArenaConfig config{};
    config.total_bytes = 4ull << 20;
    config.alignment = 8192;
    auto created = Arena::create(context, config);
    CHECK(created.has_value());
    if (!created) {
        return;
    }
    auto arena = std::move(*created);
    auto first = arena->allocate(RegionKind::Backbone, 100);
    auto second = arena->allocate(RegionKind::Backbone, 100);
    CHECK(first.has_value());
    CHECK(second.has_value());
    if (first && second) {
        CHECK(aligned(first->bytes.data(), 8192));
        CHECK(aligned(second->bytes.data(), 8192));
        const auto spacing = reinterpret_cast<std::uintptr_t>(second->bytes.data()) -
                             reinterpret_cast<std::uintptr_t>(first->bytes.data());
        CHECK(spacing == 8192);
    }
}

void test_concurrent_allocates(MetalContext& context) {
    ArenaConfig config{};
    config.total_bytes = 4ull << 20;
    auto created = Arena::create(context, config);
    CHECK(created.has_value());
    if (!created) {
        return;
    }
    auto arena = std::move(*created);

    constexpr int kThreads = 4;
    constexpr int kAllocationsPerThread = 50;
    std::vector<std::uintptr_t> pointers;
    pointers.reserve(kThreads * kAllocationsPerThread);
    std::mutex pointers_mutex;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kAllocationsPerThread; ++i) {
                auto region = arena->allocate(RegionKind::Backbone, 4096);
                if (region) {
                    std::lock_guard lock(pointers_mutex);
                    pointers.push_back(
                        reinterpret_cast<std::uintptr_t>(region->bytes.data()));
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }

    CHECK(pointers.size() == static_cast<std::size_t>(kThreads * kAllocationsPerThread));
    std::sort(pointers.begin(), pointers.end());
    bool disjoint_and_aligned = true;
    for (std::size_t i = 0; i < pointers.size(); ++i) {
        disjoint_and_aligned = disjoint_and_aligned && pointers[i] % 4096 == 0;
        if (i > 0) {
            disjoint_and_aligned =
                disjoint_and_aligned && pointers[i] - pointers[i - 1] >= 4096;
        }
    }
    CHECK(disjoint_and_aligned);
    CHECK(arena->used() == pointers.size() * 4096);
}

void test_full_arena(MetalContext& context) {
    auto created = Arena::create(context, ArenaConfig{});
    CHECK(created.has_value());
    if (!created) {
        return;
    }
    auto arena = std::move(*created);

    CHECK(arena->total_bytes() == MemoryBudget::kArenaBytes);
    for (std::size_t i = 0; i < kNumRegionKinds; ++i) {
        CHECK(arena->reserved(kAllKinds[i]) == (kBudgetMiB[i] << 20));
    }

    // Carve every region at its exact budget size; touch only the first
    // and last byte of each so the test commits a handful of pages and
    // does not drive an 8 GB machine into swap.
    for (const RegionKind kind : kAllKinds) {
        auto region = arena->allocate(kind, arena->reserved(kind));
        CHECK(region.has_value());
        if (!region) {
            continue;
        }
        CHECK(region->bytes.size() == arena->reserved(kind));
        CHECK(aligned(region->bytes.data(), 4096));
        region->bytes.front() = std::byte{0x3C};
        region->bytes.back() = std::byte{0xC3};
        CHECK(region->bytes.front() == std::byte{0x3C});
        CHECK(region->bytes.back() == std::byte{0xC3});
    }
    CHECK(arena->used() == MemoryBudget::kArenaBytes);
    CHECK(arena->high_water() == MemoryBudget::kArenaBytes);
    CHECK(arena->allocate(RegionKind::Backbone, 4096).status().code ==
          StatusCode::OutOfMemory);
}

}  // namespace

int main() {
    auto created_context = MetalContext::create();
    CHECK(created_context.has_value());
    if (!created_context) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created_context);

    test_budget_constants_and_check();
    test_small_arena(*context);
    test_large_base_alignment(*context);
    test_concurrent_allocates(*context);
    test_full_arena(*context);

    if (failures == 0) {
        std::printf("all arena checks passed\n");
        return 0;
    }
    std::printf("%d arena check(s) failed\n", failures);
    return 1;
}
