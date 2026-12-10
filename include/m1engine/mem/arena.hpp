#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>

#include "m1engine/core/config.hpp"
#include "m1engine/core/status.hpp"

namespace m1engine {

class MetalContext;

// Fixed regions of the static arena, in budget order. Their exact sizes
// (see region_budget_bytes) sum to MemoryBudget::kArenaBytes.
enum class RegionKind : std::uint8_t {
    Backbone,    // 1,514 MiB resident weights
    Mtp,         //   487 MiB draft layer
    Recurrent,   //   216 MiB DeltaNet / indexer state
    KvHot,       //   320 MiB paged-attention hot pool
    Staging,     //   128 MiB NVMe staging ring
    ExpertMeta,  //    64 MiB expert index + LRU metadata
    ExpertLru,   // 2,669 MiB hot expert cache
};

inline constexpr std::size_t kNumRegionKinds = 7;

// Exact budget size of one region at the default arena total.
[[nodiscard]] constexpr std::uint64_t region_budget_bytes(RegionKind kind) noexcept {
    switch (kind) {
        case RegionKind::Backbone:   return 1514ull << 20;
        case RegionKind::Mtp:        return  487ull << 20;
        case RegionKind::Recurrent:  return  216ull << 20;
        case RegionKind::KvHot:      return  320ull << 20;
        case RegionKind::Staging:    return  128ull << 20;
        case RegionKind::ExpertMeta: return   64ull << 20;
        case RegionKind::ExpertLru:  return 2669ull << 20;
    }
    return 0;
}

struct ArenaConfig {
    std::uint64_t total_bytes = MemoryBudget::kArenaBytes;
    // Base alignment of every suballocation. Must be a power of two of at
    // least 4 KiB; the engine aligns at page granularity everywhere.
    std::uint64_t alignment = 4096;
};

// Validates an arena config against the fixed memory budget: the total
// (rounded up to `alignment`) must fit under the 5,398 MiB arena ceiling
// and leave at least MemoryBudget::kMinReserveBytes of the implied
// system memory (arena + macOS reserve, using the constants in
// core/config.hpp) untouched. With the current constants the ceiling is
// the binding limit; the reserve check keeps the floor enforced if those
// constants change. Malformed values (zero total,
// zero/non-power-of-two/too-small alignment, overflow) report
// InvalidArgument; exceeding the byte budget reports OutOfMemory.
[[nodiscard]] Status check_budget(const ArenaConfig& config);

struct Region {
    RegionKind kind = RegionKind::Backbone;
    // Exactly the requested bytes; the next carve in this region resumes
    // at the following alignment boundary. The span borrows arena storage:
    // the Arena must outlive every Region (and any GPU work encoded from
    // one), because destroying the Arena releases the region buffers.
    std::span<std::byte> bytes;
};

// Static unified-memory arena: one MTLStorageModeShared buffer per region,
// each pre-sized to its budget capacity, carved bump-style at startup. A
// single 5,398 MiB buffer is rejected by Metal on the 8 GB target, and
// per-region buffers also enforce that no subsystem allocates outside its
// region. There is no general-purpose allocator in the hot path and no
// freeing; ExpertCache/KVStore carve slots inside their own regions.
// Allocation is internally locked, so carving is thread-safe.
//
// The public header stays free of Objective-C and Metal types (it is
// includable from pure C++): the one MTLDevice is borrowed from the
// MetalContext passed to create(), and buffer handles are exposed only
// as opaque void* for ObjC++ callers (see buffer_native).
class Arena {
public:
    // Validates `config` with check_budget(), then allocates the seven
    // region buffers on the context's device. A non-default `total_bytes`
    // scales the region capacities proportionally (ExpertLru absorbs the
    // alignment rounding remainder); the default total yields the exact
    // budget sizes. Buffer-allocation failure reports OutOfMemory, a
    // missing/misaligned device buffer reports MetalError. Note Metal
    // does not guarantee page-aligned contents for very small buffers, so
    // a config that passes check_budget() can still fail here with
    // MetalError; prefer totals of at least a few MiB in tests.
    [[nodiscard]] static Result<std::unique_ptr<Arena>> create(MetalContext& context,
                                                               ArenaConfig config);

    // Carves `bytes` from `kind`'s region so the returned pointer is
    // `align`-aligned (accounting for the buffer base address, not just
    // the offset). `bytes` must be non-zero and `align` a power of two of
    // at least 4 KiB, else InvalidArgument. Carving past the region
    // capacity reports OutOfMemory and leaves the arena unchanged.
    [[nodiscard]] Result<Region> allocate(RegionKind kind, std::uint64_t bytes,
                                          std::uint64_t align = 4096);

    // Total bytes carved across all regions so far (including alignment
    // padding between carves).
    [[nodiscard]] std::uint64_t used() const;

    // Peak value of used() so far. The bump allocator never frees, so
    // this currently equals used(); it is tracked for telemetry parity.
    [[nodiscard]] std::uint64_t high_water() const;

    // Fixed capacity of one region (its share of the arena total).
    // An out-of-range kind reports 0.
    [[nodiscard]] std::uint64_t reserved(RegionKind kind) const;
    [[nodiscard]] std::uint64_t capacity(RegionKind kind) const {
        return reserved(kind);
    }

    // Sum of reserved() over all regions: the arena total actually backed
    // by Metal buffers (config total rounded up to the base alignment).
    [[nodiscard]] std::uint64_t total_bytes() const;

    // The region's MTLBuffer* as an opaque handle, borrowed by the caller
    // and only valid while the Arena lives. nullptr for an out-of-range
    // kind or a zero-capacity region (possible at scaled-down totals).
    // ObjC++ callers bridge it back, e.g.
    // (__bridge id<MTLBuffer>)arena.buffer_native(kind), and encode work
    // at the region offset (data pointer minus buffer contents).
    [[nodiscard]] void* buffer_native(RegionKind kind);
    [[nodiscard]] const void* buffer_native(RegionKind kind) const;

    ~Arena();

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

private:
    Arena();

    struct Impl;
    std::unique_ptr<Impl> impl_;
    ArenaConfig config_{};
    // Per-kind bump offsets, indexed by RegionKind value.
    std::array<std::uint64_t, kNumRegionKinds> offsets_{};
    std::uint64_t used_ = 0;
    std::uint64_t high_water_ = 0;
    mutable std::mutex mutex_;
};

}  // namespace m1engine
