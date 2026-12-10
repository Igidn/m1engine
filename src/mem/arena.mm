#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "m1engine/mem/arena.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include "m1engine/core/log.hpp"
#include "m1engine/metal/context.hpp"

namespace m1engine {

namespace {

bool is_power_of_two(std::uint64_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

// Round `value` up to a multiple of power-of-two `alignment`.
// Returns false on overflow.
bool align_up(std::uint64_t value, std::uint64_t alignment, std::uint64_t& out) noexcept {
    const std::uint64_t mask = alignment - 1;
    if (value > std::numeric_limits<std::uint64_t>::max() - mask) {
        return false;
    }
    out = (value + mask) & ~mask;
    return true;
}

std::size_t region_index(RegionKind kind) noexcept {
    return static_cast<std::size_t>(kind);
}

bool valid_region(RegionKind kind) noexcept {
    return region_index(kind) < kNumRegionKinds;
}

constexpr std::array<const char*, kNumRegionKinds> kRegionNames = {
    "backbone", "mtp", "recurrent", "kv_hot", "staging", "expert_meta", "expert_lru",
};

// Per-region capacities for a (rounded) arena total: the region budgets
// scaled proportionally and floored to the base alignment, with
// ExpertLru absorbing the remainder so the capacities sum to the total.
// At the default total this reproduces the exact budget sizes.
std::array<std::uint64_t, kNumRegionKinds> region_capacities(std::uint64_t total_rounded,
                                                             std::uint64_t alignment) {
    std::array<std::uint64_t, kNumRegionKinds> capacities{};
    std::uint64_t assigned = 0;
    for (std::size_t i = 0; i < kNumRegionKinds; ++i) {
        const auto kind = static_cast<RegionKind>(i);
        const unsigned __int128 scaled =
            static_cast<unsigned __int128>(region_budget_bytes(kind)) * total_rounded /
            MemoryBudget::kArenaBytes;
        std::uint64_t capacity = static_cast<std::uint64_t>(scaled);
        capacity &= ~(alignment - 1);
        capacities[i] = capacity;
        assigned += capacity;
    }
    capacities[region_index(RegionKind::ExpertLru)] += total_rounded - assigned;
    return capacities;
}

}  // namespace

Status check_budget(const ArenaConfig& config) {
    if (config.total_bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "arena total_bytes is zero");
    }
    if (!is_power_of_two(config.alignment) || config.alignment < 4096) {
        return Status::error(StatusCode::InvalidArgument,
                             "arena alignment must be a power of two of at least 4096");
    }
    std::uint64_t total_rounded = 0;
    if (!align_up(config.total_bytes, config.alignment, total_rounded)) {
        return Status::error(StatusCode::InvalidArgument, "arena total_bytes overflows");
    }
    if (total_rounded > MemoryBudget::kArenaBytes) {
        return Status::error(StatusCode::OutOfMemory,
                             "arena total exceeds the 5398 MiB budget ceiling");
    }
    // The budget constants define the implied system memory as the arena
    // ceiling plus the macOS reserve; the reserve left over after this
    // arena must stay at or above the 3,000 MiB floor. With the current
    // constants the ceiling check above is the binding limit (at the
    // ceiling the implied reserve is kMacReserveBytes, above the floor);
    // this check keeps the reserve floor enforced if they change.
    constexpr std::uint64_t kImpliedSystemBytes =
        MemoryBudget::kArenaBytes + MemoryBudget::kMacReserveBytes;
    if (kImpliedSystemBytes - total_rounded < MemoryBudget::kMinReserveBytes) {
        return Status::error(StatusCode::OutOfMemory,
                             "arena would drop the macOS reserve below 3000 MiB");
    }
    return Status::ok();
}

// One MTLStorageModeShared buffer per region, each pre-sized to its
// region capacity. A single buffer spanning the whole 5,398 MiB arena is
// rejected by Metal on the 8 GB target (as is one heap of that size);
// per-region buffers allocate successfully and keep subsystems inside
// their own region. Buffers are created eagerly in create() so reserved()
// reports the exact budget sizes from the start.
struct Arena::Impl {
    std::array<id<MTLBuffer>, kNumRegionKinds> buffers{};
    std::array<std::byte*, kNumRegionKinds> bases{};
    std::array<std::uint64_t, kNumRegionKinds> capacities{};
};

Arena::Arena() = default;

Arena::~Arena() = default;

Result<std::unique_ptr<Arena>> Arena::create(MetalContext& context, ArenaConfig config) {
    const Status budget = check_budget(config);
    if (!budget) {
        log(LogLevel::Error, std::string("arena budget rejected: ") +
                                 std::string(budget.message));
        return Result<std::unique_ptr<Arena>>::error(budget);
    }

    std::uint64_t total_rounded = 0;
    (void)align_up(config.total_bytes, config.alignment, total_rounded);
    const std::array<std::uint64_t, kNumRegionKinds> capacities =
        region_capacities(total_rounded, config.alignment);

    @autoreleasepool {
        void* device_native = context.device_native();
        if (device_native == nullptr) {
            log(LogLevel::Error, "arena: MetalContext has no device");
            return Result<std::unique_ptr<Arena>>::error(
                StatusCode::MetalError, "MetalContext has no device");
        }
        auto* device = (__bridge id<MTLDevice>)device_native;

        std::unique_ptr<Arena> arena(new Arena());
        arena->config_ = config;
        arena->impl_ = std::make_unique<Impl>();
        arena->impl_->capacities = capacities;

        for (std::size_t i = 0; i < kNumRegionKinds; ++i) {
            const std::uint64_t capacity = capacities[i];
            if (capacity == 0) {
                continue;
            }
            id<MTLBuffer> buffer =
                [device newBufferWithLength:capacity
                                    options:MTLResourceStorageModeShared];
            if (buffer == nil) {
                log(LogLevel::Error,
                    std::string("arena: failed to allocate region buffer: ") +
                        kRegionNames[i]);
                return Result<std::unique_ptr<Arena>>::error(
                    StatusCode::OutOfMemory, "failed to allocate arena region buffer");
            }
            buffer.label = [NSString
                stringWithFormat:@"m1engine.arena.%s", kRegionNames[i]];
            void* contents = buffer.contents;
            if (contents == nullptr ||
                reinterpret_cast<std::uintptr_t>(contents) % config.alignment != 0) {
                log(LogLevel::Error,
                    std::string("arena: region buffer is not aligned: ") + kRegionNames[i]);
                return Result<std::unique_ptr<Arena>>::error(
                    StatusCode::MetalError, "arena region buffer is misaligned");
            }
            arena->impl_->buffers[i] = buffer;
            arena->impl_->bases[i] = static_cast<std::byte*>(contents);
        }
        arena->used_ = 0;
        arena->high_water_ = 0;
        return Result<std::unique_ptr<Arena>>::ok(std::move(arena));
    }
}

Result<Region> Arena::allocate(RegionKind kind, std::uint64_t bytes, std::uint64_t align) {
    if (!valid_region(kind)) {
        return Result<Region>::error(StatusCode::InvalidArgument, "invalid region kind");
    }
    if (bytes == 0) {
        return Result<Region>::error(StatusCode::InvalidArgument,
                                     "arena allocation of zero bytes");
    }
    if (!is_power_of_two(align) || align < 4096) {
        return Result<Region>::error(
            StatusCode::InvalidArgument,
            "arena allocation alignment must be a power of two of at least 4096");
    }

    std::lock_guard lock(mutex_);
    const std::size_t index = region_index(kind);
    const std::uint64_t effective_align = std::max(align, config_.alignment);

    // Align the resulting pointer, not just the offset: create() only
    // guarantees config_.alignment for the buffer base, so for a larger
    // `align` the base residue must be folded into the carve position.
    const std::uint64_t offset = offsets_[index];
    const std::uint64_t base_residue =
        reinterpret_cast<std::uintptr_t>(impl_->bases[index]) % effective_align;
    const std::uint64_t want_residue =
        (effective_align - base_residue) % effective_align;
    const std::uint64_t delta = (want_residue + effective_align -
                                 (offset % effective_align)) %
                                effective_align;
    if (offset > std::numeric_limits<std::uint64_t>::max() - delta) {
        return Result<Region>::error(StatusCode::OutOfMemory, "arena offset overflow");
    }
    const std::uint64_t aligned_offset = offset + delta;
    const std::uint64_t capacity = impl_->capacities[index];
    if (aligned_offset > capacity || bytes > capacity - aligned_offset) {
        log(LogLevel::Warn, std::string("arena: region over-allocation rejected: ") +
                                kRegionNames[index]);
        return Result<Region>::error(StatusCode::OutOfMemory,
                                     "arena region capacity exceeded");
    }

    const std::uint64_t new_offset = aligned_offset + bytes;
    Region region;
    region.kind = kind;
    region.bytes = std::span<std::byte>(impl_->bases[index] + aligned_offset,
                                        static_cast<std::size_t>(bytes));
    offsets_[index] = new_offset;
    used_ += new_offset - offset;
    high_water_ = std::max(high_water_, used_);
    return Result<Region>::ok(region);
}

std::uint64_t Arena::used() const {
    std::lock_guard lock(mutex_);
    return used_;
}

std::uint64_t Arena::high_water() const {
    std::lock_guard lock(mutex_);
    return high_water_;
}

std::uint64_t Arena::reserved(RegionKind kind) const {
    if (!valid_region(kind)) {
        return 0;
    }
    std::lock_guard lock(mutex_);
    return impl_->capacities[region_index(kind)];
}

std::uint64_t Arena::total_bytes() const {
    std::lock_guard lock(mutex_);
    std::uint64_t total = 0;
    for (const std::uint64_t capacity : impl_->capacities) {
        total += capacity;
    }
    return total;
}

void* Arena::buffer_native(RegionKind kind) {
    if (!valid_region(kind)) {
        return nullptr;
    }
    std::lock_guard lock(mutex_);
    return (__bridge void*)impl_->buffers[region_index(kind)];
}

const void* Arena::buffer_native(RegionKind kind) const {
    if (!valid_region(kind)) {
        return nullptr;
    }
    std::lock_guard lock(mutex_);
    return (__bridge const void*)impl_->buffers[region_index(kind)];
}

}  // namespace m1engine
