#pragma once

#include <cstdint>
#include <filesystem>

#include "m1engine/core/status.hpp"

namespace m1engine {

struct MemoryBudget {
    static constexpr std::uint64_t kArenaBytes = 5398ull << 20;
    static constexpr std::uint64_t kMacReserveBytes = 3189ull << 20;
    static constexpr std::uint64_t kMinReserveBytes = 3000ull << 20;
};

struct RunConfig {
    std::filesystem::path bundle_dir;
    std::uint32_t context_tokens = 131072;
    std::uint32_t max_batch = 1;
    std::uint32_t pager_depth = 16;
    std::uint64_t pager_inflight = 64ull << 20;
    std::uint64_t arena_bytes = MemoryBudget::kArenaBytes;
    bool enable_mtp = true;
    bool enable_prefetch = true;
    bool enable_kv_swap = true;
};

struct BundlePaths {
    std::filesystem::path core_resident;
    std::filesystem::path experts;
    std::filesystem::path expert_index;
    std::filesystem::path ple;
    std::filesystem::path kv_swap;
};

// Canonical file names under `bundle_dir`:
// core_resident.bin, experts_4k.bin, expert_index.bin, engram_ple.bin,
// kv_nvme.swap.
[[nodiscard]] BundlePaths make_bundle_paths(const std::filesystem::path& bundle_dir);

// An empty `path` yields the default RunConfig. A named file is parsed
// as simple `key=value` lines; see the implementation for the key set.
// Missing files report NotFound, unknown keys and malformed values
// report InvalidArgument. No exceptions escape this function.
[[nodiscard]] Result<RunConfig> load_config(const std::filesystem::path& path);

}  // namespace m1engine
