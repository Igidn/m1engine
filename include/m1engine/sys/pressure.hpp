#pragma once

#include <cstdint>
#include <string>

#include "m1engine/core/status.hpp"

namespace m1engine {

enum class PressureLevel : std::uint8_t {
    Normal = 0,
    Warning = 1,
    Critical = 2,
};

// Stable lowercase name for logs and JSON telemetry:
// "normal", "warning", or "critical".
[[nodiscard]] const char* pressure_level_name(PressureLevel level) noexcept;

struct MemorySample {
    std::uint64_t total_bytes = 0;  // Physical memory (sysctl hw.memsize).
    std::uint64_t free_bytes = 0;
    std::uint64_t active_bytes = 0;
    std::uint64_t inactive_bytes = 0;
    std::uint64_t speculative_bytes = 0;
    std::uint64_t wired_bytes = 0;
    std::uint64_t compressed_bytes = 0;  // compressor_page_count * page size.
    std::uint64_t timestamp_ns = 0;      // CLOCK_MONOTONIC, converted to ns.

    // Available memory is defined exactly as
    // free_bytes + inactive_bytes + speculative_bytes.
    // Injected samples treat the three fields as disjoint inputs to this
    // sum; callers must not adjust the fields before classification.
    [[nodiscard]] std::uint64_t available_bytes() const noexcept;

    // available_bytes() / total_bytes, or 0 when total_bytes is 0.
    [[nodiscard]] double available_fraction() const noexcept;
};

// Samples host memory via host_statistics64(HOST_VM_INFO64) and
// sysctlbyname("hw.memsize"). Page counts are converted to bytes using
// host_page_size. The timestamp comes from clock_gettime(CLOCK_MONOTONIC).
// Never throws; host failures are reported as IoError.
[[nodiscard]] Result<MemorySample> sample_now() noexcept;

struct PressureConfig {
    std::uint64_t warning_available_bytes = 2ull << 30;   // below -> Warning
    std::uint64_t critical_available_bytes = 1ull << 30;  // below -> Critical
    std::uint32_t base_depth = 16;
    std::uint64_t base_inflight_bytes = 64ull << 20;
};

class PressureMonitor {
public:
    // Misordered thresholds are normalized by swapping them so that
    // critical <= warning always holds for the stored config:
    // effective critical = min(critical, warning) and
    // effective warning = max(critical, warning). config() returns the
    // normalized values.
    explicit PressureMonitor(PressureConfig cfg = {});

    // Pure classification:
    //   total_bytes == 0       -> Critical (unknown memory is treated
    //                              conservatively)
    //   available < critical   -> Critical
    //   available < warning    -> Warning
    //   otherwise              -> Normal
    // available is MemorySample::available_bytes().
    [[nodiscard]] PressureLevel classify(const MemorySample& sample) const noexcept;

    // sample_now() followed by classify().
    [[nodiscard]] Result<PressureLevel> level_now() const noexcept;

    [[nodiscard]] const PressureConfig& config() const noexcept { return cfg_; }

private:
    PressureConfig cfg_;
};

struct PaceDecision {
    PressureLevel level = PressureLevel::Normal;
    std::uint32_t pager_depth = 0;              // Effective depth to use now.
    std::uint64_t max_inflight_bytes = 0;       // Effective in-flight cap now.
    bool prefetch_enabled = true;
};

class Governor {
public:
    // Threshold normalization matches PressureMonitor. A zero base_depth
    // is treated as the default 16 and a zero base_inflight_bytes as the
    // default 64 MiB when deciding.
    explicit Governor(PressureConfig cfg = {});

    // Pure and deterministic: classify the sample, then apply the
    // level-to-decision map below.
    [[nodiscard]] PaceDecision decide(const MemorySample& sample) const noexcept;

    // Pinned scaling rule, relative to the effective bases:
    //   Normal:   depth = base_depth,
    //             inflight = base_inflight_bytes, prefetch = true
    //   Warning:  depth = max(1, base_depth / 2),
    //             inflight = max(1, base_inflight_bytes / 2), prefetch = true
    //   Critical: depth = max(1, base_depth / 4),
    //             inflight = min(base_inflight_bytes,
    //                            max(1 MiB, base_inflight_bytes / 4)),
    //             prefetch = false
    // The Critical in-flight result is therefore at least 1 MiB when the
    // base is at least 1 MiB, and never above the base itself.
    [[nodiscard]] PaceDecision decide(PressureLevel level) const noexcept;

    [[nodiscard]] const PressureConfig& config() const noexcept { return cfg_; }

private:
    PressureConfig cfg_;
};

// Best-effort process-wide disk I/O policy for the current process:
// Normal -> IOPOL_PASSIVE, Warning/Critical -> IOPOL_THROTTLE, applied via
// setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, policy). This is a
// process-wide hint, not a per-pager setting. Returns IoError when the
// system call fails; never throws.
[[nodiscard]] Status set_io_policy(PressureLevel level) noexcept;

// QoS class to hand to a pager/work queue: QOS_CLASS_UTILITY for
// Normal and Warning, QOS_CLASS_BACKGROUND for Critical. Returned as int
// because qos_class_t is an unsigned enum type.
[[nodiscard]] int qos_for_pager(PressureLevel level) noexcept;

// One flat JSON object on a single line, keys in this stable order:
// total_bytes, free_bytes, active_bytes, inactive_bytes,
// speculative_bytes, wired_bytes, compressed_bytes, available_bytes,
// available_fraction, level, timestamp_ns. Integer values are emitted as
// integers, available_fraction with fixed 6 decimals, and level as the
// pressure_level_name string.
[[nodiscard]] std::string sample_to_json(const MemorySample& sample, PressureLevel level);

}  // namespace m1engine
