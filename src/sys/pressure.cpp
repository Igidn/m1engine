#include "m1engine/sys/pressure.hpp"

#include <sys/qos.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <cstdio>

#include <mach/host_info.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>

namespace m1engine {
namespace {

constexpr std::uint64_t kDefaultBaseInflightBytes = 64ull << 20;
constexpr std::uint32_t kDefaultBaseDepth = 16;
constexpr std::uint64_t kMinCriticalInflightBytes = 1ull << 20;

PressureConfig normalized(PressureConfig cfg) {
    if (cfg.critical_available_bytes > cfg.warning_available_bytes) {
        std::swap(cfg.critical_available_bytes, cfg.warning_available_bytes);
    }
    return cfg;
}

std::uint32_t effective_base_depth(const PressureConfig& cfg) noexcept {
    return cfg.base_depth == 0 ? kDefaultBaseDepth : cfg.base_depth;
}

std::uint64_t effective_base_inflight(const PressureConfig& cfg) noexcept {
    return cfg.base_inflight_bytes == 0 ? kDefaultBaseInflightBytes
                                        : cfg.base_inflight_bytes;
}

std::uint64_t now_ns() noexcept {
    timespec ts{};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull +
           static_cast<std::uint64_t>(ts.tv_nsec);
}

}  // namespace

const char* pressure_level_name(PressureLevel level) noexcept {
    switch (level) {
        case PressureLevel::Normal:
            return "normal";
        case PressureLevel::Warning:
            return "warning";
        case PressureLevel::Critical:
            return "critical";
    }
    return "normal";
}

std::uint64_t MemorySample::available_bytes() const noexcept {
    return free_bytes + inactive_bytes + speculative_bytes;
}

double MemorySample::available_fraction() const noexcept {
    if (total_bytes == 0) {
        return 0.0;
    }
    return static_cast<double>(available_bytes()) /
           static_cast<double>(total_bytes);
}

Result<MemorySample> sample_now() noexcept {
    std::uint64_t total = 0;
    std::size_t total_size = sizeof(total);
    if (::sysctlbyname("hw.memsize", &total, &total_size, nullptr, 0) != 0) {
        return Result<MemorySample>::error(StatusCode::IoError,
                                            "sysctlbyname hw.memsize failed");
    }

    vm_size_t page_size = 0;
    if (::host_page_size(::mach_host_self(), &page_size) != KERN_SUCCESS ||
        page_size == 0) {
        return Result<MemorySample>::error(StatusCode::IoError,
                                            "host_page_size failed");
    }

    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (::host_statistics64(::mach_host_self(), HOST_VM_INFO64,
                            reinterpret_cast<host_info_t>(&stats),
                            &count) != KERN_SUCCESS) {
        return Result<MemorySample>::error(StatusCode::IoError,
                                            "host_statistics64 failed");
    }

    const std::uint64_t ps = static_cast<std::uint64_t>(page_size);
    MemorySample sample;
    sample.total_bytes = total;
    sample.free_bytes = static_cast<std::uint64_t>(stats.free_count) * ps;
    sample.active_bytes = static_cast<std::uint64_t>(stats.active_count) * ps;
    sample.inactive_bytes =
        static_cast<std::uint64_t>(stats.inactive_count) * ps;
    sample.speculative_bytes =
        static_cast<std::uint64_t>(stats.speculative_count) * ps;
    sample.wired_bytes = static_cast<std::uint64_t>(stats.wire_count) * ps;
    sample.compressed_bytes =
        static_cast<std::uint64_t>(stats.compressor_page_count) * ps;
    sample.timestamp_ns = now_ns();
    return Result<MemorySample>::ok(sample);
}

PressureMonitor::PressureMonitor(PressureConfig cfg) : cfg_(normalized(cfg)) {}

PressureLevel PressureMonitor::classify(const MemorySample& sample) const noexcept {
    if (sample.total_bytes == 0) {
        return PressureLevel::Critical;
    }
    const std::uint64_t available = sample.available_bytes();
    if (available < cfg_.critical_available_bytes) {
        return PressureLevel::Critical;
    }
    if (available < cfg_.warning_available_bytes) {
        return PressureLevel::Warning;
    }
    return PressureLevel::Normal;
}

Result<PressureLevel> PressureMonitor::level_now() const noexcept {
    Result<MemorySample> sample = sample_now();
    if (!sample.is_ok()) {
        return Result<PressureLevel>::error(sample.status());
    }
    return Result<PressureLevel>::ok(classify(sample.value()));
}

Governor::Governor(PressureConfig cfg) : cfg_(normalized(cfg)) {}

PaceDecision Governor::decide(PressureLevel level) const noexcept {
    const std::uint32_t base_depth = effective_base_depth(cfg_);
    const std::uint64_t base_inflight = effective_base_inflight(cfg_);
    PaceDecision decision;
    decision.level = level;
    switch (level) {
        case PressureLevel::Normal:
            decision.pager_depth = base_depth;
            decision.max_inflight_bytes = base_inflight;
            decision.prefetch_enabled = true;
            break;
        case PressureLevel::Warning:
            decision.pager_depth = std::max<std::uint32_t>(1, base_depth / 2);
            decision.max_inflight_bytes =
                std::max<std::uint64_t>(1, base_inflight / 2);
            decision.max_inflight_bytes =
                std::min(decision.max_inflight_bytes, base_inflight);
            decision.prefetch_enabled = true;
            break;
        case PressureLevel::Critical:
            decision.pager_depth = std::max<std::uint32_t>(1, base_depth / 4);
            decision.max_inflight_bytes = std::min(
                base_inflight,
                std::max(kMinCriticalInflightBytes, base_inflight / 4));
            decision.prefetch_enabled = false;
            break;
    }
    return decision;
}

PaceDecision Governor::decide(const MemorySample& sample) const noexcept {
    const PressureMonitor monitor(cfg_);
    return decide(monitor.classify(sample));
}

Status set_io_policy(PressureLevel level) noexcept {
    const int policy = (level == PressureLevel::Normal) ? IOPOL_PASSIVE : IOPOL_THROTTLE;
    if (::setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, policy) != 0) {
        return Status::error(StatusCode::IoError, "setiopolicy_np failed");
    }
    return Status::ok();
}

int qos_for_pager(PressureLevel level) noexcept {
    if (level == PressureLevel::Critical) {
        return static_cast<int>(QOS_CLASS_BACKGROUND);
    }
    return static_cast<int>(QOS_CLASS_UTILITY);
}

std::string sample_to_json(const MemorySample& sample, PressureLevel level) {
    std::array<char, 64> fraction{};
    const int written = std::snprintf(fraction.data(), fraction.size(), "%.6f",
                                      sample.available_fraction());
    std::string fraction_str = written > 0 ? fraction.data() : "0.000000";
    const std::uint64_t available = sample.available_bytes();

    char buffer[1024];
    const int n = std::snprintf(
        buffer, sizeof(buffer),
        "{\"total_bytes\":%llu,\"free_bytes\":%llu,\"active_bytes\":%llu,"
        "\"inactive_bytes\":%llu,\"speculative_bytes\":%llu,\"wired_bytes\":%llu,"
        "\"compressed_bytes\":%llu,\"available_bytes\":%llu,"
        "\"available_fraction\":%s,\"level\":\"%s\",\"timestamp_ns\":%llu}",
        static_cast<unsigned long long>(sample.total_bytes),
        static_cast<unsigned long long>(sample.free_bytes),
        static_cast<unsigned long long>(sample.active_bytes),
        static_cast<unsigned long long>(sample.inactive_bytes),
        static_cast<unsigned long long>(sample.speculative_bytes),
        static_cast<unsigned long long>(sample.wired_bytes),
        static_cast<unsigned long long>(sample.compressed_bytes),
        static_cast<unsigned long long>(available), fraction_str.c_str(),
        pressure_level_name(level),
        static_cast<unsigned long long>(sample.timestamp_ns));
    if (n <= 0) {
        return std::string("{}");
    }
    const std::size_t len =
        std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(buffer) - 1);
    return std::string(buffer, len);
}

}  // namespace m1engine
