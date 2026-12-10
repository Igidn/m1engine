#include <sys/qos.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "m1engine/sys/pressure.hpp"

using namespace m1engine;

namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", expression, file, line);
        ++g_failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

constexpr std::uint64_t kGiB = 1ull << 30;
constexpr std::uint64_t kMiB = 1ull << 20;

// Builds a sample whose available_bytes() equals `available` exactly, using
// free_bytes alone, on an 8 GiB machine.
MemorySample sample_with_available(std::uint64_t available) {
    MemorySample sample;
    sample.total_bytes = 8 * kGiB;
    sample.free_bytes = available;
    return sample;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

void test_level_names() {
    CHECK(std::string(pressure_level_name(PressureLevel::Normal)) == "normal");
    CHECK(std::string(pressure_level_name(PressureLevel::Warning)) == "warning");
    CHECK(std::string(pressure_level_name(PressureLevel::Critical)) == "critical");
}

void test_available_arithmetic() {
    MemorySample sample;
    sample.total_bytes = 8 * kGiB;
    sample.free_bytes = 1 * kGiB;
    sample.inactive_bytes = 512 * kMiB;
    sample.speculative_bytes = 256 * kMiB;
    sample.active_bytes = 2 * kGiB;
    sample.wired_bytes = 1 * kGiB;
    sample.compressed_bytes = 512 * kMiB;

    // available = free + inactive + speculative = 1GiB + 512MiB + 256MiB.
    CHECK(sample.available_bytes() == (1536ull + 256ull) * kMiB);
    const double expected = static_cast<double>((1536ull + 256ull) * kMiB) /
                            static_cast<double>(8 * kGiB);
    CHECK(std::fabs(sample.available_fraction() - expected) < 1e-12);

    const MemorySample zero;
    CHECK(zero.available_bytes() == 0);
    CHECK(zero.available_fraction() == 0.0);
}

void test_injected_determinism_and_boundaries() {
    const PressureMonitor monitor;
    const Governor governor;

    // Above warning (2 GiB): Normal, full base.
    {
        const PaceDecision d = governor.decide(sample_with_available(3 * kGiB));
        CHECK(d.level == PressureLevel::Normal);
        CHECK(d.pager_depth == 16);
        CHECK(d.max_inflight_bytes == 64 * kMiB);
        CHECK(d.prefetch_enabled);
    }
    // Between critical (1 GiB) and warning (2 GiB): Warning, halved.
    {
        const PaceDecision d =
            governor.decide(sample_with_available(1536ull * kMiB));
        CHECK(d.level == PressureLevel::Warning);
        CHECK(d.pager_depth == 8);
        CHECK(d.max_inflight_bytes == 32 * kMiB);
        CHECK(d.prefetch_enabled);
    }
    // Below critical: Critical, quartered, prefetch off.
    {
        const PaceDecision d =
            governor.decide(sample_with_available(512 * kMiB));
        CHECK(d.level == PressureLevel::Critical);
        CHECK(d.pager_depth == 4);
        CHECK(d.max_inflight_bytes == 16 * kMiB);
        CHECK(!d.prefetch_enabled);
    }

    // Boundaries under the strict "< threshold" rule.
    CHECK(monitor.classify(sample_with_available(2 * kGiB - 1)) ==
          PressureLevel::Warning);
    CHECK(monitor.classify(sample_with_available(2 * kGiB)) ==
          PressureLevel::Normal);
    CHECK(monitor.classify(sample_with_available(1 * kGiB - 1)) ==
          PressureLevel::Critical);
    CHECK(monitor.classify(sample_with_available(1 * kGiB)) ==
          PressureLevel::Warning);
    CHECK(governor.decide(sample_with_available(1 * kGiB)).level ==
          PressureLevel::Warning);
    CHECK(governor.decide(sample_with_available(2 * kGiB)).level ==
          PressureLevel::Normal);
}

void test_zero_sample_is_critical() {
    const MemorySample zero;
    const PressureMonitor monitor;
    const Governor governor;

    CHECK(monitor.classify(zero) == PressureLevel::Critical);
    const PaceDecision d = governor.decide(zero);
    CHECK(d.level == PressureLevel::Critical);
    CHECK(d.pager_depth == 4);
    CHECK(d.max_inflight_bytes == 16 * kMiB);
    CHECK(!d.prefetch_enabled);
}

void test_custom_config_scaling() {
    PressureConfig cfg;
    cfg.base_depth = 8;
    cfg.base_inflight_bytes = 32 * kMiB;
    const Governor governor(cfg);

    CHECK(governor.decide(PressureLevel::Normal).pager_depth == 8);
    CHECK(governor.decide(PressureLevel::Normal).max_inflight_bytes == 32 * kMiB);
    CHECK(governor.decide(PressureLevel::Warning).pager_depth == 4);
    CHECK(governor.decide(PressureLevel::Warning).max_inflight_bytes == 16 * kMiB);
    CHECK(governor.decide(PressureLevel::Critical).pager_depth == 2);
    CHECK(governor.decide(PressureLevel::Critical).max_inflight_bytes == 8 * kMiB);

    // Depth floor: base_depth = 1 stays 1 at every level.
    PressureConfig tiny_depth;
    tiny_depth.base_depth = 1;
    const Governor tiny_governor(tiny_depth);
    CHECK(tiny_governor.decide(PressureLevel::Warning).pager_depth == 1);
    CHECK(tiny_governor.decide(PressureLevel::Critical).pager_depth == 1);

    // Critical in-flight floor: base 2 MiB -> quarter is 512 KiB, floored to
    // 1 MiB (still within the base).
    PressureConfig small_inflight;
    small_inflight.base_inflight_bytes = 2 * kMiB;
    const Governor small_governor(small_inflight);
    CHECK(small_governor.decide(PressureLevel::Critical).max_inflight_bytes ==
          1 * kMiB);
    CHECK(small_governor.decide(PressureLevel::Warning).max_inflight_bytes ==
          1 * kMiB);

    // Base below the 1 MiB floor: result is capped at the base itself.
    PressureConfig sub_floor;
    sub_floor.base_inflight_bytes = 512 * 1024ull;
    const Governor sub_governor(sub_floor);
    CHECK(sub_governor.decide(PressureLevel::Critical).max_inflight_bytes ==
          512 * 1024ull);

    // Zero bases fall back to the defaults (depth 16, 64 MiB).
    PressureConfig zero_bases;
    zero_bases.base_depth = 0;
    zero_bases.base_inflight_bytes = 0;
    const Governor zero_governor(zero_bases);
    CHECK(zero_governor.decide(PressureLevel::Normal).pager_depth == 16);
    CHECK(zero_governor.decide(PressureLevel::Normal).max_inflight_bytes ==
          64 * kMiB);
    CHECK(zero_governor.decide(PressureLevel::Critical).pager_depth == 4);
}

void test_misordered_thresholds() {
    // Pinned behavior: thresholds are normalized by swapping, so effective
    // critical = min(given) = 2 GiB and effective warning = max(given) = 3 GiB.
    PressureConfig cfg;
    cfg.critical_available_bytes = 3 * kGiB;
    cfg.warning_available_bytes = 2 * kGiB;
    const PressureMonitor monitor(cfg);
    const Governor governor(cfg);

    CHECK(monitor.config().critical_available_bytes == 2 * kGiB);
    CHECK(monitor.config().warning_available_bytes == 3 * kGiB);
    CHECK(governor.config().critical_available_bytes == 2 * kGiB);
    CHECK(governor.config().warning_available_bytes == 3 * kGiB);

    CHECK(monitor.classify(sample_with_available(4 * kGiB)) ==
          PressureLevel::Normal);
    CHECK(monitor.classify(sample_with_available(2500ull * kMiB)) ==
          PressureLevel::Warning);
    CHECK(monitor.classify(sample_with_available(1536ull * kMiB)) ==
          PressureLevel::Critical);
}

void test_sample_to_json() {
    MemorySample sample;
    sample.total_bytes = 8 * kGiB;
    sample.free_bytes = 1 * kGiB;
    sample.active_bytes = 2 * kGiB;
    sample.inactive_bytes = 512 * kMiB;
    sample.speculative_bytes = 256 * kMiB;
    sample.wired_bytes = 1 * kGiB;
    sample.compressed_bytes = 512 * kMiB;
    sample.timestamp_ns = 123456789;

    const std::string json =
        sample_to_json(sample, PressureLevel::Warning);
    const std::string again =
        sample_to_json(sample, PressureLevel::Warning);
    CHECK(json == again);  // Stable key order and formatting.

    CHECK(contains(json, "\"total_bytes\":8589934592"));
    CHECK(contains(json, "\"free_bytes\":1073741824"));
    CHECK(contains(json, "\"active_bytes\":2147483648"));
    CHECK(contains(json, "\"inactive_bytes\":536870912"));
    CHECK(contains(json, "\"speculative_bytes\":268435456"));
    CHECK(contains(json, "\"wired_bytes\":1073741824"));
    CHECK(contains(json, "\"compressed_bytes\":536870912"));
    CHECK(contains(json, "\"available_bytes\":1879048192"));
    // 1879048192 / 8589934592 = 0.21875 exactly.
    CHECK(contains(json, "\"available_fraction\":0.218750"));
    CHECK(contains(json, "\"level\":\"warning\""));
    CHECK(contains(json, "\"timestamp_ns\":123456789"));
    CHECK(!json.empty() && json.front() == '{' && json.back() == '}');

    const MemorySample zero;
    const std::string zero_json =
        sample_to_json(zero, PressureLevel::Critical);
    CHECK(contains(zero_json, "\"available_fraction\":0.000000"));
    CHECK(contains(zero_json, "\"level\":\"critical\""));
}

void test_live_smoke() {
    const PressureMonitor monitor;
    const Governor governor;

    Result<MemorySample> sampled = sample_now();
    CHECK(sampled.is_ok());
    if (sampled.is_ok()) {
        const MemorySample& sample = sampled.value();
        CHECK(sample.total_bytes > 0);
        CHECK(sample.timestamp_ns > 0);
        const PressureLevel level = monitor.classify(sample);
        CHECK(level == PressureLevel::Normal || level == PressureLevel::Warning ||
              level == PressureLevel::Critical);
        const PaceDecision from_sample = governor.decide(sample);
        const PaceDecision from_level = governor.decide(level);
        CHECK(from_sample.level == from_level.level);
        CHECK(from_sample.pager_depth == from_level.pager_depth);
        CHECK(from_sample.max_inflight_bytes == from_level.max_inflight_bytes);
        CHECK(from_sample.prefetch_enabled == from_level.prefetch_enabled);
    }

    Result<PressureLevel> level = monitor.level_now();
    CHECK(level.is_ok());

    CHECK(qos_for_pager(PressureLevel::Normal) ==
          static_cast<int>(QOS_CLASS_UTILITY));
    CHECK(qos_for_pager(PressureLevel::Warning) ==
          static_cast<int>(QOS_CLASS_UTILITY));
    CHECK(qos_for_pager(PressureLevel::Critical) ==
          static_cast<int>(QOS_CLASS_BACKGROUND));

    // Process-scope I/O policy should succeed for the owning process.
    const Status normal = set_io_policy(PressureLevel::Normal);
    if (!normal.is_ok()) {
        std::fprintf(stderr, "set_io_policy(Normal) failed: %.*s\n",
                     static_cast<int>(normal.message.size()),
                     normal.message.data());
    }
    CHECK(normal.is_ok());
    const Status critical = set_io_policy(PressureLevel::Critical);
    if (!critical.is_ok()) {
        std::fprintf(stderr, "set_io_policy(Critical) failed: %.*s\n",
                     static_cast<int>(critical.message.size()),
                     critical.message.data());
    }
    CHECK(critical.is_ok());
}

}  // namespace

int main() {
    test_level_names();
    test_available_arithmetic();
    test_injected_determinism_and_boundaries();
    test_zero_sample_is_critical();
    test_custom_config_scaling();
    test_misordered_thresholds();
    test_sample_to_json();
    test_live_smoke();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_pressure: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_pressure: all checks passed\n");
    return 0;
}
