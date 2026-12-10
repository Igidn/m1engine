#include "m1engine/core/config.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

namespace m1engine {
namespace {

std::string_view trim(std::string_view text) noexcept {
    const auto ws = [](char ch) noexcept { return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n'; };
    while (!text.empty() && ws(text.front())) text.remove_prefix(1);
    while (!text.empty() && ws(text.back())) text.remove_suffix(1);
    return text;
}

bool parse_u64(std::string_view text, std::uint64_t& out) noexcept {
    if (text.empty()) return false;
    for (const char ch : text) if (ch < '0' || ch > '9') return false;
    const char* const first = text.data();
    const char* const last = text.data() + text.size();
    const auto parsed = std::from_chars(first, last, out);
    return parsed.ec == std::errc{} && parsed.ptr == last;
}

bool parse_u32(std::string_view text, std::uint32_t& out) noexcept {
    std::uint64_t value = 0;
    if (!parse_u64(text, value) || value > std::numeric_limits<std::uint32_t>::max()) return false;
    out = static_cast<std::uint32_t>(value);
    return true;
}

char lower_ascii(char ch) noexcept { return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch; }

bool equals_ignore_case(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) if (lower_ascii(a[i]) != lower_ascii(b[i])) return false;
    return true;
}

bool parse_bool(std::string_view text, bool& out) noexcept {
    if (equals_ignore_case(text, "true") || text == "1") { out = true; return true; }
    if (equals_ignore_case(text, "false") || text == "0") { out = false; return true; }
    return false;
}

Result<RunConfig> fail(StatusCode code, std::string_view message) {
    return Result<RunConfig>::error(Status::error(code, message));
}

}  // namespace

BundlePaths make_bundle_paths(const std::filesystem::path& bundle_dir) {
    return BundlePaths{
        .core_resident = bundle_dir / "core_resident.bin",
        .experts = bundle_dir / "experts_4k.bin",
        .expert_index = bundle_dir / "expert_index.bin",
        .ple = bundle_dir / "engram_ple.bin",
        .kv_swap = bundle_dir / "kv_nvme.swap",
    };
}

Result<RunConfig> load_config(const std::filesystem::path& path) {
    RunConfig config;
    if (path.empty()) return Result<RunConfig>::ok(config);

    std::error_code ec;
    if (ec || !std::filesystem::exists(path, ec)) {
        return fail(StatusCode::NotFound, "config file not found");
    }
    std::ifstream input(path);
    if (!input) return fail(StatusCode::IoError, "failed to open config file");

    std::string line;
    while (std::getline(input, line)) {
        const std::string_view view = trim(line);
        if (view.empty() || view.front() == '#') continue;
        const std::size_t eq = view.find('=');
        if (eq == std::string_view::npos) return fail(StatusCode::InvalidArgument, "invalid config line");
        const std::string_view key = trim(view.substr(0, eq));
        const std::string_view value = trim(view.substr(eq + 1));
        if (key.empty() || value.empty()) return fail(StatusCode::InvalidArgument, "invalid config line");

        bool ok = true;
        if (key == "bundle_dir") config.bundle_dir = std::filesystem::path(std::string(value));
        else if (key == "context_tokens") ok = parse_u32(value, config.context_tokens);
        else if (key == "max_batch") ok = parse_u32(value, config.max_batch);
        else if (key == "pager_depth") ok = parse_u32(value, config.pager_depth);
        else if (key == "pager_inflight") ok = parse_u64(value, config.pager_inflight);
        else if (key == "arena_bytes") ok = parse_u64(value, config.arena_bytes);
        else if (key == "enable_mtp") ok = parse_bool(value, config.enable_mtp);
        else if (key == "enable_prefetch") ok = parse_bool(value, config.enable_prefetch);
        else if (key == "enable_kv_swap") ok = parse_bool(value, config.enable_kv_swap);
        else return fail(StatusCode::InvalidArgument, "unknown config key");
        if (!ok) return fail(StatusCode::InvalidArgument, "malformed config value");
    }
    if (input.bad()) return fail(StatusCode::IoError, "failed to read config file");
    return Result<RunConfig>::ok(config);
}

}  // namespace m1engine
