#pragma once

#include <cstdint>
#include <string_view>

namespace m1engine {

enum class LogLevel : std::uint8_t { Debug, Info, Warn, Error };

[[nodiscard]] std::string_view log_level_name(LogLevel level) noexcept;

// Writes one line to stderr, prefixed with the level name.
void log(LogLevel level, std::string_view message);

}  // namespace m1engine
