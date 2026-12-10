#include "m1engine/core/log.hpp"

#include <cstdio>
#include <mutex>

namespace m1engine {
namespace {

std::mutex& log_mutex() {
    static std::mutex mutex;
    return mutex;
}

}  // namespace

std::string_view log_level_name(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::Debug:
            return "DEBUG";
        case LogLevel::Info:
            return "INFO";
        case LogLevel::Warn:
            return "WARN";
        case LogLevel::Error:
            return "ERROR";
    }
    return "UNKNOWN";
}

void log(LogLevel level, std::string_view message) {
    const std::string_view name = log_level_name(level);
    const std::lock_guard<std::mutex> lock(log_mutex());
    std::fprintf(stderr, "[%.*s] ", static_cast<int>(name.size()), name.data());
    if (!message.empty()) {
        std::fwrite(message.data(), 1, message.size(), stderr);
    }
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

}  // namespace m1engine
