#pragma once

#include <cstdint>
#include <string_view>

#include "m1engine/core/status.hpp"

namespace m1engine {

// Move-only RAII wrapper around a read-only file descriptor opened
// with data caching disabled for that descriptor. A default-constructed
// or moved-from File holds fd -1 and is falsy.
class File {
public:
    File() noexcept = default;
    explicit File(int fd) noexcept : fd_(fd) {}

    ~File();

    File(const File&) = delete;
    File& operator=(const File&) = delete;

    File(File&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    File& operator=(File&& other) noexcept {
        if (this != &other) {
            (void)close();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    // Opens `path` read-only and disables data caching on the
    // descriptor. A missing path reports NotFound; other open failures
    // report IoError. An empty path, or a path containing an embedded
    // NUL, reports InvalidArgument.
    [[nodiscard]] static Result<File> open_nocache(std::string_view path);

    [[nodiscard]] int fd() const noexcept { return fd_; }

    [[nodiscard]] explicit operator bool() const noexcept { return fd_ >= 0; }

    // Closes the descriptor if one is held. Idempotent: closing an
    // already-closed or moved-from File returns Ok and does nothing.
    Status close() noexcept;

private:
    int fd_ = -1;
};

// Convenience forwarder to File::open_nocache.
[[nodiscard]] Result<File> open_nocache(std::string_view path);

}  // namespace m1engine
