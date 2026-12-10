#include "m1engine/io/file.hpp"

#include <cerrno>
#include <string>

#include <fcntl.h>
#include <unistd.h>

namespace m1engine {

namespace {

Status status_for_errno(int err) noexcept {
    if (err == ENOENT || err == ENOTDIR) {
        return Status::error(StatusCode::NotFound, "file not found");
    }
    return Status::error(StatusCode::IoError, "failed to open file");
}

}  // namespace

File::~File() { (void)close(); }

Status File::close() noexcept {
    if (fd_ < 0) {
        return Status::ok();
    }
    const int closing = fd_;
    fd_ = -1;
    if (::close(closing) != 0) {
        return Status::error(StatusCode::IoError, "failed to close file");
    }
    return Status::ok();
}

Result<File> File::open_nocache(std::string_view path) {
    if (path.empty() || path.find('\0') != std::string_view::npos) {
        return Result<File>::error(StatusCode::InvalidArgument, "invalid file path");
    }
    try {
        const std::string owned(path);
        const int fd = ::open(owned.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return Result<File>::error(status_for_errno(errno));
        }
        if (::fcntl(fd, F_NOCACHE, 1) != 0) {
            const int err = errno;
            (void)::close(fd);
            return Result<File>::error(status_for_errno(err));
        }
        return Result<File>::ok(File(fd));
    } catch (...) {
        return Result<File>::error(StatusCode::OutOfMemory, "out of memory");
    }
}

Result<File> open_nocache(std::string_view path) { return File::open_nocache(path); }

}  // namespace m1engine
