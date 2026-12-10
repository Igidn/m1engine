#pragma once

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>

namespace m1engine {

enum class StatusCode : std::uint8_t {
    Ok,
    InvalidArgument,
    NotFound,
    IoError,
    MetalError,
    OutOfMemory,
    Unsupported,
    Cancelled,
    Internal,
};

// Outcome of an operation that does not produce a value.
//
// `message` is a non-owning view: when a Status is built from
// non-static storage, the pointed-to text must outlive the Status.
// Prefer string literals, which have static storage duration.
struct Status {
    StatusCode code = StatusCode::Ok;
    std::string_view message{};

    explicit operator bool() const noexcept { return code == StatusCode::Ok; }

    [[nodiscard]] bool is_ok() const noexcept { return code == StatusCode::Ok; }

    [[nodiscard]] static Status ok() noexcept { return Status{StatusCode::Ok, {}}; }

    [[nodiscard]] static Status error(StatusCode error_code,
                                      std::string_view error_message) noexcept {
        return Status{error_code, error_message};
    }
};

// A value paired with a Status: either Ok(value) or an error Status.
//
// Misuse is not silent undefined behaviour: calling value() (or
// operator* / operator->) on an error Result aborts the process.
// No exceptions are thrown across this API.
template <typename T>
class Result {
public:
    Result() : status_(Status::error(StatusCode::Internal, "empty Result")) {}

    // An Ok status has no value to carry, so it becomes an Internal
    // error; an error status is preserved as-is.
    Result(const Status& status) : status_(status) {  // NOLINT: error propagation
        if (status_.is_ok()) {
            status_ = Status::error(StatusCode::Internal, "empty Result");
        }
    }

    [[nodiscard]] static Result ok(T value) {
        Result result;
        result.value_.emplace(std::move(value));
        result.status_ = Status::ok();
        return result;
    }

    [[nodiscard]] static Result error(Status status) {
        Result result;
        result.status_ = status.is_ok()
                              ? Status::error(StatusCode::Internal, "empty Result")
                              : status;
        return result;
    }

    [[nodiscard]] static Result error(StatusCode code, std::string_view message) {
        return error(Status::error(code, message));
    }

    explicit operator bool() const noexcept { return has_value(); }

    [[nodiscard]] bool has_value() const noexcept {
        return value_.has_value() && status_.is_ok();
    }

    [[nodiscard]] bool is_ok() const noexcept { return has_value(); }

    T& value() & {
        ensure_has_value();
        return *value_;
    }

    const T& value() const& {
        ensure_has_value();
        return *value_;
    }

    T&& value() && {
        ensure_has_value();
        return std::move(*value_);
    }

    T& operator*() & { return value(); }
    const T& operator*() const& { return value(); }
    T* operator->() { return &value(); }
    const T* operator->() const { return &value(); }

    [[nodiscard]] const Status& status() const noexcept { return status_; }
    [[nodiscard]] const Status& error() const noexcept { return status_; }

private:
    void ensure_has_value() const noexcept {
        if (!has_value()) {
            std::abort();
        }
    }

    std::optional<T> value_{};
    Status status_ = Status::ok();
};

template <>
class Result<void> {
public:
    Result() = default;

    Result(const Status& status) : status_(status) {}  // NOLINT: error propagation

    [[nodiscard]] static Result ok() noexcept { return Result{}; }

    [[nodiscard]] static Result error(Status status) { return Result{status}; }

    [[nodiscard]] static Result error(StatusCode code, std::string_view message) {
        return error(Status::error(code, message));
    }

    explicit operator bool() const noexcept { return is_ok(); }

    [[nodiscard]] bool has_value() const noexcept { return is_ok(); }
    [[nodiscard]] bool is_ok() const noexcept { return status_.is_ok(); }

    void value() const {
        if (!is_ok()) {
            std::abort();
        }
    }

    [[nodiscard]] const Status& status() const noexcept { return status_; }
    [[nodiscard]] const Status& error() const noexcept { return status_; }

private:
    Status status_ = Status::ok();
};

}  // namespace m1engine
