#include "m1engine/io/pager.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include <pthread/qos.h>
#include <sys/resource.h>
#include <unistd.h>

namespace m1engine {

namespace {

constexpr std::uint64_t kAlign = 4096;

bool valid_policy(IOPolicy policy) noexcept {
    return policy == IOPolicy::Normal || policy == IOPolicy::Throttled ||
           policy == IOPolicy::Background;
}

void apply_disk_policy(IOPolicy policy) noexcept {
    const int value =
        (policy == IOPolicy::Normal) ? IOPOL_PASSIVE : IOPOL_THROTTLE;
    (void)::setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, value);
}

}  // namespace

struct Pager::Impl {
    explicit Impl(PagerConfig cfg) : config(cfg) {}
    ~Impl() { stop_and_join(); }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    Status start() {
        const std::uint32_t count = std::min<std::uint32_t>(config.depth, 4);
        try {
            workers.reserve(count);
            for (std::uint32_t i = 0; i < count; ++i) {
                workers.emplace_back([this] { worker_loop(); });
            }
        } catch (const std::bad_alloc&) {
            stop_and_join();
            return Status::error(StatusCode::OutOfMemory, "out of memory");
        } catch (...) {
            stop_and_join();
            return Status::error(StatusCode::Internal, "failed to start pager workers");
        }
        return Status::ok();
    }

    void stop_and_join() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work_cv.notify_all();
        done_cv.notify_all();
        space_cv.notify_all();
        for (auto& worker : workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        workers.clear();
    }

    void worker_loop() noexcept {
        const qos_class_t qos_class = (config.policy == IOPolicy::Background)
                                          ? QOS_CLASS_BACKGROUND
                                          : QOS_CLASS_UTILITY;
        (void)::pthread_set_qos_class_self_np(qos_class, 0);

        for (;;) {
            ReadOp op;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [this] { return stopping || !queue.empty(); });
                if (stopping) {
                    return;
                }
                if (queue.empty()) {
                    continue;
                }
                op = queue.front();
                queue.pop_front();
            }

            ReadResult result;
            result.tag = op.tag;
            result.status = do_read(op, result.bytes);

            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stats.in_flight > 0) {
                    --stats.in_flight;
                }
                stats.in_flight_bytes =
                    (op.bytes <= stats.in_flight_bytes)
                        ? (stats.in_flight_bytes - op.bytes)
                        : 0;
                ++stats.completed;
                if (!result.status.is_ok()) {
                    ++stats.failed;
                }
                stats.bytes_out += result.bytes;
                try {
                    completed.push_back(result);
                } catch (...) {
                    // Accounting above still holds; only the stored
                    // result is lost, and only under memory exhaustion.
                }
            }
            space_cv.notify_all();
            done_cv.notify_all();
        }
    }

    // Reads exactly op.bytes unless EOF or an error intervenes.
    // Returns the outcome; `read_bytes` receives the byte count
    // actually transferred, including any partial progress.
    static Status do_read(const ReadOp& op, std::uint32_t& read_bytes) noexcept {
        read_bytes = 0;
        char* const base = static_cast<char*>(op.dst);
        while (read_bytes < op.bytes) {
            const std::uint32_t remaining = op.bytes - read_bytes;
            const off_t offset =
                static_cast<off_t>(op.offset + read_bytes);
            const ssize_t n = ::pread(op.fd, base + read_bytes, remaining, offset);
            if (n > 0) {
                read_bytes += static_cast<std::uint32_t>(n);
                continue;
            }
            if (n == 0) {
                return Status::error(StatusCode::IoError,
                                     "short read at end of file");
            }
            const int err = errno;
            if (err == EINTR) {
                continue;
            }
            return Status::error(StatusCode::IoError, "pread failed");
        }
        return Status::ok();
    }

    PagerConfig config;
    std::vector<std::thread> workers;

    mutable std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::condition_variable space_cv;

    std::deque<ReadOp> queue;
    std::deque<ReadResult> completed;
    PagerStats stats;
    bool stopping = false;
};

Pager::Pager(PagerConfig config) : impl_(std::make_unique<Impl>(config)) {}

Pager::~Pager() = default;

Result<std::unique_ptr<Pager>> Pager::create(PagerConfig config) {
    if (config.depth == 0 || config.max_inflight_bytes == 0 ||
        (config.max_inflight_bytes % kAlign) != 0 || !valid_policy(config.policy)) {
        return Result<std::unique_ptr<Pager>>::error(
            StatusCode::InvalidArgument, "invalid pager config");
    }
    apply_disk_policy(config.policy);
    try {
        auto pager = std::unique_ptr<Pager>(new Pager(config));
        const Status started = pager->impl_->start();
        if (!started.is_ok()) {
            return Result<std::unique_ptr<Pager>>::error(started);
        }
        return Result<std::unique_ptr<Pager>>::ok(std::move(pager));
    } catch (const std::bad_alloc&) {
        return Result<std::unique_ptr<Pager>>::error(StatusCode::OutOfMemory,
                                                     "out of memory");
    } catch (...) {
        return Result<std::unique_ptr<Pager>>::error(StatusCode::Internal,
                                                     "failed to create pager");
    }
}

Result<File> Pager::open(std::string_view path) { return File::open_nocache(path); }

Status Pager::submit(std::span<const ReadOp> ops) {
    if (ops.empty()) {
        return Status::ok();
    }
    if (!impl_) {
        return Status::error(StatusCode::Internal, "pager is not initialized");
    }

    for (const ReadOp& op : ops) {
        const bool invalid =
            op.fd < 0 || op.bytes == 0 || (op.bytes % kAlign) != 0 ||
            (op.offset % kAlign) != 0 || op.dst == nullptr ||
            (reinterpret_cast<std::uintptr_t>(op.dst) % kAlign) != 0 ||
            (static_cast<std::uint64_t>(op.bytes) >
             impl_->config.max_inflight_bytes);
        if (invalid) {
            return Status::error(StatusCode::InvalidArgument,
                                 "invalid read operation");
        }
    }

    try {
        std::vector<ReadOp> sorted(ops.begin(), ops.end());
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const ReadOp& a, const ReadOp& b) {
                             if (a.fd != b.fd) {
                                 return a.fd < b.fd;
                             }
                             return a.offset < b.offset;
                         });

        Impl& impl = *impl_;
        for (const ReadOp& op : sorted) {
            std::unique_lock<std::mutex> lock(impl.mutex);
            impl.space_cv.wait(lock, [&impl, &op] {
                return impl.stopping ||
                       (impl.stats.in_flight < impl.config.depth &&
                        static_cast<std::uint64_t>(op.bytes) <=
                            impl.config.max_inflight_bytes -
                                impl.stats.in_flight_bytes);
            });
            if (impl.stopping) {
                return Status::error(StatusCode::Cancelled,
                                     "pager is stopping");
            }
            impl.queue.push_back(op);
            ++impl.stats.submitted;
            impl.stats.bytes_in += op.bytes;
            ++impl.stats.in_flight;
            impl.stats.in_flight_bytes += op.bytes;
            if (impl.stats.in_flight > impl.stats.peak_depth) {
                impl.stats.peak_depth = impl.stats.in_flight;
            }
            lock.unlock();
            impl.work_cv.notify_one();
        }
        return Status::ok();
    } catch (const std::bad_alloc&) {
        return Status::error(StatusCode::OutOfMemory, "out of memory");
    } catch (...) {
        return Status::error(StatusCode::Internal, "failed to submit reads");
    }
}

Result<std::span<ReadResult>> Pager::wait(std::span<ReadResult> out,
                                          std::uint32_t timeout_ms) {
    if (out.empty()) {
        return Result<std::span<ReadResult>>::ok(out);
    }
    if (!impl_) {
        return Result<std::span<ReadResult>>::error(StatusCode::Internal,
                                                    "pager is not initialized");
    }
    Impl& impl = *impl_;
    std::unique_lock<std::mutex> lock(impl.mutex);
    if (impl.completed.empty() && !impl.stopping && timeout_ms > 0) {
        impl.done_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                              [&impl] {
                                  return impl.stopping || !impl.completed.empty();
                              });
    }
    const std::size_t count =
        std::min<std::size_t>(out.size(), impl.completed.size());
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = impl.completed.front();
        impl.completed.pop_front();
    }
    return Result<std::span<ReadResult>>::ok(out.subspan(0, count));
}

Status Pager::drain() {
    if (!impl_) {
        return Status::error(StatusCode::Internal, "pager is not initialized");
    }
    Impl& impl = *impl_;
    std::unique_lock<std::mutex> lock(impl.mutex);
    impl.done_cv.wait(lock, [&impl] {
        return impl.stopping || impl.stats.in_flight == 0;
    });
    if (impl.stopping) {
        return Status::error(StatusCode::Cancelled, "pager is stopping");
    }
    return Status::ok();
}

PagerStats Pager::stats() const {
    if (!impl_) {
        return PagerStats{};
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats;
}

}  // namespace m1engine
