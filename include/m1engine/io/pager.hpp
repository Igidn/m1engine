#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "m1engine/core/status.hpp"
#include "m1engine/io/file.hpp"

namespace m1engine {

enum class IOPolicy : std::uint8_t { Normal, Throttled, Background };

struct PagerConfig {
    std::uint32_t depth = 16;
    std::uint64_t max_inflight_bytes = 64ull << 20;
    IOPolicy policy = IOPolicy::Throttled;
};

// One aligned read. `offset` and `dst` must be 4 KiB-aligned and
// `bytes` must be a nonzero multiple of 4 KiB; `submit` validates
// every field of every operation before accepting any of them.
struct ReadOp {
    int fd = -1;
    std::uint64_t offset = 0;
    std::uint32_t bytes = 0;
    void* dst = nullptr;
    std::uint64_t tag = 0;
};

struct ReadResult {
    std::uint64_t tag = 0;
    Status status;
    std::uint32_t bytes = 0;  // bytes actually read into dst
};

struct PagerStats {
    std::uint64_t submitted = 0;
    std::uint64_t completed = 0;
    std::uint64_t failed = 0;
    std::uint64_t bytes_in = 0;
    std::uint64_t bytes_out = 0;
    std::uint32_t in_flight = 0;
    std::uint64_t in_flight_bytes = 0;
    std::uint32_t peak_depth = 0;
};

// Bounded-depth asynchronous reader over pread.
//
// A fixed pool of worker threads (at most four, fewer for small
// depths) pulls operations from a bounded FIFO queue and issues
// aligned reads. `submit` sorts each batch by (fd, offset) before
// dispatch, with a stable sort so operations with equal keys keep
// their relative submission order. The number of queued-plus-running
// operations never exceeds `depth`, and their combined byte count
// never exceeds `max_inflight_bytes`: a batch larger than either cap
// is accepted in waves, with `submit` blocking on a condition
// variable until running operations free space. Results collect in
// an internal deque; retrieve them with `wait`, which may return
// fewer than were submitted, so callers loop.
//
// Worker threads run at utility QoS, or background QoS under the
// Background policy (see `create`). Reading continues after a failed
// operation; a short read at end of file completes that single
// operation with IoError and the partial byte count.
class Pager {
public:
    // Validates the config, applies the process-wide disk IO policy
    // for it, and starts the worker pool. `depth` is the maximum
    // number of queued-plus-running operations and must be nonzero;
    // `max_inflight_bytes` must be nonzero and a multiple of 4 KiB.
    // Worker count is min(depth, 4).
    //
    // The disk IO policy is process-wide: it affects every thread in
    // the process, not only this pager's workers. Normal maps to the
    // passive disk policy; Throttled and Background map to the
    // throttled disk policy, with Background additionally lowering
    // worker QoS. A failure to apply the policy is not fatal.
    [[nodiscard]] static Result<std::unique_ptr<Pager>> create(PagerConfig config);

    // Opens `path` read-only with data caching disabled on the
    // descriptor; delegates to File::open_nocache.
    [[nodiscard]] Result<File> open(std::string_view path);

    // Validates and enqueues a batch. Validation is atomic: if any
    // operation is invalid (negative fd, zero or non-multiple-of-4KiB
    // `bytes`, unaligned `offset` or `dst`, null `dst`, or a single
    // operation larger than `max_inflight_bytes`, which could never
    // fit under the cap), the whole call returns InvalidArgument and
    // submits nothing. An empty span is an Ok no-op. Batches larger
    // than the caps are processed in waves as described above; this
    // method never needs the caller to invoke `wait` to make
    // progress. Operations are sorted by (fd, offset) ascending
    // before dispatch. No exceptions escape this API.
    Status submit(std::span<const ReadOp> ops);

    // Copies up to `out.size()` completed results into `out` and
    // returns the filled subspan. If no result is pending, blocks up
    // to `timeout_ms` waiting for one; `timeout_ms == 0` polls
    // without blocking. Timing out with no results returns an empty
    // span with Ok, not an error. An empty `out` returns an empty
    // span with Ok immediately.
    Result<std::span<ReadResult>> wait(std::span<ReadResult> out, std::uint32_t timeout_ms);

    // Blocks until every submitted operation has completed. Results
    // remain retrievable via `wait` afterwards, and the pager stays
    // usable for further submissions. Idempotent.
    Status drain();

    // Snapshot of cumulative and current counters. `submitted`,
    // `completed`, and `bytes_in` count accepted operations;
    // `failed` counts operations that completed with an error status;
    // `bytes_out` sums bytes actually read, including partial reads
    // of failed operations; `peak_depth` is the largest observed
    // in-flight operation count. Safe to call from any thread.
    [[nodiscard]] PagerStats stats() const;

    // Stops the worker pool. A worker finishes the operation it is
    // currently running, then exits; operations still queued are
    // abandoned, since no observer remains once destruction begins.
    // Joins every worker cleanly. The pager must not be used
    // concurrently with its own destruction.
    ~Pager();

    Pager(const Pager&) = delete;
    Pager& operator=(const Pager&) = delete;
    Pager(Pager&&) = delete;
    Pager& operator=(Pager&&) = delete;

private:
    struct Impl;
    explicit Pager(PagerConfig config);
    std::unique_ptr<Impl> impl_;
};

}  // namespace m1engine
