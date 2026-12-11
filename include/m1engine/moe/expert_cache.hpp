#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/io/manifest.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/mem/arena.hpp"

namespace m1engine {

class ExpertCache;

// Identifies one routed expert record in the bundle manifest.
struct ExpertKey {
    layer_id layer = 0;
    expert_id expert = 0;

    auto operator<=>(const ExpertKey&) const = default;
    bool operator==(const ExpertKey&) const = default;
};

// A borrowed view of one resident expert record.
//
// `quant` is the record's *gate slice* quant only -- the same meaning as
// `ExpertIndexEntry::quant` in the manifest (gate, up and down slices of
// one expert routinely carry different quants). Always dispatch the three
// slices on `gate_quant` / `up_quant` / `down_quant` and their byte
// counts; treating `quant` as the quant of the whole record is a bug.
// Within `bytes` the slices appear in gate, up, down order at
// `gate_offset` / `up_offset` / `down_offset`, followed by zero padding
// to a 4 KiB multiple. `bytes` is the padded record length and its data
// pointer is 4 KiB-aligned.
//
// The view borrows cache-owned arena storage: it is valid only while a
// matching ExpertLease is held (and the cache and arena are alive).
struct ExpertSlotView {
    ExpertKey key{};
    QuantType quant = QuantType::Unknown;  // GATE slice quant; see above
    QuantType gate_quant = QuantType::Unknown;  // == quant
    QuantType up_quant = QuantType::Unknown;
    QuantType down_quant = QuantType::Unknown;
    std::uint64_t gate_bytes = 0;
    std::uint64_t up_bytes = 0;
    std::uint64_t down_bytes = 0;
    std::uint64_t unpadded_bytes = 0;
    std::uint64_t gate_offset = 0;   // always 0
    std::uint64_t up_offset = 0;     // == gate_bytes
    std::uint64_t down_offset = 0;   // == gate_bytes + up_bytes
    std::uint64_t file_offset = 0;   // record offset in experts_4k.bin
    std::span<const std::byte> bytes;  // padded; 4 KiB-aligned data
};

// Move-only RAII handle owning one reference to a resident expert.
//
// While a lease is alive the entry's refcount is positive, so the entry
// is never evicted and `slot.bytes` stays stable. Destruction releases
// the reference if `release()` was not called explicitly; `release()` is
// idempotent, including on a moved-from lease. The ExpertCache (and the
// Arena and Pager it borrowed) must outlive every lease: releasing a
// lease after its cache was destroyed is undefined behaviour.
class ExpertLease {
public:
    ExpertSlotView slot{};

    ExpertLease() noexcept = default;
    ~ExpertLease();

    ExpertLease(const ExpertLease&) = delete;
    ExpertLease& operator=(const ExpertLease&) = delete;

    ExpertLease(ExpertLease&& other) noexcept;
    ExpertLease& operator=(ExpertLease&& other) noexcept;

    // Drops this lease's cache reference. Safe to call repeatedly and on
    // a moved-from lease. The (then dangling) view in `slot` must not be
    // read afterwards.
    void release() noexcept;

    [[nodiscard]] bool active() const noexcept { return cache_ != nullptr; }
    explicit operator bool() const noexcept { return active(); }

private:
    friend class ExpertCache;

    ExpertLease(ExpertCache* cache, ExpertSlotView slot) noexcept
        : slot(slot), cache_(cache), key_(slot.key) {}

    ExpertCache* cache_ = nullptr;
    ExpertKey key_{};
};

struct ExpertCacheConfig {
    // Bytes carved once from the arena's ExpertLru region at create.
    // Rounded down to a 4 KiB multiple; zero (or < 4 KiB after rounding)
    // is InvalidArgument. The whole region is never carved, only this
    // many bytes, so scaled-down test arenas work.
    std::uint64_t capacity_bytes = 2669ull << 20;
    // Metadata budget hint, retained for budgeting parity with the
    // ExpertMeta region size. The entry/slot tables are preallocated on
    // the heap at create, sized by the manifest expert count (see
    // ExpertCache below), so this value does not change carving; it is
    // accepted as-is (including zero) and otherwise unused.
    std::uint64_t metadata_bytes = 64ull << 20;
    // Recorded for callers, with no automatic effect in create(): the
    // manifest has no explicit shared-expert flag on routed
    // ExpertIndexEntry records, and shared-expert tensors are not
    // routed (layer, expert) records, so create() does not guess at
    // them by tensor name. Callers pin shared experts explicitly via
    // pin() when pin_shared_experts is set.
    bool pin_shared_experts = true;
};

// Cumulative cache counters. `hits` counts acquires that found the
// entry resident or joined an in-flight read (prefetch or another
// thread's load) at lookup, without initiating a new read; `misses`
// counts acquires that initiated a new read. Classification happens at
// lookup/initiation, so a joined or initiated load that later times out
// or fails still counts. `bytes_read` sums the byte counts of this
// cache's own completed pager reads (including partial bytes of failed
// reads). PagerStats::bytes_out aggregates every user of the shared
// pager, so the two agree only when this cache is its sole submitter.
// Per-layer counters use the same hit/miss classification; layers at or
// beyond kNumTrunkLayers have no counter slot. `pinned_entries` counts
// resident entries whose pin count is positive. `outstanding_leases` is
// the total live reference count across all entries.
struct ExpertCacheStats {
    std::uint64_t capacity_bytes = 0;
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t prefetches_submitted = 0;  // keys for which a read was submitted
    std::uint64_t reads_submitted = 0;       // pager ReadOps submitted by this cache
    std::uint64_t bytes_read = 0;
    std::uint64_t resident_entries = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t pinned_entries = 0;
    std::uint64_t outstanding_leases = 0;
    std::array<std::uint64_t, kNumTrunkLayers> hits_by_layer{};
    std::array<std::uint64_t, kNumTrunkLayers> misses_by_layer{};
};

// LRU residency cache for routed trunk experts.
//
// Storage: create() carves exactly `config.capacity_bytes` (rounded down
// to 4 KiB) from the arena's ExpertLru region, once, and manages that
// span with an internal address-ordered, coalescing free list; the bump
// Arena is never asked for per-expert allocations. Allocation after
// create is bounded and honest about the exceptions: entry/info/index
// tables, the free list (headroom for one block per expert), the
// intrusive LRU links, the fixed pending-read slots (at most 16 reads
// outstanding, see below) and the prefetch scratch buffers (pre-reserved
// for 256-key batches) are all allocated at create and reused. The only
// post-create growth possible is that prefetch scratch growing for a
// single batch larger than the reservation; it is failure-guarded --
// a bad allocation during prefetch registration rolls the whole batch
// back (no partially registered loads) and reports OutOfMemory.
// `config.metadata_bytes` remains a budget hint only.
//
// Reads and the shared Pager: the pager is shared with other subsystems
// (e.g. KV swap), so this cache never calls wait(). At create it
// registers a result handler with the pager (handlers are tried in
// registration order on the pager's dispatcher thread; first claimer
// wins). The handler is a fast path: it first checks the tag against
// this cache's allocated range and declines foreign tags immediately,
// touching no state; only its own tags are ever claimed. Tag ranges are
// a system-wide convention (documented, not enforced by either side):
// expert caches allocate disjoint blocks of 2^60 tags starting at 2^62
// from a process-wide allocator (a range is recycled only after its
// cache has drained and unregistered, so live ranges never overlap);
// KV swap_in tags live at 2^61 + counter, whose unbounded counter could
// theoretically reach 2^62 after 2^60 swap-ins -- unreachable in
// practice. Multiple ExpertCaches may share one pager (disjoint
// ranges); each carves its own ExpertLru span from its arena at
// create. The handler captures cache state weakly (shared ownership):
// unregistration does not wait for dispatcher invocations in flight,
// so a late call with an expired guard discards own-range results
// (true: a dying cache's result must not fall into wait(), where a
// foreign waiter could trip on the tag) and declines foreign ones
// (false) -- never a use-after-free. Feeding is done by a cache-owned
// feeder thread, never on the shared dispatcher thread: the handler
// completes the entry, signals the feeder and returns immediately, so
// no submit (which may wave-block) ever stalls other handlers' routing.
// The feeder submits queued loads under a self-throttle of at most 16
// own reads outstanding (and 32 MiB, always allowing one read when
// idle) whatever the pager config; with a pager depth below 16 its
// submit may still wave-block briefly on its own thread, which cannot
// deadlock because pager workers progress independently of the cache
// mutex (submit is always called with no cache lock held) and the
// handler never waits on the feeder. prefetch()/acquire() register and
// signal the feeder and return without blocking on pager capacity.
// The Manifest is consulted only at create (its expert table is
// copied); the Arena and Pager must outlive the cache and the cache
// must outlive all leases. The cache destructor keeps the handler
// registered while it waits (indefinitely, like a pager drain) for
// queued and outstanding reads to dispatch, then stops and joins the
// feeder, and only then unregisters the handler.
//
// Thread safety: acquire, release (via leases), prefetch, pin, unpin,
// is_resident and stats may be called concurrently from any threads.
// Destruction must not race any other use. No exceptions escape this API.
class ExpertCache {
public:
    // Validates `config` and the manifest expert table, opens the
    // experts file through `pager`, carves the ExpertLru span, allocates
    // a tag range, registers the result handler on `pager` and starts
    // the feeder thread (see above). Errors: zero/too-small capacity is
    // InvalidArgument; an empty or malformed manifest expert table is
    // InvalidArgument; a capacity beyond the arena's ExpertLru region
    // is OutOfMemory; a missing experts file propagates the pager's
    // open status (NotFound/IoError); a failed handler registration
    // (pager returns id 0) is OutOfMemory; exhaustion of the tag-range
    // space (more than four simultaneously live caches process-wide --
    // fresh blocks are capped at four above 2^62; destroyed ranges
    // recycle) is Unsupported. Any failure after registration cleans up fully: no
    // handler, thread, or tag range is leaked.
    [[nodiscard]] static Result<std::unique_ptr<ExpertCache>> create(
        const Manifest& manifest, Arena& arena, Pager& pager, ExpertCacheConfig config);

    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ExpertCache(ExpertCache&&) = delete;
    ExpertCache& operator=(ExpertCache&&) = delete;

    // Returns a lease on `key`'s resident bytes, loading the expert on a
    // miss. If an in-flight read for the key exists (from prefetch or a
    // concurrent acquire), this call joins it within `timeout_ms` and
    // never submits a second read for the key; the timeout bounds the
    // total wait across joining and any load this call initiates. A load
    // this call initiates continues in the background past a timeout, so
    // a later acquire can still join it. Errors: a key absent from the
    // manifest is NotFound; an entry larger than the cache capacity, or
    // one for which no evictable entry can make room (all candidates
    // leased or pinned), is OutOfMemory; expiry of `timeout_ms` while a
    // read is in flight is Cancelled; a failed read is IoError.
    [[nodiscard]] Result<ExpertLease> acquire(ExpertKey key, std::uint32_t timeout_ms);

    // Best-effort asynchronous warm-up: dedupes keys within the batch and
    // against resident/in-flight entries, evicts LRU entries to make
    // room, registers one load per remaining key and submits reads up
    // to the cache's outstanding-read throttle (see above), returning
    // immediately; excess loads stay queued inside the cache and the
    // feeder thread submits them as completions free capacity. Keys that are invalid,
    // oversized, or for which no space can be made are skipped rather
    // than failing the batch; the only error status is OutOfMemory
    // when registering the batch itself cannot be allocated (the batch
    // is then rolled back whole).
    Status prefetch(std::span<const ExpertKey> keys);

    // Increments `key`'s pin count; pinned entries are never evicted,
    // with or without a lease. Pinning a non-resident key is remembered
    // and applies when it loads. Unknown keys are ignored.
    void pin(ExpertKey key);
    // Decrements `key`'s pin count (floored at zero), making the entry
    // evictable again once the count reaches zero. Unknown keys are
    // ignored.
    void unpin(ExpertKey key);

    // Snapshot: true iff `key` is resident right now. Racy by nature;
    // intended for tests and telemetry.
    [[nodiscard]] bool is_resident(ExpertKey key) const;

    [[nodiscard]] ExpertCacheStats stats() const;
    [[nodiscard]] const ExpertCacheConfig& config() const noexcept;

private:
    friend class ExpertLease;
    struct Impl;
    explicit ExpertCache(std::shared_ptr<Impl> impl);
    void release_ref(ExpertKey key) noexcept;

    // Shared ownership: the pager's result handler holds a weak
    // reference to the same state, so an in-flight completion racing
    // destruction completes safely instead of touching freed memory.
    std::shared_ptr<Impl> impl_;
};

}  // namespace m1engine
