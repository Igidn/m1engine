#include "m1engine/moe/expert_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m1engine {
namespace {

constexpr std::uint64_t kAlign = 4096;
// One cache's pager tags live in [tag_base, tag_base + kTagRangeSize).
// Tag bases are allocated process-wide from 2^62 upward in 2^60 blocks
// (recycled on cache destruction, when no live tags remain in the
// range). Other pager users must not mint tags in an allocated expert
// range; the result handler declines everything outside its own range
// before touching any state.
constexpr std::uint64_t kTagFirstBase = 1ull << 62;
constexpr std::uint64_t kTagRangeSize = 1ull << 60;
// Fresh allocation is capped at four blocks: bases 2^62 + i*2^60 for
// i in 0..3, i.e. the half-open span [2^62, 2^63). The counter tops out
// at 2^63 and can never wrap; destroyed ranges recycle through the
// pool below, so the cap limits simultaneously live caches, not total
// creates over the process lifetime.
constexpr std::uint64_t kMaxTagBlocks = 4;
constexpr std::uint64_t kTagFreshEnd =
    kTagFirstBase + kMaxTagBlocks * kTagRangeSize;  // exactly 2^63

std::atomic<std::uint64_t> g_next_tag_base{kTagFirstBase};

struct TagRangePool {
    std::mutex mutex;
    std::uint64_t recycled[16]{};
    std::size_t count = 0;
};

TagRangePool& tag_range_pool() {
    static TagRangePool pool;
    return pool;
}

// Returns a disjoint live tag base, or nullopt when the space above
// 2^62 is exhausted (more than four simultaneously live caches).
[[nodiscard]] std::optional<std::uint64_t> allocate_tag_base() {
    TagRangePool& pool = tag_range_pool();
    {
        std::lock_guard lock(pool.mutex);
        if (pool.count > 0) {
            return pool.recycled[--pool.count];
        }
    }
    while (true) {
        std::uint64_t current =
            g_next_tag_base.load(std::memory_order_relaxed);
        // Hand arithmetic for the fresh counter (pool is checked first
        // above, so this only runs when no recycled range exists):
        //   i=0: current 2^62            -> handed out, counter -> 2^62+2^60
        //   i=1: current 2^62+2^60       -> handed out, counter -> 2^62+2*2^60
        //   i=2: current 2^62+2*2^60     -> handed out, counter -> 2^62+3*2^60
        //   i=3: current 2^62+3*2^60     -> handed out, counter -> 2^63
        //   i=4: current 2^63 >= kTagFreshEnd -> rejected (exhausted)
        //   i=5: current still 2^63      -> rejected
        // `current < kTagFirstBase` additionally rejects 0 and any
        // wrapped/small value outright; the UINT64_MAX bound is kept
        // as a second, independent guard (the last admissible base
        // under it alone would be UINT64_MAX - 2^60 + 1, unreachable
        // under the four-block cap). The counter is only ever CASed to
        // at most 2^63, so it can never wrap into a valid-looking value.
        if (current < kTagFirstBase || current >= kTagFreshEnd ||
            current > UINT64_MAX - kTagRangeSize + 1) {
            return std::nullopt;
        }
        if (g_next_tag_base.compare_exchange_weak(
                current, current + kTagRangeSize,
                std::memory_order_relaxed)) {
            return current;
        }
    }
}

// Returns a base whose cache has drained and unregistered (no live
// tags remain), making it available for reuse. Base 0 is never
// allocated (see allocate_tag_base), so the guard below is purely
// defensive: 0 must never enter the pool.
void recycle_tag_base(std::uint64_t base) {
    if (base == 0) {
        return;
    }
    TagRangePool& pool = tag_range_pool();
    std::lock_guard lock(pool.mutex);
    if (pool.count < 16) {
        pool.recycled[pool.count++] = base;
    }
}
// Conservative self-throttle: never more than this many of the cache's
// own reads outstanding, whatever the pager config (the default pager
// depth is 16). See the header for the depth caveat.
constexpr std::uint64_t kMaxOutstandingOps = 16;
constexpr std::uint64_t kMaxOutstandingBytes = 32ull << 20;
// Fixed pending-read slots: comfortably above the outstanding cap.
constexpr std::size_t kPendingSlots = 32;
// Prefetch scratch pre-reservation (keys); larger batches may grow it.
constexpr std::size_t kPrefetchScratchReserve = 256;

[[nodiscard]] std::uint64_t combine_key(ExpertKey key) noexcept {
    return (static_cast<std::uint64_t>(key.layer) << 32) |
           static_cast<std::uint64_t>(key.expert);
}

struct FreeBlock {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

// First-fit with in-place split. `blocks` stays sorted by offset and is
// pre-reserved by the caller, so this performs no allocation.
bool free_alloc(std::vector<FreeBlock>& blocks, std::uint64_t bytes,
                std::uint64_t* offset_out) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].bytes < bytes) {
            continue;
        }
        *offset_out = blocks[i].offset;
        if (blocks[i].bytes == bytes) {
            blocks.erase(blocks.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            blocks[i].offset += bytes;
            blocks[i].bytes -= bytes;
        }
        return true;
    }
    return false;
}

// Sorted insert with coalescing against both neighbours.
void free_release(std::vector<FreeBlock>& blocks, std::uint64_t offset,
                  std::uint64_t bytes) {
    if (bytes == 0) {
        return;
    }
    std::size_t pos = 0;
    while (pos < blocks.size() && blocks[pos].offset < offset) {
        ++pos;
    }
    const bool merge_prev =
        pos > 0 && blocks[pos - 1].offset + blocks[pos - 1].bytes == offset;
    const bool merge_next =
        pos < blocks.size() && blocks[pos].offset == offset + bytes;
    if (merge_prev && merge_next) {
        blocks[pos - 1].bytes += bytes + blocks[pos].bytes;
        blocks.erase(blocks.begin() + static_cast<std::ptrdiff_t>(pos));
    } else if (merge_prev) {
        blocks[pos - 1].bytes += bytes;
    } else if (merge_next) {
        blocks[pos].offset = offset;
        blocks[pos].bytes += bytes;
    } else {
        blocks.insert(blocks.begin() + static_cast<std::ptrdiff_t>(pos),
                      FreeBlock{offset, bytes});
    }
}

bool free_fits(const std::vector<FreeBlock>& blocks, std::uint64_t bytes) {
    for (const FreeBlock& block : blocks) {
        if (block.bytes >= bytes) {
            return true;
        }
    }
    return false;
}

}  // namespace

struct ExpertCache::Impl : std::enable_shared_from_this<Impl> {
    struct Info {
        ExpertKey key{};
        std::uint64_t file_offset = 0;
        std::uint32_t bytes = 0;  // padded record length
        QuantType gate_quant = QuantType::Unknown;
        QuantType up_quant = QuantType::Unknown;
        QuantType down_quant = QuantType::Unknown;
        std::uint64_t gate_bytes = 0;
        std::uint64_t up_bytes = 0;
        std::uint64_t down_bytes = 0;
        std::uint64_t unpadded_bytes = 0;
    };

    struct Entry {
        bool resident = false;
        bool loading = false;     // registered (queued or submitted)
        bool submitted = false;   // handed to the pager, awaiting completion
        bool from_prefetch = false;
        std::uint32_t pin_count = 0;
        std::uint32_t refcount = 0;
        std::uint64_t region_offset = 0;
        std::uint32_t region_bytes = 0;
        std::uint64_t tag = 0;
        Status load_status = Status::ok();
        // Intrusive LRU links (entry indices, -1 = none); head is MRU.
        std::int64_t lru_prev = -1;
        std::int64_t lru_next = -1;
    };

    struct PendingSlot {
        bool used = false;
        std::uint64_t tag = 0;
        std::size_t idx = 0;
    };

    ExpertCacheConfig config{};
    std::uint64_t capacity_bytes = 0;
    Pager* pager = nullptr;
    File file{};
    int fd = -1;
    std::span<std::byte> region{};

    std::vector<Info> infos;
    std::vector<Entry> entries;
    std::unordered_map<std::uint64_t, std::size_t> index;

    // Address-ordered free blocks inside `region`, coalesced on free.
    std::vector<FreeBlock> free_blocks;
    std::int64_t lru_head = -1;  // most recently used
    std::int64_t lru_tail = -1;  // least recently used
    std::vector<PendingSlot> pending_slots;
    std::uint64_t next_tag_seq = 0;
    std::uint64_t queued_count = 0;
    std::uint64_t outstanding_ops = 0;
    std::uint64_t outstanding_bytes = 0;

    // Reused scratch, guarded by mutex: prefetch batching and the
    // eviction simulation in ensure_space_locked.
    std::vector<ExpertKey> prefetch_keys;
    std::vector<std::size_t> prefetch_registered;
    std::vector<FreeBlock> sim_free;
    std::vector<std::size_t> sim_victims;

    mutable std::mutex mutex;
    std::condition_variable cv;
    // Feeder signalling shares mutex_ (single lock, no ordering to
    // reason about): the handler signals feeder_cv after dispatch,
    // the feeder waits on it with mutex_ held in the usual cv pattern.
    std::condition_variable feeder_cv;
    std::thread feeder_thread;
    bool feeder_started = false;
    bool feeder_stop = false;
    std::uint64_t tag_base = 0;
    bool tag_base_returned = false;
    std::uint64_t handler_id = 0;
    bool handler_registered = false;
    bool shutdown_done = false;

    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::array<std::uint64_t, kNumTrunkLayers> hits_by_layer{};
    std::array<std::uint64_t, kNumTrunkLayers> misses_by_layer{};
    std::uint64_t evictions = 0;
    std::uint64_t prefetches_submitted = 0;
    std::uint64_t reads_submitted = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t resident_entries = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t pinned_resident = 0;
    std::uint64_t outstanding_refs = 0;

    ~Impl() { shutdown(); }

    // Wakes the feeder thread (it re-checks under mutex_). Safe to
    // call with or without the lock held; never blocks on the feeder.
    void signal_feeder() { feeder_cv.notify_one(); }

    // Destructor order: keep the handler registered while queued and
    // outstanding reads drain (completions still arrive through it and
    // the feeder keeps submitting queued loads), then stop and join
    // the feeder, unregister the handler, and recycle the tag range
    // (no live tags remain in it after the drain). Unregistration does
    // not wait for an in-flight dispatcher invocation, but after the
    // drain the only possible late call is one already inside the
    // handler past its dispatch, and the handler's weak guard makes
    // any later call a safe discard. Destruction must not race other
    // calls. Idempotent.
    void shutdown() {
        std::uint64_t registered_id = 0;
        {
            std::unique_lock lock(mutex);
            if (shutdown_done) {
                return;
            }
            shutdown_done = true;
            cv.wait(lock, [this] {
                return queued_count == 0 && outstanding_ops == 0;
            });
            feeder_stop = true;
            registered_id = handler_registered ? handler_id : 0;
        }
        feeder_cv.notify_all();
        if (feeder_thread.joinable()) {
            feeder_thread.join();
        }
        feeder_started = false;
        if (registered_id != 0 && pager != nullptr) {
            pager->unregister_result_handler(registered_id);
        }
        {
            std::lock_guard lock(mutex);
            handler_registered = false;
            if (!tag_base_returned && tag_base != 0) {
                tag_base_returned = true;
                recycle_tag_base(tag_base);
            }
        }
    }

    bool start_feeder() {
        try {
            feeder_thread = std::thread([this] { feeder_loop(); });
            feeder_started = true;
            signal_feeder();
            return true;
        } catch (...) {
            feeder_started = false;
            return false;
        }
    }

    [[nodiscard]] std::optional<std::size_t> find_locked(ExpertKey key) const {
        const auto it = index.find(combine_key(key));
        if (it == index.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    void lru_unlink_locked(std::size_t idx) {
        Entry& entry = entries[idx];
        if (entry.lru_prev >= 0) {
            entries[static_cast<std::size_t>(entry.lru_prev)].lru_next =
                entry.lru_next;
        } else {
            lru_head = entry.lru_next;
        }
        if (entry.lru_next >= 0) {
            entries[static_cast<std::size_t>(entry.lru_next)].lru_prev =
                entry.lru_prev;
        } else {
            lru_tail = entry.lru_prev;
        }
        entry.lru_prev = -1;
        entry.lru_next = -1;
    }

    void lru_push_front_locked(std::size_t idx) {
        Entry& entry = entries[idx];
        entry.lru_prev = -1;
        entry.lru_next = lru_head;
        if (lru_head >= 0) {
            entries[static_cast<std::size_t>(lru_head)].lru_prev =
                static_cast<std::int64_t>(idx);
        }
        lru_head = static_cast<std::int64_t>(idx);
        if (lru_tail < 0) {
            lru_tail = static_cast<std::int64_t>(idx);
        }
    }

    void touch_locked(std::size_t idx) {
        if (lru_head == static_cast<std::int64_t>(idx)) {
            return;
        }
        lru_unlink_locked(idx);
        lru_push_front_locked(idx);
    }

    // Ensures a contiguous block of `bytes` exists, evicting LRU
    // victims only when the simulated result actually fits: simulate
    // freeing victims (LRU first, skipping leased/pinned entries) into
    // a scratch free list, and only commit evictions once some block
    // fits. If nothing fits, nothing is evicted. Caller holds mutex_.
    bool ensure_space_locked(std::uint64_t bytes, std::uint64_t* offset_out) {
        if (bytes > capacity_bytes) {
            return false;
        }
        if (free_alloc(free_blocks, bytes, offset_out)) {
            return true;
        }
        sim_victims.clear();
        for (std::int64_t cur = lru_tail; cur >= 0;) {
            const std::size_t idx = static_cast<std::size_t>(cur);
            const Entry& entry = entries[idx];
            const std::int64_t prev = entry.lru_prev;
            if (entry.resident && entry.refcount == 0 && entry.pin_count == 0) {
                sim_victims.push_back(idx);
            }
            cur = prev;
        }
        if (sim_victims.empty()) {
            return false;
        }
        sim_free = free_blocks;
        std::size_t chosen = 0;
        bool fits = false;
        for (; chosen < sim_victims.size(); ++chosen) {
            const Entry& victim = entries[sim_victims[chosen]];
            free_release(sim_free, victim.region_offset, victim.region_bytes);
            if (free_fits(sim_free, bytes)) {
                fits = true;
                ++chosen;
                break;
            }
        }
        if (!fits) {
            return false;
        }
        for (std::size_t i = 0; i < chosen; ++i) {
            const std::size_t victim_idx = sim_victims[i];
            Entry& victim = entries[victim_idx];
            lru_unlink_locked(victim_idx);
            victim.resident = false;
            --resident_entries;
            resident_bytes -= victim.region_bytes;
            free_release(free_blocks, victim.region_offset, victim.region_bytes);
            victim.region_offset = 0;
            victim.region_bytes = 0;
            ++evictions;
        }
        return free_alloc(free_blocks, bytes, offset_out);
    }

    [[nodiscard]] ExpertSlotView slot_view_locked(std::size_t idx) const {
        const Info& info = infos[idx];
        const Entry& entry = entries[idx];
        ExpertSlotView view;
        view.key = info.key;
        view.quant = info.gate_quant;  // the gate slice quant, by definition
        view.gate_quant = info.gate_quant;
        view.up_quant = info.up_quant;
        view.down_quant = info.down_quant;
        view.gate_bytes = info.gate_bytes;
        view.up_bytes = info.up_bytes;
        view.down_bytes = info.down_bytes;
        view.unpadded_bytes = info.unpadded_bytes;
        view.gate_offset = 0;
        view.up_offset = info.gate_bytes;
        view.down_offset = info.gate_bytes + info.up_bytes;
        view.file_offset = info.file_offset;
        view.bytes = region.subspan(
            static_cast<std::size_t>(entry.region_offset), info.bytes);
        return view;
    }

    // Marks an entry queued for loading. Caller holds mutex_. Returns
    // false only when the namespaced tag range is exhausted.
    bool register_load_locked(std::size_t idx, std::uint64_t offset,
                              bool from_prefetch) {
        if (next_tag_seq >= kTagRangeSize) {
            return false;
        }
        const Info& info = infos[idx];
        Entry& entry = entries[idx];
        entry.tag = tag_base + next_tag_seq++;
        entry.loading = true;
        entry.submitted = false;
        entry.resident = false;
        entry.from_prefetch = from_prefetch;
        entry.region_offset = offset;
        entry.region_bytes = info.bytes;
        entry.load_status = Status::ok();
        ++queued_count;
        return true;
    }

    // Fails a queued (never submitted) load and returns its block.
    // Caller holds mutex_.
    void cancel_queued_locked(std::size_t idx, Status status) {
        Entry& entry = entries[idx];
        if (!entry.loading) {
            return;  // recorded for rollback but never registered
        }
        if (!entry.submitted) {
            --queued_count;
        }
        entry.loading = false;
        entry.submitted = false;
        entry.load_status = status;
        entry.tag = 0;
        free_release(free_blocks, entry.region_offset, entry.region_bytes);
        entry.region_offset = 0;
        entry.region_bytes = 0;
    }

    [[nodiscard]] std::int64_t find_pending_slot_locked(std::uint64_t tag) const {
        for (std::size_t i = 0; i < pending_slots.size(); ++i) {
            if (pending_slots[i].used && pending_slots[i].tag == tag) {
                return static_cast<std::int64_t>(i);
            }
        }
        return -1;
    }

    // True when a queued load could be submitted right now under the
    // self-throttle. Caller holds mutex_.
    [[nodiscard]] bool feedable_locked() const {
        if (outstanding_ops >= kMaxOutstandingOps) {
            return false;
        }
        for (const Entry& candidate : entries) {
            if (!candidate.loading || candidate.submitted) {
                continue;
            }
            if (outstanding_ops > 0 &&
                outstanding_bytes + candidate.region_bytes >
                    kMaxOutstandingBytes) {
                continue;
            }
            return true;
        }
        return false;
    }

    // Submits one queued load if the throttle allows. Runs only on the
    // feeder thread; the pager submit happens with no cache lock held,
    // so a wave-block there stalls only this thread. Returns true when
    // an op was processed (submitted or failed-and-cleaned), false
    // when there is nothing to do right now. Never throws.
    bool feed_once() noexcept {
        try {
            if (pager == nullptr) {
                return false;
            }
            {
                ReadOp op;
                std::size_t idx = 0;
                std::uint64_t slot = 0;
                bool from_prefetch = false;
                {
                    std::lock_guard lock(mutex);
                    if (outstanding_ops >= kMaxOutstandingOps) {
                        return false;
                    }
                    std::int64_t chosen = -1;
                    for (std::size_t i = 0; i < entries.size(); ++i) {
                        const Entry& candidate = entries[i];
                        if (!candidate.loading || candidate.submitted) {
                            continue;
                        }
                        if (outstanding_ops > 0 &&
                            outstanding_bytes + candidate.region_bytes >
                                kMaxOutstandingBytes) {
                            continue;  // a later, smaller load may fit
                        }
                        chosen = static_cast<std::int64_t>(i);
                        break;
                    }
                    if (chosen < 0) {
                        return false;
                    }
                    idx = static_cast<std::size_t>(chosen);
                    std::int64_t free_slot = -1;
                    for (std::size_t i = 0; i < pending_slots.size(); ++i) {
                        if (!pending_slots[i].used) {
                            free_slot = static_cast<std::int64_t>(i);
                            break;
                        }
                    }
                    if (free_slot < 0) {
                        return false;  // unreachable while outstanding <= 16 < slots
                    }
                    slot = static_cast<std::uint64_t>(free_slot);
                    Entry& entry = entries[idx];
                    const Info& info = infos[idx];
                    pending_slots[slot] = PendingSlot{true, entry.tag, idx};
                    entry.submitted = true;
                    from_prefetch = entry.from_prefetch;
                    --queued_count;
                    ++outstanding_ops;
                    outstanding_bytes += entry.region_bytes;
                    ++reads_submitted;
                    if (from_prefetch) {
                        ++prefetches_submitted;
                    }
                    op.fd = fd;
                    op.offset = info.file_offset;
                    op.bytes = entry.region_bytes;
                    op.dst = region.data() +
                             static_cast<std::ptrdiff_t>(entry.region_offset);
                    op.tag = entry.tag;
                }

                const Status submitted =
                    pager->submit(std::span<const ReadOp>{&op, 1});
                if (submitted.is_ok()) {
                    return true;
                }
                {
                    std::lock_guard lock(mutex);
                    pending_slots[slot].used = false;
                    if (outstanding_ops > 0) {
                        --outstanding_ops;
                    }
                    Entry& entry = entries[idx];
                    outstanding_bytes =
                        entry.region_bytes <= outstanding_bytes
                            ? outstanding_bytes - entry.region_bytes
                            : 0;
                    if (reads_submitted > 0) {
                        --reads_submitted;
                    }
                    if (from_prefetch && prefetches_submitted > 0) {
                        --prefetches_submitted;
                    }
                    entry.loading = false;
                    entry.submitted = false;
                    entry.load_status = submitted;
                    entry.tag = 0;
                    free_release(free_blocks, entry.region_offset,
                                 entry.region_bytes);
                    entry.region_offset = 0;
                    entry.region_bytes = 0;
                }
                cv.notify_all();
                return true;
            }
        } catch (...) {
            // Queued entries stay queued; the next completion or
            // registration signal retries them.
            return false;
        }
    }

    // Cache-owned feeder thread: submits queued loads as the throttle
    // allows, blocking in pager submit only on this thread -- never on
    // the pager's shared dispatcher thread (where the handler runs) and
    // never under mutex_. Waits on feeder_cv (same mutex_) for a
    // feedable load or shutdown.
    void feeder_loop() noexcept {
        while (true) {
            {
                std::unique_lock lock(mutex);
                feeder_cv.wait(lock, [this] {
                    return feeder_stop || feedable_locked();
                });
                if (feeder_stop) {
                    return;
                }
            }
            if (!feed_once()) {
                // feedable_locked() just passed, so this is unreachable
                // in practice; never spin.
                std::unique_lock lock(mutex);
                feeder_cv.wait_for(lock, std::chrono::milliseconds(1));
            }
        }
    }

    // Completion path, invoked on the pager's dispatcher thread via
    // the registered handler. Returns true when the result belongs to
    // this cache (consumed), false for foreign tags (left for wait()).
    // Never throws.
    bool handle_result(const ReadResult& result) noexcept {
        if (result.tag < tag_base || result.tag >= tag_base + kTagRangeSize) {
            return false;
        }
        try {
            {
                std::lock_guard lock(mutex);
                const std::int64_t slot = find_pending_slot_locked(result.tag);
                if (slot < 0) {
                    return false;
                }
                const std::size_t idx =
                    pending_slots[static_cast<std::size_t>(slot)].idx;
                pending_slots[static_cast<std::size_t>(slot)].used = false;
                Entry& entry = entries[idx];
                const std::uint32_t region_bytes = entry.region_bytes;
                if (outstanding_ops > 0) {
                    --outstanding_ops;
                }
                outstanding_bytes = region_bytes <= outstanding_bytes
                                        ? outstanding_bytes - region_bytes
                                        : 0;
                bytes_read += result.bytes;
                entry.loading = false;
                entry.submitted = false;
                entry.tag = 0;
                if (result.status.is_ok() && result.bytes == region_bytes) {
                    entry.resident = true;
                    entry.load_status = Status::ok();
                    ++resident_entries;
                    resident_bytes += region_bytes;
                    if (entry.pin_count > 0) {
                        ++pinned_resident;
                    }
                    lru_push_front_locked(idx);
                } else {
                    entry.load_status =
                        result.status.is_ok()
                            ? Status::error(StatusCode::IoError,
                                            "expert read returned short")
                            : result.status;
                    free_release(free_blocks, entry.region_offset, region_bytes);
                    entry.region_offset = 0;
                    entry.region_bytes = 0;
                }
            }
            cv.notify_all();
            signal_feeder();  // freed capacity may admit queued loads;
                              // feeding itself happens on the feeder
                              // thread, never here on the dispatcher
            return true;
        } catch (...) {
            // Fail the entry (best effort) and consume the result so a
            // misbehaving allocation path can never strand the entry
            // in `loading` or leak the result to wait() consumers.
            try {
                std::lock_guard lock(mutex);
                const std::int64_t slot = find_pending_slot_locked(result.tag);
                if (slot >= 0) {
                    const std::size_t idx =
                        pending_slots[static_cast<std::size_t>(slot)].idx;
                    pending_slots[static_cast<std::size_t>(slot)].used = false;
                    Entry& entry = entries[idx];
                    if (outstanding_ops > 0) {
                        --outstanding_ops;
                    }
                    outstanding_bytes =
                        entry.region_bytes <= outstanding_bytes
                            ? outstanding_bytes - entry.region_bytes
                            : 0;
                    entry.loading = false;
                    entry.submitted = false;
                    entry.tag = 0;
                    entry.load_status = Status::error(
                        StatusCode::IoError, "expert read failed");
                    free_release(free_blocks, entry.region_offset,
                                 entry.region_bytes);
                    entry.region_offset = 0;
                    entry.region_bytes = 0;
                }
            } catch (...) {
            }
            cv.notify_all();
            signal_feeder();
            return true;
        }
    }

    [[nodiscard]] Result<ExpertSlotView> load_or_join(ExpertKey key,
                                                       std::uint32_t timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(timeout_ms);
        bool counted = false;
        while (true) {
            bool register_loader = false;
            std::size_t register_idx = 0;
            {
                std::unique_lock lock(mutex);
                const auto found = find_locked(key);
                if (!found) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::NotFound, "expert key not in manifest");
                }
                const std::size_t idx = *found;
                const Info& info = infos[idx];
                if (info.bytes > capacity_bytes) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::OutOfMemory,
                        "expert entry larger than cache capacity");
                }
                Entry& entry = entries[idx];
                if (entry.resident) {
                    if (!counted) {
                        ++hits;
                        if (key.layer < kNumTrunkLayers) {
                            ++hits_by_layer[key.layer];
                        }
                    }
                    ++entry.refcount;
                    ++outstanding_refs;
                    touch_locked(idx);
                    return Result<ExpertSlotView>::ok(slot_view_locked(idx));
                }
                if (entry.loading) {
                    if (!counted) {
                        ++hits;
                        if (key.layer < kNumTrunkLayers) {
                            ++hits_by_layer[key.layer];
                        }
                        counted = true;
                    }
                    const bool done = cv.wait_until(lock, deadline, [&] {
                        return entries[idx].resident || !entries[idx].loading;
                    });
                    if (!done && !entries[idx].resident && entries[idx].loading) {
                        return Result<ExpertSlotView>::error(
                            StatusCode::Cancelled,
                            "expert acquire timed out waiting for in-flight read");
                    }
                    // Resident (loop returns it as a hit) or failed
                    // (loop retries as the loader).
                    continue;
                }
                // Miss: register the load; the feeder submits it.
                std::uint64_t offset = 0;
                if (!ensure_space_locked(info.bytes, &offset)) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::OutOfMemory,
                        "no evictable expert entry can make room");
                }
                if (!register_load_locked(idx, offset, false)) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::Internal, "expert read tag range exhausted");
                }
                if (!counted) {
                    ++misses;
                    if (key.layer < kNumTrunkLayers) {
                        ++misses_by_layer[key.layer];
                    }
                    counted = true;
                }
                register_loader = true;
                register_idx = idx;
            }
            if (register_loader) {
                signal_feeder();
                std::unique_lock lock(mutex);
                cv.wait_until(lock, deadline, [&] {
                    return entries[register_idx].resident ||
                           !entries[register_idx].loading;
                });
                Entry& entry = entries[register_idx];
                if (entry.resident) {
                    ++entry.refcount;
                    ++outstanding_refs;
                    touch_locked(register_idx);
                    return Result<ExpertSlotView>::ok(
                        slot_view_locked(register_idx));
                }
                if (entry.loading) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::Cancelled,
                        "expert acquire timed out waiting for read");
                }
                const Status status =
                    entry.load_status.is_ok()
                        ? Status::error(StatusCode::IoError, "expert read failed")
                        : entry.load_status;
                return Result<ExpertSlotView>::error(status);
            }
        }
    }

    Status prefetch_impl(std::span<const ExpertKey> keys) {
        {
            std::lock_guard lock(mutex);
            prefetch_registered.clear();
            try {
                prefetch_keys.assign(keys.begin(), keys.end());
                std::sort(prefetch_keys.begin(), prefetch_keys.end());
                prefetch_keys.erase(
                    std::unique(prefetch_keys.begin(), prefetch_keys.end()),
                    prefetch_keys.end());
                for (const ExpertKey key : prefetch_keys) {
                    const auto found = find_locked(key);
                    if (!found) {
                        continue;  // best-effort: unknown keys are skipped
                    }
                    const std::size_t idx = *found;
                    const Info& info = infos[idx];
                    Entry& entry = entries[idx];
                    if (entry.resident || entry.loading) {
                        continue;
                    }
                    if (info.bytes > capacity_bytes) {
                        continue;  // oversized: skipped, not a batch failure
                    }
                    // Record the entry for rollback BEFORE any call
                    // that could throw or mutate state: if push_back
                    // itself throws, this entry is untouched and the
                    // rollback below only undoes earlier registrations.
                    prefetch_registered.push_back(idx);
                    std::uint64_t offset = 0;
                    if (!ensure_space_locked(info.bytes, &offset)) {
                        prefetch_registered.pop_back();
                        continue;  // no room right now: skipped
                    }
                    if (!register_load_locked(idx, offset, true)) {
                        free_release(free_blocks, offset, info.bytes);
                        prefetch_registered.pop_back();
                        continue;  // tag range exhausted (unreachable)
                    }
                }
            } catch (const std::bad_alloc&) {
                // Roll the whole batch back: feeder (which needs this
                // mutex) cannot have submitted any of it yet.
                for (const std::size_t idx : prefetch_registered) {
                    cancel_queued_locked(
                        idx, Status::error(StatusCode::OutOfMemory,
                                           "expert prefetch registration failed"));
                }
                prefetch_registered.clear();
                return Status::error(StatusCode::OutOfMemory,
                                     "expert prefetch registration failed");
            } catch (...) {
                for (const std::size_t idx : prefetch_registered) {
                    cancel_queued_locked(
                        idx, Status::error(StatusCode::Internal,
                                           "expert prefetch registration failed"));
                }
                prefetch_registered.clear();
                return Status::error(StatusCode::Internal,
                                     "expert prefetch registration failed");
            }
            prefetch_registered.clear();
        }
        signal_feeder();
        return Status::ok();
    }

    void pin_impl(ExpertKey key, bool increment) {
        std::lock_guard lock(mutex);
        const auto found = find_locked(key);
        if (!found) {
            return;
        }
        Entry& entry = entries[*found];
        if (increment) {
            if (entry.pin_count == 0 && entry.resident) {
                ++pinned_resident;
            }
            if (entry.pin_count < UINT32_MAX) {
                ++entry.pin_count;
            }
        } else if (entry.pin_count > 0) {
            --entry.pin_count;
            if (entry.pin_count == 0 && entry.resident) {
                --pinned_resident;
            }
        }
    }

    [[nodiscard]] bool is_resident_impl(ExpertKey key) const {
        std::lock_guard lock(mutex);
        const auto found = find_locked(key);
        return found && entries[*found].resident;
    }

    [[nodiscard]] ExpertCacheStats stats_impl() const {
        std::lock_guard lock(mutex);
        ExpertCacheStats stats;
        stats.capacity_bytes = capacity_bytes;
        stats.hits = hits;
        stats.misses = misses;
        stats.evictions = evictions;
        stats.prefetches_submitted = prefetches_submitted;
        stats.reads_submitted = reads_submitted;
        stats.bytes_read = bytes_read;
        stats.resident_entries = resident_entries;
        stats.resident_bytes = resident_bytes;
        stats.pinned_entries = pinned_resident;
        stats.outstanding_leases = outstanding_refs;
        stats.hits_by_layer = hits_by_layer;
        stats.misses_by_layer = misses_by_layer;
        return stats;
    }

    void release_ref_impl(ExpertKey key) noexcept {
        std::lock_guard lock(mutex);
        const auto found = find_locked(key);
        if (!found) {
            return;
        }
        Entry& entry = entries[*found];
        if (entry.refcount > 0) {
            --entry.refcount;
            --outstanding_refs;
        }
    }
};

// ---------------------------------------------------------------------------
// ExpertLease
// ---------------------------------------------------------------------------

ExpertLease::~ExpertLease() { release(); }

ExpertLease::ExpertLease(ExpertLease&& other) noexcept
    : slot(other.slot), cache_(other.cache_), key_(other.key_) {
    other.cache_ = nullptr;
    other.slot = ExpertSlotView{};
}

ExpertLease& ExpertLease::operator=(ExpertLease&& other) noexcept {
    if (this != &other) {
        release();
        slot = other.slot;
        cache_ = other.cache_;
        key_ = other.key_;
        other.cache_ = nullptr;
        other.slot = ExpertSlotView{};
    }
    return *this;
}

void ExpertLease::release() noexcept {
    if (cache_ != nullptr) {
        ExpertCache* cache = cache_;
        cache_ = nullptr;
        const ExpertKey key = key_;
        slot = ExpertSlotView{};
        cache->release_ref(key);
    }
}

// ---------------------------------------------------------------------------
// ExpertCache
// ---------------------------------------------------------------------------

ExpertCache::ExpertCache(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

// Handler stays registered while outstanding reads drain, then clears.
ExpertCache::~ExpertCache() {
    if (impl_) {
        impl_->shutdown();
    }
}

Result<std::unique_ptr<ExpertCache>> ExpertCache::create(const Manifest& manifest,
                                                         Arena& arena, Pager& pager,
                                                         ExpertCacheConfig config) {
    try {
        if (config.capacity_bytes < kAlign) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::InvalidArgument, "expert cache capacity is too small");
        }
        const std::uint64_t capacity =
            config.capacity_bytes & ~(kAlign - 1);
        if (manifest.experts().empty()) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::InvalidArgument, "manifest has no experts");
        }
        if (capacity > arena.reserved(RegionKind::ExpertLru)) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::OutOfMemory,
                "expert cache capacity exceeds ExpertLru region");
        }

        auto file = pager.open(manifest.paths().experts.string());
        if (!file) {
            return Result<std::unique_ptr<ExpertCache>>::error(file.status());
        }
        auto region = arena.allocate(RegionKind::ExpertLru, capacity, kAlign);
        if (!region) {
            return Result<std::unique_ptr<ExpertCache>>::error(region.status());
        }

        auto impl = std::make_shared<Impl>();
        impl->config = config;
        impl->capacity_bytes = capacity;
        impl->pager = &pager;
        impl->fd = file->fd();
        impl->file = std::move(*file);
        impl->region = region->bytes;

        const std::size_t count = manifest.experts().size();
        impl->infos.reserve(count);
        impl->entries.reserve(count);
        impl->index.reserve(count * 2);
        // Free blocks never exceed one per allocated entry plus one.
        impl->free_blocks.reserve(count + 2);
        impl->sim_free.reserve(count + 2);
        impl->sim_victims.reserve(count);
        impl->pending_slots.assign(kPendingSlots, Impl::PendingSlot{});
        impl->prefetch_keys.reserve(kPrefetchScratchReserve);
        impl->prefetch_registered.reserve(kPrefetchScratchReserve);
        for (const ExpertIndexEntry& expert : manifest.experts()) {
            const bool slice_overflow =
                expert.gate_bytes > UINT64_MAX - expert.up_bytes ||
                expert.gate_bytes + expert.up_bytes >
                    UINT64_MAX - expert.down_bytes;
            const std::uint64_t slice_sum = slice_overflow
                                                ? 1
                                                : expert.gate_bytes +
                                                      expert.up_bytes +
                                                      expert.down_bytes;
            const std::uint64_t aligned_unpadded =
                expert.unpadded_bytes > UINT64_MAX - (kAlign - 1)
                    ? 0
                    : (expert.unpadded_bytes + kAlign - 1) &
                          ~(kAlign - 1);
            if (expert.bytes == 0 || expert.bytes % kAlign != 0 ||
                expert.offset % kAlign != 0 || expert.gate_bytes == 0 ||
                expert.up_bytes == 0 || expert.down_bytes == 0 ||
                slice_overflow || slice_sum != expert.unpadded_bytes ||
                aligned_unpadded != expert.bytes) {
                return Result<std::unique_ptr<ExpertCache>>::error(
                    StatusCode::InvalidArgument,
                    "manifest expert entry failed cache validation");
            }
            Impl::Info info;
            info.key = ExpertKey{expert.layer, expert.expert};
            info.file_offset = expert.offset;
            info.bytes = expert.bytes;
            info.gate_quant = expert.gate_quant;
            info.up_quant = expert.up_quant;
            info.down_quant = expert.down_quant;
            info.gate_bytes = expert.gate_bytes;
            info.up_bytes = expert.up_bytes;
            info.down_bytes = expert.down_bytes;
            info.unpadded_bytes = expert.unpadded_bytes;
            if (!impl->index.emplace(combine_key(info.key), impl->infos.size()).second) {
                return Result<std::unique_ptr<ExpertCache>>::error(
                    StatusCode::InvalidArgument, "duplicate expert key in manifest");
            }
            impl->infos.push_back(info);
            impl->entries.emplace_back();
        }
        impl->free_blocks.push_back(FreeBlock{0, capacity});

        // Allocate a disjoint tag range, then register the completion
        // handler and start the feeder -- all before the cache is
        // exposed, so no read can be submitted before its completion
        // path exists. Any failure below destroys `impl`, whose
        // shutdown unregisters the handler, joins the feeder and
        // recycles the tag range: nothing leaks.
        const auto tag_base = allocate_tag_base();
        if (!tag_base) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::Unsupported, "expert cache tag range exhausted");
        }
        impl->tag_base = *tag_base;
        const std::uint64_t base = *tag_base;
        const std::weak_ptr<Impl> weak = impl;
        const std::uint64_t handler_id = pager.register_result_handler(
            [weak, base](const ReadResult& result) {
                // Fast path first: foreign tags are declined before
                // touching any cache state.
                if (result.tag < base || result.tag >= base + kTagRangeSize) {
                    return false;
                }
                const auto self = weak.lock();
                if (!self) {
                    // Own range, dead cache: discard consume-style so
                    // the result never reaches wait() consumers.
                    return true;
                }
                return self->handle_result(result);
            });
        if (handler_id == 0) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::OutOfMemory,
                "failed to register expert cache result handler");
        }
        impl->handler_id = handler_id;
        impl->handler_registered = true;
        if (!impl->start_feeder()) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::Internal, "failed to start expert cache feeder");
        }

        auto cache = std::unique_ptr<ExpertCache>(new ExpertCache(std::move(impl)));
        return Result<std::unique_ptr<ExpertCache>>::ok(std::move(cache));
    } catch (const std::bad_alloc&) {
        return Result<std::unique_ptr<ExpertCache>>::error(
            StatusCode::OutOfMemory, "expert cache creation failed");
    } catch (...) {
        return Result<std::unique_ptr<ExpertCache>>::error(
            StatusCode::Internal, "expert cache creation failed");
    }
}

Result<ExpertLease> ExpertCache::acquire(ExpertKey key, std::uint32_t timeout_ms) {
    try {
        auto slot = impl_->load_or_join(key, timeout_ms);
        if (!slot) {
            return Result<ExpertLease>::error(slot.status());
        }
        ExpertLease lease(this, *slot);
        return Result<ExpertLease>::ok(std::move(lease));
    } catch (...) {
        return Result<ExpertLease>::error(StatusCode::Internal,
                                          "expert acquire failed");
    }
}

Status ExpertCache::prefetch(std::span<const ExpertKey> keys) {
    try {
        return impl_->prefetch_impl(keys);
    } catch (...) {
        return Status::error(StatusCode::Internal, "expert prefetch failed");
    }
}

void ExpertCache::pin(ExpertKey key) { impl_->pin_impl(key, true); }

void ExpertCache::unpin(ExpertKey key) { impl_->pin_impl(key, false); }

bool ExpertCache::is_resident(ExpertKey key) const {
    return impl_->is_resident_impl(key);
}

ExpertCacheStats ExpertCache::stats() const { return impl_->stats_impl(); }

const ExpertCacheConfig& ExpertCache::config() const noexcept {
    return impl_->config;
}

void ExpertCache::release_ref(ExpertKey key) noexcept {
    impl_->release_ref_impl(key);
}

}  // namespace m1engine
