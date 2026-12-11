#include "m1engine/moe/expert_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m1engine {
namespace {

constexpr std::uint64_t kAlign = 4096;

[[nodiscard]] std::uint64_t combine_key(ExpertKey key) noexcept {
    return (static_cast<std::uint64_t>(key.layer) << 32) |
           static_cast<std::uint64_t>(key.expert);
}

}  // namespace

struct ExpertCache::Impl {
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
        bool loading = false;
        std::uint32_t pin_count = 0;
        std::uint32_t refcount = 0;
        std::uint64_t region_offset = 0;
        std::uint32_t region_bytes = 0;
        Status load_status = Status::ok();
        bool in_lru = false;
        std::list<std::size_t>::iterator lru_it;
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

    // Address-ordered free blocks (offset -> bytes) inside `region`,
    // coalesced on free. First-fit allocation.
    std::map<std::uint64_t, std::uint64_t> free_blocks;
    // Resident expert indices, front = most recently used.
    std::list<std::size_t> lru;
    // In-flight pager tags -> entry index.
    std::unordered_map<std::uint64_t, std::size_t> pending;
    std::uint64_t next_tag = 1;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> stopping{false};
    std::thread collector;
    bool collector_started = false;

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

    [[nodiscard]] std::optional<std::size_t> find_locked(ExpertKey key) const {
        const auto it = index.find(combine_key(key));
        if (it == index.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    void touch_locked(std::size_t idx) {
        Entry& entry = entries[idx];
        if (!entry.in_lru) {
            return;
        }
        lru.splice(lru.begin(), lru, entry.lru_it);
    }

    void insert_lru_locked(std::size_t idx) {
        Entry& entry = entries[idx];
        lru.push_front(idx);
        entry.lru_it = lru.begin();
        entry.in_lru = true;
    }

    void remove_lru_locked(std::size_t idx) {
        Entry& entry = entries[idx];
        if (entry.in_lru) {
            lru.erase(entry.lru_it);
            entry.in_lru = false;
        }
    }

    // First-fit over the address-ordered free list. Caller holds mutex_.
    bool alloc_locked(std::uint64_t bytes, std::uint64_t* offset_out) {
        for (auto it = free_blocks.begin(); it != free_blocks.end(); ++it) {
            if (it->second < bytes) {
                continue;
            }
            const std::uint64_t offset = it->first;
            const std::uint64_t remainder = it->second - bytes;
            free_blocks.erase(it);
            if (remainder > 0) {
                free_blocks.emplace(offset + bytes, remainder);
            }
            *offset_out = offset;
            return true;
        }
        return false;
    }

    // Returns a block to the free list, coalescing with both neighbours.
    // Caller holds mutex_.
    void free_locked(std::uint64_t offset, std::uint64_t bytes) {
        if (bytes == 0) {
            return;
        }
        auto next = free_blocks.lower_bound(offset);
        if (next != free_blocks.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                prev->second += bytes;
                offset = prev->first;
                bytes = prev->second;
                // `next` may now be adjacent to the merged block.
                if (next != free_blocks.end() && offset + bytes == next->first) {
                    prev->second += next->second;
                    free_blocks.erase(next);
                }
                return;
            }
        }
        if (next != free_blocks.end() && offset + bytes == next->first) {
            const std::uint64_t merged = bytes + next->second;
            free_blocks.erase(next);
            free_blocks.emplace(offset, merged);
            return;
        }
        free_blocks.emplace(offset, bytes);
    }

    // Evicts the least-recently-used entry that is resident, unleased and
    // unpinned. Returns false when no entry is evictable.
    bool evict_one_locked() {
        for (auto it = lru.rbegin(); it != lru.rend(); ++it) {
            Entry& entry = entries[*it];
            if (!entry.resident || entry.refcount > 0 || entry.pin_count > 0) {
                continue;
            }
            const std::size_t victim = *it;
            remove_lru_locked(victim);
            entry.resident = false;
            --resident_entries;
            resident_bytes -= entry.region_bytes;
            free_locked(entry.region_offset, entry.region_bytes);
            entry.region_offset = 0;
            entry.region_bytes = 0;
            ++evictions;
            return true;
        }
        return false;
    }

    // Allocates `bytes` of region space, evicting LRU entries until a
    // contiguous block fits. Caller holds mutex_.
    bool ensure_space_locked(std::uint64_t bytes, std::uint64_t* offset_out) {
        if (bytes > capacity_bytes) {
            return false;
        }
        while (true) {
            if (alloc_locked(bytes, offset_out)) {
                return true;
            }
            if (!evict_one_locked()) {
                return false;
            }
        }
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

    // Marks an entry loading and registers its read. Caller holds mutex_.
    [[nodiscard]] ReadOp begin_load_locked(std::size_t idx, std::uint64_t offset) {
        const Info& info = infos[idx];
        Entry& entry = entries[idx];
        const std::uint64_t tag = next_tag++;
        if (next_tag == 0) {  // wrapped; tags only need uniqueness among live reads
            next_tag = 1;
        }
        entry.loading = true;
        entry.resident = false;
        entry.region_offset = offset;
        entry.region_bytes = info.bytes;
        entry.load_status = Status::ok();
        pending.emplace(tag, idx);
        ReadOp op;
        op.fd = fd;
        op.offset = info.file_offset;
        op.bytes = info.bytes;
        op.dst = region.data() + static_cast<std::ptrdiff_t>(offset);
        op.tag = tag;
        return op;
    }

    // Undoes begin_load_locked after a failed pager submit.
    void cancel_load_locked(std::size_t idx, std::uint64_t tag, Status status) {
        Entry& entry = entries[idx];
        pending.erase(tag);
        entry.loading = false;
        entry.load_status = status;
        free_locked(entry.region_offset, entry.region_bytes);
        entry.region_offset = 0;
        entry.region_bytes = 0;
    }

    // Processes one completed read. Foreign tags (results this cache did
    // not submit) are ignored. Caller holds mutex_.
    void dispatch_locked(const ReadResult& result) {
        const auto found = pending.find(result.tag);
        if (found == pending.end()) {
            return;
        }
        const std::size_t idx = found->second;
        pending.erase(found);
        bytes_read += result.bytes;
        Entry& entry = entries[idx];
        entry.loading = false;
        if (result.status.is_ok() && result.bytes == entry.region_bytes) {
            entry.resident = true;
            entry.load_status = Status::ok();
            ++resident_entries;
            resident_bytes += entry.region_bytes;
            if (entry.pin_count > 0) {
                ++pinned_resident;
            }
            insert_lru_locked(idx);
        } else {
            entry.load_status = result.status.is_ok()
                                    ? Status::error(StatusCode::IoError,
                                                    "expert read returned short")
                                    : result.status;
            free_locked(entry.region_offset, entry.region_bytes);
            entry.region_offset = 0;
            entry.region_bytes = 0;
        }
    }

    void collector_loop() {
        while (!stopping.load(std::memory_order_relaxed)) {
            ReadResult buffer[64];
            auto got = pager->wait(buffer, 20);
            if (!got || got->empty()) {
                continue;
            }
            {
                std::lock_guard lock(mutex);
                for (const ReadResult& result : *got) {
                    dispatch_locked(result);
                }
            }
            cv.notify_all();
        }
    }

    bool start_collector() {
        try {
            collector = std::thread([this] { collector_loop(); });
            collector_started = true;
            return true;
        } catch (...) {
            collector_started = false;
            return false;
        }
    }

    // Waits for outstanding reads to be dispatched (none can be started
    // concurrently: destruction must not race other calls), then stops
    // and joins the collector.
    void shutdown() {
        if (!collector_started) {
            return;
        }
        {
            std::unique_lock lock(mutex);
            cv.wait(lock, [this] { return pending.empty(); });
        }
        stopping.store(true, std::memory_order_relaxed);
        if (collector.joinable()) {
            collector.join();
        }
        collector_started = false;
    }

    [[nodiscard]] Result<ExpertSlotView> load_or_join(ExpertKey key,
                                                       std::uint32_t timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(timeout_ms);
        bool counted = false;
        while (true) {
            std::optional<ReadOp> op;
            std::size_t op_idx = 0;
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
                        return entries[idx].resident || !entries[idx].loading ||
                               stopping.load(std::memory_order_relaxed);
                    });
                    if (!done && !entries[idx].resident && entries[idx].loading) {
                        return Result<ExpertSlotView>::error(
                            StatusCode::Cancelled,
                            "expert acquire timed out waiting for in-flight read");
                    }
                    if (entries[idx].resident) {
                        continue;
                    }
                    if (stopping.load(std::memory_order_relaxed)) {
                        return Result<ExpertSlotView>::error(
                            StatusCode::Cancelled, "expert cache is shutting down");
                    }
                    // The joined read failed; loop to become the loader.
                    continue;
                }
                // Miss: initiate the load ourselves.
                std::uint64_t offset = 0;
                if (!ensure_space_locked(info.bytes, &offset)) {
                    return Result<ExpertSlotView>::error(
                        StatusCode::OutOfMemory,
                        "no evictable expert entry can make room");
                }
                if (!counted) {
                    ++misses;
                    if (key.layer < kNumTrunkLayers) {
                        ++misses_by_layer[key.layer];
                    }
                    counted = true;
                }
                op = begin_load_locked(idx, offset);
                op_idx = idx;
            }

            const Status submitted = pager->submit(
                std::span<const ReadOp>{&*op, 1});
            if (!submitted.is_ok()) {
                {
                    std::lock_guard lock(mutex);
                    cancel_load_locked(op_idx, op->tag, submitted);
                }
                cv.notify_all();
                return Result<ExpertSlotView>::error(submitted);
            }
            {
                std::lock_guard lock(mutex);
                ++reads_submitted;
            }

            std::unique_lock lock(mutex);
            cv.wait_until(lock, deadline, [&] {
                return entries[op_idx].resident || !entries[op_idx].loading ||
                       stopping.load(std::memory_order_relaxed);
            });
            Entry& entry = entries[op_idx];
            if (entry.resident) {
                ++entry.refcount;
                ++outstanding_refs;
                touch_locked(op_idx);
                return Result<ExpertSlotView>::ok(slot_view_locked(op_idx));
            }
            if (entry.loading) {
                return Result<ExpertSlotView>::error(
                    StatusCode::Cancelled,
                    "expert acquire timed out waiting for read");
            }
            const Status status = entry.load_status.is_ok()
                                      ? Status::error(StatusCode::IoError,
                                                      "expert read failed")
                                      : entry.load_status;
            return Result<ExpertSlotView>::error(status);
        }
    }

    Status prefetch_impl(std::span<const ExpertKey> keys) {
        // Dedupe within the batch outside the lock.
        std::vector<ExpertKey> sorted(keys.begin(), keys.end());
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

        std::vector<ReadOp> ops;
        std::vector<std::size_t> op_indices;
        ops.reserve(sorted.size());
        op_indices.reserve(sorted.size());
        for (const ExpertKey key : sorted) {
            std::lock_guard lock(mutex);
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
            std::uint64_t offset = 0;
            if (!ensure_space_locked(info.bytes, &offset)) {
                continue;  // no room right now: skipped
            }
            ops.push_back(begin_load_locked(idx, offset));
            op_indices.push_back(idx);
        }
        if (ops.empty()) {
            return Status::ok();
        }
        const Status submitted = pager->submit(ops);
        if (!submitted.is_ok()) {
            {
                std::lock_guard lock(mutex);
                for (std::size_t i = 0; i < ops.size(); ++i) {
                    cancel_load_locked(op_indices[i], ops[i].tag, submitted);
                }
            }
            cv.notify_all();
            return submitted;
        }
        {
            std::lock_guard lock(mutex);
            reads_submitted += ops.size();
            prefetches_submitted += ops.size();
        }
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

ExpertCache::ExpertCache(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ExpertCache::~ExpertCache() = default;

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

        auto impl = std::make_unique<Impl>();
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
        for (const ExpertIndexEntry& expert : manifest.experts()) {
            const std::uint64_t slice_sum =
                expert.gate_bytes + expert.up_bytes + expert.down_bytes;
            if (expert.bytes == 0 || expert.bytes % kAlign != 0 ||
                expert.offset % kAlign != 0 || expert.gate_bytes == 0 ||
                expert.up_bytes == 0 || expert.down_bytes == 0 ||
                slice_sum != expert.unpadded_bytes) {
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
        impl->free_blocks.emplace(0, capacity);

        auto cache = std::unique_ptr<ExpertCache>(new ExpertCache(std::move(impl)));
        if (!cache->impl_->start_collector()) {
            return Result<std::unique_ptr<ExpertCache>>::error(
                StatusCode::Internal, "failed to start expert cache collector");
        }
        return Result<std::unique_ptr<ExpertCache>>::ok(std::move(cache));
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
