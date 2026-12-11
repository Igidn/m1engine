#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/io/file.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/mem/arena.hpp"

namespace m1engine {

class Manifest;

// ---------------------------------------------------------------------------
// Paged KV store with SSD swap (storage only; no attention/indexer compute).
//
// One record exists per (QSA layer, token). A record is the K bytes for the
// token followed by the V bytes:
//
//   NVFP4 mode (default): per head, head_dim/64 blocks of 36 bytes, so
//     K = kv_heads * (head_dim/64 * 36) bytes. With the shipped geometry
//     (10 layers, 2 KV heads, head_dim 256) K = V = 288 B, one record is
//     576 B, and one token across all layers is 5,760 B. The 320 MiB hot
//     pool therefore holds floor(320 MiB / 10 / 576) = 58,254 tokens per
//     layer-partitioned slot count before any swap-out.
//   FP16 reference mode: K = V = kv_heads * head_dim * 2 bytes (1,024 B at
//     the shipped geometry; one record is 2,048 B).
//
// NVFP4 block layout (36 bytes per 64 elements, matching the GGUF NVFP4
// block): bytes [0,4) are four unsigned-E4M3 scales, one per 16-element
// sub-block, and bytes [4,36) are 32 packed E2M1 nibbles. Within a
// sub-block, byte j holds element j in its low nibble and element j+8 in
// its high nibble. The scale encoding follows the reference ggml
// convention: the stored UE4M3 byte encodes (amax/6), the decoded scale
// used with the doubled E2M1 table {0,1,2,3,4,6,8,12,-0,-1,...,-12} is
// half the byte's true UE4M3 value, and the product reproduces values in
// [-amax, amax]. `append` quantizes float rows into this layout;
// `get` returns the raw stored bytes and consumers dequantize from them
// (see kv_dequantize_nvfp4_row below, byte-compatible with the reference
// dequantizer).
//
// Hot pool: config.hot_pool_bytes is carved ONCE from the arena KvHot
// region at create (Arena allocation is bump-only, so slots are managed
// internally thereafter). The pool is partitioned equally per layer:
// slots_per_layer = (hot_pool_bytes / record_bytes) / qsa_layers, and any
// remainder bytes are unused padding. Trade-off: a layer can never starve
// another of slots, at the cost of not being able to lend a busy layer the
// idle slots of a quiet one. Records are packed at record_bytes stride in
// the hot pool (no 4 KiB stride: that would cut NVFP4 capacity ~7x).
//
// Swap file: one record per swap page. The swap page stride is
// align_up(record_bytes, 4096) (4,096 B at the shipped geometry in both
// modes), so swap slots are 4 KiB-aligned file offsets and satisfy the
// Pager's alignment contract directly. swap_bytes bounds the slot count
// (swap_bytes / stride). create() (re)initializes the file at
// manifest.paths().kv_swap to swap_bytes sparse bytes; any previous
// contents are scratch from an older store instance and are not read.
// swap_out writes synchronously with pwrite on the store's own
// O_RDWR|O_CREAT descriptor (F_NOCACHE set, best effort): the Pager and
// File APIs are read-only, and swap-out is a cold path, so a synchronous
// write is acceptable and keeps ordering trivially correct. swap_in reads
// through the Pager into an internal 4 KiB-aligned staging buffer (one
// heap allocation made at create; the record is then memcpy'd into the
// packed hot slot), because Pager destinations must be 4 KiB-aligned.
//
// Thread ownership: alloc/append/swap_out/swap_in/free are mutation
// operations and must be called from the single scheduler thread.
// swap_in marks its block Loading and reserves a hot slot under the
// internal mutex, then DROPS that mutex for the pager read: it registers
// a short-lived Pager result handler (namespaced tag, shared result
// slot) and blocks only its own caller on a condition variable, so
// get()/stats() on other blocks are not stalled behind a swap-in.
// While a block is Loading, get()/append()/swap_out() on it fail
// cleanly (InvalidArgument, not resident), a concurrent swap_in of the
// same block fails the same way rather than joining, and free() on it
// is a no-op until the load settles. The single staging buffer is
// serialized by a dedicated staging mutex (held across the read and
// the commit memcpy; lock order is staging mutex -> internal mutex,
// and no path takes the staging mutex while holding the internal
// mutex -- swap_out's staging use is under the internal mutex but is
// scheduler-thread-only, serialized against swap_in by the mutation
// contract above). get() and stats() are safe to call from the graph
// thread once a block is resident: they take the internal mutex
// briefly. A KVPageView borrows hot-pool storage and is invalidated by
// swap_out/free of that block (and the storage may then be reused by
// another block); the caller must not hold a view across those calls.
// block_table() spans are invalidated by the next mutation of that
// (layer, seq) table.
//
// Block identity: KVBlockId values are unique, non-zero, never reused
// within a store instance (0 is invalid). block_table(layer, seq) lists
// ids in token_index order; freeing an entry leaves a 0 tombstone at its
// position (indices never shift). alloc requires token_index to equal the
// current table size for (layer, seq) -- sequential append semantics;
// out-of-order or replayed indices are InvalidArgument.
//
// Sequence teardown/reset is deferred to a later task: until then a
// sequence's table only grows, freed entries stay as tombstones
// forever, and there is no reset that reclaims a (layer, seq) table.
// ---------------------------------------------------------------------------

struct KVBlockId {
    std::uint32_t value = 0;

    [[nodiscard]] explicit operator bool() const noexcept { return value != 0; }
    [[nodiscard]] bool operator==(const KVBlockId&) const noexcept = default;
};

struct KVPageView {
    std::span<const std::byte> k;
    std::span<const std::byte> v;
};

struct KVConfig {
    std::uint32_t qsa_layers = 10;
    std::uint32_t kv_heads = 2;
    std::uint32_t head_dim = 256;
    std::uint32_t hot_pool_bytes = 320ull << 20;
    std::uint32_t swap_bytes = 2ull << 30;
    bool nvfp4 = true;  // false = FP16 reference mode
};

struct KVStats {
    std::uint64_t allocs = 0;
    std::uint64_t frees = 0;
    std::uint64_t swap_outs = 0;        // transitions to Swapped state
    std::uint64_t swap_ins = 0;         // successful Swapped -> Resident loads
    std::uint64_t resident_blocks = 0;
    std::uint64_t swapped_blocks = 0;
    std::uint64_t hot_slots_used = 0;
    std::uint64_t hot_slots_total = 0;
    std::uint64_t swap_slots_used = 0;
    std::uint64_t swap_slots_total = 0;
    // Swap traffic counted in whole swap pages (record + zero padding),
    // matching the bytes the Pager reports for swap_in reads.
    std::uint64_t swap_bytes_written = 0;
    std::uint64_t swap_bytes_read = 0;
};

// --- Quantization helpers (also used by append; exposed for tests and for
// --- consumers dequantizing KVPageView bytes) -------------------------------

inline constexpr std::uint32_t kNvfp4BlockElems = 64;
inline constexpr std::uint32_t kNvfp4SubBlockElems = 16;
inline constexpr std::uint32_t kNvfp4BlockBytes = 36;

// FP32 -> FP16 bits, round-to-nearest-even, including subnormal FP16
// results. -0.0 keeps its sign; infinities map to infinities (overflow
// rounds to infinity); NaN inputs map to a canonical quiet NaN, so NaN
// payloads are not preserved.
[[nodiscard]] std::uint16_t kv_float_to_half(float value) noexcept;
// FP16 bits -> FP32 (exact for every finite/inf value; NaN -> NaN).
[[nodiscard]] float kv_half_to_float(std::uint16_t value) noexcept;

// Quantizes `in` (element count must be a multiple of 64) into NVFP4 block
// bytes; `out` must be exactly in.size()/64*36 bytes. InvalidArgument on
// any size mismatch.
[[nodiscard]] Status kv_quantize_nvfp4_row(std::span<const float> in,
                                           std::span<std::byte> out);
// Inverse of kv_quantize_nvfp4_row; `in` size must be a multiple of 36 and
// `out` exactly in.size()/36*64 floats.
[[nodiscard]] Status kv_dequantize_nvfp4_row(std::span<const std::byte> in,
                                             std::span<float> out);
// FP16 row conversion: `out` must be exactly 2*in.size() bytes, and
// conversely for the dequantizer (in.size() must be even).
[[nodiscard]] Status kv_quantize_fp16_row(std::span<const float> in,
                                          std::span<std::byte> out);
[[nodiscard]] Status kv_dequantize_fp16_row(std::span<const std::byte> in,
                                            std::span<float> out);

class KVStore {
public:
    // Validates `config` (layer/head/dimension sanity, head_dim % 64 == 0
    // in NVFP4 mode, hot_pool_bytes large enough for at least one slot per
    // layer, swap_bytes a nonzero multiple of 4 KiB), cross-checks any
    // architecture fields present in `manifest` (kv_heads / head_dim /
    // qsa_layers; mismatch is InvalidArgument, absent fields are fine),
    // carves the hot pool from `arena`'s KvHot region (OutOfMemory when
    // the region is too small), creates/truncates the swap file at
    // manifest.paths().kv_swap, and opens it read-only through `pager`
    // for swap_in. `arena` and `pager` are borrowed and must outlive the
    // store.
    [[nodiscard]] static Result<std::unique_ptr<KVStore>> create(const Manifest& manifest,
                                                                 Arena& arena, Pager& pager,
                                                                 KVConfig config);

    ~KVStore();

    KVStore(const KVStore&) = delete;
    KVStore& operator=(const KVStore&) = delete;
    KVStore(KVStore&&) = delete;
    KVStore& operator=(KVStore&&) = delete;

    // Allocates one token record for (layer_id, seq_id) at position
    // token_index, which must equal the current block-table size for that
    // (layer, seq). InvalidArgument for an out-of-range layer or a
    // non-sequential token_index; OutOfMemory when the layer's hot
    // partition is full (the caller must swap_out first; alloc never
    // swaps silently). The record contents are uninitialized until
    // append() is called.
    [[nodiscard]] Result<KVBlockId> alloc(layer_id layer, seq_id seq,
                                          std::uint32_t token_index);

    // Raw stored bytes of a resident block: k is record_bytes/2 bytes,
    // then v. Errors (returned as an error Result) for an unknown id
    // (NotFound), a wrong layer, or a block that is swapped/freed
    // (InvalidArgument). The view borrows hot-pool storage; see the
    // thread-ownership note at the top of this header.
    [[nodiscard]] Result<KVPageView> get(layer_id layer, KVBlockId id);

    // Stores one token's K and V rows into a resident block, quantizing
    // in NVFP4 mode or converting to FP16 in FP16 mode. Both spans must
    // hold exactly kv_heads*head_dim floats. InvalidArgument for wrong
    // sizes/layer or a non-resident block; NotFound for an unknown id.
    // Appending to a resident block that still has a swap copy marks the
    // swap copy stale (the next swap_out rewrites it).
    Status append(layer_id layer, KVBlockId id, std::span<const float> k,
                  std::span<const float> v);

    // Moves a resident block to the swap file and frees its hot slot.
    // Idempotent: swapping an already-swapped block is an Ok no-op.
    // When the block already has a clean swap copy (resident after a
    // swap_in and not appended since), no write is issued. OutOfMemory
    // when no swap slot is free (the block stays resident).
    Status swap_out(layer_id layer, KVBlockId id);

    // Loads the swapped block whose swap page starts at `nvme_offset`
    // (a multiple of the swap page stride, as previously reported by
    // swap_offset()) back into a hot slot and returns its ORIGINAL
    // KVBlockId, so block tables stay valid across swap-out/in. The
    // block keeps its swap copy until freed or re-appended. If the block
    // is already resident this is an Ok no-op returning its id.
    // NotFound when no live block owns that offset; InvalidArgument for
    // an unaligned/out-of-range offset, a layer mismatch, or a block
    // whose swap-in is already in flight; OutOfMemory when the layer's
    // hot partition is full -- checked BEFORE any pager IO, so a failed
    // swap_in issues no read and leaves pager/KV swap byte counters
    // unchanged (block stays swapped). The read itself is demultiplexed
    // through a registered Pager result handler with a namespaced tag;
    // foreign completions are never consumed or dropped.
    [[nodiscard]] Result<KVBlockId> swap_in(layer_id layer, std::uint64_t nvme_offset);

    // Releases the block: frees its hot slot if resident and its swap
    // slot if swapped, marks it Freed and leaves a 0 tombstone in its
    // block table (the table keeps its size; later allocs append at the
    // end). Idempotent no-op for invalid, unknown, already-freed, or
    // currently-Loading (swap-in in flight) ids.
    // Freeing a resident block that was never swapped discards its data;
    // swap_out first if the contents must survive.
    void free(KVBlockId id);

    // Block ids for (layer, seq) in token_index order (0 = freed
    // tombstone). Empty span for an unknown (layer, seq) or an
    // out-of-range layer. The span is invalidated by the next mutation
    // of that table.
    [[nodiscard]] std::span<const KVBlockId> block_table(layer_id layer,
                                                         seq_id seq) const;

    // Swap file offset of a block's swap copy. Ok only while the block
    // owns a swap slot (swapped, or resident with a retained copy);
    // NotFound for an unknown id, InvalidArgument when it has none or
    // the layer does not match.
    [[nodiscard]] Result<std::uint64_t> swap_offset(layer_id layer, KVBlockId id) const;

    [[nodiscard]] KVStats stats() const;
    [[nodiscard]] const KVConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::uint32_t k_bytes() const noexcept { return k_bytes_; }
    [[nodiscard]] std::uint32_t v_bytes() const noexcept { return v_bytes_; }
    [[nodiscard]] std::uint32_t record_bytes() const noexcept { return record_bytes_; }
    [[nodiscard]] std::uint32_t swap_page_bytes() const noexcept { return swap_stride_; }

private:
    // Loading: a swap_in read is in flight (internal mutex dropped).
    // Visible to get()/stats() concurrently; mutations reject or no-op.
    enum class BlockState : std::uint8_t { Resident, Swapped, Loading, Freed };

    struct Entry {
        layer_id layer = 0;
        seq_id seq = 0;
        std::uint32_t token_index = 0;
        BlockState state = BlockState::Freed;
        std::int32_t hot_slot = -1;    // global hot slot index, -1 when not resident
        std::int64_t swap_slot = -1;   // swap page index, -1 when no swap copy
        bool swap_dirty = false;       // resident contents newer than the swap copy
    };

    KVStore() = default;

    [[nodiscard]] std::byte* record_ptr(std::int32_t global_hot_slot) noexcept {
        return hot_pool_.data() + static_cast<std::size_t>(global_hot_slot) * record_bytes_;
    }
    [[nodiscard]] const std::byte* record_ptr(std::int32_t global_hot_slot) const noexcept {
        return hot_pool_.data() + static_cast<std::size_t>(global_hot_slot) * record_bytes_;
    }

    KVConfig config_{};
    std::uint32_t k_bytes_ = 0;
    std::uint32_t v_bytes_ = 0;
    std::uint32_t record_bytes_ = 0;
    std::uint32_t swap_stride_ = 0;
    std::uint32_t slots_per_layer_ = 0;

    std::span<std::byte> hot_pool_;  // borrowed arena storage (KvHot carve)
    std::vector<Entry> entries_;     // index = KVBlockId.value - 1; never reused
    std::vector<std::vector<std::int32_t>> hot_free_;  // per layer, local slot ids
    std::vector<std::int64_t> swap_free_;              // free swap page indices
    std::unordered_map<std::uint64_t, std::uint32_t> swap_by_offset_;  // offset -> id - 1
    std::unordered_map<std::uint64_t, std::vector<KVBlockId>> tables_;  // (layer<<32)|seq

    Pager* pager_ = nullptr;  // borrowed
    File pager_file_;         // read-only swap handle for swap_in
    int write_fd_ = -1;       // O_RDWR swap handle for swap_out
    // 4 KiB-aligned staging page for swap_in reads (heap, made at create).
    std::unique_ptr<void, decltype(&std::free)> staging_buffer_{nullptr, &std::free};

    KVStats stats_{};
    mutable std::mutex mutex_;
    // Serializes swap_in staging-buffer use across the pager read and
    // the commit memcpy. Lock order: staging_mutex_ -> mutex_.
    mutable std::mutex staging_mutex_;
    // Namespaced swap_in pager tags: (1 << 61) + per-store counter, so a
    // KV tag can never collide with a foreign user's tag.
    std::atomic<std::uint64_t> next_swap_tag_{std::uint64_t{1} << 61};
};

}  // namespace m1engine
