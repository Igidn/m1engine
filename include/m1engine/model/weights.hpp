#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/io/manifest.hpp"
#include "m1engine/mem/arena.hpp"

namespace m1engine {

class Pager;

// ---------------------------------------------------------------------------
// Weight table and tensor binding.
//
// `bind_weights` binds every tensor of a loaded Manifest to an address for
// the rest of the process lifetime. Binding completes before any forward
// pass runs: resident tensors are copied into the arena exactly once, here,
// at startup, so the runtime hot path performs no weight copies -- later
// stages read tensor payloads straight out of the arena spans exposed by
// TensorView.
//
// Binding rule (basename-first, because the file decides what can be
// resident):
//
//   * A tensor whose `file` is "core_resident.bin" is arena-bound. It is
//     carved from the Arena's Mtp region when its class is TensorClass::Mtp
//     and from the Backbone region otherwise (Resident, Rope and Other
//     tensors in core_resident.bin -- Rope tables are small lookups that
//     must be resident, and Other core tensors are by construction the
//     small leftovers the packer placed in the resident file).
//   * A tensor in any other bundle file is NOT copied into the arena:
//     stacked Expert tensors (cls == Expert, experts_4k.bin) are resolved
//     per expert at use time through `expert_slice`, and Ple tensors
//     (engram_ple.bin) are fetched on demand by later stages. Their views
//     carry an empty `data` span and `resident() == false`.
//   * Class alone never forces binding: a Resident-class tensor stored in
//     experts_4k.bin would stay file-resolved. In a valid shipped bundle
//     the classes and files agree (Resident/Rope/Other/Mtp in
//     core_resident.bin, Expert in experts_4k.bin, Ple in engram_ple.bin),
//     so the two rules coincide there.
//
// Ownership and lifetime: TensorView::desc points into the Manifest and
// TensorView::data borrows arena storage. The Manifest and the Arena must
// outlive the WeightTable (and every view handed out of it). Manifest
// tensor vectors do not grow after load, so desc pointers are stable.
//
// Allocation: all allocation happens inside `bind_weights` (the view
// vector, the name index and the read batch). After it returns, `find`,
// `require` and `expert_slice` are allocation-free, and a WeightTable is
// immutable: its const accessors are safe to call concurrently from
// multiple threads.
// ---------------------------------------------------------------------------

// Which slice of an expert record a stacked expert tensor describes.
enum class ExpertSliceRole : std::uint8_t {
    Gate,
    Up,
    Down,
};

// A typed view of one manifest tensor.
struct TensorView {
    // Points into the Manifest that was bound; never null in a view
    // produced by `bind_weights`.
    const TensorDesc* desc = nullptr;
    // Arena-resident payload, exactly `desc->bytes` long (the 4 KiB
    // alignment padding of the carve is not part of the span) when the
    // tensor was bound into the arena; empty for file-resolved tensors
    // (stacked experts, Ple). Borrows arena storage.
    std::span<const std::byte> data;
    // Arena region the tensor was carved from when resident; nullopt for
    // file-resolved tensors.
    std::optional<RegionKind> region;

    // True when the tensor payload is bound in the arena.
    [[nodiscard]] bool resident() const noexcept {
        return desc != nullptr && !data.empty();
    }
};

// Resolution of one expert's slice of a stacked expert tensor. Produced by
// value; points into the Manifest (desc and entry) and the arena is not
// involved -- the payload stays in experts_4k.bin until a later stage
// fetches it through `file_offset`/`bytes`.
struct ExpertSliceView {
    const TensorDesc* desc = nullptr;              // the stacked tensor
    const ExpertIndexEntry* entry = nullptr;       // resolved expert record
    ExpertSliceRole role = ExpertSliceRole::Gate;  // slice within the record
    std::uint64_t file_offset = 0;  // entry->offset + slice offset in record
    std::uint64_t bytes = 0;        // slice length (desc->slice_bytes)
    QuantType quant = QuantType::Unknown;  // this slice's own quant
};

// Aggregate counts and byte totals of a bound table. All byte counts are
// logical payload bytes (desc->bytes for whole tensors; slice_bytes *
// stacked_experts for stacked expert tensors), not padded carve sizes.
struct WeightTableStats {
    std::uint64_t tensors_total = 0;
    std::uint64_t bound_count = 0;    // tensors resident in the arena
    std::uint64_t unbound_count = 0;  // tensors resolved through their file
    // Logical bytes of tensors carved from each region.
    std::uint64_t bound_bytes_backbone = 0;
    std::uint64_t bound_bytes_mtp = 0;
    // Logical bytes of all stacked expert tensors (every expert slice).
    std::uint64_t expert_logical_bytes = 0;
};

// Immutable-after-bind table of TensorViews, one per manifest tensor, in
// manifest order. Lookups are exact-name only; layer-structured naming
// conventions are applied by callers.
class WeightTable {
public:
    WeightTable() = default;

    // Exact-name lookup; nullptr when absent. Allocation-free.
    [[nodiscard]] const TensorView* find(std::string_view name) const noexcept;

    // Exact-name lookup; a NotFound error (message "tensor not found in
    // weight table") when absent. Allocation-free.
    [[nodiscard]] Result<const TensorView*> require(std::string_view name) const;

    // All views, in manifest tensor order. Allocation-free.
    [[nodiscard]] std::span<const TensorView> views() const noexcept {
        return views_;
    }

    // Resolves one expert's slice of a stacked expert tensor by name.
    //
    // Errors: NotFound when the tensor or the expert index entry is
    // absent; InvalidArgument when the tensor is not a stacked Expert
    // tensor, when the tensor is not in experts_4k.bin (the returned
    // `file_offset` is defined in that file; stacked expert tensors
    // always live there), when `expert` is at or past the stacked expert
    // count, when the tensor's slice offset is not a slice boundary in
    // the resolved record, or when its slice length disagrees with that
    // record. The returned quant is the resolved slice's own quant
    // (gate, up and down routinely differ). Allocation-free.
    [[nodiscard]] Result<ExpertSliceView> expert_slice(std::string_view tensor_name,
                                                       expert_id expert) const;

    // TensorView-based overload of the above; a null or default view is
    // InvalidArgument.
    [[nodiscard]] Result<ExpertSliceView> expert_slice(const TensorView& view,
                                                       expert_id expert) const;

    [[nodiscard]] WeightTableStats stats() const;

private:
    friend Result<WeightTable> bind_weights(const Manifest& manifest, Arena& arena,
                                            Pager& pager);

    const Manifest* manifest_ = nullptr;  // borrowed; must outlive the table
    std::vector<TensorView> views_;
    std::unordered_map<std::string_view, std::size_t> index_;
};

// Binds `manifest`'s tensors into `arena`, loading every bound tensor from
// its bundle file through `pager` exactly once. See the file header for
// the binding rule.
//
// Validation runs before any arena carve or file read and fails fast with
// the arena untouched:
//   * every tensor: bytes > 0, size that does not overflow 4 KiB rounding
//     (checked align_up; a wrapped carve size would be misleading), 1..4
//     dims, every present dim > 0, element count computed without
//     overflow, file offset + bytes within the manifest-declared file
//     size, known bundle basename (only the four files a manifest can
//     declare), and no duplicate tensor names (the loader already rejects
//     duplicates; guarded again);
//   * shape/quant consistency where `quant_name` is a known GGUF name: the
//     expected payload is ceil(elems / block_elems) * block_bytes for block
//     quants and elems * bytes_per_elem for F32/F16/BF16-style quants
//     (block table mirrors the GGUF block sizes). For stacked expert
//     tensors the same check applies to one slice: slice elements are the
//     total element count divided by stacked_experts (must divide evenly)
//     and the expectation is compared against slice_bytes. An unknown
//     `quant_name` skips size validation but the tensor still binds;
//   * a cheap capacity pre-check: the summed 4 KiB-rounded carve sizes per
//     region must fit that region's total reserved() capacity. That is an
//     exact guarantee only against a fresh arena (nothing carved yet); an
//     arena already carrying carves can still pass this pre-check and
//     then fail mid-bind, which follows the partial-carve discard
//     semantics below.
//
// All of the above report InvalidArgument except the capacity pre-check,
// which reports OutOfMemory. A zero-byte tensor is InvalidArgument.
// Allocation failure inside bind_weights reports OutOfMemory; no
// exception escapes this API.
//
// Loading: each bound tensor is carved with
// arena.allocate(region, align_up(bytes, 4096), 4096), giving a 4 KiB
// aligned destination. Reads whose file offset is 4 KiB aligned and whose
// rounded length (align_up(bytes, 4096)) fits within the manifest-declared
// file size (manifest.file_size) go through the pager in 1 MiB chunks.
// The manifest guarantees 4 KiB-aligned offsets for whole tensors, but a
// tensor whose offset is unaligned, or whose rounded read would run past
// the end of its file -- the last tensor in a file ending exactly at EOF
// is the common case -- falls back to plain pread into the arena span.
// A pager submit failure propagates its own status; per-operation pager
// failures and short reads abort the bind with IoError; each completed
// read is checked to have delivered at least the tensor's bytes. Opening
// a bound tensor's bundle file fails before the first carve, so that
// error also leaves the arena untouched.
//
// A failure after carving has begun (mid-bind OutOfMemory from the arena,
// or an IoError while loading) leaves the arena partially carved: the
// bump allocator has no rollback. The caller must discard both the arena
// and any partial table in that case; the returned Result is an error and
// no table is produced.
//
// No allocation happens after this function returns.
[[nodiscard]] Result<WeightTable> bind_weights(const Manifest& manifest, Arena& arena,
                                               Pager& pager);

}  // namespace m1engine
