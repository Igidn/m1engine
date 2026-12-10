#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "m1engine/core/config.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"

namespace m1engine {

// ---------------------------------------------------------------------------
// Manifest reader and bundle locator (schema v1; see
// tools/q4m/manifest.py and tools/q4m/manifest_schema.json).
//
// `Manifest::load` reads and validates `<bundle_dir>/manifest.json` (or the
// manifest `.json` file itself when given one) and returns a typed view of
// it. It performs no Metal work and copies no weight payloads: the bundle
// binary files are located later through `paths()` and the per-tensor /
// per-expert offsets recorded here. Validation is internal to the manifest
// document (structure, versions, alignment, ordering, slice arithmetic and
// totals); it does not open the bundle binaries and does not decode
// `expert_index.bin` (the packer's `verify` does that offline).
//
// MIXED EXPERT QUANTS -- READ THIS BEFORE USING `quant` ON AN EXPERT.
// Gate, up and down slices of one expert routinely have *different* quant
// types, and the combination varies by layer (in the shipped shards:
// e.g. gate IQ2_XXS / up IQ2_XXS / down IQ2_XS in some
// layers, gate IQ2_XS / up IQ2_S / down IQ2_S in others). A single quant
// field therefore cannot describe a whole expert record. By definition in
// layout.py / manifest.py / manifest.json:
//
//   * the 24-byte binary record's `quant_type` (and `ExpertIndexEntry::quant`
//     here, and the manifest expert entry's `"quant"` string) is the *gate*
//     slice's quant, as an engine-enum value in the binary record and as a
//     GGUF name string in the JSON;
//   * the per-slice quants live only in the manifest `experts[]` entries as
//     `gate_quant` / `up_quant` / `down_quant` (here: `gate_quant`,
//     `up_quant`, `down_quant` on ExpertIndexEntry), together with the
//     per-slice byte counts `gate_bytes` / `up_bytes` / `down_bytes`.
//
// Code that decodes an expert must dispatch gate, up and down slices on
// their own quants and lengths, in that fixed order inside the record;
// treating `quant` as the quant of all three slices is a bug.
// ---------------------------------------------------------------------------

enum class TensorClass : std::uint16_t {
    Resident,
    Mtp,
    Expert,
    Ple,
    Rope,
    Other,
};

// Stable names, identical to the strings in manifest.json ("Resident", ...).
[[nodiscard]] std::string_view tensor_class_name(TensorClass cls) noexcept;

// Engine-enum name for a QuantType ("IQ2_XXS", ..., "BF16", "Unknown").
// This is NOT the GGUF quant id; see ENGINE_QUANT_BY_NAME in layout.py.
[[nodiscard]] std::string_view quant_type_name(QuantType quant) noexcept;

// Maps a GGUF quant name to its engine enum value. Returns nullopt for
// names the engine enum cannot represent (e.g. "F32", "F16"): ordinary
// tensors in the bundle may carry such quants (norms are F32), so tensor
// parsing keeps the original name alongside the enum (see TensorDesc) and
// only expert slices -- whose quants the packer already required to be
// representable -- are rejected when unrepresentable.
[[nodiscard]] std::optional<QuantType> quant_type_from_name(std::string_view name) noexcept;

inline constexpr std::uint16_t kGlobalLayer = 0xFFFFu;  // layer of a global tensor

struct TensorDesc {
    std::string name;
    // GGUF quant name exactly as written in the manifest ("F32", "Q8_0",
    // ...). This string is authoritative; `quant` is its engine-enum
    // mapping when one exists.
    std::string quant_name;
    QuantType quant = QuantType::Unknown;  // Unknown iff quant_name has no engine value
    TensorClass cls = TensorClass::Other;
    std::string file;  // bundle basename, e.g. "core_resident.bin"
    std::array<std::uint64_t, 4> shape{};
    std::uint32_t n_dims = 0;
    std::uint64_t file_offset = 0;  // manifest "offset", from the start of `file`
    std::uint64_t bytes = 0;
    // 0..40 for block tensors (40 trunk layers + the MTP block 40), or
    // kGlobalLayer (0xFFFF) for global tensors (manifest layer null).
    std::uint16_t layer = kGlobalLayer;
    // Stacked trunk-expert tensors only (cls == Expert); zero otherwise.
    // `bytes`/`file_offset` describe expert 0's slice only; expert e's
    // slice of this tensor is at
    // experts[e].offset + slice_offset_in_record in `file`, and the whole
    // source tensor spans slice_bytes * stacked_experts bytes.
    std::uint64_t stacked_experts = 0;
    std::uint64_t slice_bytes = 0;
    std::uint64_t slice_offset_in_record = 0;

    // Logical (unpadded, source) payload bytes: for a stacked expert tensor
    // slice_bytes * stacked_experts, otherwise `bytes`.
    [[nodiscard]] std::uint64_t logical_bytes() const noexcept {
        return cls == TensorClass::Expert ? slice_bytes * stacked_experts : bytes;
    }
};

// One routed trunk expert, from manifest.json `experts[]` in layer-major
// order. The first four fields mirror the compact fields of the 24-byte
// binary expert_index.bin record (offset u64, bytes u32, quant_type u16,
// flags u16, little-endian "<QIHHHHI", which additionally carries layer,
// expert and reserved=0); the remaining fields exist only in the JSON.
//
// `quant` is the GATE slice's quant -- the same meaning as the binary
// record's quant_type (engine enum) -- NOT the quant of the whole record.
// Use `up_quant` / `down_quant` (and gate_bytes / up_bytes / down_bytes)
// for the other slices. Invariants enforced at load: quant == gate_quant,
// unpadded_bytes == gate_bytes + up_bytes + down_bytes, and
// bytes == align_up(unpadded_bytes, 4096) with `offset` 4096-aligned at the
// cumulative padded position of the record in experts_4k.bin. The record
// payload is the gate slice, then the up slice, then the down slice, then
// zero padding to a 4096 multiple.
struct ExpertIndexEntry {
    std::uint64_t offset = 0;  // in experts_4k.bin, 4096-aligned
    std::uint32_t bytes = 0;   // padded record length
    QuantType quant = QuantType::Unknown;  // GATE slice quant; see above
    std::uint16_t flags = 0;
    std::uint16_t layer = 0;
    std::uint16_t expert = 0;
    std::uint32_t global_id = 0;  // layer * experts_per_layer + expert
    QuantType gate_quant = QuantType::Unknown;  // == quant
    QuantType up_quant = QuantType::Unknown;
    QuantType down_quant = QuantType::Unknown;
    std::uint64_t gate_bytes = 0;
    std::uint64_t up_bytes = 0;
    std::uint64_t down_bytes = 0;
    std::uint64_t unpadded_bytes = 0;
};

// Optional architecture block of the manifest (values may be null there).
struct ManifestArchitecture {
    std::optional<std::uint32_t> block_count;
    std::optional<std::uint32_t> expert_count;
    std::optional<std::uint32_t> active_experts;
    std::optional<std::uint32_t> q_heads;
    std::optional<std::uint32_t> kv_heads;
    std::optional<std::uint32_t> head_dim;
    std::optional<std::uint32_t> qsa_layers;
    std::optional<std::uint32_t> deltanet_layers;
    std::optional<std::uint32_t> vocab_size;
    std::optional<std::uint32_t> split_count;
};

class Manifest {
public:
    Manifest() = default;

    // Loads and validates a bundle manifest. `bundle_dir` may be the bundle
    // directory (manifest.json inside it is read) or the path of a
    // manifest.json file itself. An empty path is InvalidArgument; a
    // missing manifest/file is NotFound; a non-object document ("bad
    // magic"), truncated or otherwise malformed JSON, a wrong schema
    // version/page_size (Unsupported), duplicate tensor names, unaligned
    // (non-stacked) tensor or expert offsets, out-of-range layer ids, and
    // every other schema or cross-field inconsistency described in
    // manifest_schema.json is InvalidArgument. No exceptions escape.
    [[nodiscard]] static Result<Manifest> load(const std::filesystem::path& bundle_dir);

    [[nodiscard]] const BundlePaths& paths() const noexcept { return paths_; }
    [[nodiscard]] std::span<const TensorDesc> tensors() const noexcept { return tensors_; }
    [[nodiscard]] std::span<const ExpertIndexEntry> experts() const noexcept { return experts_; }
    [[nodiscard]] const ManifestArchitecture& architecture() const noexcept {
        return architecture_;
    }

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint64_t page_size() const noexcept { return page_size_; }

    // Bundle file sizes as recorded in the manifest ("files" block);
    // 0 for a name that is not one of the four bundle files.
    [[nodiscard]] std::uint64_t file_size(std::string_view basename) const noexcept;

    // Total bundle bytes: the sum of the four manifest file sizes.
    [[nodiscard]] std::uint64_t total_bytes() const noexcept;

    // Logical payload bytes for one tensor class, recomputed from the
    // tensor list (stacked expert tensors count slice_bytes *
    // stacked_experts, per the manifest totals semantics). Load rejects a
    // manifest whose declared totals differ from these values.
    [[nodiscard]] std::uint64_t bytes_by_class(TensorClass cls) const noexcept;

    // Linear lookup by exact tensor name; nullptr when absent.
    [[nodiscard]] const TensorDesc* find(std::string_view name) const noexcept;

    // Lookup by (layer, expert); nullptr when out of range. `quant` on the
    // returned entry is the gate slice's quant (see ExpertIndexEntry).
    [[nodiscard]] const ExpertIndexEntry* expert(layer_id layer, expert_id expert) const noexcept;

private:
    [[nodiscard]] static Result<Manifest> load_impl(const std::filesystem::path& bundle_dir);

    BundlePaths paths_;
    std::vector<TensorDesc> tensors_;
    std::vector<ExpertIndexEntry> experts_;
    // (basename, bytes) pairs for the four bundle files, manifest order.
    std::vector<std::pair<std::string, std::uint64_t>> files_;
    ManifestArchitecture architecture_;
    std::uint32_t version_ = 1;
    std::uint64_t page_size_ = 4096;
    std::uint32_t experts_per_layer_ = 0;  // inferred, 0 when no experts
    std::uint16_t first_layer_ = 0;
};

// Convenience forwarder to Manifest::load.
[[nodiscard]] Result<Manifest> load_manifest(const std::filesystem::path& bundle_dir);

}  // namespace m1engine
