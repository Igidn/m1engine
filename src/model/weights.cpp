#include "m1engine/model/weights.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <new>
#include <string>
#include <unordered_set>
#include <utility>

#include <unistd.h>

#include "m1engine/io/file.hpp"
#include "m1engine/io/pager.hpp"

namespace m1engine {

namespace {

constexpr std::uint64_t kPage = 4096;
constexpr std::uint32_t kPagerChunkBytes = 1u << 20;  // multiple of kPage

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    return (value + (alignment - 1)) & ~(alignment - 1);
}

// align_up that reports overflow instead of wrapping (a wrapped-to-zero
// carve size would fail later with a misleading error).
[[nodiscard]] std::optional<std::uint64_t> checked_align_up(
    std::uint64_t value, std::uint64_t alignment) noexcept {
    if (value > std::numeric_limits<std::uint64_t>::max() - (alignment - 1)) {
        return std::nullopt;
    }
    return align_up(value, alignment);
}

[[nodiscard]] bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    out = a + b;
    return out >= a;
}

// (GGUF name, block elements, block bytes). A block size of 1 element
// means bytes_per_elem == block_bytes. Mirrors the GGUF block table the
// packer uses; names absent here skip shape/size validation at bind.
struct QuantBlockInfo {
    std::string_view name;
    std::uint64_t block_elems;
    std::uint64_t block_bytes;
};

constexpr std::array<QuantBlockInfo, 36> kQuantBlocks{{
    {"F32", 1, 4},
    {"F16", 1, 2},
    {"BF16", 1, 2},
    {"F64", 1, 8},
    {"I8", 1, 1},
    {"I16", 1, 2},
    {"I32", 1, 4},
    {"I64", 1, 8},
    {"F8_E4M3", 1, 1},
    {"Q4_0", 32, 18},
    {"Q4_1", 32, 20},
    {"Q5_0", 32, 22},
    {"Q5_1", 32, 24},
    {"Q8_0", 32, 34},
    {"Q8_1", 32, 36},
    {"IQ4_NL", 32, 18},
    {"MXFP4", 32, 17},
    {"NVFP4", 64, 36},
    {"Q2_0", 64, 18},
    {"Q1_0", 128, 18},
    {"Q2_K", 256, 84},
    {"Q3_K", 256, 110},
    {"Q4_K", 256, 144},
    {"Q5_K", 256, 176},
    {"Q6_K", 256, 210},
    {"Q8_K", 256, 292},
    {"IQ2_XXS", 256, 66},
    {"IQ2_XS", 256, 74},
    {"IQ3_XXS", 256, 98},
    {"IQ1_S", 256, 50},
    {"IQ3_S", 256, 110},
    {"IQ2_S", 256, 82},
    {"IQ4_XS", 256, 136},
    {"IQ1_M", 256, 56},
    {"TQ1_0", 256, 54},
    {"TQ2_0", 256, 66},
}};

[[nodiscard]] const QuantBlockInfo* quant_block_info(std::string_view name) noexcept {
    for (const QuantBlockInfo& info : kQuantBlocks) {
        if (info.name == name) {
            return &info;
        }
    }
    return nullptr;
}

// Expected payload bytes for `elems` elements, or nullopt on overflow.
[[nodiscard]] std::optional<std::uint64_t> expected_bytes(std::uint64_t elems,
                                                          const QuantBlockInfo& info) noexcept {
    const std::uint64_t blocks =
        elems / info.block_elems + (elems % info.block_elems != 0 ? 1 : 0);
    std::uint64_t out = 0;
    if (!checked_mul(blocks, info.block_bytes, out)) {
        return std::nullopt;
    }
    return out;
}

// Bundle basename -> BundlePaths field. nullptr for an unknown basename.
[[nodiscard]] const std::filesystem::path* bundle_path_for(const Manifest& manifest,
                                                           std::string_view basename) noexcept {
    const BundlePaths& paths = manifest.paths();
    if (basename == "core_resident.bin") {
        return &paths.core_resident;
    }
    if (basename == "experts_4k.bin") {
        return &paths.experts;
    }
    if (basename == "expert_index.bin") {
        return &paths.expert_index;
    }
    if (basename == "engram_ple.bin") {
        return &paths.ple;
    }
    // No kv_nvme.swap entry: the manifest declares only the four bundle
    // files above, and kv swap is not a weight file.
    return nullptr;
}

// The binding rule: core_resident.bin tensors bind (Mtp class into the
// Mtp region, everything else into Backbone); all other files stay
// file-resolved.
[[nodiscard]] std::optional<RegionKind> bind_region_for(const TensorDesc& desc) noexcept {
    if (desc.file != "core_resident.bin") {
        return std::nullopt;
    }
    if (desc.cls == TensorClass::Mtp) {
        return RegionKind::Mtp;
    }
    return RegionKind::Backbone;
}

[[nodiscard]] Status validate_tensor(const Manifest& manifest, const TensorDesc& desc) {
    if (desc.bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "tensor has zero bytes");
    }
    if (desc.n_dims == 0 || desc.n_dims > 4) {
        return Status::error(StatusCode::InvalidArgument, "tensor rank out of range");
    }
    if (!checked_align_up(desc.bytes, kPage).has_value()) {
        return Status::error(StatusCode::InvalidArgument,
                             "tensor size overflows page alignment");
    }
    if (bundle_path_for(manifest, desc.file) == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "tensor file basename is unknown");
    }
    std::uint64_t elems = 1;
    for (std::uint32_t i = 0; i < desc.n_dims; ++i) {
        if (desc.shape[i] == 0) {
            return Status::error(StatusCode::InvalidArgument, "tensor shape dimension is zero");
        }
        if (!checked_mul(elems, desc.shape[i], elems)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "tensor element count overflows");
        }
    }
    std::uint64_t end = 0;
    const std::uint64_t file_size = manifest.file_size(desc.file);
    if (!checked_add(desc.file_offset, desc.bytes, end) || end > file_size) {
        return Status::error(StatusCode::InvalidArgument,
                             "tensor extends past its bundle file");
    }
    const QuantBlockInfo* info = quant_block_info(desc.quant_name);
    if (info == nullptr) {
        return Status::ok();  // unknown quant name: size validation skipped
    }
    if (desc.cls == TensorClass::Expert) {
        if (desc.stacked_experts == 0 || desc.slice_bytes == 0 ||
            desc.bytes != desc.slice_bytes) {
            return Status::error(StatusCode::InvalidArgument,
                                 "stacked expert tensor slice sizes are invalid");
        }
        if (elems % desc.stacked_experts != 0) {
            return Status::error(StatusCode::InvalidArgument,
                                 "stacked expert tensor elements do not divide by expert count");
        }
        const auto expected = expected_bytes(elems / desc.stacked_experts, *info);
        if (!expected || *expected != desc.slice_bytes) {
            return Status::error(StatusCode::InvalidArgument,
                                 "tensor shape and quant size disagree");
        }
        return Status::ok();
    }
    const auto expected = expected_bytes(elems, *info);
    if (!expected || *expected != desc.bytes) {
        return Status::error(StatusCode::InvalidArgument,
                             "tensor shape and quant size disagree");
    }
    return Status::ok();
}

// Plain pread loop into a host-visible arena span. Used where a pager read
// cannot be expressed (unaligned offset, or a rounded read that would run
// past the manifest-declared end of file).
[[nodiscard]] Status read_with_pread(int fd, std::uint64_t offset, std::span<std::byte> dst) {
    std::uint64_t done = 0;
    while (done < dst.size()) {
        const std::size_t want =
            static_cast<std::size_t>(std::min<std::uint64_t>(
                dst.size() - done, std::numeric_limits<std::size_t>::max()));
        const ssize_t n = ::pread(fd, dst.data() + done, want,
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Status::error(StatusCode::IoError, "pread failed during weight binding");
        }
        if (n == 0) {
            return Status::error(StatusCode::IoError,
                                 "short read during weight binding");
        }
        done += static_cast<std::uint64_t>(n);
    }
    return Status::ok();
}

}  // namespace

const TensorView* WeightTable::find(std::string_view name) const noexcept {
    // unordered_map::find is allocation-free; its throwing overloads are
    // not used and std::hash<string_view> does not throw.
    const auto it = index_.find(name);
    if (it == index_.end() || it->second >= views_.size()) {
        return nullptr;
    }
    return &views_[it->second];
}

Result<const TensorView*> WeightTable::require(std::string_view name) const {
    const TensorView* view = find(name);
    if (view == nullptr) {
        return Result<const TensorView*>::error(StatusCode::NotFound,
                                                 "tensor not found in weight table");
    }
    return Result<const TensorView*>::ok(view);
}

Result<ExpertSliceView> WeightTable::expert_slice(std::string_view tensor_name,
                                                  expert_id expert) const {
    const TensorView* view = find(tensor_name);
    if (view == nullptr) {
        return Result<ExpertSliceView>::error(StatusCode::NotFound,
                                              "tensor not found in weight table");
    }
    return expert_slice(*view, expert);
}

Result<ExpertSliceView> WeightTable::expert_slice(const TensorView& view,
                                                  expert_id expert) const {
    using ResultType = Result<ExpertSliceView>;
    const TensorDesc* desc = view.desc;
    if (desc == nullptr) {
        return ResultType::error(StatusCode::InvalidArgument, "expert slice view is empty");
    }
    if (desc->cls != TensorClass::Expert) {
        return ResultType::error(StatusCode::InvalidArgument,
                                 "tensor is not a stacked expert tensor");
    }
    if (desc->file != "experts_4k.bin") {
        // Stacked expert tensors always live in experts_4k.bin; the
        // returned file_offset is defined in that file.
        return ResultType::error(StatusCode::InvalidArgument,
                                 "stacked expert tensor is not in experts_4k.bin");
    }
    if (manifest_ == nullptr) {
        return ResultType::error(StatusCode::Internal, "weight table has no manifest");
    }
    if (expert >= desc->stacked_experts) {
        return ResultType::error(StatusCode::InvalidArgument,
                                 "expert id is past the stacked expert count");
    }
    const ExpertIndexEntry* entry = manifest_->expert(desc->layer, expert);
    if (entry == nullptr) {
        return ResultType::error(StatusCode::NotFound, "expert index entry not found");
    }
    const std::uint64_t up_start = entry->gate_bytes;
    const std::uint64_t down_start = entry->gate_bytes + entry->up_bytes;
    ExpertSliceView out;
    out.desc = desc;
    out.entry = entry;
    out.bytes = desc->slice_bytes;
    if (desc->slice_offset_in_record == 0) {
        out.role = ExpertSliceRole::Gate;
        out.quant = entry->gate_quant;
        if (desc->slice_bytes != entry->gate_bytes) {
            return ResultType::error(StatusCode::InvalidArgument,
                                     "expert slice size disagrees with index entry");
        }
    } else if (desc->slice_offset_in_record == up_start) {
        out.role = ExpertSliceRole::Up;
        out.quant = entry->up_quant;
        if (desc->slice_bytes != entry->up_bytes) {
            return ResultType::error(StatusCode::InvalidArgument,
                                     "expert slice size disagrees with index entry");
        }
    } else if (desc->slice_offset_in_record == down_start) {
        out.role = ExpertSliceRole::Down;
        out.quant = entry->down_quant;
        if (desc->slice_bytes != entry->down_bytes) {
            return ResultType::error(StatusCode::InvalidArgument,
                                     "expert slice size disagrees with index entry");
        }
    } else {
        return ResultType::error(StatusCode::InvalidArgument,
                                 "expert slice offset is not a slice boundary");
    }
    std::uint64_t offset = 0;
    if (!checked_add(entry->offset, desc->slice_offset_in_record, offset)) {
        return ResultType::error(StatusCode::InvalidArgument,
                                 "expert slice offset overflows");
    }
    out.file_offset = offset;
    return ResultType::ok(out);
}

WeightTableStats WeightTable::stats() const {
    WeightTableStats out;
    out.tensors_total = views_.size();
    for (const TensorView& view : views_) {
        if (view.desc == nullptr) {
            continue;
        }
        if (view.desc->cls == TensorClass::Expert) {
            std::uint64_t logical = 0;
            (void)checked_mul(view.desc->slice_bytes, view.desc->stacked_experts, logical);
            out.expert_logical_bytes += logical;
        }
        if (view.resident() && view.region.has_value()) {
            ++out.bound_count;
            if (*view.region == RegionKind::Mtp) {
                out.bound_bytes_mtp += view.desc->bytes;
            } else if (*view.region == RegionKind::Backbone) {
                out.bound_bytes_backbone += view.desc->bytes;
            }
        } else {
            ++out.unbound_count;
        }
    }
    return out;
}

Result<WeightTable> bind_weights(const Manifest& manifest, Arena& arena, Pager& pager) {
    using ResultType = Result<WeightTable>;
    try {
        // ---- Phase 1: validation. No carves, no reads; arena untouched. ----
        std::unordered_set<std::string_view> seen;
        seen.reserve(manifest.tensors().size() * 2);
        std::uint64_t backbone_carve = 0;
        std::uint64_t mtp_carve = 0;
        for (const TensorDesc& desc : manifest.tensors()) {
            if (!seen.insert(desc.name).second) {
                return ResultType::error(StatusCode::InvalidArgument,
                                         "duplicate tensor name in manifest");
            }
            const Status valid = validate_tensor(manifest, desc);
            if (!valid) {
                return ResultType::error(valid);
            }
            const std::optional<RegionKind> region = bind_region_for(desc);
            if (region.has_value()) {
                const std::optional<std::uint64_t> padded = checked_align_up(desc.bytes, kPage);
                if (!padded.has_value()) {
                    return ResultType::error(StatusCode::InvalidArgument,
                                             "tensor size overflows page alignment");
                }
                std::uint64_t& total = (*region == RegionKind::Mtp) ? mtp_carve : backbone_carve;
                if (!checked_add(total, *padded, total)) {
                    return ResultType::error(StatusCode::OutOfMemory,
                                             "bound tensors overflow arena region accounting");
                }
            }
        }
        if (backbone_carve > arena.reserved(RegionKind::Backbone) ||
            mtp_carve > arena.reserved(RegionKind::Mtp)) {
            return ResultType::error(StatusCode::OutOfMemory,
                                     "bound tensors exceed arena region capacity");
        }

        WeightTable table;
        table.manifest_ = &manifest;
        table.views_.reserve(manifest.tensors().size());
        table.index_.reserve(manifest.tensors().size() * 2);
        for (const TensorDesc& desc : manifest.tensors()) {
            TensorView view;
            view.desc = &desc;
            table.index_.emplace(desc.name, table.views_.size());
            table.views_.push_back(view);
        }

        // ---- Phase 2: open every bound tensor's file before the first carve.
        struct OpenFile {
            std::string_view basename;
            File file;
        };
        std::vector<OpenFile> open_files;
        const auto fd_for = [&](std::string_view basename) noexcept -> int {
            for (const OpenFile& open : open_files) {
                if (open.basename == basename) {
                    return open.file.fd();
                }
            }
            return -1;
        };
        for (const TensorDesc& desc : manifest.tensors()) {
            if (!bind_region_for(desc).has_value() || fd_for(desc.file) >= 0) {
                continue;
            }
            const std::filesystem::path* path = bundle_path_for(manifest, desc.file);
            if (path == nullptr) {
                return ResultType::error(StatusCode::InvalidArgument,
                                         "tensor file basename is unknown");
            }
            auto opened = pager.open(path->string());
            if (!opened) {
                return ResultType::error(opened.status());
            }
            open_files.push_back(OpenFile{desc.file, std::move(*opened)});
        }

        // ---- Phase 3: carve. From here a failure may leave the arena
        // partially carved; the caller discards the arena (see header). ----
        struct PendingRead {
            std::size_t view_index = 0;
            std::uint64_t file_offset = 0;
            std::uint64_t bytes = 0;       // tensor payload bytes
            std::uint64_t rounded = 0;     // align_up(bytes, kPage)
            std::byte* carve_data = nullptr;
            int fd = -1;
            bool via_pager = false;
        };
        std::vector<PendingRead> pending;
        pending.reserve(table.views_.size());
        for (std::size_t i = 0; i < table.views_.size(); ++i) {
            TensorView& view = table.views_[i];
            const TensorDesc& desc = *view.desc;
            const std::optional<RegionKind> region = bind_region_for(desc);
            if (!region.has_value()) {
                continue;
            }
            const std::optional<std::uint64_t> rounded_opt =
                checked_align_up(desc.bytes, kPage);
            if (!rounded_opt.has_value()) {
                return ResultType::error(StatusCode::InvalidArgument,
                                         "tensor size overflows page alignment");
            }
            const std::uint64_t rounded = *rounded_opt;
            auto carved = arena.allocate(*region, rounded, kPage);
            if (!carved) {
                return ResultType::error(carved.status());
            }
            view.region = region;
            view.data = carved->bytes.subspan(0, static_cast<std::size_t>(desc.bytes));

            PendingRead read;
            read.view_index = i;
            read.file_offset = desc.file_offset;
            read.bytes = desc.bytes;
            read.rounded = rounded;
            read.carve_data = carved->bytes.data();
            read.fd = fd_for(desc.file);
            const std::uint64_t remaining = manifest.file_size(desc.file) - desc.file_offset;
            read.via_pager = desc.file_offset % kPage == 0 && rounded <= remaining &&
                             rounded <= std::numeric_limits<std::uint32_t>::max();
            pending.push_back(read);
        }

        // ---- Phase 4a: pager reads (1 MiB chunks; tag = tensor index). ----
        std::vector<ReadOp> ops;
        for (const PendingRead& read : pending) {
            if (!read.via_pager) {
                continue;
            }
            for (std::uint64_t done = 0; done < read.rounded;) {
                const std::uint64_t chunk =
                    std::min<std::uint64_t>(kPagerChunkBytes, read.rounded - done);
                ReadOp op;
                op.fd = read.fd;
                op.offset = read.file_offset + done;
                op.bytes = static_cast<std::uint32_t>(chunk);
                op.dst = read.carve_data + done;
                op.tag = read.view_index;
                ops.push_back(op);
                done += chunk;
            }
        }
        if (!ops.empty()) {
            const Status submitted = pager.submit(ops);
            if (!submitted) {
                return ResultType::error(submitted);
            }
            std::vector<std::uint64_t> delivered(table.views_.size(), 0);
            std::size_t completed = 0;
            std::array<ReadResult, 16> buffer{};
            while (completed < ops.size()) {
                auto waited = pager.wait(buffer, 1000);
                if (!waited) {
                    return ResultType::error(waited.status());
                }
                const std::span<ReadResult> results = *waited;
                if (results.empty()) {
                    continue;  // timeout with work outstanding: keep waiting
                }
                for (const ReadResult& result : results) {
                    ++completed;
                    if (!result.status) {
                        return ResultType::error(StatusCode::IoError,
                                                 "pager read failed during weight binding");
                    }
                    if (result.tag >= delivered.size()) {
                        return ResultType::error(StatusCode::Internal,
                                                 "pager returned an unknown tag during weight binding");
                    }
                    delivered[static_cast<std::size_t>(result.tag)] += result.bytes;
                }
            }
            for (const PendingRead& read : pending) {
                if (!read.via_pager) {
                    continue;
                }
                if (delivered[read.view_index] < read.bytes) {
                    return ResultType::error(StatusCode::IoError,
                                             "short pager read during weight binding");
                }
            }
        }

        // ---- Phase 4b: pread fallback for the remaining tensors. ----
        for (const PendingRead& read : pending) {
            if (read.via_pager) {
                continue;
            }
            const Status read_status = read_with_pread(
                read.fd, read.file_offset,
                std::span<std::byte>(read.carve_data, static_cast<std::size_t>(read.bytes)));
            if (!read_status) {
                return ResultType::error(read_status);
            }
        }

        return ResultType::ok(std::move(table));
    } catch (const std::bad_alloc&) {
        return ResultType::error(StatusCode::OutOfMemory, "out of memory");
    }
}

}  // namespace m1engine
