// Checks for the weight table: binding manifest tensors into arena
// regions through the pager, file-resolved expert/Ple views, expert slice
// resolution, and validation failures that must leave the arena untouched.
// Objective-C++ because Arena::create needs a MetalContext, as in
// tests/mem.

#import <Foundation/Foundation.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "m1engine/io/manifest.hpp"
#include "m1engine/io/pager.hpp"
#include "m1engine/mem/arena.hpp"
#include "m1engine/metal/context.hpp"
#include "m1engine/model/weights.hpp"

namespace {

using namespace m1engine;

int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::printf("FAIL (line %d): %s\n", line, expression);
        ++failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

constexpr std::uint64_t kPage = 4096;

std::uint64_t align_up(std::uint64_t v) { return (v + kPage - 1) & ~(kPage - 1); }

enum class Mutation { None, BadShape, ZeroBytes, UnknownFile };

struct TensorSpec {
    std::string name;
    std::string cls;
    std::string quant;
    std::vector<std::uint64_t> shape;
    std::string file;
    std::uint64_t bytes = 0;
    std::optional<std::uint64_t> layer;
    std::uint64_t offset = 0;
    std::uint8_t seed = 0;
    // Stacked expert tensors only.
    std::uint64_t stacked_experts = 0;
    std::uint64_t slice_bytes = 0;
    std::uint64_t slice_offset = 0;
};

struct ExpertLayerSpec {
    std::uint32_t layer;
    std::array<const char*, 3> quants;       // gate, up, down
    std::array<std::uint64_t, 3> slices;     // gate, up, down bytes
};

struct Fixture {
    std::string json;
    std::vector<std::uint8_t> core_payload;
    std::uint64_t experts_bytes = 0;
    std::uint64_t ple_bytes = 0;
    std::vector<TensorSpec> specs;  // whole tensors (incl. Ple) for patterns
};

std::string shape_json(const std::vector<std::uint64_t>& shape) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out << ", ";
        out << shape[i];
    }
    out << "]";
    return out.str();
}

std::size_t class_index(const std::string& cls) {
    if (cls == "Resident") return 0;
    if (cls == "Mtp") return 1;
    if (cls == "Expert") return 2;
    if (cls == "Ple") return 3;
    if (cls == "Rope") return 4;
    return 5;
}

Fixture build_fixture(Mutation mutation) {
    Fixture fx;
    constexpr std::uint32_t kEpl = 3;
    constexpr std::uint64_t kPleRows = 2;

    std::vector<TensorSpec> core = {
        {"blk.0.hc_attn_norm.weight", "Resident", "F32", {32}, "core_resident.bin", 128, 0, 0, 0x11},
        {"blk.0.attn_q.weight", "Resident", "Q8_0", {64, 32}, "core_resident.bin", 2176, 0, 0, 0x22},
        {"blk.40.nextn.eh_proj.weight", "Mtp", "Q4_K", {32, 32}, "core_resident.bin", 576, 40, 0, 0x33},
        {"blk.0.rope_freqs.weight", "Rope", "F32", {16}, "core_resident.bin", 64, 0, 0, 0x44},
        // >2 MiB resident tensor: forces the 1 MiB pager chunk loop to
        // iterate more than once and exercises per-tag byte aggregation
        // across chunks (production tensors are this size and larger).
        {"blk.0.big_proj.weight", "Resident", "F32", {600000}, "core_resident.bin", 2400000, 0, 0,
         0x77},
        // Odd size, and the last whole tensor: it ends exactly at the end
        // of core_resident.bin, exercising the rounded-read EOF fallback.
        {"mystery.weight", "Other", "BF16", {37}, "core_resident.bin", 74, std::nullopt, 0, 0x55},
    };
    if (mutation == Mutation::BadShape) {
        core[1].shape = {65, 32};  // Q8_0 expectation 2210 != 2176 bytes
    } else if (mutation == Mutation::ZeroBytes) {
        core[1].bytes = 0;
    } else if (mutation == Mutation::UnknownFile) {
        core[5].file = "bogus.bin";
    }

    std::uint64_t cursor = 0;
    for (TensorSpec& t : core) {
        t.offset = align_up(cursor);
        cursor = t.offset + t.bytes;
    }
    const std::uint64_t core_bytes = cursor;
    fx.core_payload.assign(static_cast<std::size_t>(core_bytes), 0xEE);
    for (const TensorSpec& t : core) {
        for (std::uint64_t i = 0; i < t.bytes; ++i) {
            fx.core_payload[static_cast<std::size_t>(t.offset + i)] =
                static_cast<std::uint8_t>(t.seed + i * 31u);
        }
    }

    // Expert layers: slice quants differ within each record.
    const std::vector<ExpertLayerSpec> layers = {
        {0, {"IQ2_XXS", "IQ2_XS", "Q8_0"}, {528, 592, 2176}},
        {1, {"Q4_K", "IQ2_S", "BF16"}, {1152, 656, 4096}},
    };
    std::vector<std::uint64_t> layer_padded;
    std::vector<std::uint64_t> layer_base;
    std::uint64_t expert_cursor = 0;
    for (const ExpertLayerSpec& l : layers) {
        layer_base.push_back(expert_cursor);
        const std::uint64_t padded =
            align_up(l.slices[0] + l.slices[1] + l.slices[2]);
        layer_padded.push_back(padded);
        expert_cursor += padded * kEpl;
    }
    fx.experts_bytes = expert_cursor;

    TensorSpec ple{"per_layer_token_embd.weight", "Ple", "IQ4_NL", {kPleRows, 128},
                   "engram_ple.bin", kPleRows * 72, std::nullopt, 0, 0x66};
    fx.ple_bytes = align_up(ple.bytes);

    std::vector<TensorSpec> all = core;
    all.push_back(ple);

    std::vector<TensorSpec> stacked;
    const char* role_names[3] = {"gate", "up", "down"};
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const ExpertLayerSpec& l = layers[li];
        std::uint64_t slice_off = 0;
        for (int role = 0; role < 3; ++role) {
            TensorSpec s;
            s.name = "blk." + std::to_string(l.layer) + ".ffn_" + role_names[role] +
                     "_exps.weight";
            s.cls = "Expert";
            s.quant = l.quants[role];
            s.shape = role == 2 ? std::vector<std::uint64_t>{kEpl, 32, 64}
                                : std::vector<std::uint64_t>{kEpl, 64, 32};
            s.file = "experts_4k.bin";
            s.bytes = l.slices[role];
            s.layer = l.layer;
            s.offset = layer_base[li] + slice_off;
            s.stacked_experts = kEpl;
            s.slice_bytes = l.slices[role];
            s.slice_offset = slice_off;
            stacked.push_back(s);
            slice_off += l.slices[role];
        }
    }

    std::array<std::uint64_t, 6> by_class{};
    for (const TensorSpec& t : all) {
        by_class[class_index(t.cls)] += t.bytes;
    }
    for (const TensorSpec& t : stacked) {
        by_class[class_index(t.cls)] += t.slice_bytes * t.stacked_experts;
    }
    fx.specs = all;

    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": 1,\n";
    out << "  \"page_size\": 4096,\n";
    out << "  \"files\": {\n";
    out << "    \"core_resident.bin\": {\"bytes\": " << core_bytes << "},\n";
    out << "    \"experts_4k.bin\": {\"bytes\": " << fx.experts_bytes << "},\n";
    out << "    \"expert_index.bin\": {\"bytes\": " << (layers.size() * kEpl * 24) << "},\n";
    out << "    \"engram_ple.bin\": {\"bytes\": " << fx.ple_bytes << "}\n";
    out << "  },\n";
    out << "  \"expert_record\": {\n";
    out << "    \"size\": 24,\n";
    out << "    \"format\": \"<QIHHHHI\",\n";
    out << "    \"fields\": ["
           "{\"name\": \"offset\", \"type\": \"u64\", \"offset\": 0, \"bytes\": 8}, "
           "{\"name\": \"bytes\", \"type\": \"u32\", \"offset\": 8, \"bytes\": 4}, "
           "{\"name\": \"quant_type\", \"type\": \"u16\", \"offset\": 12, \"bytes\": 2}, "
           "{\"name\": \"flags\", \"type\": \"u16\", \"offset\": 14, \"bytes\": 2}, "
           "{\"name\": \"layer\", \"type\": \"u16\", \"offset\": 16, \"bytes\": 2}, "
           "{\"name\": \"expert\", \"type\": \"u16\", \"offset\": 18, \"bytes\": 2}, "
           "{\"name\": \"reserved\", \"type\": \"u32\", \"offset\": 20, \"bytes\": 4}],\n";
    out << "    \"quant_type\": \"engine enum value of the gate slice quant\",\n";
    out << "    \"quant_by_name\": {\"Unknown\": 0, \"IQ2_XXS\": 1, \"IQ2_XS\": 2, \"IQ2_S\": 3, "
           "\"IQ3_S\": 4, \"IQ4_XS\": 5, \"IQ4_NL\": 6, \"Q4_K\": 7, \"Q5_K\": 8, \"Q6_K\": 9, "
           "\"Q8_0\": 10, \"BF16\": 11}\n";
    out << "  },\n";
    out << "  \"tensors\": [\n";
    bool first = true;
    const auto emit = [&](const TensorSpec& t) {
        if (!first) out << ",\n";
        first = false;
        out << "    {\"name\": \"" << t.name << "\", \"class\": \"" << t.cls << "\", \"quant\": \""
            << t.quant << "\", \"shape\": " << shape_json(t.shape) << ", \"file\": \"" << t.file
            << "\", \"offset\": " << t.offset << ", \"bytes\": " << t.bytes << ", \"layer\": ";
        if (t.layer) out << *t.layer;
        else out << "null";
        if (t.cls == "Expert") {
            out << ", \"stacked_experts\": " << t.stacked_experts
                << ", \"slice_bytes\": " << t.slice_bytes
                << ", \"slice_offset_in_record\": " << t.slice_offset;
        }
        out << "}";
    };
    for (const TensorSpec& t : all) emit(t);
    for (const TensorSpec& t : stacked) emit(t);
    out << "\n  ],\n";
    out << "  \"experts\": [\n";
    bool first_expert = true;
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const ExpertLayerSpec& l = layers[li];
        const std::uint64_t unpadded = l.slices[0] + l.slices[1] + l.slices[2];
        for (std::uint32_t e = 0; e < kEpl; ++e) {
            if (!first_expert) out << ",\n";
            first_expert = false;
            out << "    {\"layer\": " << l.layer << ", \"expert\": " << e << ", \"global_id\": "
                << (l.layer * kEpl + e)
                << ", \"offset\": " << (layer_base[li] + e * layer_padded[li])
                << ", \"bytes\": " << layer_padded[li] << ", \"quant\": \"" << l.quants[0]
                << "\", \"flags\": 0, \"gate_quant\": \"" << l.quants[0] << "\", \"up_quant\": \""
                << l.quants[1] << "\", \"down_quant\": \"" << l.quants[2]
                << "\", \"gate_bytes\": " << l.slices[0] << ", \"up_bytes\": " << l.slices[1]
                << ", \"down_bytes\": " << l.slices[2] << ", \"unpadded_bytes\": " << unpadded
                << "}";
        }
    }
    out << "\n  ],\n";
    out << "  \"ple\": {\"tensor\": \"per_layer_token_embd.weight\", \"rows\": " << kPleRows
        << ", \"row_bytes\": 72, \"rows_per_page\": 56, \"pages\": " << (fx.ple_bytes / kPage)
        << ", \"bytes\": " << fx.ple_bytes << "},\n";
    out << "  \"totals\": {\n";
    out << "    \"bytes_by_class\": {\"Resident\": " << by_class[0] << ", \"Mtp\": " << by_class[1]
        << ", \"Expert\": " << by_class[2] << ", \"Ple\": " << by_class[3]
        << ", \"Rope\": " << by_class[4] << ", \"Other\": " << by_class[5] << "},\n";
    out << "    \"bytes_by_file\": {\"core_resident.bin\": " << core_bytes
        << ", \"experts_4k.bin\": " << fx.experts_bytes
        << ", \"expert_index.bin\": " << (layers.size() * kEpl * 24)
        << ", \"engram_ple.bin\": " << fx.ple_bytes << "},\n";
    out << "    \"tensor_count\": " << (all.size() + stacked.size()) << "\n";
    out << "  },\n";
    out << "  \"architecture\": {\"block_count\": 41, \"expert_count\": " << kEpl
        << ", \"active_experts\": 2, \"q_heads\": 16, \"kv_heads\": 2, \"head_dim\": 256, "
           "\"qsa_layers\": 10, \"deltanet_layers\": 30, \"vocab_size\": 248320, "
           "\"split_count\": 2}\n";
    out << "}\n";
    fx.json = out.str();
    return fx;
}

std::filesystem::path make_bundle(const std::filesystem::path& root, const std::string& name,
                                  const Fixture& fx) {
    const std::filesystem::path dir = root / name;
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "manifest.json", std::ios::binary);
        out << fx.json;
    }
    {
        std::ofstream out(dir / "core_resident.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(fx.core_payload.data()),
                  static_cast<std::streamsize>(fx.core_payload.size()));
    }
    const auto sparse = [&](const char* fname, std::uint64_t bytes) {
        std::ofstream out(dir / fname, std::ios::binary);
        out.close();
        std::error_code ec;
        std::filesystem::resize_file(dir / fname, bytes, ec);
        CHECK(!ec);
    };
    sparse("experts_4k.bin", fx.experts_bytes);
    sparse("expert_index.bin", 144);
    sparse("engram_ple.bin", fx.ple_bytes);
    return dir;
}

Result<std::unique_ptr<Arena>> make_arena(MetalContext& context,
                                          std::uint64_t total_bytes = 16ull << 20) {
    ArenaConfig config{};
    // Default 16 MiB: proportional Backbone share (~28%) is ~4.5 MiB,
    // which fits the fixture's >2 MiB tensor plus the small tensors.
    config.total_bytes = total_bytes;
    return Arena::create(context, config);
}

bool view_matches_payload(const TensorView* view, const Fixture& fx) {
    if (view == nullptr || view->desc == nullptr) {
        return false;
    }
    if (view->data.size() != view->desc->bytes) {
        return false;
    }
    return std::memcmp(view->data.data(),
                       fx.core_payload.data() + view->desc->file_offset,
                       static_cast<std::size_t>(view->desc->bytes)) == 0;
}

}  // namespace

int main() {
    auto created_context = MetalContext::create();
    CHECK(created_context.has_value());
    if (!created_context) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created_context);

    auto pager_created = Pager::create(PagerConfig{});
    CHECK(pager_created.has_value());
    if (!pager_created) {
        return 1;
    }
    auto pager = std::move(*pager_created);

    std::error_code ec;
    const std::filesystem::path root =
        std::filesystem::temp_directory_path(ec) /
        ("m1engine_weights_test_" + std::to_string(static_cast<long long>(::getpid())));
    CHECK(!ec);
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);

    // --- Valid fixture: full bind -------------------------------------------
    {
        const Fixture fx = build_fixture(Mutation::None);
        const auto dir = make_bundle(root, "valid", fx);
        auto loaded = Manifest::load(dir);
        CHECK(loaded);
        if (!loaded) {
            std::printf("valid fixture rejected by loader: %s\n",
                        loaded.status().message.data());
        } else {
            auto arena_created = make_arena(*context);
            CHECK(arena_created.has_value());
            auto arena = std::move(*arena_created);
            auto bound = bind_weights(*loaded, *arena, *pager);
            CHECK(bound.has_value());
            if (bound) {
                WeightTable& table = *bound;
                CHECK(table.views().size() == 13);

                const TensorView* norm = table.find("blk.0.hc_attn_norm.weight");
                CHECK(norm != nullptr && norm->resident());
                CHECK(norm != nullptr && norm->region == RegionKind::Backbone);
                CHECK(view_matches_payload(norm, fx));

                const TensorView* attn = table.find("blk.0.attn_q.weight");
                CHECK(attn != nullptr && attn->resident());
                CHECK(view_matches_payload(attn, fx));

                const TensorView* mtp = table.find("blk.40.nextn.eh_proj.weight");
                CHECK(mtp != nullptr && mtp->resident());
                CHECK(mtp != nullptr && mtp->region == RegionKind::Mtp);
                CHECK(view_matches_payload(mtp, fx));

                const TensorView* rope = table.find("blk.0.rope_freqs.weight");
                CHECK(rope != nullptr && rope->resident());
                CHECK(rope != nullptr && rope->region == RegionKind::Backbone);
                CHECK(view_matches_payload(rope, fx));

                // Multi-chunk pager tensor (>2 MiB): memcmp against the
                // on-disk payload like every other bound tensor.
                const TensorView* big = table.find("blk.0.big_proj.weight");
                CHECK(big != nullptr && big->resident());
                CHECK(big != nullptr && big->data.size() == 2400000);
                CHECK(big != nullptr && big->region == RegionKind::Backbone);
                CHECK(view_matches_payload(big, fx));

                // Last tensor, odd size, ending exactly at EOF.
                const TensorView* mystery = table.find("mystery.weight");
                CHECK(mystery != nullptr && mystery->resident());
                CHECK(mystery != nullptr && mystery->data.size() == 74);
                CHECK(view_matches_payload(mystery, fx));

                const TensorView* ple = table.find("per_layer_token_embd.weight");
                CHECK(ple != nullptr && !ple->resident() && ple->data.empty());
                CHECK(ple != nullptr && !ple->region.has_value());

                const TensorView* gate = table.find("blk.0.ffn_gate_exps.weight");
                CHECK(gate != nullptr && !gate->resident() && gate->data.empty());
                const TensorView* down1 = table.find("blk.1.ffn_down_exps.weight");
                CHECK(down1 != nullptr && !down1->resident());

                // find / require semantics.
                CHECK(table.find("no_such_tensor.weight") == nullptr);
                auto required = table.require("blk.0.attn_q.weight");
                CHECK(required.has_value() && *required == attn);
                auto missing = table.require("no_such_tensor.weight");
                CHECK(!missing && missing.status().code == StatusCode::NotFound);

                // Stats.
                const WeightTableStats stats = table.stats();
                CHECK(stats.tensors_total == 13);
                CHECK(stats.bound_count == 6);
                CHECK(stats.unbound_count == 7);
                CHECK(stats.bound_bytes_backbone == 128 + 2176 + 64 + 2400000 + 74);
                CHECK(stats.bound_bytes_mtp == 576);
                CHECK(stats.expert_logical_bytes == 9888 + 17712);

                // Expert slices: gate/up/down with differing quants.
                auto gate_slice = table.expert_slice("blk.0.ffn_gate_exps.weight", 2);
                CHECK(gate_slice.has_value());
                if (gate_slice) {
                    CHECK(gate_slice->role == ExpertSliceRole::Gate);
                    CHECK(gate_slice->file_offset == 8192);
                    CHECK(gate_slice->bytes == 528);
                    CHECK(gate_slice->quant == QuantType::IQ2_XXS);
                    CHECK(gate_slice->entry != nullptr && gate_slice->entry->global_id == 2);
                    CHECK(gate_slice->desc != nullptr &&
                          gate_slice->desc->name == "blk.0.ffn_gate_exps.weight");
                }
                auto up_slice = table.expert_slice("blk.0.ffn_up_exps.weight", 1);
                CHECK(up_slice.has_value());
                if (up_slice) {
                    CHECK(up_slice->role == ExpertSliceRole::Up);
                    CHECK(up_slice->file_offset == 4096 + 528);
                    CHECK(up_slice->bytes == 592);
                    CHECK(up_slice->quant == QuantType::IQ2_XS);
                }
                auto down_slice = table.expert_slice("blk.0.ffn_down_exps.weight", 0);
                CHECK(down_slice.has_value());
                if (down_slice) {
                    CHECK(down_slice->role == ExpertSliceRole::Down);
                    CHECK(down_slice->file_offset == 528 + 592);
                    CHECK(down_slice->bytes == 2176);
                    CHECK(down_slice->quant == QuantType::Q8_0);
                }
                auto down1_slice = table.expert_slice("blk.1.ffn_down_exps.weight", 2);
                CHECK(down1_slice.has_value());
                if (down1_slice) {
                    CHECK(down1_slice->file_offset == 28672 + 1152 + 656);
                    CHECK(down1_slice->bytes == 4096);
                    CHECK(down1_slice->quant == QuantType::BF16);
                    CHECK(down1_slice->entry != nullptr && down1_slice->entry->layer == 1 &&
                          down1_slice->entry->expert == 2);
                }
                // TensorView-based overload agrees.
                if (gate != nullptr) {
                    auto via_view = table.expert_slice(*gate, 2);
                    CHECK(via_view.has_value());
                    if (via_view && gate_slice) {
                        CHECK(via_view->file_offset == gate_slice->file_offset);
                        CHECK(via_view->quant == gate_slice->quant);
                    }
                }
                // Expert slice errors.
                auto bad_expert = table.expert_slice("blk.0.ffn_gate_exps.weight", 3);
                CHECK(!bad_expert && bad_expert.status().code == StatusCode::InvalidArgument);
                auto non_expert = table.expert_slice("blk.0.attn_q.weight", 0);
                CHECK(!non_expert && non_expert.status().code == StatusCode::InvalidArgument);
                auto no_tensor = table.expert_slice("no_such_tensor.weight", 0);
                CHECK(!no_tensor && no_tensor.status().code == StatusCode::NotFound);
                // View-based overload rejects an Expert tensor recorded in
                // the wrong file (offsets are defined in experts_4k.bin).
                if (gate != nullptr && gate->desc != nullptr) {
                    TensorDesc wrong_file = *gate->desc;
                    wrong_file.file = "core_resident.bin";
                    TensorView wrong_view;
                    wrong_view.desc = &wrong_file;
                    auto wrong = table.expert_slice(wrong_view, 0);
                    CHECK(!wrong && wrong.status().code == StatusCode::InvalidArgument);
                }

                // Determinism: a second bind into a second arena yields
                // byte-identical resident views.
                auto arena2_created = make_arena(*context);
                CHECK(arena2_created.has_value());
                auto arena2 = std::move(*arena2_created);
                auto bound2 = bind_weights(*loaded, *arena2, *pager);
                CHECK(bound2.has_value());
                if (bound2) {
                    bool identical = bound2->views().size() == table.views().size();
                    for (std::size_t i = 0; i < table.views().size() && identical; ++i) {
                        const TensorView& a = table.views()[i];
                        const TensorView& b = bound2->views()[i];
                        identical = a.resident() == b.resident() &&
                                    a.data.size() == b.data.size() &&
                                    (!a.resident() ||
                                     std::memcmp(a.data.data(), b.data.data(),
                                                 a.data.size()) == 0);
                    }
                    CHECK(identical);
                }
                std::printf("PASS: valid bind, slices, stats, determinism\n");
            }
        }
    }

    // --- Corrupted fixtures ---------------------------------------------------
    // Comment on unreachable binder guards: duplicate tensor names, tensor
    // extents past the declared file size, and unknown bundle basenames
    // cannot be exercised through bind_weights, because Manifest::load
    // already rejects all three. The binder re-checks them as
    // defense-in-depth only; the unknown-basename case below is therefore
    // asserted as a loader rejection and is not binder coverage.
    //
    // Binder rejections that ARE reachable: the manifest loads, then
    // bind_weights itself must reject with the asserted code and leave a
    // fresh arena untouched.
    const auto expect_bind_rejected = [&](const char* name, Mutation mutation,
                                          StatusCode expected) {
        const Fixture fx = build_fixture(mutation);
        const auto dir = make_bundle(root, name, fx);
        auto loaded = Manifest::load(dir);
        CHECK(loaded.has_value());  // rejection must come from the binder
        if (!loaded) {
            std::printf("FAIL: %s was rejected at load, expected bind rejection (%s)\n", name,
                        loaded.status().message.data());
            ++failures;
            return;
        }
        auto arena_created = make_arena(*context);
        CHECK(arena_created.has_value());
        auto arena = std::move(*arena_created);
        CHECK(arena->used() == 0);
        auto bound = bind_weights(*loaded, *arena, *pager);
        CHECK(!bound);
        CHECK(bound.status().code == expected);
        CHECK(arena->used() == 0);
        std::printf("PASS: %s rejected at bind (%s)\n", name,
                    bound.status().message.data());
    };
    expect_bind_rejected("bad_shape", Mutation::BadShape, StatusCode::InvalidArgument);
    expect_bind_rejected("zero_bytes", Mutation::ZeroBytes, StatusCode::InvalidArgument);

    // Loader guard (not binder coverage): an unknown bundle basename is
    // rejected by Manifest::load itself.
    {
        const Fixture fx = build_fixture(Mutation::UnknownFile);
        const auto dir = make_bundle(root, "unknown_file", fx);
        auto loaded = Manifest::load(dir);
        CHECK(!loaded && loaded.status().code == StatusCode::InvalidArgument);
        std::printf("PASS: unknown_file rejected at load (loader guard)\n");
    }

    // Missing physical bundle file: the manifest loads (the loader never
    // opens the binaries), then bind_weights must fail on the open path
    // before any carve, leaving the arena untouched.
    {
        const Fixture fx = build_fixture(Mutation::None);
        const auto dir = make_bundle(root, "missing_bin", fx);
        auto loaded = Manifest::load(dir);
        CHECK(loaded.has_value());
        std::error_code rm_ec;
        std::filesystem::remove(dir / "core_resident.bin", rm_ec);
        CHECK(!rm_ec);
        auto arena_created = make_arena(*context);
        CHECK(arena_created.has_value());
        auto arena = std::move(*arena_created);
        auto bound = bind_weights(*loaded, *arena, *pager);
        CHECK(!bound);
        CHECK(bound.status().code == StatusCode::NotFound);  // pager.open failure
        CHECK(arena->used() == 0);
        std::printf("PASS: missing core_resident.bin rejected at bind open (%s)\n",
                    bound.status().message.data());
    }

    // Truncated physical bundle file: manifest declares far more bytes
    // than the file holds. All carves complete before any read (documented
    // phase order), so the bind fails with IoError on the short pager
    // read and the arena is left fully carved -- callers discard it.
    {
        const Fixture fx = build_fixture(Mutation::None);
        const auto dir = make_bundle(root, "truncated_bin", fx);
        auto loaded = Manifest::load(dir);
        CHECK(loaded.has_value());
        std::error_code rs_ec;
        std::filesystem::resize_file(dir / "core_resident.bin", 100, rs_ec);
        CHECK(!rs_ec);
        auto arena_created = make_arena(*context);
        CHECK(arena_created.has_value());
        auto arena = std::move(*arena_created);
        auto bound = bind_weights(*loaded, *arena, *pager);
        CHECK(!bound);
        CHECK(bound.status().code == StatusCode::IoError);
        // Every bound tensor was carved before the first read:
        // Backbone 4096*4 + align_up(2400000), Mtp 4096.
        CHECK(arena->used() == 4096 * 4 + align_up(2400000) + 4096);
        std::printf("PASS: truncated core_resident.bin rejected at bind read (%s)\n",
                    bound.status().message.data());
    }

    // Capacity: a fresh arena whose total reserved Backbone capacity is
    // below the fixture's summed carve sizes fails the pre-check with
    // OutOfMemory before any carve.
    {
        const Fixture fx = build_fixture(Mutation::None);
        const auto dir = make_bundle(root, "capacity", fx);
        auto loaded = Manifest::load(dir);
        CHECK(loaded.has_value());
        auto arena_created = make_arena(*context, 4ull << 20);  // Backbone ~1.1 MiB
        CHECK(arena_created.has_value());
        auto arena = std::move(*arena_created);
        auto bound = bind_weights(*loaded, *arena, *pager);
        CHECK(!bound);
        CHECK(bound.status().code == StatusCode::OutOfMemory);
        CHECK(arena->used() == 0);
        std::printf("PASS: undersized arena rejected at bind capacity pre-check (%s)\n",
                    bound.status().message.data());
    }

    std::filesystem::remove_all(root, ec);
    if (failures == 0) {
        std::printf("PASS: all weight binding tests\n");
        return 0;
    }
    std::printf("%d weight binding check(s) failed\n", failures);
    return 1;
}
