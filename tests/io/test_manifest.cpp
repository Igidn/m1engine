#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <unistd.h>

#include "m1engine/io/manifest.hpp"

namespace {

using m1engine::ExpertIndexEntry;
using m1engine::Manifest;
using m1engine::QuantType;
using m1engine::StatusCode;
using m1engine::TensorClass;

[[noreturn]] void fail_here(const char* expr, const char* section, int line) {
    std::fprintf(stderr, "FAIL [%s] line %d: %s\n", section, line, expr);
    std::exit(1);
}

#define CHECK(section, cond)                          \
    do {                                              \
        if (!(cond)) {                                \
            fail_here(#cond, section, __LINE__);      \
        }                                             \
    } while (0)

constexpr std::uint64_t kPage = 4096;
constexpr std::uint32_t kLayers = 40;
constexpr std::uint32_t kExpertsPerLayer = 256;
constexpr std::uint64_t kPleRows = 130;

std::uint64_t align_up(std::uint64_t v) { return (v + kPage - 1) & ~(kPage - 1); }

// Mixed per-layer slice quants: gate/up/down differ within an expert and
// the combination rotates by layer, mirroring the shipped shards.
std::tuple<const char*, const char*, const char*> combo_for_layer(std::uint32_t layer) {
    switch (layer % 4) {
        case 0: return {"IQ2_XXS", "IQ2_XXS", "IQ2_XS"};
        case 1: return {"IQ2_XS", "IQ2_S", "IQ2_S"};
        case 2: return {"Q8_0", "Q4_K", "BF16"};
        default: return {"IQ3_S", "IQ4_XS", "Q6_K"};
    }
}

std::uint64_t slice_bytes_for(std::uint32_t layer, int role) {  // 0 gate, 1 up, 2 down
    if (role == 0) return 1000 + layer * 7;
    if (role == 1) return 2000 + layer * 11;
    return 3000 + layer * 13;
}

std::uint64_t padded_for_layer(std::uint32_t layer) {
    return align_up(slice_bytes_for(layer, 0) + slice_bytes_for(layer, 1) + slice_bytes_for(layer, 2));
}

std::uint64_t expert_offset(std::uint32_t layer, std::uint32_t expert) {
    std::uint64_t offset = 0;
    for (std::uint32_t l = 0; l < layer; ++l) offset += kExpertsPerLayer * padded_for_layer(l);
    return offset + expert * padded_for_layer(layer);
}

std::uint64_t experts_total_bytes() {
    std::uint64_t total = 0;
    for (std::uint32_t l = 0; l < kLayers; ++l) total += kExpertsPerLayer * padded_for_layer(l);
    return total;
}

struct WholeTensor {
    std::string name;
    const char* cls;
    const char* quant;
    std::vector<std::uint64_t> shape;
    const char* file;
    std::uint64_t bytes;
    std::optional<std::uint64_t> layer;
    std::uint64_t offset = 0;
};

struct Fixture {
    std::string json;
    std::uint64_t core_bytes = 0;
    std::uint64_t experts_bytes = 0;
    std::uint64_t index_bytes = 0;
    std::uint64_t ple_bytes = 0;
    std::array<std::uint64_t, 6> by_class{};  // Resident, Mtp, Expert, Ple, Rope, Other
    std::size_t tensor_count = 0;
};

std::size_t class_index(const std::string& cls) {
    if (cls == "Resident") return 0;
    if (cls == "Mtp") return 1;
    if (cls == "Expert") return 2;
    if (cls == "Ple") return 3;
    if (cls == "Rope") return 4;
    return 5;
}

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

Fixture build_fixture() {
    Fixture fx;
    fx.experts_bytes = experts_total_bytes();
    fx.index_bytes = std::uint64_t(kLayers) * kExpertsPerLayer * 24;
    fx.ple_bytes = ((kPleRows + 55) / 56) * kPage;

    std::vector<WholeTensor> whole = {
        {"token_embd.weight", "Resident", "Q8_0", {16, 32}, "core_resident.bin", 544, std::nullopt},
        {"output.weight", "Resident", "Q5_K", {8, 32}, "core_resident.bin", 3000, std::nullopt},
        {"blk.0.hc_attn_norm.weight", "Resident", "F32", {32}, "core_resident.bin", 128, 0},
        {"blk.0.attn_q.weight", "Resident", "Q8_0", {64, 32}, "core_resident.bin", 2176, 0},
        {"blk.40.nextn.eh_proj.weight", "Mtp", "Q4_K", {32, 32}, "core_resident.bin", 1024, 40},
        {"blk.0.rope_freqs.weight", "Rope", "F32", {16}, "core_resident.bin", 64, 0},
        {"mystery.weight", "Other", "BF16", {32}, "core_resident.bin", 32, std::nullopt},
    };
    std::uint64_t cursor = 0;
    for (WholeTensor& t : whole) {
        t.offset = align_up(cursor);
        cursor = t.offset + t.bytes;
        fx.by_class[class_index(t.cls)] += t.bytes;
    }
    fx.core_bytes = cursor;

    // Stacked expert tensors for layers 0 and 39 (of the 40 trunk layers).
    struct Stacked {
        std::string name;
        std::string quant;
        std::uint64_t layer;
        int role;
        std::uint64_t offset;
        std::uint64_t slice_offset;
    };
    std::vector<Stacked> stacked;
    const char* role_names[3] = {"gate", "up", "down"};
    for (const std::uint32_t layer : {0u, 39u}) {
        const auto [gate_q, up_q, down_q] = combo_for_layer(layer);
        const char* quants[3] = {gate_q, up_q, down_q};
        std::uint64_t slice_off = 0;
        for (int role = 0; role < 3; ++role) {
            Stacked s;
            s.name = "blk." + std::to_string(layer) + ".ffn_" + role_names[role] + "_exps.weight";
            s.quant = quants[role];
            s.layer = layer;
            s.role = role;
            s.slice_offset = slice_off;
            s.offset = expert_offset(layer, 0) + slice_off;
            stacked.push_back(s);
            slice_off += slice_bytes_for(layer, role);
            fx.by_class[2] += slice_bytes_for(layer, role) * kExpertsPerLayer;
        }
    }
    fx.by_class[3] += kPleRows * 72;  // Ple logical bytes
    fx.tensor_count = whole.size() + stacked.size() + 1;  // + the Ple tensor

    std::ostringstream out;
    out << "{\n";
    out << "  \"version\": 1,\n";
    out << "  \"page_size\": 4096,\n";
    out << "  \"files\": {\n";
    out << "    \"core_resident.bin\": {\"bytes\": " << fx.core_bytes << "},\n";
    out << "    \"experts_4k.bin\": {\"bytes\": " << fx.experts_bytes << "},\n";
    out << "    \"expert_index.bin\": {\"bytes\": " << fx.index_bytes << "},\n";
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
    const auto emit_whole = [&](const WholeTensor& t) {
        if (!first) out << ",\n";
        first = false;
        out << "    {\"name\": \"" << t.name << "\", \"class\": \"" << t.cls << "\", \"quant\": \""
            << t.quant << "\", \"shape\": " << shape_json(t.shape) << ", \"file\": \"" << t.file
            << "\", \"offset\": " << t.offset << ", \"bytes\": " << t.bytes << ", \"layer\": ";
        if (t.layer) out << *t.layer;
        else out << "null";
        out << "}";
    };
    for (const WholeTensor& t : whole) emit_whole(t);
    {
        WholeTensor ple{"per_layer_token_embd.weight", "Ple", "IQ4_NL", {kPleRows, 128},
                        "engram_ple.bin", kPleRows * 72, std::nullopt, 0};
        emit_whole(ple);
    }
    for (const Stacked& s : stacked) {
        if (!first) out << ",\n";
        first = false;
        const std::vector<std::uint64_t> shape =
            s.role == 2 ? std::vector<std::uint64_t>{256, 32, 64}
                        : std::vector<std::uint64_t>{256, 64, 32};
        out << "    {\"name\": \"" << s.name << "\", \"class\": \"Expert\", \"quant\": \"" << s.quant
            << "\", \"shape\": " << shape_json(shape)
            << ", \"file\": \"experts_4k.bin\", \"offset\": " << s.offset
            << ", \"bytes\": " << slice_bytes_for(std::uint32_t(s.layer), s.role)
            << ", \"layer\": " << s.layer
            << ", \"stacked_experts\": 256, \"slice_bytes\": "
            << slice_bytes_for(std::uint32_t(s.layer), s.role)
            << ", \"slice_offset_in_record\": " << s.slice_offset << "}";
    }
    out << "\n  ],\n";
    out << "  \"experts\": [\n";
    bool first_expert = true;
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        const auto [gate_q, up_q, down_q] = combo_for_layer(layer);
        const std::uint64_t padded = padded_for_layer(layer);
        const std::uint64_t unpadded =
            slice_bytes_for(layer, 0) + slice_bytes_for(layer, 1) + slice_bytes_for(layer, 2);
        for (std::uint32_t expert = 0; expert < kExpertsPerLayer; ++expert) {
            if (!first_expert) out << ",\n";
            first_expert = false;
            out << "    {\"layer\": " << layer << ", \"expert\": " << expert << ", \"global_id\": "
                << (layer * kExpertsPerLayer + expert) << ", \"offset\": "
                << expert_offset(layer, expert) << ", \"bytes\": " << padded << ", \"quant\": \""
                << gate_q << "\", \"flags\": 0, \"gate_quant\": \"" << gate_q << "\", \"up_quant\": \""
                << up_q << "\", \"down_quant\": \"" << down_q << "\", \"gate_bytes\": "
                << slice_bytes_for(layer, 0) << ", \"up_bytes\": " << slice_bytes_for(layer, 1)
                << ", \"down_bytes\": " << slice_bytes_for(layer, 2)
                << ", \"unpadded_bytes\": " << unpadded << "}";
        }
    }
    out << "\n  ],\n";
    out << "  \"ple\": {\"tensor\": \"per_layer_token_embd.weight\", \"rows\": " << kPleRows
        << ", \"row_bytes\": 72, \"rows_per_page\": 56, \"pages\": " << (fx.ple_bytes / kPage)
        << ", \"bytes\": " << fx.ple_bytes << "},\n";
    out << "  \"totals\": {\n";
    out << "    \"bytes_by_class\": {\"Resident\": " << fx.by_class[0] << ", \"Mtp\": " << fx.by_class[1]
        << ", \"Expert\": " << fx.by_class[2] << ", \"Ple\": " << fx.by_class[3]
        << ", \"Rope\": " << fx.by_class[4] << ", \"Other\": " << fx.by_class[5] << "},\n";
    out << "    \"bytes_by_file\": {\"core_resident.bin\": " << fx.core_bytes
        << ", \"experts_4k.bin\": " << fx.experts_bytes
        << ", \"expert_index.bin\": " << fx.index_bytes << ", \"engram_ple.bin\": " << fx.ple_bytes
        << "},\n";
    out << "    \"tensor_count\": " << fx.tensor_count << "\n";
    out << "  },\n";
    out << "  \"architecture\": {\"block_count\": 41, \"expert_count\": 256, \"active_experts\": 8, "
           "\"q_heads\": 16, \"kv_heads\": 2, \"head_dim\": 256, \"qsa_layers\": 10, "
           "\"deltanet_layers\": 30, \"vocab_size\": 248320, \"split_count\": 2}\n";
    out << "}\n";
    fx.json = out.str();
    return fx;
}

std::filesystem::path make_bundle(const std::filesystem::path& root, const std::string& name,
                                  const std::string& json) {
    const std::filesystem::path dir = root / name;
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / "manifest.json", std::ios::binary);
    out << json;
    return dir;
}

std::string replace_once(const char* section, std::string text, const std::string& needle,
                         const std::string& replacement) {
    const std::size_t pos = text.find(needle);
    CHECK(section, pos != std::string::npos);
    text.replace(pos, needle.size(), replacement);
    return text;
}

std::string replace_after(const char* section, std::string text, const std::string& marker,
                          const std::string& needle, const std::string& replacement) {
    const std::size_t pos = text.find(marker);
    CHECK(section, pos != std::string::npos);
    const std::size_t at = text.find(needle, pos);
    CHECK(section, at != std::string::npos);
    text.replace(at, needle.size(), replacement);
    return text;
}

void expect_rejected(const char* section, const std::filesystem::path& root,
                     const std::string& name, const std::string& json) {
    const auto dir = make_bundle(root, name, json);
    auto loaded = Manifest::load(dir);
    CHECK(section, !loaded);
    std::printf("PASS: rejects %s (%s)\n", name.c_str(), loaded.status().message.data());
}

}  // namespace

int main() {
    const char* section = "setup";
    std::error_code ec;
    const std::filesystem::path root =
        std::filesystem::temp_directory_path(ec) /
        ("m1engine_manifest_test_" + std::to_string(static_cast<long long>(::getpid())));
    CHECK(section, !ec);
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);

    const Fixture fx = build_fixture();

    // --- Valid fixture: the full 40 x 256 = 10240 expert bundle -------------
    {
        const char* s = "valid";
        const auto dir = make_bundle(root, "valid", fx.json);
        auto loaded = Manifest::load(dir);
        CHECK(s, loaded);
        const Manifest& m = *loaded;

        CHECK(s, m.version() == 1);
        CHECK(s, m.page_size() == 4096);
        CHECK(s, m.tensors().size() == fx.tensor_count);
        CHECK(s, m.experts().size() == 10240);
        CHECK(s, m.architecture().block_count && *m.architecture().block_count == 41);
        CHECK(s, m.architecture().vocab_size && *m.architecture().vocab_size == 248320);

        // Bundle locator paths.
        CHECK(s, m.paths().core_resident == dir / "core_resident.bin");
        CHECK(s, m.paths().experts == dir / "experts_4k.bin");
        CHECK(s, m.paths().expert_index == dir / "expert_index.bin");
        CHECK(s, m.paths().ple == dir / "engram_ple.bin");
        CHECK(s, m.paths().kv_swap == dir / "kv_nvme.swap");

        // Tensor lookup and typed fields.
        const auto* embd = m.find("token_embd.weight");
        CHECK(s, embd != nullptr);
        CHECK(s, embd->cls == TensorClass::Resident);
        CHECK(s, embd->quant == QuantType::Q8_0 && embd->quant_name == "Q8_0");
        CHECK(s, embd->file == "core_resident.bin");
        CHECK(s, embd->file_offset == 0 && embd->bytes == 544);
        CHECK(s, embd->layer == m1engine::kGlobalLayer);
        CHECK(s, embd->n_dims == 2 && embd->shape[0] == 16 && embd->shape[1] == 32);

        const auto* output = m.find("output.weight");
        CHECK(s, output != nullptr && output->file_offset == 4096 && output->bytes == 3000);

        // F32 has no engine enum value: the name is kept, quant is Unknown.
        const auto* norm = m.find("blk.0.hc_attn_norm.weight");
        CHECK(s, norm != nullptr);
        CHECK(s, norm->quant_name == "F32" && norm->quant == QuantType::Unknown);
        CHECK(s, norm->layer == 0);

        const auto* mtp = m.find("blk.40.nextn.eh_proj.weight");
        CHECK(s, mtp != nullptr && mtp->cls == TensorClass::Mtp && mtp->layer == 40);

        const auto* ple = m.find("per_layer_token_embd.weight");
        CHECK(s, ple != nullptr && ple->cls == TensorClass::Ple);
        CHECK(s, ple->file == "engram_ple.bin" && ple->file_offset == 0 && ple->bytes == 9360);
        CHECK(s, ple->n_dims == 2 && ple->shape[0] == 130 && ple->shape[1] == 128);
        CHECK(s, ple->quant == QuantType::IQ4_NL);

        CHECK(s, m.find("blk.0.rope_freqs.weight") != nullptr &&
                     m.find("blk.0.rope_freqs.weight")->cls == TensorClass::Rope);
        CHECK(s, m.find("mystery.weight") != nullptr &&
                     m.find("mystery.weight")->cls == TensorClass::Other);
        CHECK(s, m.find("no_such_tensor.weight") == nullptr);

        // Stacked expert tensor: entry points at expert 0's slice.
        const auto* down39 = m.find("blk.39.ffn_down_exps.weight");
        CHECK(s, down39 != nullptr && down39->cls == TensorClass::Expert);
        const std::uint64_t slice_off39 = slice_bytes_for(39, 0) + slice_bytes_for(39, 1);
        CHECK(s, down39->slice_offset_in_record == slice_off39);
        CHECK(s, down39->file_offset == expert_offset(39, 0) + slice_off39);
        CHECK(s, down39->bytes == slice_bytes_for(39, 2));
        CHECK(s, down39->stacked_experts == 256);
        CHECK(s, down39->logical_bytes() == slice_bytes_for(39, 2) * 256);
        const auto [g39, u39, d39] = combo_for_layer(39);
        (void)g39; (void)u39;
        CHECK(s, down39->quant_name == d39 && down39->quant == QuantType::Q6_K);
        CHECK(s, down39->layer == 39 && down39->n_dims == 3 && down39->shape[0] == 256);

        // Experts: mixed quants. `quant` must be the gate slice's quant.
        const ExpertIndexEntry* e00 = m.expert(0, 0);
        CHECK(s, e00 != nullptr);
        CHECK(s, e00->layer == 0 && e00->expert == 0 && e00->global_id == 0);
        CHECK(s, e00->offset == 0 && e00->bytes == padded_for_layer(0));
        CHECK(s, e00->quant == QuantType::IQ2_XXS && e00->gate_quant == QuantType::IQ2_XXS);
        CHECK(s, e00->up_quant == QuantType::IQ2_XXS && e00->down_quant == QuantType::IQ2_XS);
        CHECK(s, e00->gate_bytes == slice_bytes_for(0, 0));
        CHECK(s, e00->up_bytes == slice_bytes_for(0, 1));
        CHECK(s, e00->down_bytes == slice_bytes_for(0, 2));
        CHECK(s, e00->unpadded_bytes == e00->gate_bytes + e00->up_bytes + e00->down_bytes);
        CHECK(s, e00->flags == 0);

        const ExpertIndexEntry* e10 = m.expert(1, 0);
        CHECK(s, e10 != nullptr);
        CHECK(s, e10->quant == QuantType::IQ2_XS && e10->gate_quant == QuantType::IQ2_XS);
        CHECK(s, e10->up_quant == QuantType::IQ2_S && e10->down_quant == QuantType::IQ2_S);
        CHECK(s, e10->offset == expert_offset(1, 0));

        // Layer 2: all three slice quants differ from each other.
        const ExpertIndexEntry* e20 = m.expert(2, 7);
        CHECK(s, e20 != nullptr);
        CHECK(s, e20->gate_quant == QuantType::Q8_0 && e20->up_quant == QuantType::Q4_K &&
                     e20->down_quant == QuantType::BF16);
        CHECK(s, e20->quant == e20->gate_quant);
        CHECK(s, e20->offset == expert_offset(2, 7));
        CHECK(s, e20->global_id == 2 * 256 + 7);

        const ExpertIndexEntry* last = m.expert(39, 255);
        CHECK(s, last != nullptr);
        CHECK(s, last->global_id == 10239);
        CHECK(s, last->offset == fx.experts_bytes - padded_for_layer(39));
        CHECK(s, m.expert(40, 0) == nullptr);
        CHECK(s, m.expert(0, 256) == nullptr);
        CHECK(s, m.expert(39, 256) == nullptr);

        // Totals: bundle total and per-class logical bytes.
        CHECK(s, m.file_size("core_resident.bin") == fx.core_bytes);
        CHECK(s, m.file_size("experts_4k.bin") == fx.experts_bytes);
        CHECK(s, m.file_size("expert_index.bin") == fx.index_bytes);
        CHECK(s, m.file_size("engram_ple.bin") == fx.ple_bytes);
        CHECK(s, m.file_size("nope.bin") == 0);
        CHECK(s, m.total_bytes() ==
                     fx.core_bytes + fx.experts_bytes + fx.index_bytes + fx.ple_bytes);
        CHECK(s, m.bytes_by_class(TensorClass::Resident) == fx.by_class[0]);
        CHECK(s, m.bytes_by_class(TensorClass::Mtp) == fx.by_class[1]);
        CHECK(s, m.bytes_by_class(TensorClass::Expert) == fx.by_class[2]);
        CHECK(s, m.bytes_by_class(TensorClass::Ple) == fx.by_class[3]);
        CHECK(s, m.bytes_by_class(TensorClass::Rope) == fx.by_class[4]);
        CHECK(s, m.bytes_by_class(TensorClass::Other) == fx.by_class[5]);
        std::printf("PASS: valid manifest (10240 experts, total_bytes=%llu)\n",
                    static_cast<unsigned long long>(m.total_bytes()));

        // Loading via the manifest.json path and via load_manifest agrees.
        auto by_file = m1engine::load_manifest(dir / "manifest.json");
        CHECK(s, by_file);
        CHECK(s, by_file->experts().size() == 10240);
        CHECK(s, by_file->find("output.weight") != nullptr);
        CHECK(s, by_file->total_bytes() == m.total_bytes());
        std::printf("PASS: load via manifest.json path\n");

        // Quant/class name helpers.
        CHECK(s, m1engine::quant_type_from_name("IQ2_XXS") == QuantType::IQ2_XXS);
        CHECK(s, m1engine::quant_type_from_name("BF16") == QuantType::BF16);
        CHECK(s, !m1engine::quant_type_from_name("F32").has_value());
        CHECK(s, !m1engine::quant_type_from_name("").has_value());
        CHECK(s, m1engine::quant_type_name(QuantType::IQ4_NL) == "IQ4_NL");
        CHECK(s, m1engine::tensor_class_name(TensorClass::Mtp) == "Mtp");
        std::printf("PASS: quant/class helpers\n");
    }

    // --- Missing / empty ------------------------------------------------------
    {
        const char* s = "missing";
        auto missing = Manifest::load(root / "does_not_exist");
        CHECK(s, !missing && missing.status().code == StatusCode::NotFound);
        auto empty = Manifest::load("");
        CHECK(s, !empty && empty.status().code == StatusCode::InvalidArgument);
        std::printf("PASS: missing manifest and empty path\n");
    }

    // --- Rejections ------------------------------------------------------------
    {
        const char* s = "reject";
        expect_rejected(s, root, "bad_magic", "MZ" + fx.json);
        expect_rejected(s, root, "array_root", "[1, 2, 3]");
        expect_rejected(s, root, "truncated", fx.json.substr(0, fx.json.size() / 2));
        expect_rejected(s, root, "trailing_garbage", fx.json + " garbage\n");

        const std::string bad_version =
            replace_once(s, fx.json, "\"version\": 1", "\"version\": 99");
        {
            auto loaded = Manifest::load(make_bundle(root, "bad_version", bad_version));
            CHECK(s, !loaded && loaded.status().code == StatusCode::Unsupported);
            std::printf("PASS: rejects wrong version (Unsupported)\n");
        }
        expect_rejected(s, root, "bad_page_size",
                        replace_once(s, fx.json, "\"page_size\": 4096", "\"page_size\": 8192"));
        expect_rejected(s, root, "duplicate_key",
                        replace_once(s, fx.json, "\"version\": 1,", "\"version\": 1, \"version\": 1,"));
        expect_rejected(s, root, "duplicate_tensor",
                        replace_once(s, fx.json, "\"name\": \"output.weight\"",
                                     "\"name\": \"token_embd.weight\""));
        expect_rejected(s, root, "unaligned_offset",
                        replace_once(s, fx.json, "\"offset\": 4096, \"bytes\": 3000",
                                     "\"offset\": 4097, \"bytes\": 3000"));
        expect_rejected(s, root, "layer_out_of_range",
                        replace_after(s, fx.json, "\"name\": \"blk.0.attn_q.weight\"",
                                      "\"layer\": 0", "\"layer\": 999"));
        expect_rejected(s, root, "layer_negative",
                        replace_after(s, fx.json, "\"name\": \"blk.0.attn_q.weight\"",
                                      "\"layer\": 0", "\"layer\": -1"));

        // Expert quant disagrees with its gate_quant (record quant_type is
        // defined as the gate quant, so the document must say so twice,
        // identically).
        const std::string expert0_prefix =
            "{\"layer\": 0, \"expert\": 0, \"global_id\": 0, \"offset\": 0, \"bytes\": " +
            std::to_string(padded_for_layer(0)) +
            ", \"quant\": \"IQ2_XXS\", \"flags\": 0, \"gate_quant\": \"IQ2_XXS\"";
        expect_rejected(s, root, "expert_quant_not_gate",
                        replace_once(s, fx.json, expert0_prefix,
                                     "{\"layer\": 0, \"expert\": 0, \"global_id\": 0, \"offset\": 0, \"bytes\": " +
                                         std::to_string(padded_for_layer(0)) +
                                         ", \"quant\": \"IQ2_XXS\", \"flags\": 0, \"gate_quant\": \"IQ2_XS\""));
        // An unrepresentable up slice quant must reject (never silently
        // degrade to Unknown), even though the gate quant is fine.
        expect_rejected(s, root, "expert_up_unrepresentable",
                        replace_once(s, fx.json, "\"up_quant\": \"IQ2_XXS\"", "\"up_quant\": \"F32\""));
        // Overlapping whole tensors in one file.
        expect_rejected(s, root, "tensor_overlap",
                        replace_once(s, fx.json, "\"offset\": 4096, \"bytes\": 3000",
                                     "\"offset\": 0, \"bytes\": 3000"));
        // Totals that disagree with the tensor list.
        expect_rejected(
            s, root, "bad_totals",
            replace_once(s, fx.json, "\"tensor_count\": " + std::to_string(fx.tensor_count),
                         "\"tensor_count\": 1"));
        std::printf("PASS: rejection suite\n");
    }

    std::filesystem::remove_all(root, ec);
    std::printf("PASS: all manifest tests\n");
    return 0;
}
