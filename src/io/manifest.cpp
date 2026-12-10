#include "m1engine/io/manifest.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace m1engine {
namespace {

// ---------------------------------------------------------------------------
// Minimal strict JSON parser for the manifest schema (no external JSON
// dependency in this project). It accepts the JSON subset manifest v1 uses
// -- objects, arrays, strings, integer numbers, booleans and null -- and
// rejects everything else: fractional/exponent numbers, duplicate object
// keys, trailing garbage, unescaped control characters, invalid escapes,
// lone surrogates and invalid UTF-8. Nesting is depth-limited. Every
// failure is reported through the caller with a string-literal message
// (Status messages are non-owning string_views by contract).
// ---------------------------------------------------------------------------

constexpr std::uint64_t kManifestPageSize = 4096;
constexpr std::uint64_t kMaxManifestBytes = 64ull << 20;
constexpr std::size_t kMaxJsonDepth = 64;
constexpr std::uint64_t kExpertRecordSize = 24;
// Qwen4-35B-A3B has 40 trunk blocks + 1 MTP block. Used as the layer bound
// only when the manifest architecture block does not state block_count.
constexpr std::int64_t kDefaultLayerBound = 41;

constexpr std::array<std::string_view, 4> kBundleFiles = {
    "core_resident.bin", "experts_4k.bin", "expert_index.bin", "engram_ple.bin"};

bool is_known_file(std::string_view name) noexcept {
    return std::find(kBundleFiles.begin(), kBundleFiles.end(), name) != kBundleFiles.end();
}

bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

std::uint64_t align_up(std::uint64_t value) noexcept {
    return (value + (kManifestPageSize - 1)) & ~(kManifestPageSize - 1);
}

template <typename T>
Result<T> fail_with(StatusCode code, std::string_view message) {
    return Result<T>::error(Status::error(code, message));
}

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_value = false;
    bool negative = false;          // Number only
    std::uint64_t magnitude = 0;    // Number only: absolute value
    std::string string_value;       // String only
    std::vector<JsonValue> array;   // Array only
    std::vector<std::pair<std::string, JsonValue>> object;  // Object only

    [[nodiscard]] const JsonValue* find(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (const auto& [k, v] : object) {
            if (k == key) return &v;
        }
        return nullptr;
    }

    [[nodiscard]] bool as_u64(std::uint64_t& out) const noexcept {
        if (kind != Kind::Number || negative) return false;
        out = magnitude;
        return true;
    }

    [[nodiscard]] bool as_i64(std::int64_t& out) const noexcept {
        if (kind != Kind::Number) return false;
        if (negative) {
            constexpr std::uint64_t kMinMagnitude =
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1;
            if (magnitude > kMinMagnitude) return false;
            out = magnitude == kMinMagnitude ? std::numeric_limits<std::int64_t>::min()
                                             : -static_cast<std::int64_t>(magnitude);
        } else {
            if (magnitude > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return false;
            }
            out = static_cast<std::int64_t>(magnitude);
        }
        return true;
    }

    [[nodiscard]] bool as_u32(std::uint32_t& out) const noexcept {
        std::uint64_t v = 0;
        if (!as_u64(v) || v > std::numeric_limits<std::uint32_t>::max()) return false;
        out = static_cast<std::uint32_t>(v);
        return true;
    }

    [[nodiscard]] bool is_null() const noexcept { return kind == Kind::Null; }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) noexcept : text_(text) {}

    bool parse(JsonValue& out) {
        if (!parse_value(0, out)) return false;
        skip_ws();
        if (pos_ != text_.size()) return fail("invalid manifest JSON");
        return true;
    }

private:
    bool fail(const char* /*message*/) noexcept { return false; }

    void skip_ws() noexcept {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            ++pos_;
        }
    }

    bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ >= text_.size() || text_[pos_] != expected) return false;
        ++pos_;
        return true;
    }

    bool parse_value(std::size_t depth, JsonValue& out) {
        if (depth > kMaxJsonDepth) return false;
        skip_ws();
        if (pos_ >= text_.size()) return false;
        const char c = text_[pos_];
        if (c == '{') return parse_object(depth, out);
        if (c == '[') return parse_array(depth, out);
        if (c == '"') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::String;
            return parse_string(out.string_value);
        }
        if (c == 't') return parse_literal("true", JsonValue::Kind::Bool, true, out);
        if (c == 'f') return parse_literal("false", JsonValue::Kind::Bool, false, out);
        if (c == 'n') return parse_literal("null", JsonValue::Kind::Null, false, out);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return false;
    }

    bool parse_literal(std::string_view literal, JsonValue::Kind kind, bool value, JsonValue& out) {
        if (text_.substr(pos_, literal.size()) != literal) return false;
        pos_ += literal.size();
        out = JsonValue{};
        out.kind = kind;
        out.bool_value = value;
        return true;
    }

    bool parse_object(std::size_t depth, JsonValue& out) {
        ++pos_;  // '{'
        out = JsonValue{};
        out.kind = JsonValue::Kind::Object;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != '"') return false;
            std::string key;
            if (!parse_string(key)) return false;
            for (const auto& [existing, _] : out.object) {
                if (existing == key) return false;  // duplicate key
            }
            if (!consume(':')) return false;
            JsonValue value;
            if (!parse_value(depth + 1, value)) return false;
            out.object.emplace_back(std::move(key), std::move(value));
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return false;
        }
    }

    bool parse_array(std::size_t depth, JsonValue& out) {
        ++pos_;  // '['
        out = JsonValue{};
        out.kind = JsonValue::Kind::Array;
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue value;
            if (!parse_value(depth + 1, value)) return false;
            out.array.push_back(std::move(value));
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return false;
        }
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(std::uint32_t& out) noexcept {
        if (pos_ + 4 > text_.size()) return false;
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = value;
        return true;
    }

    // Validates and copies one raw multi-byte UTF-8 sequence at pos_.
    bool consume_utf8(std::string& out) {
        const auto byte_at = [&](std::size_t i) -> unsigned char {
            return static_cast<unsigned char>(text_[pos_ + i]);
        };
        const unsigned char lead = byte_at(0);
        std::size_t len = 0;
        std::uint32_t cp = 0;
        std::uint32_t min_cp = 0;
        if ((lead & 0xE0) == 0xC0) {
            len = 2; cp = lead & 0x1F; min_cp = 0x80;
        } else if ((lead & 0xF0) == 0xE0) {
            len = 3; cp = lead & 0x0F; min_cp = 0x800;
        } else if ((lead & 0xF8) == 0xF0) {
            len = 4; cp = lead & 0x07; min_cp = 0x10000;
        } else {
            return false;
        }
        if (pos_ + len > text_.size()) return false;
        for (std::size_t i = 1; i < len; ++i) {
            const unsigned char cont = byte_at(i);
            if ((cont & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (cont & 0x3F);
        }
        if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        out.append(text_.substr(pos_, len));
        pos_ += len;
        return true;
    }

    bool parse_string(std::string& out) {
        // Caller guarantees text_[pos_] == '"'.
        ++pos_;
        out.clear();
        while (true) {
            if (pos_ >= text_.size()) return false;  // truncated string
            const unsigned char c = static_cast<unsigned char>(text_[pos_]);
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c == '\\') {
                ++pos_;
                if (pos_ >= text_.size()) return false;
                const char esc = text_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        std::uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // High surrogate: a "\uDC00"..\uDFFF must follow.
                            if (pos_ + 2 > text_.size() || text_[pos_] != '\\' ||
                                text_[pos_ + 1] != 'u') {
                                return false;
                            }
                            pos_ += 2;
                            std::uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low < 0xDC00 || low > 0xDFFF) return false;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            return false;  // lone low surrogate
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
                continue;
            }
            if (c < 0x20) return false;  // unescaped control character
            if (c < 0x80) {
                out.push_back(static_cast<char>(c));
                ++pos_;
            } else if (!consume_utf8(out)) {
                return false;
            }
        }
    }

    bool parse_number(JsonValue& out) {
        bool negative = false;
        if (text_[pos_] == '-') {
            negative = true;
            ++pos_;
            if (pos_ >= text_.size()) return false;
        }
        // Integer part: "0" or [1-9][0-9]* (no leading zeros).
        std::uint64_t magnitude = 0;
        if (text_[pos_] == '0') {
            ++pos_;
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                const std::uint64_t digit = static_cast<std::uint64_t>(text_[pos_] - '0');
                if (magnitude > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
                    return false;
                }
                magnitude = magnitude * 10 + digit;
                ++pos_;
            }
        } else {
            return false;
        }
        if (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == '.' || c == 'e' || c == 'E') return false;  // integers only in v1
            if (c >= '0' && c <= '9') return false;               // leading zero
        }
        out = JsonValue{};
        out.kind = JsonValue::Kind::Number;
        out.negative = negative && magnitude != 0;
        out.magnitude = magnitude;
        return true;
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

// --- Field access helpers (bool success; callers map to a literal message) --

bool has_fields(const JsonValue& obj, std::initializer_list<std::string_view> keys) noexcept {
    if (obj.kind != JsonValue::Kind::Object) return false;
    for (const std::string_view key : keys) {
        if (obj.find(key) == nullptr) return false;
    }
    return true;
}

bool get_string(const JsonValue& obj, std::string_view key, std::string& out) {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->kind != JsonValue::Kind::String) return false;
    out = v->string_value;
    return true;
}

bool get_u64(const JsonValue& obj, std::string_view key, std::uint64_t& out) noexcept {
    const JsonValue* v = obj.find(key);
    return v != nullptr && v->as_u64(out);
}

bool get_i64(const JsonValue& obj, std::string_view key, std::int64_t& out) noexcept {
    const JsonValue* v = obj.find(key);
    return v != nullptr && v->as_i64(out);
}

bool get_u32_or_null(const JsonValue& obj, std::string_view key,
                     std::optional<std::uint32_t>& out) noexcept {
    const JsonValue* v = obj.find(key);
    if (v == nullptr) return false;
    if (v->is_null()) {
        out.reset();
        return true;
    }
    std::uint32_t value = 0;
    if (!v->as_u32(value)) return false;
    out = value;
    return true;
}

std::optional<TensorClass> tensor_class_from_name(std::string_view name) noexcept {
    if (name == "Resident") return TensorClass::Resident;
    if (name == "Mtp") return TensorClass::Mtp;
    if (name == "Expert") return TensorClass::Expert;
    if (name == "Ple") return TensorClass::Ple;
    if (name == "Rope") return TensorClass::Rope;
    if (name == "Other") return TensorClass::Other;
    return std::nullopt;
}

std::uint64_t file_size_of(const std::vector<std::pair<std::string, std::uint64_t>>& files,
                           std::string_view basename) noexcept {
    for (const auto& [name, bytes] : files) {
        if (name == basename) return bytes;
    }
    return 0;
}

}  // namespace

Result<Manifest> Manifest::load_impl(const std::filesystem::path& bundle_dir) {
    using ManifestResult = Result<Manifest>;
    if (bundle_dir.empty()) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "empty bundle path");
    }

    // Resolve the manifest file and the bundle directory. A directory (or a
    // nonexistent path without a .json suffix) means <dir>/manifest.json; a
    // .json path or an existing regular file is the manifest itself.
    std::error_code ec;
    const bool is_dir = std::filesystem::is_directory(bundle_dir, ec);
    ec.clear();
    const bool is_file = std::filesystem::is_regular_file(bundle_dir, ec);
    ec.clear();
    std::filesystem::path manifest_path;
    std::filesystem::path resolved_dir;
    if (!is_dir && (is_file || bundle_dir.extension() == ".json")) {
        manifest_path = bundle_dir;
        resolved_dir = bundle_dir.parent_path();
        if (resolved_dir.empty()) resolved_dir = ".";
    } else {
        manifest_path = bundle_dir / "manifest.json";
        resolved_dir = bundle_dir;
    }

    if (!std::filesystem::is_regular_file(manifest_path, ec)) {
        return fail_with<Manifest>(StatusCode::NotFound, "manifest file not found");
    }
    const std::uint64_t manifest_bytes = std::filesystem::file_size(manifest_path, ec);
    if (ec) {
        return fail_with<Manifest>(StatusCode::IoError, "failed to stat manifest file");
    }
    if (manifest_bytes > kMaxManifestBytes) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "manifest file is too large");
    }
    std::ifstream input(manifest_path, std::ios::binary);
    if (!input) {
        return fail_with<Manifest>(StatusCode::IoError, "failed to open manifest file");
    }
    std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad()) {
        return fail_with<Manifest>(StatusCode::IoError, "failed to read manifest file");
    }

    // "Bad magic": the document must be a JSON object. Anything else --
    // binary garbage, a BOM, a bare array or scalar -- is rejected here
    // before parsing (manifest.json has no magic number of its own).
    std::size_t first = 0;
    const auto is_json_ws = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    while (first < text.size() && is_json_ws(text[first])) {
        ++first;
    }
    if (first >= text.size() || text[first] != '{') {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "manifest must be a JSON object");
    }

    JsonValue root;
    if (!JsonParser(text).parse(root)) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest JSON");
    }
    if (!has_fields(root,
                    {"version", "page_size", "files", "expert_record", "tensors", "experts", "ple",
                     "totals", "architecture"})) {
        return fail_with<Manifest>(StatusCode::InvalidArgument,
            "manifest is missing a required section");
    }

    std::uint64_t version = 0;
    if (!get_u64(root, "version", version)) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest version");
    }
    if (version != 1) {
        return fail_with<Manifest>(StatusCode::Unsupported, "unsupported manifest version");
    }
    std::uint64_t page_size = 0;
    if (!get_u64(root, "page_size", page_size)) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest page_size");
    }
    if (page_size != kManifestPageSize) {
        return fail_with<Manifest>(StatusCode::Unsupported, "unsupported manifest page_size");
    }

    Manifest manifest;
    manifest.version_ = 1;
    manifest.page_size_ = page_size;
    manifest.paths_ = make_bundle_paths(resolved_dir);

    // --- Architecture (determines the layer bound) -------------------------
    const JsonValue* arch = root.find("architecture");
    if (arch->kind != JsonValue::Kind::Object ||
        !has_fields(*arch,
                    {"block_count", "expert_count", "active_experts", "q_heads", "kv_heads",
                     "head_dim", "qsa_layers", "deltanet_layers", "vocab_size", "split_count"}) ||
        !get_u32_or_null(*arch, "block_count", manifest.architecture_.block_count) ||
        !get_u32_or_null(*arch, "expert_count", manifest.architecture_.expert_count) ||
        !get_u32_or_null(*arch, "active_experts", manifest.architecture_.active_experts) ||
        !get_u32_or_null(*arch, "q_heads", manifest.architecture_.q_heads) ||
        !get_u32_or_null(*arch, "kv_heads", manifest.architecture_.kv_heads) ||
        !get_u32_or_null(*arch, "head_dim", manifest.architecture_.head_dim) ||
        !get_u32_or_null(*arch, "qsa_layers", manifest.architecture_.qsa_layers) ||
        !get_u32_or_null(*arch, "deltanet_layers", manifest.architecture_.deltanet_layers) ||
        !get_u32_or_null(*arch, "vocab_size", manifest.architecture_.vocab_size) ||
        !get_u32_or_null(*arch, "split_count", manifest.architecture_.split_count)) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest architecture");
    }
    if ((manifest.architecture_.block_count && *manifest.architecture_.block_count == 0) ||
        (manifest.architecture_.expert_count && *manifest.architecture_.expert_count == 0)) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest architecture");
    }
    const std::int64_t layer_bound =
        manifest.architecture_.block_count
            ? static_cast<std::int64_t>(*manifest.architecture_.block_count)
            : kDefaultLayerBound;
    if (layer_bound < 1 || layer_bound > 0x10000) {
        return fail_with<Manifest>(StatusCode::InvalidArgument,
            "manifest block_count out of range");
    }

    // --- Files --------------------------------------------------------------
    const JsonValue* files = root.find("files");
    if (files->kind != JsonValue::Kind::Object || files->object.size() != kBundleFiles.size()) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest files section");
    }
    for (const std::string_view name : kBundleFiles) {
        const JsonValue* entry = files->find(name);
        std::uint64_t bytes = 0;
        if (entry == nullptr || entry->kind != JsonValue::Kind::Object ||
            !get_u64(*entry, "bytes", bytes)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest files section");
        }
        manifest.files_.emplace_back(std::string(name), bytes);
    }

    // --- Expert record section ----------------------------------------------
    // quant_type in the 24-byte binary record is the GATE slice's quant as
    // an engine enum value; quant_by_name is that name->value table and
    // must match the engine enum exactly.
    const JsonValue* record_section = root.find("expert_record");
    {
        std::uint64_t record_size = 0;
        std::string format;
        std::string quant_type_desc;
        if (record_section->kind != JsonValue::Kind::Object ||
            !get_u64(*record_section, "size", record_size) || record_size != kExpertRecordSize ||
            !get_string(*record_section, "format", format) || format != "<QIHHHHI" ||
            !get_string(*record_section, "quant_type", quant_type_desc) ||
            quant_type_desc.empty()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert_record section");
        }
        const JsonValue* by_name = record_section->find("quant_by_name");
        constexpr std::array<std::pair<std::string_view, std::uint64_t>, 12> kExpected = {{
            {"Unknown", 0}, {"IQ2_XXS", 1}, {"IQ2_XS", 2}, {"IQ2_S", 3}, {"IQ3_S", 4},
            {"IQ4_XS", 5},  {"IQ4_NL", 6},  {"Q4_K", 7},   {"Q5_K", 8},  {"Q6_K", 9},
            {"Q8_0", 10},   {"BF16", 11},
        }};
        if (by_name == nullptr || by_name->kind != JsonValue::Kind::Object ||
            by_name->object.size() != kExpected.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert_record quant table");
        }
        for (const auto& [name, value] : kExpected) {
            const JsonValue* entry = by_name->find(name);
            std::uint64_t actual = 0;
            if (entry == nullptr || !entry->as_u64(actual) || actual != value) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid manifest expert_record quant table");
            }
        }
    }

    // --- Experts -------------------------------------------------------------
    // Per-slice quants are mandatory here: gate/up/down may all differ, and
    // an unrepresentable expert quant is an error, never a silent Unknown.
    const JsonValue* experts = root.find("experts");
    if (experts->kind != JsonValue::Kind::Array) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest experts section");
    }
    manifest.experts_.reserve(experts->array.size());
    std::uint64_t expert_cursor = 0;
    for (const JsonValue& entry : experts->array) {
        if (!has_fields(entry,
                        {"layer", "expert", "global_id", "offset", "bytes", "quant", "flags",
                         "gate_quant", "up_quant", "down_quant", "gate_bytes", "up_bytes",
                         "down_bytes", "unpadded_bytes"})) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert entry");
        }
        ExpertIndexEntry out;
        std::int64_t layer = 0;
        std::int64_t expert = 0;
        std::uint64_t global_id = 0;
        std::uint64_t bytes64 = 0;
        std::uint64_t flags = 0;
        std::string quant_name;
        std::string gate_name;
        std::string up_name;
        std::string down_name;
        if (!get_i64(entry, "layer", layer) || layer < 0 || layer >= layer_bound ||
            !get_i64(entry, "expert", expert) || expert < 0 || expert > 0xFFFF ||
            (manifest.architecture_.expert_count &&
             std::uint64_t(expert) >= *manifest.architecture_.expert_count) ||
            !get_u64(entry, "global_id", global_id) ||
            global_id > std::numeric_limits<std::uint32_t>::max() ||
            !get_u64(entry, "offset", out.offset) || !get_u64(entry, "bytes", bytes64) ||
            bytes64 > std::numeric_limits<std::uint32_t>::max() ||
            !get_u64(entry, "flags", flags) ||
            flags != 0 ||  // routed trunk expert flags are always 0 in v1
            !get_string(entry, "quant", quant_name) ||
            !get_string(entry, "gate_quant", gate_name) ||
            !get_string(entry, "up_quant", up_name) ||
            !get_string(entry, "down_quant", down_name) ||
            !get_u64(entry, "gate_bytes", out.gate_bytes) ||
            !get_u64(entry, "up_bytes", out.up_bytes) ||
            !get_u64(entry, "down_bytes", out.down_bytes) ||
            !get_u64(entry, "unpadded_bytes", out.unpadded_bytes)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert entry");
        }
        if (quant_name != gate_name) {
            // "quant" is defined as the gate slice's quant; a mismatch means
            // the document disagrees with itself about the binary record.
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert quant does not match gate quant in manifest");
        }
        const auto gate_quant = quant_type_from_name(gate_name);
        const auto up_quant = quant_type_from_name(up_name);
        const auto down_quant = quant_type_from_name(down_name);
        if (!gate_quant || !up_quant || !down_quant) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert quant is not representable in manifest");
        }
        std::uint64_t slice_sum = 0;
        if (!checked_add(out.gate_bytes, out.up_bytes, slice_sum) ||
            !checked_add(slice_sum, out.down_bytes, slice_sum) || slice_sum != out.unpadded_bytes ||
            out.unpadded_bytes >
                std::numeric_limits<std::uint64_t>::max() - (kManifestPageSize - 1) ||
            align_up(out.unpadded_bytes) != bytes64 || bytes64 == 0 ||
            out.gate_bytes == 0 || out.up_bytes == 0 || out.down_bytes == 0 ||
            *gate_quant == QuantType::Unknown || *up_quant == QuantType::Unknown ||
            *down_quant == QuantType::Unknown ||
            out.offset % kManifestPageSize != 0) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert slice sizes");
        }
        if (out.offset != expert_cursor) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert offsets are not cumulative in manifest");
        }
        if (!checked_add(expert_cursor, bytes64, expert_cursor)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest expert slice sizes");
        }
        out.bytes = static_cast<std::uint32_t>(bytes64);
        out.quant = *gate_quant;  // gate slice quant, by definition
        out.flags = 0;
        out.layer = static_cast<std::uint16_t>(layer);
        out.expert = static_cast<std::uint16_t>(expert);
        out.global_id = static_cast<std::uint32_t>(global_id);
        out.gate_quant = *gate_quant;
        out.up_quant = *up_quant;
        out.down_quant = *down_quant;
        manifest.experts_.push_back(std::move(out));
    }
    // Layer-major contiguity: experts are exactly (first_layer + i/epl,
    // i%epl) for a uniform experts-per-layer count epl, starting at expert 0
    // of the first layer, and global_id == layer*epl + expert.
    if (!manifest.experts_.empty()) {
        const std::uint16_t first_layer = manifest.experts_.front().layer;
        std::size_t first_count = 0;
        while (first_count < manifest.experts_.size() &&
               manifest.experts_[first_count].layer == first_layer) {
            ++first_count;
        }
        if (first_count == 0 || manifest.experts_.size() % first_count != 0) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert layers are not uniform in manifest");
        }
        const std::uint64_t epl = first_count;
        if (manifest.architecture_.expert_count && epl != *manifest.architecture_.expert_count) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert count does not match architecture in manifest");
        }
        for (std::size_t i = 0; i < manifest.experts_.size(); ++i) {
            const ExpertIndexEntry& e = manifest.experts_[i];
            const std::uint64_t expected_layer = std::uint64_t(first_layer) + i / epl;
            const std::uint64_t expected_expert = i % epl;
            if (e.layer != expected_layer || e.expert != expected_expert ||
                e.global_id != expected_layer * epl + expected_expert) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "experts are not sorted layer-major in manifest");
            }
        }
        manifest.first_layer_ = first_layer;
        manifest.experts_per_layer_ = static_cast<std::uint32_t>(epl);
    }
    if (expert_cursor != file_size_of(manifest.files_, "experts_4k.bin")) {
        return fail_with<Manifest>(StatusCode::InvalidArgument,
            "expert records do not fill experts_4k.bin in manifest");
    }
    {
        std::uint64_t index_bytes = 0;
        if (!checked_mul(std::uint64_t(manifest.experts_.size()), kExpertRecordSize, index_bytes) ||
            index_bytes != file_size_of(manifest.files_, "expert_index.bin")) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "expert_index.bin size does not match expert count in manifest");
        }
    }

    // --- Tensors -------------------------------------------------------------
    const JsonValue* tensors = root.find("tensors");
    if (tensors->kind != JsonValue::Kind::Array) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest tensors section");
    }
    manifest.tensors_.reserve(tensors->array.size());
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(tensors->array.size() * 2);
    for (const JsonValue& entry : tensors->array) {
        if (!has_fields(entry, {"name", "class", "quant", "shape", "file", "offset", "bytes",
                                "layer"})) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest tensor entry");
        }
        TensorDesc desc;
        std::string class_name;
        const JsonValue* layer_value = entry.find("layer");
        if (!get_string(entry, "name", desc.name) || desc.name.empty() ||
            !get_string(entry, "class", class_name) ||
            !get_string(entry, "quant", desc.quant_name) || desc.quant_name.empty() ||
            !get_string(entry, "file", desc.file) || !is_known_file(desc.file) ||
            !get_u64(entry, "offset", desc.file_offset) || !get_u64(entry, "bytes", desc.bytes)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest tensor entry");
        }
        const auto parsed_class = tensor_class_from_name(class_name);
        if (!parsed_class) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest tensor entry");
        }
        desc.cls = *parsed_class;
        desc.quant = quant_type_from_name(desc.quant_name).value_or(QuantType::Unknown);
        if (!seen_names.insert(desc.name).second) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "duplicate tensor name in manifest");
        }
        const JsonValue* shape = entry.find("shape");
        if (shape->kind != JsonValue::Kind::Array || shape->array.size() > desc.shape.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid tensor shape in manifest");
        }
        desc.n_dims = static_cast<std::uint32_t>(shape->array.size());
        for (std::size_t i = 0; i < shape->array.size(); ++i) {
            std::uint64_t dim = 0;
            if (!shape->array[i].as_u64(dim) || dim == 0) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid tensor shape in manifest");
            }
            desc.shape[i] = dim;
        }
        if (layer_value->is_null()) {
            desc.layer = kGlobalLayer;
        } else {
            std::int64_t layer = 0;
            if (!layer_value->as_i64(layer) || layer < 0 || layer >= layer_bound) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "tensor layer out of range in manifest");
            }
            desc.layer = static_cast<std::uint16_t>(layer);
        }
        std::uint64_t end = 0;
        if (!checked_add(desc.file_offset, desc.bytes, end) ||
            end > file_size_of(manifest.files_, desc.file)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "tensor exceeds its bundle file in manifest");
        }
        if (desc.cls == TensorClass::Expert) {
            // Stacked entries point inside expert 0's record, so the
            // absolute offset need not be 4096-aligned; it is validated
            // against that record (and the per-slice sizes/quants) below.
            if (!get_u64(entry, "stacked_experts", desc.stacked_experts) ||
                !get_u64(entry, "slice_bytes", desc.slice_bytes) ||
                !get_u64(entry, "slice_offset_in_record", desc.slice_offset_in_record) ||
                desc.stacked_experts == 0 || desc.slice_bytes == 0 ||
                desc.bytes != desc.slice_bytes ||
                desc.layer == kGlobalLayer) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid stacked expert tensor in manifest");
            }
        } else {
            std::uint64_t stacked = 0;
            std::uint64_t slice_bytes = 0;
            std::uint64_t slice_off = 0;
            const bool has_stacked = entry.find("stacked_experts") != nullptr ||
                                     entry.find("slice_bytes") != nullptr ||
                                     entry.find("slice_offset_in_record") != nullptr;
            if (has_stacked &&
                (!get_u64(entry, "stacked_experts", stacked) ||
                 !get_u64(entry, "slice_bytes", slice_bytes) ||
                 !get_u64(entry, "slice_offset_in_record", slice_off) || stacked != 0 ||
                 slice_bytes != 0 || slice_off != 0)) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid stacked expert tensor in manifest");
            }
            if (desc.file_offset % kManifestPageSize != 0) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "tensor offset is not 4096-byte aligned in manifest");
            }
        }
        manifest.tensors_.push_back(std::move(desc));
    }

    // Stacked expert tensors: cross-check against the experts[] records of
    // their layer (slice position, per-slice bytes and per-slice quant).
    for (const TensorDesc& t : manifest.tensors_) {
        if (t.cls != TensorClass::Expert) continue;
        if (manifest.experts_per_layer_ == 0 || t.stacked_experts != manifest.experts_per_layer_ ||
            t.layer < manifest.first_layer_) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid stacked expert tensor in manifest");
        }
        const std::size_t base =
            std::size_t(t.layer - manifest.first_layer_) * manifest.experts_per_layer_;
        if (base + manifest.experts_per_layer_ > manifest.experts_.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid stacked expert tensor in manifest");
        }
        const ExpertIndexEntry& e0 = manifest.experts_[base];
        std::uint64_t expected_offset = 0;
        if (!checked_add(e0.offset, t.slice_offset_in_record, expected_offset) ||
            expected_offset != t.file_offset) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "stacked expert tensor does not point at expert 0 slice in manifest");
        }
        // Which slice is this? Its offset in the record must be exactly the
        // cumulative start of the gate, up or down slice, its size must
        // match that slice in every expert of the layer, and its quant
        // name must match that slice's quant (gate/up/down may differ).
        std::uint64_t up_start = 0;
        if (!checked_add(e0.gate_bytes, e0.up_bytes, up_start)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid stacked expert tensor in manifest");
        }
        const bool is_gate = t.slice_offset_in_record == 0;
        const bool is_up = t.slice_offset_in_record == e0.gate_bytes;
        const bool is_down = t.slice_offset_in_record == up_start;
        if ((!is_gate && !is_up && !is_down) || (is_gate && is_up) || (is_up && is_down) ||
            (is_gate && is_down)) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "stacked expert tensor slice offset is not a slice boundary in manifest");
        }
        const QuantType expected_quant =
            is_gate ? e0.gate_quant : (is_up ? e0.up_quant : e0.down_quant);
        const std::uint64_t expected_slice_bytes =
            is_gate ? e0.gate_bytes : (is_up ? e0.up_bytes : e0.down_bytes);
        // Tensor quant is a GGUF name; every expert slice quant is
        // representable, so the name must convert to the same enum value.
        if (t.slice_bytes != expected_slice_bytes ||
            !quant_type_from_name(t.quant_name).has_value() ||
            *quant_type_from_name(t.quant_name) == QuantType::Unknown ||
            *quant_type_from_name(t.quant_name) != expected_quant) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "stacked expert tensor quant does not match slice quant in manifest");
        }
        for (std::uint32_t i = 0; i < manifest.experts_per_layer_; ++i) {
            const ExpertIndexEntry& e = manifest.experts_[base + i];
            const std::uint64_t slice_bytes =
                is_gate ? e.gate_bytes : (is_up ? e.up_bytes : e.down_bytes);
            const QuantType slice_quant =
                is_gate ? e.gate_quant : (is_up ? e.up_quant : e.down_quant);
            if (slice_bytes != t.slice_bytes || slice_quant != expected_quant) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "stacked expert tensor slice disagrees across experts in manifest");
            }
        }
    }

    // Whole tensors must not overlap within their file (stacked expert and
    // PLE addressing are covered by their own checks above).
    {
        std::vector<const TensorDesc*> whole;
        for (const TensorDesc& t : manifest.tensors_) {
            if (t.cls != TensorClass::Expert) whole.push_back(&t);
        }
        std::sort(whole.begin(), whole.end(), [](const TensorDesc* a, const TensorDesc* b) {
            if (a->file != b->file) return a->file < b->file;
            return a->file_offset < b->file_offset;
        });
        for (std::size_t i = 1; i < whole.size(); ++i) {
            if (whole[i]->file == whole[i - 1]->file &&
                whole[i]->file_offset < whole[i - 1]->file_offset + whole[i - 1]->bytes) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "tensors overlap in manifest");
            }
        }
    }

    // --- PLE ------------------------------------------------------------------
    const JsonValue* ple = root.find("ple");
    {
        std::uint64_t rows = 0;
        std::uint64_t row_bytes = 0;
        std::uint64_t rows_per_page = 0;
        std::uint64_t pages = 0;
        std::uint64_t ple_bytes = 0;
        if (ple->kind != JsonValue::Kind::Object ||
            !has_fields(*ple, {"tensor", "rows", "row_bytes", "rows_per_page", "pages", "bytes"}) ||
            !get_u64(*ple, "rows", rows) || !get_u64(*ple, "row_bytes", row_bytes) ||
            !get_u64(*ple, "rows_per_page", rows_per_page) || !get_u64(*ple, "pages", pages) ||
            !get_u64(*ple, "bytes", ple_bytes) || row_bytes != 72 || rows_per_page != 56) {
            return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest ple section");
        }
        const std::uint64_t expected_pages = rows == 0 ? 0 : (rows + 55) / 56;
        std::uint64_t expected_bytes = 0;
        if (pages != expected_pages || !checked_mul(pages, kManifestPageSize, expected_bytes) ||
            ple_bytes != expected_bytes ||
            ple_bytes != file_size_of(manifest.files_, "engram_ple.bin")) {
            return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest ple section");
        }
        if (rows > 0) {
            std::string ple_tensor;
            if (!get_string(*ple, "tensor", ple_tensor) || ple_tensor.empty()) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid manifest ple section");
            }
            const TensorDesc* entry = manifest.find(ple_tensor);
            std::uint64_t expected_tensor_bytes = 0;
            if (entry == nullptr || entry->cls != TensorClass::Ple ||
                entry->file != "engram_ple.bin" ||
                entry->file_offset != 0 || entry->quant_name != "IQ4_NL" || entry->n_dims != 2 ||
                entry->shape[0] != rows || entry->shape[1] != 128 ||
                !checked_mul(rows, row_bytes, expected_tensor_bytes) ||
                entry->bytes != expected_tensor_bytes) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid manifest ple tensor");
            }
        }
    }

    // --- Totals ---------------------------------------------------------------
    // bytes_by_class is logical payload bytes: a stacked expert tensor
    // contributes slice_bytes * stacked_experts, not its entry `bytes`.
    const JsonValue* totals = root.find("totals");
    if (totals->kind != JsonValue::Kind::Object ||
        !has_fields(*totals, {"bytes_by_class", "bytes_by_file", "tensor_count"})) {
        return fail_with<Manifest>(StatusCode::InvalidArgument, "invalid manifest totals section");
    }
    {
        std::array<std::uint64_t, 6> by_class{};
        for (const TensorDesc& t : manifest.tensors_) {
            std::uint64_t logical = 0;
            if (t.cls == TensorClass::Expert) {
                if (!checked_mul(t.slice_bytes, t.stacked_experts, logical)) {
                    return fail_with<Manifest>(StatusCode::InvalidArgument,
                        "invalid manifest totals section");
                }
            } else {
                logical = t.bytes;
            }
            std::uint64_t updated = 0;
            if (!checked_add(by_class[static_cast<std::size_t>(t.cls)], logical, updated)) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "invalid manifest totals section");
            }
            by_class[static_cast<std::size_t>(t.cls)] = updated;
        }
        const JsonValue* declared_class = totals->find("bytes_by_class");
        constexpr std::array<TensorClass, 6> kClasses = {TensorClass::Resident, TensorClass::Mtp,
                                                         TensorClass::Expert, TensorClass::Ple,
                                                         TensorClass::Rope, TensorClass::Other};
        if (declared_class->kind != JsonValue::Kind::Object ||
            declared_class->object.size() != kClasses.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest totals section");
        }
        for (const TensorClass cls : kClasses) {
            std::uint64_t declared = 0;
            const JsonValue* v = declared_class->find(tensor_class_name(cls));
            if (v == nullptr || !v->as_u64(declared) ||
                declared != by_class[static_cast<std::size_t>(cls)]) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "manifest class totals do not match tensors");
            }
        }
        const JsonValue* declared_files = totals->find("bytes_by_file");
        if (declared_files->kind != JsonValue::Kind::Object ||
            declared_files->object.size() != kBundleFiles.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "invalid manifest totals section");
        }
        for (const std::string_view name : kBundleFiles) {
            std::uint64_t declared = 0;
            if (!get_u64(*declared_files, name, declared) ||
                declared != file_size_of(manifest.files_, name)) {
                return fail_with<Manifest>(StatusCode::InvalidArgument,
                    "manifest file totals do not match files section");
            }
        }
        std::uint64_t tensor_count = 0;
        if (!get_u64(*totals, "tensor_count", tensor_count) ||
            tensor_count != manifest.tensors_.size()) {
            return fail_with<Manifest>(StatusCode::InvalidArgument,
                "manifest tensor_count does not match tensors");
        }
    }

    return ManifestResult::ok(std::move(manifest));
}

std::string_view tensor_class_name(TensorClass cls) noexcept {
    switch (cls) {
        case TensorClass::Resident: return "Resident";
        case TensorClass::Mtp: return "Mtp";
        case TensorClass::Expert: return "Expert";
        case TensorClass::Ple: return "Ple";
        case TensorClass::Rope: return "Rope";
        case TensorClass::Other: return "Other";
    }
    return "Other";
}

std::string_view quant_type_name(QuantType quant) noexcept {
    switch (quant) {
        case QuantType::Unknown: return "Unknown";
        case QuantType::IQ2_XXS: return "IQ2_XXS";
        case QuantType::IQ2_XS: return "IQ2_XS";
        case QuantType::IQ2_S: return "IQ2_S";
        case QuantType::IQ3_S: return "IQ3_S";
        case QuantType::IQ4_XS: return "IQ4_XS";
        case QuantType::IQ4_NL: return "IQ4_NL";
        case QuantType::Q4_K: return "Q4_K";
        case QuantType::Q5_K: return "Q5_K";
        case QuantType::Q6_K: return "Q6_K";
        case QuantType::Q8_0: return "Q8_0";
        case QuantType::BF16: return "BF16";
    }
    return "Unknown";
}

std::optional<QuantType> quant_type_from_name(std::string_view name) noexcept {
    if (name == "Unknown") return QuantType::Unknown;
    if (name == "IQ2_XXS") return QuantType::IQ2_XXS;
    if (name == "IQ2_XS") return QuantType::IQ2_XS;
    if (name == "IQ2_S") return QuantType::IQ2_S;
    if (name == "IQ3_S") return QuantType::IQ3_S;
    if (name == "IQ4_XS") return QuantType::IQ4_XS;
    if (name == "IQ4_NL") return QuantType::IQ4_NL;
    if (name == "Q4_K") return QuantType::Q4_K;
    if (name == "Q5_K") return QuantType::Q5_K;
    if (name == "Q6_K") return QuantType::Q6_K;
    if (name == "Q8_0") return QuantType::Q8_0;
    if (name == "BF16") return QuantType::BF16;
    return std::nullopt;
}

Result<Manifest> Manifest::load(const std::filesystem::path& bundle_dir) {
    try {
        return load_impl(bundle_dir);
    } catch (...) {
        return fail_with<Manifest>(StatusCode::Internal, "manifest allocation failed");
    }
}

Result<Manifest> load_manifest(const std::filesystem::path& bundle_dir) {
    return Manifest::load(bundle_dir);
}

std::uint64_t Manifest::file_size(std::string_view basename) const noexcept {
    return file_size_of(files_, basename);
}

std::uint64_t Manifest::total_bytes() const noexcept {
    std::uint64_t total = 0;
    for (const auto& [name, bytes] : files_) {
        (void)name;
        total += bytes;
    }
    return total;
}

std::uint64_t Manifest::bytes_by_class(TensorClass cls) const noexcept {
    std::uint64_t total = 0;
    for (const TensorDesc& t : tensors_) {
        if (t.cls == cls) total += t.logical_bytes();
    }
    return total;
}

const TensorDesc* Manifest::find(std::string_view name) const noexcept {
    for (const TensorDesc& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const ExpertIndexEntry* Manifest::expert(layer_id layer, expert_id expert_id) const noexcept {
    if (experts_.empty()) return nullptr;
    if (experts_per_layer_ > 0 && layer >= first_layer_) {
        const std::size_t index =
            std::size_t(layer - first_layer_) * experts_per_layer_ + expert_id;
        if (index < experts_.size() && experts_[index].layer == layer &&
            experts_[index].expert == expert_id) {
            return &experts_[index];
        }
        return nullptr;
    }
    for (const ExpertIndexEntry& e : experts_) {
        if (e.layer == layer && e.expert == expert_id) return &e;
    }
    return nullptr;
}

}  // namespace m1engine
