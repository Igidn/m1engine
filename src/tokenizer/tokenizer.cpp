#include "m1engine/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace m1engine {
namespace {

// ---------------------------------------------------------------------------
// Byte <-> codepoint alphabet (GPT-2 style, derived algorithmically).
// Printable bytes 33-126, 161-172, 174-255 map to themselves; the rest map
// to 256+n in increasing byte order.
// ---------------------------------------------------------------------------

struct ByteAlphabet {
    std::array<std::uint32_t, 256> byte_to_cp{};
    // cp -> byte, -1 when cp is not in the alphabet. Max cp is 256+67.
    std::array<int, 512> cp_to_byte{};

    ByteAlphabet() {
        cp_to_byte.fill(-1);
        std::uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const std::uint32_t cp = printable ? static_cast<std::uint32_t>(b) : 256u + n++;
            byte_to_cp[static_cast<std::size_t>(b)] = cp;
            cp_to_byte[cp] = b;
        }
    }
};

const ByteAlphabet& alphabet() {
    static const ByteAlphabet a;
    return a;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string byte_symbol(unsigned char b) {
    std::string s;
    append_utf8(s, alphabet().byte_to_cp[b]);
    return s;
}

// Decode one UTF-8 codepoint at `pos`. Returns false (consuming one byte as
// an "other" unit whose cp is the raw byte) on any invalid sequence:
// bad lead/continuations, overlong forms, surrogates, beyond U+10FFFF.
struct CpItem {
    std::uint32_t cp = 0;
    std::size_t begin = 0;  // byte offset in the source string
    std::size_t len = 0;    // byte length (1 for invalid bytes)
    bool valid = true;
};

bool decode_one(std::string_view s, std::size_t pos, CpItem& out) {
    const auto c = static_cast<unsigned char>(s[pos]);
    out.begin = pos;
    out.valid = true;
    if (c < 0x80u) {
        out.cp = c;
        out.len = 1;
        return true;
    }
    std::size_t need = 0;
    std::uint32_t cp = 0;
    std::uint32_t min_cp = 0;
    if ((c & 0xE0u) == 0xC0u) {
        need = 2; cp = c & 0x1Fu; min_cp = 0x80u;
    } else if ((c & 0xF0u) == 0xE0u) {
        need = 3; cp = c & 0x0Fu; min_cp = 0x800u;
    } else if ((c & 0xF8u) == 0xF0u) {
        need = 4; cp = c & 0x07u; min_cp = 0x10000u;
    } else {
        out.cp = c; out.len = 1; out.valid = false;
        return false;
    }
    if (pos + need > s.size()) {
        out.cp = c; out.len = 1; out.valid = false;
        return false;
    }
    for (std::size_t i = 1; i < need; ++i) {
        const auto cc = static_cast<unsigned char>(s[pos + i]);
        if ((cc & 0xC0u) != 0x80u) {
            out.cp = c; out.len = 1; out.valid = false;
            return false;
        }
        cp = (cp << 6) | (cc & 0x3Fu);
    }
    if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        out.cp = c; out.len = 1; out.valid = false;
        return false;
    }
    out.cp = cp;
    out.len = need;
    return true;
}

std::vector<CpItem> decode_all(std::string_view s) {
    std::vector<CpItem> items;
    items.reserve(s.size());
    std::size_t pos = 0;
    while (pos < s.size()) {
        CpItem it;
        decode_one(s, pos, it);
        pos += it.len;
        items.push_back(it);
    }
    return items;
}

// ---------------------------------------------------------------------------
// Codepoint classification (documented approximation; see header).
// ---------------------------------------------------------------------------

bool is_space_cp(std::uint32_t cp) {
    if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du) || cp == 0x85u || cp == 0xA0u ||
        cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
        cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return false;
}

bool is_letter_cp(std::uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp == 0xAAu || cp == 0xBAu) return true;
    if (cp >= 0xC0u && cp <= 0xFFu && cp != 0xD7u && cp != 0xF7u) return true;
    if (cp >= 0x0100u && cp <= 0x024Fu) return true;          // Latin Extended
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return true;          // Latin Extended Additional
    if (cp >= 0x0370u && cp <= 0x03FFu) return true;          // Greek
    if (cp >= 0x0400u && cp <= 0x04FFu) return true;          // Cyrillic
    if (cp >= 0x0590u && cp <= 0x05FFu) return true;          // Hebrew
    if (cp >= 0x0600u && cp <= 0x06FFu) return true;          // Arabic
    if (cp >= 0x0900u && cp <= 0x097Fu) return true;          // Devanagari
    if (cp >= 0x3040u && cp <= 0x309Fu) return true;          // Hiragana
    if (cp >= 0x30A0u && cp <= 0x30FFu) return true;          // Katakana
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;          // CJK ext A
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;          // CJK unified
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;          // Hangul syllables
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;          // Hangul jamo
    if (cp >= 0xFF66u && cp <= 0xFF9Du) return true;          // halfwidth kana
    return false;
}

bool is_digit_cp(std::uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) return true;
    if (cp >= 0x0966u && cp <= 0x096Fu) return true;
    if (cp >= 0xFF10u && cp <= 0xFF19u) return true;
    if (cp == 0x00B2u || cp == 0x00B3u || (cp >= 0x00BCu && cp <= 0x00BEu)) return true;
    return false;
}

bool is_crlf_cp(std::uint32_t cp) { return cp == '\r' || cp == '\n'; }

// "Other" = punctuation / symbol / anything not letter/digit/space. Invalid
// bytes land here too (their cp is the raw byte, which is never a letter in
// the ranges above except ASCII letters -- guard with `valid`).
bool is_other(const CpItem& it) {
    if (!it.valid) return true;
    return !is_letter_cp(it.cp) && !is_digit_cp(it.cp) && !is_space_cp(it.cp);
}

bool is_letter_item(const CpItem& it) { return it.valid && is_letter_cp(it.cp); }
bool is_digit_item(const CpItem& it) { return it.valid && is_digit_cp(it.cp); }
bool is_space_item(const CpItem& it) { return it.valid && is_space_cp(it.cp); }

// Match a contraction suffix starting at `pos` (items), case-insensitively
// for ASCII letters. Returns the end index, or pos when no match.
std::size_t match_contraction(const std::vector<CpItem>& items, std::size_t pos) {
    if (pos >= items.size() || !items[pos].valid || items[pos].cp != '\'') return pos;
    auto lower_at = [&](std::size_t i) -> char {
        if (i >= items.size() || !items[i].valid || items[i].cp >= 0x80u) return '\0';
        return static_cast<char>(std::tolower(static_cast<unsigned char>(items[i].cp)));
    };
    const char a = lower_at(pos + 1);
    const char b = lower_at(pos + 2);
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
        return pos + 3;
    }
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return pos + 2;
    return pos;
}

// Partition `text` into pretoken byte ranges [begin,end) (indices into the
// source as *item* ranges converted by the caller via byte offsets; here we
// return item ranges).
std::vector<std::pair<std::size_t, std::size_t>> pretokenize_items(
    const std::vector<CpItem>& items) {
    std::vector<std::pair<std::size_t, std::size_t>> segs;
    const std::size_t n = items.size();
    std::size_t i = 0;
    auto letter_run_end = [&](std::size_t from) {
        std::size_t j = from;
        while (j < n && is_letter_item(items[j])) ++j;
        return j;
    };
    while (i < n) {
        // 1. Contraction.
        {
            const std::size_t e = match_contraction(items, i);
            if (e > i) {
                segs.emplace_back(i, e);
                i = e;
                continue;
            }
        }
        const CpItem& cur = items[i];
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_letter_item(cur)) {
            const std::size_t e = letter_run_end(i);
            segs.emplace_back(i, e);
            i = e;
            continue;
        }
        if (i + 1 < n && is_letter_item(items[i + 1]) && cur.valid &&
            !is_crlf_cp(cur.cp) && !is_letter_cp(cur.cp) && !is_digit_cp(cur.cp)) {
            const std::size_t e = letter_run_end(i + 1);
            segs.emplace_back(i, e);
            i = e;
            continue;
        }
        // 3. \p{N}{1,3}
        if (is_digit_item(cur)) {
            std::size_t e = i;
            while (e < n && e < i + 3 && is_digit_item(items[e])) ++e;
            segs.emplace_back(i, e);
            i = e;
            continue;
        }
        // 4. " "?[^\s\p{L}\p{N}]+[\r\n]*
        if ((cur.valid && cur.cp == 0x20u && i + 1 < n && is_other(items[i + 1])) ||
            is_other(cur)) {
            std::size_t j = (cur.valid && cur.cp == 0x20u && is_other(cur) == false) ? i + 1 : i;
            // j is the first "other" item.
            while (j < n && is_other(items[j])) ++j;
            while (j < n && items[j].valid && is_crlf_cp(items[j].cp)) ++j;
            segs.emplace_back(i, j);
            i = j;
            continue;
        }
        // 5-7. Whitespace.
        if (is_space_item(cur)) {
            std::size_t j = i;
            while (j < n && is_space_item(items[j])) ++j;
            // Find last CRLF position in [i,j).
            std::size_t last_crlf = n;  // item index, n == none
            for (std::size_t k = i; k < j; ++k) {
                if (is_crlf_cp(items[k].cp)) last_crlf = k;
            }
            if (last_crlf != n) {
                // \s*[\r\n]+ : up to and including the last CRLF char.
                segs.emplace_back(i, last_crlf + 1);
                i = last_crlf + 1;
                continue;
            }
            if (j >= n) {  // trailing whitespace
                segs.emplace_back(i, j);
                i = j;
                continue;
            }
            // Followed by non-whitespace. A single space before a letter or
            // punct would have matched alternatives 2/4, so reaching here
            // means: digit follows, or a multi-space run. Emit all but the
            // last space so it attaches to the following word (digit case:
            // the last space becomes its own segment next iteration).
            if (j - i > 1) {
                segs.emplace_back(i, j - 1);
                i = j - 1;
            } else {
                segs.emplace_back(i, j);
                i = j;
            }
            continue;
        }
        // Fallback: single codepoint.
        segs.emplace_back(i, i + 1);
        ++i;
    }
    return segs;
}

// ---------------------------------------------------------------------------
// GGUF metadata reader (little-endian, versions 2 and 3).
// ---------------------------------------------------------------------------

constexpr std::uint64_t kMaxGgufString = 16ull * 1024 * 1024;

struct GgufReader {
    std::ifstream in;
    std::uint64_t size = 0;
    std::uint64_t pos = 0;
    StatusCode err_code = StatusCode::Ok;
    const char* err_msg = "";

    [[nodiscard]] bool fail(StatusCode code, const char* msg) {
        if (err_code == StatusCode::Ok) {
            err_code = code;
            err_msg = msg;
        }
        return false;
    }
    [[nodiscard]] Status status() const { return Status::error(err_code, err_msg); }
    [[nodiscard]] std::uint64_t remaining() const { return size - pos; }

    bool read_bytes(void* dst, std::size_t n) {
        if (n > remaining()) return fail(StatusCode::InvalidArgument, "truncated gguf file");
        in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
        if (!in) return fail(StatusCode::InvalidArgument, "truncated gguf file");
        pos += n;
        return true;
    }
    bool skip(std::uint64_t n) {
        if (n > remaining()) return fail(StatusCode::InvalidArgument, "truncated gguf file");
        in.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!in) return fail(StatusCode::InvalidArgument, "truncated gguf file");
        pos += n;
        return true;
    }
    bool u64(std::uint64_t& v) {
        unsigned char b[8];
        if (!read_bytes(b, 8)) return false;
        v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
        return true;
    }
    bool u32(std::uint32_t& v) {
        unsigned char b[4];
        if (!read_bytes(b, 4)) return false;
        v = static_cast<std::uint32_t>(b[0]) | (static_cast<std::uint32_t>(b[1]) << 8) |
            (static_cast<std::uint32_t>(b[2]) << 16) | (static_cast<std::uint32_t>(b[3]) << 24);
        return true;
    }
    bool u16(std::uint16_t& v) {
        unsigned char b[2];
        if (!read_bytes(b, 2)) return false;
        v = static_cast<std::uint16_t>(b[0] | (b[1] << 8));
        return true;
    }
    bool u8(std::uint8_t& v) {
        unsigned char b;
        if (!read_bytes(&b, 1)) return false;
        v = b;
        return true;
    }
    bool gguf_string(std::string& out) {
        std::uint64_t len = 0;
        if (!u64(len)) return false;
        if (len > kMaxGgufString) return fail(StatusCode::InvalidArgument, "gguf string too long");
        if (len > remaining()) return fail(StatusCode::InvalidArgument, "truncated gguf file");
        out.assign(static_cast<std::size_t>(len), '\0');
        if (len > 0 && !read_bytes(out.data(), static_cast<std::size_t>(len))) return false;
        return true;
    }
};

// GGUF metadata value type ids.
constexpr std::uint32_t kGgufUint8 = 0;
constexpr std::uint32_t kGgufInt8 = 1;
constexpr std::uint32_t kGgufUint16 = 2;
constexpr std::uint32_t kGgufInt16 = 3;
constexpr std::uint32_t kGgufUint32 = 4;
constexpr std::uint32_t kGgufInt32 = 5;
constexpr std::uint32_t kGgufFloat32 = 6;
constexpr std::uint32_t kGgufBool = 7;
constexpr std::uint32_t kGgufStringT = 8;
constexpr std::uint32_t kGgufArrayT = 9;
constexpr std::uint32_t kGgufUint64 = 10;
constexpr std::uint32_t kGgufInt64 = 11;
constexpr std::uint32_t kGgufFloat64 = 12;

std::uint64_t scalar_size(std::uint32_t t) {
    switch (t) {
        case kGgufUint8: case kGgufInt8: case kGgufBool: return 1;
        case kGgufUint16: case kGgufInt16: return 2;
        case kGgufUint32: case kGgufInt32: case kGgufFloat32: return 4;
        case kGgufUint64: case kGgufInt64: case kGgufFloat64: return 8;
        default: return 0;
    }
}

bool is_scalar_type(std::uint32_t t) { return scalar_size(t) != 0; }

// Skip a value of the given type (already read type id).
bool skip_value(GgufReader& r, std::uint32_t t) {
    if (t == kGgufStringT) {
        std::string s;
        return r.gguf_string(s);
    }
    if (t == kGgufArrayT) {
        std::uint32_t elem = 0;
        if (!r.u32(elem)) return false;
        if (elem == kGgufArrayT) return r.fail(StatusCode::InvalidArgument, "nested gguf array");
        std::uint64_t len = 0;
        if (!r.u64(len)) return false;
        if (elem == kGgufStringT) {
            // Each entry costs at least its 8-byte length.
            if (len > r.remaining() / 8 + 1) {
                // Fall through to per-string reads for exact errors, but a
                // huge len will hit truncation quickly. Cap sanity:
                if (len > r.remaining()) return r.fail(StatusCode::InvalidArgument, "truncated gguf file");
            }
            std::string s;
            for (std::uint64_t i = 0; i < len; ++i) {
                if (!r.gguf_string(s)) return false;
            }
            return true;
        }
        if (!is_scalar_type(elem)) return r.fail(StatusCode::InvalidArgument, "unknown gguf metadata type");
        const std::uint64_t es = scalar_size(elem);
        if (es != 0 && len > r.remaining() / es) return r.fail(StatusCode::InvalidArgument, "truncated gguf file");
        return r.skip(len * es);
    }
    if (!is_scalar_type(t)) return r.fail(StatusCode::InvalidArgument, "unknown gguf metadata type");
    return r.skip(scalar_size(t));
}

// Read one scalar of type `t` into an int64/uint64/double union-ish triple.
struct ScalarVal {
    std::uint64_t u = 0;
    std::int64_t i = 0;
    double d = 0.0;
    std::uint32_t type = 0;
};

bool read_scalar(GgufReader& r, std::uint32_t t, ScalarVal& out) {
    out.type = t;
    switch (t) {
        case kGgufUint8: { std::uint8_t v; if (!r.u8(v)) return false; out.u = v; out.i = v; out.d = v; return true; }
        case kGgufInt8: { std::uint8_t b; if (!r.u8(b)) return false; out.i = static_cast<std::int8_t>(b); out.u = static_cast<std::uint64_t>(out.i); out.d = static_cast<double>(out.i); return true; }
        case kGgufBool: { std::uint8_t v; if (!r.u8(v)) return false; out.u = v; out.i = v; out.d = v; return true; }
        case kGgufUint16: { std::uint16_t v; if (!r.u16(v)) return false; out.u = v; out.i = v; out.d = v; return true; }
        case kGgufInt16: { std::uint16_t b; if (!r.u16(b)) return false; out.i = static_cast<std::int16_t>(b); out.u = static_cast<std::uint64_t>(out.i); out.d = static_cast<double>(out.i); return true; }
        case kGgufUint32: { std::uint32_t v; if (!r.u32(v)) return false; out.u = v; out.i = v; out.d = v; return true; }
        case kGgufInt32: { std::uint32_t b; if (!r.u32(b)) return false; out.i = static_cast<std::int32_t>(b); out.u = static_cast<std::uint64_t>(out.i); out.d = static_cast<double>(out.i); return true; }
        case kGgufFloat32: { std::uint32_t b; if (!r.u32(b)) return false; float f; std::memcpy(&f, &b, 4); out.d = f; out.u = b; return true; }
        case kGgufUint64: { std::uint64_t v; if (!r.u64(v)) return false; out.u = v; out.i = static_cast<std::int64_t>(v); out.d = static_cast<double>(v); return true; }
        case kGgufInt64: { std::uint64_t b; if (!r.u64(b)) return false; out.i = static_cast<std::int64_t>(b); out.u = b; out.d = static_cast<double>(out.i); return true; }
        case kGgufFloat64: { std::uint64_t b; if (!r.u64(b)) return false; double d; std::memcpy(&d, &b, 8); out.d = d; out.u = b; return true; }
        default: return r.fail(StatusCode::InvalidArgument, "unknown gguf metadata type");
    }
}

bool is_int_type(std::uint32_t t) {
    return t == kGgufUint8 || t == kGgufInt8 || t == kGgufBool || t == kGgufUint16 ||
           t == kGgufInt16 || t == kGgufUint32 || t == kGgufInt32 || t == kGgufUint64 ||
           t == kGgufInt64;
}

}  // namespace

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

Result<Tokenizer> Tokenizer::from_vocab(Vocab vocab) {
    if (vocab.tokens.empty()) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument, "vocab tokens must not be empty");
    }
    for (const std::string& t : vocab.tokens) {
        if (t.empty()) {
            return Result<Tokenizer>::error(StatusCode::InvalidArgument, "vocab token must not be empty");
        }
    }
    if (!vocab.scores.empty() && vocab.scores.size() != vocab.tokens.size()) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument, "vocab scores size mismatch");
    }
    if (!vocab.token_types.empty() && vocab.token_types.size() != vocab.tokens.size()) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument, "vocab token types size mismatch");
    }
    auto in_range = [&](std::optional<token_id> id) {
        return !id.has_value() || *id < vocab.tokens.size();
    };
    if (!in_range(vocab.bos_token) || !in_range(vocab.eos_token)) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument, "special token id out of range");
    }

    Tokenizer tok;
    tok.vocab_ = std::move(vocab);
    const std::size_t n = tok.vocab_.tokens.size();
    tok.token_to_id_.reserve(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
        const std::string& t = tok.vocab_.tokens[i];
        if (!tok.token_to_id_.emplace(t, static_cast<token_id>(i)).second) {
            return Result<Tokenizer>::error(StatusCode::InvalidArgument, "duplicate token string");
        }
    }
    for (std::size_t rank = 0; rank < tok.vocab_.merges.size(); ++rank) {
        const std::string& m = tok.vocab_.merges[rank];
        const std::size_t sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size() ||
            m.find(' ', sp + 1) != std::string::npos) {
            return Result<Tokenizer>::error(StatusCode::InvalidArgument, "invalid merge entry");
        }
        MergePair pair{m.substr(0, sp), m.substr(sp + 1)};
        // Duplicate pairs: first rank wins.
        tok.merge_ranks_.emplace(std::move(pair), static_cast<std::uint32_t>(rank));
    }
    const bool has_types = !tok.vocab_.token_types.empty();
    for (std::size_t i = 0; i < n; ++i) {
        const std::int32_t type = has_types ? tok.vocab_.token_types[i] : 0;
        if (type == 1 && !tok.unk_token_.has_value()) {
            tok.unk_token_ = static_cast<token_id>(i);
        }
        if (type == 2 && !tok.vocab_.tokens[i].empty()) {
            tok.specials_.emplace_back(tok.vocab_.tokens[i], static_cast<token_id>(i));
        }
    }
    std::sort(tok.specials_.begin(), tok.specials_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.second < b.second;
              });
    auto find_tok = [&](const char* s) -> std::optional<token_id> {
        const auto it = tok.token_to_id_.find(s);
        return it == tok.token_to_id_.end() ? std::nullopt : std::optional<token_id>(it->second);
    };
    tok.im_end_token_ = find_tok("<|im_end|>");
    tok.endoftext_token_ = find_tok("<|endoftext|>");
    return Result<Tokenizer>::ok(std::move(tok));
}

Result<Tokenizer> Tokenizer::load(const Manifest& manifest) {
    std::filesystem::path dir = manifest.paths().core_resident.parent_path();
    std::filesystem::path path = dir.empty() ? std::filesystem::path("tokenizer.gguf")
                                             : dir / "tokenizer.gguf";
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Result<Tokenizer>::error(StatusCode::NotFound, "tokenizer gguf not found in bundle");
    }
    return load_gguf(path);
}

Result<Tokenizer> Tokenizer::load_gguf(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return Result<Tokenizer>::error(StatusCode::NotFound, "gguf file not found");
    }
    GgufReader r;
    r.in.open(path, std::ios::binary);
    if (!r.in) {
        return Result<Tokenizer>::error(StatusCode::NotFound, "gguf file not found");
    }
    r.size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Result<Tokenizer>::error(StatusCode::IoError, "cannot stat gguf file");
    }

    unsigned char magic[4];
    if (!r.read_bytes(magic, 4)) return Result<Tokenizer>::error(r.status());
    if (magic[0] == 'F' && magic[1] == 'U' && magic[2] == 'G' && magic[3] == 'G') {
        return Result<Tokenizer>::error(StatusCode::Unsupported, "big-endian gguf not supported");
    }
    if (!(magic[0] == 'G' && magic[1] == 'G' && magic[2] == 'U' && magic[3] == 'F')) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument, "invalid gguf magic");
    }
    std::uint32_t version = 0;
    if (!r.u32(version)) return Result<Tokenizer>::error(r.status());
    if (version != 2 && version != 3) {
        return Result<Tokenizer>::error(StatusCode::Unsupported, "unsupported gguf version");
    }
    std::uint64_t tensor_count = 0;
    std::uint64_t kv_count = 0;
    // Both GGUF v2 and v3 store tensor_count and metadata_kv_count as u64
    // (v3 differs only in allowing big-endian files, which we reject above).
    if (!r.u64(tensor_count) || !r.u64(kv_count)) return Result<Tokenizer>::error(r.status());
    (void)tensor_count;  // Tensor table/payloads are never read.

    Vocab vocab;
    bool have_tokens = false;
    for (std::uint64_t kv = 0; kv < kv_count; ++kv) {
        std::string key;
        if (!r.gguf_string(key)) return Result<Tokenizer>::error(r.status());
        const bool want_tokens = key == "tokenizer.ggml.tokens";
        const bool want_scores = key == "tokenizer.ggml.scores";
        const bool want_merges = key == "tokenizer.ggml.merges";
        const bool want_types = key == "tokenizer.ggml.token_type";
        const bool want_bos = key == "tokenizer.ggml.bos_token_id";
        const bool want_eos = key == "tokenizer.ggml.eos_token_id";
        const bool want_template = key == "tokenizer.chat_template";
        const bool want_any = want_tokens || want_scores || want_merges || want_types ||
                              want_bos || want_eos || want_template;
        if (!want_any) {
            std::uint32_t t = 0;
            if (!r.u32(t)) return Result<Tokenizer>::error(r.status());
            if (!skip_value(r, t)) return Result<Tokenizer>::error(r.status());
            continue;
        }
        std::uint32_t t = 0;
        if (!r.u32(t)) return Result<Tokenizer>::error(r.status());
        if (want_template) {
            if (t != kGgufStringT) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "invalid tokenizer metadata type");
            }
            if (!r.gguf_string(vocab.chat_template)) return Result<Tokenizer>::error(r.status());
            continue;
        }
        if (want_bos || want_eos) {
            if (!is_int_type(t)) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "invalid tokenizer metadata type");
            }
            ScalarVal v;
            if (!read_scalar(r, t, v)) return Result<Tokenizer>::error(r.status());
            if (v.i < 0 || static_cast<std::uint64_t>(v.i) > 0xFFFFFFFFull) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "special token id out of range");
            }
            if (want_bos) vocab.bos_token = static_cast<token_id>(v.u);
            else vocab.eos_token = static_cast<token_id>(v.u);
            continue;
        }
        // Array keys.
        if (t != kGgufArrayT) {
            return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                            "invalid tokenizer metadata type");
        }
        std::uint32_t elem = 0;
        if (!r.u32(elem)) return Result<Tokenizer>::error(r.status());
        std::uint64_t len = 0;
        if (!r.u64(len)) return Result<Tokenizer>::error(r.status());
        if (want_tokens || want_merges) {
            if (elem != kGgufStringT) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "invalid tokenizer metadata type");
            }
            if (len > r.remaining() && len > 0) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument, "truncated gguf file");
            }
            std::vector<std::string> arr;
            arr.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(len, 1u << 20)));
            for (std::uint64_t i = 0; i < len; ++i) {
                std::string s;
                if (!r.gguf_string(s)) return Result<Tokenizer>::error(r.status());
                arr.push_back(std::move(s));
            }
            if (want_tokens) {
                vocab.tokens = std::move(arr);
                have_tokens = true;
            } else {
                vocab.merges = std::move(arr);
            }
        } else if (want_scores) {
            if (elem != kGgufFloat32 && elem != kGgufFloat64) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "invalid tokenizer metadata type");
            }
            const std::uint64_t es = scalar_size(elem);
            if (len > r.remaining() / es) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument, "truncated gguf file");
            }
            vocab.scores.assign(static_cast<std::size_t>(len), 0.0f);
            for (std::uint64_t i = 0; i < len; ++i) {
                ScalarVal v;
                if (!read_scalar(r, elem, v)) return Result<Tokenizer>::error(r.status());
                vocab.scores[static_cast<std::size_t>(i)] = static_cast<float>(v.d);
            }
        } else if (want_types) {
            if (!is_int_type(elem)) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                                "invalid tokenizer metadata type");
            }
            const std::uint64_t es = scalar_size(elem);
            if (len > r.remaining() / es) {
                return Result<Tokenizer>::error(StatusCode::InvalidArgument, "truncated gguf file");
            }
            vocab.token_types.assign(static_cast<std::size_t>(len), 0);
            for (std::uint64_t i = 0; i < len; ++i) {
                ScalarVal v;
                if (!read_scalar(r, elem, v)) return Result<Tokenizer>::error(r.status());
                vocab.token_types[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(v.i);
            }
        }
    }
    if (!have_tokens) {
        return Result<Tokenizer>::error(StatusCode::InvalidArgument,
                                        "missing tokenizer tokens in gguf");
    }
    return from_vocab(std::move(vocab));
}

namespace {

std::int32_t token_type_of(const Vocab& v, std::size_t i) {
    return v.token_types.empty() ? 0 : v.token_types[i];
}

bool parse_byte_token(std::string_view s, unsigned char& out) {
    // "<0xXX>"
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const int hi = hex(s[3]);
    const int lo = hex(s[4]);
    if (hi < 0 || lo < 0) return false;
    out = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

}  // namespace

Result<std::vector<token_id>> Tokenizer::encode(std::string_view text,
                                                bool add_special) const {
    if (vocab_.tokens.empty()) {
        return Result<std::vector<token_id>>::error(StatusCode::InvalidArgument,
                                                    "vocab tokens must not be empty");
    }
    std::vector<token_id> out;
    if (add_special && vocab_.bos_token.has_value()) {
        out.push_back(*vocab_.bos_token);
    }

    // Encode one regular (non-special) chunk: pretokenize, then BPE.
    auto encode_chunk = [&](std::string_view chunk) -> Status {
        if (chunk.empty()) return Status::ok();
        const std::vector<CpItem> items = decode_all(chunk);
        const auto segs = pretokenize_items(items);
        for (const auto& [bi, ei] : segs) {
            if (bi >= ei) continue;  // defensive: pretokenizer never emits empty segments
            const std::size_t byte_begin = items[bi].begin;
            const std::size_t byte_end = items[ei - 1].begin + items[ei - 1].len;
            // Initial symbols: one byte-alphabet symbol per raw byte.
            std::vector<std::string> symbols;
            symbols.reserve(byte_end - byte_begin);
            for (std::size_t k = byte_begin; k < byte_end; ++k) {
                symbols.push_back(byte_symbol(static_cast<unsigned char>(chunk[k])));
            }
            // Repeatedly merge all occurrences of the lowest-rank pair.
            while (symbols.size() > 1) {
                std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
                const std::string* best_l = nullptr;
                const std::string* best_r = nullptr;
                for (std::size_t k = 0; k + 1 < symbols.size(); ++k) {
                    const MergePair probe{symbols[k], symbols[k + 1]};
                    const auto it = merge_ranks_.find(probe);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_l = &symbols[k];
                        best_r = &symbols[k + 1];
                    }
                }
                if (best_l == nullptr) break;
                const std::string bl = *best_l;
                const std::string br = *best_r;
                std::vector<std::string> next;
                next.reserve(symbols.size());
                for (std::size_t k = 0; k < symbols.size();) {
                    if (k + 1 < symbols.size() && symbols[k] == bl && symbols[k + 1] == br) {
                        next.push_back(bl + br);
                        k += 2;
                    } else {
                        next.push_back(std::move(symbols[k]));
                        ++k;
                    }
                }
                symbols = std::move(next);
            }
            for (const std::string& sym : symbols) {
                const auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else if (unk_token_.has_value()) {
                    out.push_back(*unk_token_);
                } else {
                    return Status::error(StatusCode::Unsupported,
                                         "merged symbol missing from vocabulary");
                }
            }
        }
        return Status::ok();
    };

    std::size_t chunk_begin = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        bool matched = false;
        for (const auto& [sp_str, sp_id] : specials_) {
            if (!sp_str.empty() && sp_str.size() <= text.size() - pos &&
                text.compare(pos, sp_str.size(), sp_str) == 0) {
                if (const Status st = encode_chunk(text.substr(chunk_begin, pos - chunk_begin));
                    !st.is_ok()) {
                    return Result<std::vector<token_id>>::error(st);
                }
                out.push_back(sp_id);
                pos += sp_str.size();
                chunk_begin = pos;
                matched = true;
                break;
            }
        }
        if (!matched) ++pos;
    }
    if (const Status st = encode_chunk(text.substr(chunk_begin)); !st.is_ok()) {
        return Result<std::vector<token_id>>::error(st);
    }
    return Result<std::vector<token_id>>::ok(std::move(out));
}

Result<std::string> Tokenizer::decode(std::span<const token_id> ids,
                                      bool skip_special) const {
    std::string out;
    for (const token_id id : ids) {
        if (id >= vocab_.tokens.size()) {
            return Result<std::string>::error(StatusCode::InvalidArgument,
                                              "token id out of range");
        }
        const std::int32_t type = token_type_of(vocab_, id);
        const std::string& tok = vocab_.tokens[id];
        if (skip_special && type == 2) continue;
        if (type == 6) {
            unsigned char b = 0;
            if (parse_byte_token(tok, b)) {
                out.push_back(static_cast<char>(b));
                continue;
            }
            // Malformed byte token: fall through to literal byte decoding.
        }
        if (type == 2) {
            out += tok;
            continue;
        }
        // Byte-alphabet inverse; codepoints outside the alphabet are
        // re-encoded as UTF-8 (round-trips non-byte-level token text).
        for (const CpItem& it : decode_all(tok)) {
            const std::int32_t byte = (it.cp < alphabet().cp_to_byte.size())
                                          ? alphabet().cp_to_byte[it.cp]
                                          : -1;
            if (it.valid && byte >= 0) {
                out.push_back(static_cast<char>(static_cast<unsigned char>(byte)));
            } else if (it.valid) {
                append_utf8(out, it.cp);
            } else {
                // Raw byte from an invalid sequence inside the token string.
                out.push_back(tok[it.begin]);
            }
        }
    }
    return Result<std::string>::ok(std::move(out));
}

bool Tokenizer::is_eog(token_id id) const {
    if (vocab_.eos_token.has_value() && id == *vocab_.eos_token) return true;
    if (im_end_token_.has_value() && id == *im_end_token_) return true;
    if (endoftext_token_.has_value() && id == *endoftext_token_) return true;
    return false;
}

Result<std::string> Tokenizer::apply_chat_template(std::string_view user_prompt) const {
    return apply_chat_template(std::string_view("You are a helpful assistant."), user_prompt);
}

Result<std::string> Tokenizer::apply_chat_template(std::string_view system_prompt,
                                                   std::string_view user_prompt) const {
    const auto im_start = token_to_id_.find("<|im_start|>");
    const auto im_end = token_to_id_.find("<|im_end|>");
    if (im_start == token_to_id_.end() || im_end == token_to_id_.end()) {
        return Result<std::string>::error(StatusCode::Unsupported,
                                          "chat template special tokens missing from vocabulary");
    }
    (void)im_start;
    (void)im_end;
    std::string out;
    if (!system_prompt.empty()) {
        out += "<|im_start|>system\n";
        out += system_prompt;
        out += "<|im_end|>\n";
    }
    out += "<|im_start|>user\n";
    out += user_prompt;
    out += "<|im_end|>\n<|im_start|>assistant\n";
    return Result<std::string>::ok(std::move(out));
}


}  // namespace m1engine
