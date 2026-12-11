#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#include "m1engine/tokenizer.hpp"

namespace {

using m1engine::StatusCode;
using m1engine::Tokenizer;
using m1engine::Vocab;
using m1engine::token_id;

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

// Test-side copy of the byte->codepoint alphabet derivation (printable
// bytes map to themselves, the rest to 256+n), used to build fixtures.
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
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
    std::uint32_t cp = b;
    if (!printable) {
        std::uint32_t n = 0;
        for (int x = 0; x < b; ++x) {
            const bool p = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174);
            if (!p) ++n;
        }
        cp = 256u + n;
    }
    std::string s;
    append_utf8(s, cp);
    return s;
}

// Byte-level token string for a raw byte string, e.g. sym(" the").
std::string sym(std::string_view raw) {
    std::string s;
    for (const char c : raw) s += byte_symbol(static_cast<unsigned char>(c));
    return s;
}

struct Fixture {
    Vocab vocab;
    std::unordered_map<std::string, token_id> ids;  // by raw/special spelling
};

Fixture build_fixture() {
    Fixture fx;
    Vocab& v = fx.vocab;
    for (int b = 0; b < 256; ++b) {
        v.tokens.push_back(byte_symbol(static_cast<unsigned char>(b)));
        v.token_types.push_back(0);
        v.scores.push_back(0.0f);
    }
    auto add_merged = [&](const char* raw) {
        fx.ids[raw] = static_cast<token_id>(v.tokens.size());
        v.tokens.push_back(sym(raw));
        v.token_types.push_back(0);
        v.scores.push_back(0.0f);
    };
    add_merged("he");
    add_merged("hel");
    add_merged("hell");
    add_merged("ll");
    add_merged(" t");
    add_merged(" the");
    add_merged("t'");
    add_merged("'s");
    add_merged("12");
    add_merged("123");
    add_merged("1234");

    auto add_special = [&](const char* s, std::int32_t type) {
        fx.ids[s] = static_cast<token_id>(v.tokens.size());
        v.tokens.push_back(s);
        v.token_types.push_back(type);
        v.scores.push_back(0.0f);
    };
    add_special("<|endoftext|>", 2);
    add_special("<|im_start|>", 2);
    add_special("<|im_end|>", 2);
    add_special("<unk>", 1);
    add_special("<0x41>", 6);
    add_special("<0x00>", 6);

    auto merge = [&](const char* l_raw, const char* r_raw) {
        v.merges.push_back(sym(l_raw) + " " + sym(r_raw));
    };
    merge("h", "e");        // rank 0: he
    merge("he", "l");       // rank 1: hel
    merge("hel", "l");      // rank 2: hell
    merge("l", "l");        // rank 3: ll
    merge(" ", "t");        // rank 4: " t"
    merge(" t", "he");      // rank 5: " the"
    merge("t", "'");        // rank 6: t' (must lose to the contraction split)
    merge("'", "s");        // rank 7: 's
    merge("1", "2");        // rank 8: 12
    merge("12", "3");       // rank 9: 123
    merge("123", "4");      // rank 10: 1234

    v.chat_template = "<|im_start|>system\n{{ system }}<|im_end|>\n";
    v.bos_token = fx.ids["<|endoftext|>"];
    v.eos_token = fx.ids["<|im_end|>"];
    return fx;
}

Tokenizer make_tokenizer(const char* s, const Fixture& fx) {
    auto tok = Tokenizer::from_vocab(fx.vocab);
    CHECK(s, tok);
    return std::move(*tok);
}

std::vector<token_id> encode_or_die(const char* s, const Tokenizer& tok, std::string_view text,
                                    bool add_special = false) {
    auto r = tok.encode(text, add_special);
    CHECK(s, r);
    return std::move(*r);
}

std::string decode_or_die(const char* s, const Tokenizer& tok,
                          std::span<const token_id> ids, bool skip = false) {
    auto r = tok.decode(ids, skip);
    CHECK(s, r);
    return std::move(*r);
}

void roundtrip(const char* s, const Tokenizer& tok, const std::string& text) {
    const auto ids = encode_or_die(s, tok, text);
    CHECK(s, !ids.empty() || text.empty());
    CHECK(s, decode_or_die(s, tok, ids) == text);
}

// -- GGUF fixture writing ----------------------------------------------------

void put_u32(std::vector<unsigned char>& buf, std::uint32_t v) {
    buf.push_back(static_cast<unsigned char>(v & 0xFF));
    buf.push_back(static_cast<unsigned char>((v >> 8) & 0xFF));
    buf.push_back(static_cast<unsigned char>((v >> 16) & 0xFF));
    buf.push_back(static_cast<unsigned char>((v >> 24) & 0xFF));
}
void put_u64(std::vector<unsigned char>& buf, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<unsigned char>((v >> (8 * i)) & 0xFF));
}
void put_f32(std::vector<unsigned char>& buf, float f) {
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    put_u32(buf, bits);
}
void put_i32(std::vector<unsigned char>& buf, std::int32_t v) { put_u32(buf, static_cast<std::uint32_t>(v)); }
void put_str(std::vector<unsigned char>& buf, std::string_view s) {
    put_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}
void put_kv_str(std::vector<unsigned char>& buf, std::string_view key, std::string_view val) {
    put_str(buf, key);
    put_u32(buf, 8);
    put_str(buf, val);
}
void put_kv_u32(std::vector<unsigned char>& buf, std::string_view key, std::uint32_t val) {
    put_str(buf, key);
    put_u32(buf, 4);
    put_u32(buf, val);
}
void put_kv_str_array(std::vector<unsigned char>& buf, std::string_view key,
                      const std::vector<std::string>& arr) {
    put_str(buf, key);
    put_u32(buf, 9);
    put_u32(buf, 8);
    put_u64(buf, arr.size());
    for (const auto& s : arr) put_str(buf, s);
}

std::vector<unsigned char> build_gguf(const Vocab& v, std::uint32_t version, bool with_extras) {
    std::vector<unsigned char> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(buf, version);
    const std::uint64_t extras = with_extras ? 2 : 0;
    const std::uint64_t kv_count = 7 + extras;
    if (version == 3) {
        put_u64(buf, 0);           // tensor_count
        put_u64(buf, kv_count);    // metadata_kv_count
    } else {
        put_u32(buf, 0);
        put_u32(buf, static_cast<std::uint32_t>(kv_count));
    }
    if (with_extras) {
        put_kv_u32(buf, "general.alignment", 8);
        put_kv_str_array(buf, "dummy.strings", {"one", "two"});
    }
    put_kv_str_array(buf, "tokenizer.ggml.tokens", v.tokens);
    // scores: f32 array
    put_str(buf, "tokenizer.ggml.scores");
    put_u32(buf, 9);
    put_u32(buf, 6);
    put_u64(buf, v.scores.size());
    for (float f : v.scores) put_f32(buf, f);
    put_kv_str_array(buf, "tokenizer.ggml.merges", v.merges);
    // token_type: i32 array
    put_str(buf, "tokenizer.ggml.token_type");
    put_u32(buf, 9);
    put_u32(buf, 5);
    put_u64(buf, v.token_types.size());
    for (std::int32_t t : v.token_types) put_i32(buf, t);
    put_kv_u32(buf, "tokenizer.ggml.bos_token_id", *v.bos_token);
    put_kv_u32(buf, "tokenizer.ggml.eos_token_id", *v.eos_token);
    put_kv_str(buf, "tokenizer.chat_template", v.chat_template);
    return buf;
}

bool write_file(const std::filesystem::path& path, const std::vector<unsigned char>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

}  // namespace

int main() {
    const char* s = "setup";
    std::error_code ec;
    const std::filesystem::path root =
        std::filesystem::temp_directory_path(ec) /
        ("m1engine_tokenizer_test_" + std::to_string(static_cast<long long>(::getpid())));
    CHECK(s, !ec);
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root);

    const Fixture fx = build_fixture();
    const Tokenizer tok = make_tokenizer(s, fx);
    const token_id id_he = fx.ids.at("he");
    const token_id id_hell = fx.ids.at("hell");
    const token_id id_ll = fx.ids.at("ll");
    const token_id id_the = fx.ids.at(" the");
    const token_id id_contraction = fx.ids.at("'s");
    const token_id id_123 = fx.ids.at("123");
    const token_id id_im_start = fx.ids.at("<|im_start|>");
    const token_id id_im_end = fx.ids.at("<|im_end|>");
    const token_id id_endoftext = fx.ids.at("<|endoftext|>");
    const token_id id_byte_a = fx.ids.at("<0x41>");
    const token_id id_byte_0 = fx.ids.at("<0x00>");

    // --- Round trips ---------------------------------------------------------
    {
        const char* sec = "roundtrip";
        roundtrip(sec, tok, "Hello, world!");
        roundtrip(sec, tok, "hello");
        roundtrip(sec, tok, "The quick brown fox jumps over the lazy dog 0123456789.");
        roundtrip(sec, tok, "  leading and  trailing  \n");
        roundtrip(sec, tok, "tabs\tand\nnewlines\r\nmixed");
        // Accented Latin-1, CJK and emoji (UTF-8 literals).
        roundtrip(sec, tok, "caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80 fin");
        roundtrip(sec, tok, "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4");
        // Every byte value 0..255 as raw input.
        std::string all_bytes;
        for (int b = 0; b < 256; ++b) all_bytes.push_back(static_cast<char>(b));
        roundtrip(sec, tok, all_bytes);
        // Invalid UTF-8 sequences round-trip byte-identically, no crash.
        const std::string invalid("\xFF\xFE\x80" "abc" "\xC3" "(\xE4\xB8\xFF" "tail");
        roundtrip(sec, tok, invalid);
        const std::string lone_lead("\xC3", 1);
        roundtrip(sec, tok, lone_lead);
        std::printf("PASS: round trips (ascii, unicode, all-bytes, invalid utf-8)\n");
    }

    // --- Deterministic merges and exact ids ----------------------------------
    {
        const char* sec = "merges";
        CHECK(sec, encode_or_die(sec, tok, "hell") == std::vector<token_id>{id_hell});
        CHECK(sec, encode_or_die(sec, tok, "hello") ==
                       (std::vector<token_id>{id_hell, static_cast<token_id>('o')}));
        CHECK(sec, encode_or_die(sec, tok, "ll") == std::vector<token_id>{id_ll});
        CHECK(sec, encode_or_die(sec, tok, "he") == std::vector<token_id>{id_he});
        // Rank pin: "hell" must not stop at "he"+"ll".
        CHECK(sec, encode_or_die(sec, tok, "hell") !=
                       (std::vector<token_id>{id_he, id_ll}));
        std::printf("PASS: deterministic merge ranks\n");
    }

    // --- Pretokenizer pins ----------------------------------------------------
    {
        const char* sec = "pretok";
        // Numbers split into 1-3 digit chunks: "1234" -> "123","4", so the
        // "1234" merged token (present in vocab) must NOT be produced.
        CHECK(sec, encode_or_die(sec, tok, "1234") ==
                       (std::vector<token_id>{id_123, static_cast<token_id>('4')}));
        CHECK(sec, encode_or_die(sec, tok, "12345") ==
                       (std::vector<token_id>{id_123, static_cast<token_id>('4'),
                                              static_cast<token_id>('5')}));
        CHECK(sec, encode_or_die(sec, tok, "123") == std::vector<token_id>{id_123});
        // Whitespace attachment: a single space joins the following word...
        CHECK(sec, encode_or_die(sec, tok, " the") == std::vector<token_id>{id_the});
        CHECK(sec, encode_or_die(sec, tok, "the") ==
                       (std::vector<token_id>{static_cast<token_id>('t'), id_he}));
        // ...but with two spaces only the last attaches.
        CHECK(sec, encode_or_die(sec, tok, "  the") ==
                       (std::vector<token_id>{static_cast<token_id>(' '), id_the}));
        // Contraction kept separate: "it's" -> "it" + "'s". (Without the
        // split, the lower-rank "t'" merge would fire first.)
        CHECK(sec, encode_or_die(sec, tok, "it's") ==
                       (std::vector<token_id>{static_cast<token_id>('i'),
                                              static_cast<token_id>('t'), id_contraction}));
        roundtrip(sec, tok, "IT'S we're they've");
        std::printf("PASS: pretokenizer (numbers, whitespace, contractions)\n");
    }

    // --- Special tokens --------------------------------------------------------
    {
        const char* sec = "specials";
        const std::string text = "hi<|im_start|>there<|im_end|>!";
        const auto ids = encode_or_die(sec, tok, text);
        bool saw_start = false;
        bool saw_end = false;
        for (token_id id : ids) {
            saw_start = saw_start || id == id_im_start;
            saw_end = saw_end || id == id_im_end;
        }
        CHECK(sec, saw_start && saw_end);
        CHECK(sec, decode_or_die(sec, tok, ids) == text);
        CHECK(sec, decode_or_die(sec, tok, ids, true) == "hithere!");
        // Special recognised even without add_special, and never merged
        // with neighbours.
        CHECK(sec, encode_or_die(sec, tok, "<|im_end|>") == std::vector<token_id>{id_im_end});
        std::printf("PASS: special tokens mid-text\n");
    }

    // --- Empty / BOS -----------------------------------------------------------
    {
        const char* sec = "empty";
        CHECK(sec, encode_or_die(sec, tok, "").empty());
        CHECK(sec, encode_or_die(sec, tok, "", true) ==
                       std::vector<token_id>{id_endoftext});
        const auto with_bos = encode_or_die(sec, tok, "hi", true);
        CHECK(sec, !with_bos.empty() && with_bos.front() == id_endoftext);
        CHECK(sec, decode_or_die(sec, tok, std::span<const token_id>{}).empty());
        std::printf("PASS: empty text and BOS handling\n");
    }

    // --- Decode errors, byte tokens, EOG ---------------------------------------
    {
        const char* sec = "decode";
        const token_id bad_id_arr[] = {static_cast<token_id>(99999)};
        auto bad = tok.decode(bad_id_arr);
        CHECK(sec, !bad && bad.status().code == StatusCode::InvalidArgument);
        const token_id arr_a[] = {id_byte_a};
        CHECK(sec, decode_or_die(sec, tok, arr_a) == "A");
        const token_id arr_0[] = {id_byte_0};
        const std::string nul = decode_or_die(sec, tok, arr_0);
        CHECK(sec, nul.size() == 1 && nul[0] == '\0');

        CHECK(sec, tok.is_eog(id_im_end));
        CHECK(sec, tok.is_eog(id_endoftext));
        CHECK(sec, !tok.is_eog(id_im_start));
        CHECK(sec, !tok.is_eog(static_cast<token_id>('a')));
        CHECK(sec, !tok.is_eog(static_cast<token_id>(99999)));
        std::printf("PASS: decode errors, byte tokens, is_eog\n");
    }

    // --- Chat template -----------------------------------------------------------
    {
        const char* sec = "chat";
        auto rendered = tok.apply_chat_template("Hello there");
        CHECK(sec, rendered);
        const std::string expected =
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nHello there<|im_end|>\n"
            "<|im_start|>assistant\n";
        CHECK(sec, *rendered == expected);
        auto no_system = tok.apply_chat_template("", "Hi");
        CHECK(sec, no_system);
        CHECK(sec, *no_system ==
                       "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
        CHECK(sec, tok.chat_template() == fx.vocab.chat_template);

        // Vocab without the ChatML specials -> Unsupported.
        Vocab bare;
        bare.tokens = {"a", "b"};
        auto bare_tok = Tokenizer::from_vocab(bare);
        CHECK(sec, bare_tok);
        auto bad = bare_tok->apply_chat_template("hi");
        CHECK(sec, !bad && bad.status().code == StatusCode::Unsupported);
        std::printf("PASS: chat template rendering\n");
    }

    // --- Validation and <unk> fallback -------------------------------------------
    {
        const char* sec = "validation";
        {
            Vocab v = fx.vocab;
            v.tokens.clear();
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        {
            Vocab v = fx.vocab;
            v.tokens.push_back(v.tokens.front());  // duplicate
            v.token_types.push_back(0);
            v.scores.push_back(0.0f);
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        {
            Vocab v = fx.vocab;
            v.merges.push_back("nospacehere");
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        {
            Vocab v = fx.vocab;
            v.merges.push_back("a b c");  // two spaces
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        {
            Vocab v = fx.vocab;
            v.scores.pop_back();
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        {
            Vocab v = fx.vocab;
            v.bos_token = static_cast<token_id>(v.tokens.size() + 5);
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, !r && r.status().code == StatusCode::InvalidArgument);
        }
        // <unk> fallback: symbol 'c' absent from the tiny vocab.
        {
            Vocab v;
            v.tokens = {"a", "b", "<unk>"};
            v.token_types = {0, 0, 1};
            auto r = Tokenizer::from_vocab(v);
            CHECK(sec, r);
            CHECK(sec, encode_or_die(sec, *r, "c") == std::vector<token_id>{2});
            CHECK(sec, encode_or_die(sec, *r, "ab") ==
                           (std::vector<token_id>{0, 1}));
            // Without an <unk> token the same encode is Unsupported.
            Vocab v2;
            v2.tokens = {"a", "b"};
            auto r2 = Tokenizer::from_vocab(v2);
            CHECK(sec, r2);
            auto enc = r2->encode("c");
            CHECK(sec, !enc && enc.status().code == StatusCode::Unsupported);
        }
        std::printf("PASS: vocab validation and unk fallback\n");
    }

    // --- GGUF loader -----------------------------------------------------------
    {
        const char* sec = "gguf";
        const auto path3 = root / "tokenizer_v3.gguf";
        CHECK(sec, write_file(path3, build_gguf(fx.vocab, 3, true)));
        auto loaded = Tokenizer::load_gguf(path3);
        CHECK(sec, loaded);
        CHECK(sec, loaded->vocab().tokens == fx.vocab.tokens);
        CHECK(sec, loaded->vocab().merges == fx.vocab.merges);
        CHECK(sec, loaded->vocab().token_types == fx.vocab.token_types);
        CHECK(sec, loaded->vocab().scores.size() == fx.vocab.scores.size());
        CHECK(sec, loaded->vocab().bos_token == fx.vocab.bos_token);
        CHECK(sec, loaded->vocab().eos_token == fx.vocab.eos_token);
        CHECK(sec, loaded->vocab().chat_template == fx.vocab.chat_template);
        CHECK(sec, encode_or_die(sec, *loaded, "hell") == std::vector<token_id>{id_hell});
        roundtrip(sec, *loaded, "round trip via gguf");

        // Version 2 header (u32 counts).
        const auto path2 = root / "tokenizer_v2.gguf";
        CHECK(sec, write_file(path2, build_gguf(fx.vocab, 2, false)));
        auto loaded2 = Tokenizer::load_gguf(path2);
        CHECK(sec, loaded2);
        CHECK(sec, loaded2->vocab().tokens == fx.vocab.tokens);

        // Bad magic.
        const auto bad_magic = root / "bad_magic.gguf";
        CHECK(sec, write_file(bad_magic, {'N', 'O', 'P', 'E', 3, 0, 0, 0}));
        auto r_bad = Tokenizer::load_gguf(bad_magic);
        CHECK(sec, !r_bad && r_bad.status().code == StatusCode::InvalidArgument);

        // Truncated (valid prefix, cut mid-array).
        std::vector<unsigned char> full = build_gguf(fx.vocab, 3, false);
        full.resize(full.size() / 2);
        const auto trunc_path = root / "truncated.gguf";
        CHECK(sec, write_file(trunc_path, full));
        auto r_trunc = Tokenizer::load_gguf(trunc_path);
        CHECK(sec, !r_trunc && r_trunc.status().code == StatusCode::InvalidArgument);

        // Unsupported version.
        std::vector<unsigned char> v9 = {'G', 'G', 'U', 'F'};
        put_u32(v9, 9);
        put_u64(v9, 0);
        put_u64(v9, 0);
        const auto v9_path = root / "v9.gguf";
        CHECK(sec, write_file(v9_path, v9));
        auto r_v9 = Tokenizer::load_gguf(v9_path);
        CHECK(sec, !r_v9 && r_v9.status().code == StatusCode::Unsupported);

        // Missing file.
        auto r_missing = Tokenizer::load_gguf(root / "does_not_exist.gguf");
        CHECK(sec, !r_missing && r_missing.status().code == StatusCode::NotFound);
        std::printf("PASS: gguf loader (v3, v2, bad magic, truncated, missing)\n");
    }

    // --- load(Manifest) ----------------------------------------------------------
    {
        const char* sec = "load_manifest";
        // A default Manifest has no bundle paths, so load() falls back to
        // "tokenizer.gguf" relative to the working directory.
        const std::filesystem::path old_cwd = std::filesystem::current_path(ec);
        CHECK(sec, !ec);
        std::filesystem::create_directories(root / "bundle");
        CHECK(sec, write_file(root / "bundle" / "tokenizer.gguf",
                              build_gguf(fx.vocab, 3, false)));
        std::filesystem::current_path(root / "bundle", ec);
        CHECK(sec, !ec);
        m1engine::Manifest manifest;
        auto loaded = Tokenizer::load(manifest);
        std::filesystem::current_path(old_cwd, ec);
        CHECK(sec, loaded);
        CHECK(sec, encode_or_die(sec, *loaded, "hell") == std::vector<token_id>{id_hell});

        // Missing in an empty directory -> NotFound.
        std::filesystem::create_directories(root / "empty_bundle");
        std::filesystem::current_path(root / "empty_bundle", ec);
        auto missing = Tokenizer::load(manifest);
        std::filesystem::current_path(old_cwd, ec);
        CHECK(sec, !missing && missing.status().code == StatusCode::NotFound);
        std::printf("PASS: load(Manifest) found and missing\n");
    }

    std::filesystem::remove_all(root, ec);
    std::printf("PASS: all tokenizer tests\n");
    return 0;
}
