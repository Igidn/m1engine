#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/io/manifest.hpp"

namespace m1engine {

// ---------------------------------------------------------------------------
// Byte-level BPE tokenizer for Qwen-family GGUF vocabularies.
//
// Vocabulary data lives in GGUF metadata (tokenizer.ggml.tokens / .scores /
// .merges / .token_type / .bos_token_id / .eos_token_id and
// tokenizer.chat_template), not in the bundle manifest. Token strings use
// the GPT-2 byte-level alphabet: each raw byte is mapped to a Unicode
// codepoint (printable bytes map to themselves; the remaining bytes map to
// U+0100 + sequential offset), UTF-8 encoded inside the token string.
//
// Decisions (pinned by tests):
//  * Control tokens (token_type == 2) are recognised in raw input *always*
//    during encode(), by longest match, before pretokenization; they are
//    emitted as single tokens and never split or merged. add_special only
//    controls prepending the BOS token (when the vocab has one).
//  * Pretokenization follows the Qwen2/GPT-4-style pattern:
//      contractions ('s/'t/'re/'ve/'m/'ll/'d, case-insensitive), then
//      [^\r\n\p{L}\p{N}]?\p{L}+ (optional single prefix char then letters --
//      this is how a single space attaches to a following word), then
//      \p{N}{1,3} (digits in chunks of at most three), then
//      " "?[^\s\p{L}\p{N}]+[\r\n]* (punctuation/symbol runs, an optional
//      leading space, trailing CRLF absorbed), then whitespace runs
//      (\s*[\r\n]+ up to the last CRLF, then all-but-last space so the last
//      space attaches to the following word, trailing whitespace alone).
//  * Codepoint classification is a documented approximation, not full
//    Unicode data: letters cover ASCII, Latin-1 letters, Latin Extended,
//    Greek, Cyrillic, Hebrew, Arabic, CJK/Hangul/Kana ranges; numbers
//    cover ASCII digits and a few common digit blocks; whitespace covers
//    ASCII whitespace plus common Unicode spaces. Characters outside these
//    ranges fall into the punctuation/other class. This is exact for
//    ASCII/Latin-1/CJK fixture text and approximate elsewhere.
//  * Invalid UTF-8 never crashes encode(): each invalid byte is treated as
//    a single "other" codepoint unit, and BPE still operates byte by byte,
//    so decode(encode(x)) == x byte-identically for arbitrary bytes.
//  * A final BPE symbol with no token id falls back to the first
//    token_type==1 (<unk>) token when one exists; otherwise encode()
//    returns Unsupported.
//  * Duplicate token strings in a Vocab are an InvalidArgument; duplicate
//    merge pairs are first-rank-wins.
//  * is_eog(): true iff the id is the vocab eos_token, or its token string
//    is "<|im_end|>" or "<|endoftext|>".
//  * apply_chat_template(): full Jinja rendering is out of scope. The
//    common Qwen ChatML form is rendered directly (the stored template is
//    exposed via chat_template() but not executed), whether or not a
//    template string is present. "<|im_start|>"/"<|im_end|>" must exist in
//    the vocab, else Unsupported.
//  * decode(skip_special=true) drops token_type==2 tokens. Byte tokens
//    (token_type==6, "<0xXX>") decode to the single byte. Other tokens
//    decode through the byte-alphabet inverse; codepoints outside the
//    alphabet are re-encoded as UTF-8, and control tokens decode to their
//    literal string when not skipped.
// ---------------------------------------------------------------------------

struct Vocab {
    std::vector<std::string> tokens;         // GGUF token strings (byte-level alphabet encoded)
    std::vector<float> scores;               // may be empty
    std::vector<std::string> merges;         // "A B" pairs in rank order
    std::vector<std::int32_t> token_types;   // GGUF llama vocab types (0 normal, 1 unknown, 2 control, 3 user_defined, 6 byte); may be empty
    std::string chat_template;               // may be empty
    std::optional<token_id> bos_token;
    std::optional<token_id> eos_token;
};

class Tokenizer {
public:
    Tokenizer() = default;

    // Validates `vocab` (non-empty token list and no empty token strings;
    // scores/token_types empty or
    // token-sized; every merge is exactly "left right" with exactly one
    // U+0020 separator and non-empty sides -- byte-alphabet symbols never
    // contain a literal space, so exactly-one-space is correct; no
    // duplicate token strings; bos/eos in range) and builds the lookup
    // tables. Violations are InvalidArgument.
    [[nodiscard]] static Result<Tokenizer> from_vocab(Vocab vocab);

    // Searches the bundle directory (parent of paths().core_resident) for
    // "tokenizer.gguf". The bundle manifest carries no token data.
    // Missing file is NotFound.
    [[nodiscard]] static Result<Tokenizer> load(const Manifest& manifest);

    // Parses GGUF metadata only (header + metadata KV table; tensor
    // payloads are never read). Supports GGUF versions 2 and 3 (both store
    // tensor_count/metadata_kv_count as u64), little-endian only. Missing file is NotFound; bad
    // magic/version/truncation/oversized strings are InvalidArgument;
    // a big-endian (reversed-magic) file is Unsupported.
    [[nodiscard]] static Result<Tokenizer> load_gguf(const std::filesystem::path& path);

    // Encodes text. Control tokens present in the text are always
    // recognised (longest match); add_special additionally prepends BOS
    // when the vocab defines one. Empty text yields an empty result (or
    // BOS alone when add_special). Arbitrary bytes (including invalid
    // UTF-8) round-trip through decode().
    [[nodiscard]] Result<std::vector<token_id>> encode(std::string_view text,
                                                       bool add_special = false) const;

    // Decodes ids by concatenating token byte decodings. skip_special
    // drops token_type==2 tokens. An id >= vocab size is
    // InvalidArgument. The result may contain invalid UTF-8 when ids form
    // partial sequences; bytes are returned as-is.
    [[nodiscard]] Result<std::string> decode(std::span<const token_id> ids,
                                             bool skip_special = false) const;

    // True iff id is the vocab eos token, or its token string is
    // "<|im_end|>" or "<|endoftext|>". Out-of-range ids return false.
    [[nodiscard]] bool is_eog(token_id id) const;

    [[nodiscard]] const Vocab& vocab() const noexcept { return vocab_; }
    [[nodiscard]] std::string_view chat_template() const noexcept {
        return vocab_.chat_template;
    }

    // Renders the Qwen ChatML prompt with a default system prompt:
    //   <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    //   <|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n
    // (actual newlines, no trailing space). Unsupported when <|im_start|>
    // or <|im_end|> is absent from the vocab.
    [[nodiscard]] Result<std::string> apply_chat_template(std::string_view user_prompt) const;

    // Same rendering with an explicit system prompt; an empty system
    // prompt omits the system block entirely.
    [[nodiscard]] Result<std::string> apply_chat_template(std::string_view system_prompt,
                                                          std::string_view user_prompt) const;

private:
    struct MergePair {
        std::string left;
        std::string right;
        bool operator==(const MergePair&) const = default;
    };
    struct MergePairHash {
        [[nodiscard]] std::size_t operator()(const MergePair& p) const noexcept {
            const std::size_t h1 = std::hash<std::string>{}(p.left);
            const std::size_t h2 = std::hash<std::string>{}(p.right);
            return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
        }
    };

    Vocab vocab_;
    std::unordered_map<std::string, token_id> token_to_id_;
    std::unordered_map<MergePair, std::uint32_t, MergePairHash> merge_ranks_;
    // (token string, id) for token_type==2 tokens, longest string first.
    std::vector<std::pair<std::string, token_id>> specials_;
    std::optional<token_id> unk_token_;
    std::optional<token_id> im_end_token_;
    std::optional<token_id> endoftext_token_;
};

}  // namespace m1engine
