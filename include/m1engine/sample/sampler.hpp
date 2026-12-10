#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"

namespace m1engine {

// Sampling controls. Defaults reproduce plain temperature-1.0 sampling
// with no filtering or penalty.
struct SamplingParams {
    // Sampling temperature. 0 means greedy argmax (see sample()).
    // A negative temperature (or NaN) is an InvalidArgument at sample
    // time; it is not validated when the struct is merely stored.
    float temperature = 1.0f;
    // Keep only the top-k tokens. <= 0 disables the filter.
    std::int32_t top_k = 0;
    // Nucleus threshold. >= 1 disables the filter; <= 0 (or NaN) also
    // disables it, so a zero top_p is a no-op rather than "keep none".
    float top_p = 1.0f;
    // Llama-style repetition penalty. 1.0 is a no-op. Values other
    // than 1.0 are applied literally by apply_penalties(); the value
    // is expected to be positive.
    float repeat_penalty = 1.0f;
    // Penalty window: only the last repeat_last_n previous tokens are
    // penalized. <= 0 disables penalty application entirely.
    std::int32_t repeat_last_n = 64;
    // Seed used by Sampler at construction / reseed().
    std::uint64_t seed = 0;
    // Sampler keeps logprobs from its most recent sample() call when
    // true; when false, Sampler::last_logprobs() stays empty.
    bool want_logprobs = false;
};

struct LogprobEntry {
    token_id token = 0;
    float logprob = 0.0f;
};

// Deterministic, platform-independent PRNG.
//
// A custom splitmix64 generator is used instead of <random> because
// std::uniform_real_distribution (and friends) are implementation-
// defined: the same seed can yield different streams on different
// standard libraries. splitmix64 is counter-based and fully specified
// in integer arithmetic -- the state advances by the golden-ratio
// constant 0x9e3779b97f4a7c15 and the output passes through the
// Stafford variant-13 bit mixer -- so the sequence is bit-identical
// on every platform and compiler.
class Rng {
public:
    explicit Rng(std::uint64_t seed = 0) : state_(seed) {}

    // Next 64-bit splitmix64 output.
    std::uint64_t next_u64();
    // High 32 bits of next_u64() (advances the state once).
    std::uint32_t next_u32();
    // Uniform float in [0, 1) from the top 24 bits of next_u32():
    // (next_u32() >> 8) * 2^-24. Every significand value this can
    // produce is exactly representable in float.
    float next_float();
    void reseed(std::uint64_t seed) { state_ = seed; }

private:
    std::uint64_t state_ = 0;
};

// Apply the repetition penalty in place on a caller-owned working copy:
//
//   logit > 0:  logit /= penalty
//   logit <= 0: logit *= penalty
//
// Applied once per distinct token in the last repeat_last_n entries of
// previous (duplicates in the window are penalized once). No-op when
// repeat_penalty == 1.0, repeat_last_n <= 0, or previous is empty;
// a no-op leaves the buffer bit-identical. Token ids at or beyond
// logits.size() are skipped. NaN logits are left unchanged;
// -inf / +inf propagate through the arithmetic above.
void apply_penalties(std::span<float> logits,
                     std::span<const token_id> previous,
                     const SamplingParams& params);

// Keep only entries at or above the k-th largest finite logit; all
// other entries become -inf. No-op when k <= 0 or k >= logits.size().
//
// Ties at the threshold are all kept (value-threshold semantics), so
// the kept set may exceed k when values tie. This trades llama.cpp's
// exact-k index tie-break for simpler, value-only determinism; the
// kept set depends only on the logit values, never on their order.
// Non-finite entries (NaN, +/-inf) are treated as -inf-equivalent
// (excluded) whenever at least one finite entry exists; if no finite
// entry exists the filter is a no-op.
void top_k_filter(std::span<float> logits, std::int32_t k);

// Nucleus (top-p) filter. No-op when p is outside (0, 1) -- that
// covers p >= 1 (disabled), p <= 0 (disabled), and NaN.
//
// Otherwise: softmax over the current logits, indices ordered by
// (probability descending, index ascending), and the smallest prefix
// whose cumulative probability reaches >= p is kept (the element
// that crosses p is included); every other entry becomes -inf.
// Non-finite logits are -inf-equivalent (probability 0, excluded)
// whenever at least one finite entry exists; if none exists the
// filter is a no-op.
void top_p_filter(std::span<float> logits, float p);

// Sample one token from `logits`. The caller's logits are never
// mutated; all filtering happens on an internal working copy.
//
// Pipeline:
//   1. Validate: empty logits, or temperature < 0 / NaN, yields
//      InvalidArgument. NaN logits are treated as -inf (excluded);
//      +inf and -inf original entries are likewise excluded, so a
//      distribution with no finite entry after sanitization yields
//      InvalidArgument ("no finite logits").
//   2. apply_penalties() over `previous`.
//   3. temperature == 0: greedy argmax of the penalized logits,
//      lowest index on ties. Penalties DO apply before the argmax
//      (a penalty can change the greedy choice). top-k / top-p and
//      the RNG are untouched, so the RNG stream does not advance.
//      If logprobs are requested they describe the unscaled
//      (temperature-1) softmax of the penalized logits.
//   4. temperature > 0: scale logits by 1/temperature, apply
//      top_k_filter(), then top_p_filter(), softmax, and draw
//      r = rng.next_float(). Tokens are scanned in index order
//      accumulating probability; the token is the smallest index
//      whose cumulative probability exceeds r, falling back to the
//      last kept token if rounding leaves the total at or below r.
//      Exactly one RNG draw is consumed for any temperature > 0,
//      even for a single-token vocabulary.
//
// If `logprobs_out` is non-null it is cleared first, then filled
// (regardless of params.want_logprobs; that flag only gates
// Sampler's storage) with entries for kept tokens only
// (probability > 0 after filtering), sorted by logprob descending,
// then token ascending. logprob is the natural log of the token's
// softmax probability over the kept set. On error it stays empty.
Result<token_id> sample(std::span<const float> logits,
                        const SamplingParams& params,
                        std::span<const token_id> previous,
                        Rng& rng,
                        std::vector<LogprobEntry>* logprobs_out = nullptr);

// Stateful convenience wrapper owning its Rng, seeded from
// params.seed at construction. set_params() replaces the parameters
// without touching the RNG stream; reseed() restarts the stream and
// records the new seed in params().seed.
class Sampler {
public:
    explicit Sampler(SamplingParams params = {});

    Result<token_id> sample(std::span<const float> logits,
                            std::span<const token_id> previous = {});

    // Logprobs of the most recent sample() call when the params in
    // effect for that call had want_logprobs set; empty otherwise.
    // Cleared at the start of every sample() call.
    const std::vector<LogprobEntry>& last_logprobs() const {
        return last_logprobs_;
    }

    const SamplingParams& params() const { return params_; }
    void set_params(SamplingParams params) { params_ = params; }
    void reseed(std::uint64_t seed);

private:
    SamplingParams params_;
    Rng rng_;
    std::vector<LogprobEntry> last_logprobs_;
};

}  // namespace m1engine
