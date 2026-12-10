#include "m1engine/sample/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <utility>

namespace m1engine {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

// Softmax in float with max subtraction. Non-finite entries get
// probability 0; if every entry is +inf (reachable only through
// overflow of a finite logit, e.g. a penalty division) probability is
// shared evenly among the +inf entries. expf is float precision:
// its last-ulp results may differ between libms, so seeded draws are
// bit-reproducible given identical logits on the same platform/libm,
// while the RNG stream itself is bit-exact everywhere.
std::vector<float> softmax(std::span<const float> logits) {
    std::vector<float> probs(logits.size(), 0.0f);
    float max_logit = kNegInf;
    std::size_t pos_inf_count = 0;
    for (float logit : logits) {
        if (std::isinf(logit) && logit > 0.0f) {
            ++pos_inf_count;
        } else if (std::isfinite(logit) && logit > max_logit) {
            max_logit = logit;
        }
    }
    if (pos_inf_count > 0) {
        const float p = 1.0f / static_cast<float>(pos_inf_count);
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (std::isinf(logits[i]) && logits[i] > 0.0f) {
                probs[i] = p;
            }
        }
        return probs;
    }
    if (!std::isfinite(max_logit)) {
        return probs;  // no finite entry: all probabilities stay 0
    }
    float sum = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            probs[i] = std::exp(logits[i] - max_logit);
            sum += probs[i];
        }
    }
    if (sum > 0.0f) {
        for (float& p : probs) {
            p /= sum;
        }
    }
    return probs;
}

bool has_finite(std::span<const float> logits) {
    return std::any_of(logits.begin(), logits.end(),
                       [](float v) { return std::isfinite(v); });
}

std::vector<LogprobEntry> build_logprobs(std::span<const float> probs) {
    std::vector<LogprobEntry> entries;
    entries.reserve(probs.size());
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            entries.push_back(LogprobEntry{static_cast<token_id>(i),
                                           std::log(probs[i])});
        }
    }
    std::sort(entries.begin(), entries.end(),
              [](const LogprobEntry& a, const LogprobEntry& b) {
                  if (a.logprob != b.logprob) {
                      return a.logprob > b.logprob;
                  }
                  return a.token < b.token;
              });
    return entries;
}

Result<token_id> invalid_argument(const char* message) {
    return Result<token_id>::error(StatusCode::InvalidArgument, message);
}

}  // namespace

std::uint64_t Rng::next_u64() {
    // splitmix64: counter advance by the golden-ratio constant, then
    // the Stafford variant-13 xor-shift/multiply mixer. All-integer
    // arithmetic, so identical on every platform.
    state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::uint32_t Rng::next_u32() {
    return static_cast<std::uint32_t>(next_u64() >> 32);
}

float Rng::next_float() {
    // Top 24 bits of next_u32(), scaled by 2^-24: exact in float.
    return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
}

void apply_penalties(std::span<float> logits,
                     std::span<const token_id> previous,
                     const SamplingParams& params) {
    const float penalty = params.repeat_penalty;
    if (penalty == 1.0f || params.repeat_last_n <= 0 || previous.empty()) {
        return;
    }
    const std::size_t window =
        std::min<std::size_t>(static_cast<std::size_t>(params.repeat_last_n),
                              previous.size());
    const std::span<const token_id> tail = previous.subspan(previous.size() - window);
    // Penalize each distinct token in the window exactly once.
    std::unordered_set<token_id> seen;
    seen.reserve(window);
    for (token_id id : tail) {
        if (id >= logits.size() || !seen.insert(id).second) {
            continue;
        }
        float& logit = logits[id];
        if (std::isnan(logit)) {
            continue;
        }
        if (logit > 0.0f) {
            logit /= penalty;
        } else {
            logit *= penalty;
        }
    }
}

void top_k_filter(std::span<float> logits, std::int32_t k) {
    if (k <= 0 || static_cast<std::size_t>(k) >= logits.size()) {
        return;
    }
    std::vector<float> finite_values;
    finite_values.reserve(logits.size());
    for (float logit : logits) {
        if (std::isfinite(logit)) {
            finite_values.push_back(logit);
        }
    }
    if (finite_values.empty()) {
        return;
    }
    float threshold = kNegInf;
    if (finite_values.size() > static_cast<std::size_t>(k)) {
        const std::size_t kk = static_cast<std::size_t>(k);
        std::nth_element(finite_values.begin(),
                         finite_values.begin() + static_cast<std::ptrdiff_t>(kk - 1),
                         finite_values.end(), std::greater<float>());
        threshold = finite_values[kk - 1];
    }
    for (float& logit : logits) {
        if (!std::isfinite(logit) || logit < threshold) {
            logit = kNegInf;
        }
    }
}

void top_p_filter(std::span<float> logits, float p) {
    if (!(p > 0.0f && p < 1.0f)) {
        return;  // >= 1, <= 0, or NaN: disabled
    }
    if (!has_finite(logits)) {
        return;
    }
    for (float& logit : logits) {
        if (!std::isfinite(logit)) {
            logit = kNegInf;
        }
    }
    const std::vector<float> probs = softmax(logits);
    std::vector<std::size_t> order(probs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&probs](std::size_t a, std::size_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    });
    std::vector<char> keep(probs.size(), 0);
    double cumulative = 0.0;
    for (std::size_t idx : order) {
        if (probs[idx] <= 0.0f) {
            break;
        }
        keep[idx] = 1;
        cumulative += static_cast<double>(probs[idx]);
        if (cumulative >= static_cast<double>(p)) {
            break;
        }
    }
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!keep[i]) {
            logits[i] = kNegInf;
        }
    }
}

Result<token_id> sample(std::span<const float> logits,
                        const SamplingParams& params,
                        std::span<const token_id> previous,
                        Rng& rng,
                        std::vector<LogprobEntry>* logprobs_out) {
    if (logprobs_out != nullptr) {
        logprobs_out->clear();
    }
    if (logits.empty()) {
        return invalid_argument("empty logits");
    }
    if (!(params.temperature >= 0.0f)) {
        return invalid_argument("temperature must be >= 0");
    }

    std::vector<float> work(logits.begin(), logits.end());
    // Sanitize: NaN and +/-inf originals are excluded (-inf-equivalent).
    for (float& logit : work) {
        if (!std::isfinite(logit)) {
            logit = kNegInf;
        }
    }

    apply_penalties(work, previous, params);
    // A +inf here can only come from finite-logit overflow in the
    // penalty arithmetic; clamp it to a dominant finite value so the
    // filters below treat it as the largest logit rather than as a
    // non-finite exclusion.
    for (float& logit : work) {
        if (std::isinf(logit) && logit > 0.0f) {
            logit = std::numeric_limits<float>::max();
        }
    }
    const bool has_usable =
        std::any_of(work.begin(), work.end(), [](float v) {
            return std::isfinite(v) || (std::isinf(v) && v > 0.0f);
        });
    if (!has_usable) {
        return invalid_argument("no finite logits");
    }

    if (params.temperature == 0.0f) {
        std::size_t best = 0;
        float best_value = kNegInf;
        bool have_best = false;
        for (std::size_t i = 0; i < work.size(); ++i) {
            if (std::isnan(work[i])) {
                continue;
            }
            if (!have_best || work[i] > best_value) {
                best = i;
                best_value = work[i];
                have_best = true;
            }
        }
        if (logprobs_out != nullptr) {
            *logprobs_out = build_logprobs(softmax(work));
        }
        return Result<token_id>::ok(static_cast<token_id>(best));
    }

    const float inv_temperature = 1.0f / params.temperature;
    for (float& logit : work) {
        if (std::isfinite(logit)) {
            logit *= inv_temperature;
            if (std::isinf(logit) && logit > 0.0f) {
                // Scaling overflow of a finite logit: clamp so the
                // filters below see a (dominant) finite value.
                logit = std::numeric_limits<float>::max();
            }
        }
    }

    top_k_filter(work, params.top_k);
    top_p_filter(work, params.top_p);

    if (!has_finite(work)) {
        return invalid_argument("no finite logits");
    }

    const std::vector<float> probs = softmax(work);
    const double draw = static_cast<double>(rng.next_float());
    token_id last_kept = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            last_kept = static_cast<token_id>(i);
        }
    }
    token_id chosen = last_kept;
    double cumulative = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] <= 0.0f) {
            continue;
        }
        cumulative += static_cast<double>(probs[i]);
        if (cumulative > draw) {
            chosen = static_cast<token_id>(i);
            break;
        }
    }

    if (logprobs_out != nullptr) {
        *logprobs_out = build_logprobs(probs);
    }
    return Result<token_id>::ok(chosen);
}

Sampler::Sampler(SamplingParams params) : params_(params), rng_(params.seed) {}

Result<token_id> Sampler::sample(std::span<const float> logits,
                                 std::span<const token_id> previous) {
    last_logprobs_.clear();
    std::vector<LogprobEntry>* out =
        params_.want_logprobs ? &last_logprobs_ : nullptr;
    return m1engine::sample(logits, params_, previous, rng_, out);
}

void Sampler::reseed(std::uint64_t seed) {
    params_.seed = seed;
    rng_.reseed(seed);
}

}  // namespace m1engine
