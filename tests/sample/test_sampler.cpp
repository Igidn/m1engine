#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/sample/sampler.hpp"

namespace {

using m1engine::Rng;
using m1engine::token_id;

int g_failures = 0;

void check(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        ++g_failures;
        std::cerr << file << ':' << line << ": CHECK failed: " << expr << '\n';
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

bool near(float a, float b, float eps) { return std::fabs(a - b) <= eps; }

float inf() { return std::numeric_limits<float>::infinity(); }
float nan_value() { return std::numeric_limits<float>::quiet_NaN(); }

void test_rng_golden() {
    // Golden values for splitmix64 (see Rng docs): the first five
    // next_u64() outputs for seeds 0 and 42.
    const std::array<std::uint64_t, 5> expected_seed0 = {
        0xe220a8397b1dcdafULL, 0x6e789e6aa1b965f4ULL, 0x6c45d188009454fULL,
        0xf88bb8a8724c81ecULL, 0x1b39896a51a8749bULL};
    const std::array<std::uint64_t, 5> expected_seed42 = {
        0xbdd732262feb6e95ULL, 0x28efe333b266f103ULL, 0x47526757130f9f52ULL,
        0x581ce1ff0e4ae394ULL, 0x9bc585a244823f2ULL};

    Rng rng0(0);
    for (std::uint64_t expected : expected_seed0) {
        CHECK(rng0.next_u64() == expected);
    }
    Rng rng42(42);
    for (std::uint64_t expected : expected_seed42) {
        CHECK(rng42.next_u64() == expected);
    }

    // next_u32() is the high 32 bits of the same next_u64() stream.
    Rng rng32(0);
    CHECK(rng32.next_u32() == 0xe220a839U);
    CHECK(rng32.next_u32() == 0x6e789e6aU);

    // next_float() stays in [0, 1).
    Rng rngf(12345);
    for (int i = 0; i < 10000; ++i) {
        const float f = rngf.next_float();
        CHECK(f >= 0.0f && f < 1.0f);
    }

    // reseed() reproduces the sequence exactly.
    Rng rngr(7);
    std::array<float, 8> first{};
    for (float& f : first) {
        f = rngr.next_float();
    }
    rngr.reseed(7);
    for (float expected : first) {
        CHECK(rngr.next_float() == expected);
    }
    rngr.reseed(42);
    Rng fresh42(42);
    for (int i = 0; i < 8; ++i) {
        CHECK(rngr.next_float() == fresh42.next_float());
    }
}

std::vector<m1engine::token_id> draw_sequence(
    const std::vector<float>& logits, const m1engine::SamplingParams& params,
    std::uint64_t seed, std::size_t draws) {
    m1engine::Rng rng(seed);
    std::vector<m1engine::token_id> out;
    out.reserve(draws);
    for (std::size_t i = 0; i < draws; ++i) {
        auto result = m1engine::sample(logits, params, {}, rng);
        CHECK(result.is_ok());
        if (result.is_ok()) {
            out.push_back(result.value());
        }
    }
    return out;
}

void test_distribution_goldens() {
    // Uniform logits, seed 42: token = bucket of the golden RNG float
    // over four 0.25-wide inverse-CDF buckets in index order.
    const std::vector<m1engine::token_id> expected_uniform = {
        2, 0, 1, 1, 0, 3, 0, 3, 1, 2, 0, 1, 2, 2, 2, 0, 0, 1, 0, 2};
    CHECK(draw_sequence({0.0f, 0.0f, 0.0f, 0.0f}, {}, 42, 20) ==
          expected_uniform);

    // Softmax of {2, 0, -2} is approximately {0.8668, 0.1173, 0.0159};
    // frozen token sequences for fixed seeds (inverse-CDF in index
    // order over the golden RNG floats).
    const std::vector<m1engine::token_id> expected_seed0 = {
        1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(draw_sequence({2.0f, 0.0f, -2.0f}, {}, 0, 20) == expected_seed0);
    const std::vector<m1engine::token_id> expected_seed42 = {
        0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(draw_sequence({2.0f, 0.0f, -2.0f}, {}, 42, 20) == expected_seed42);
}

void test_top_k() {
    const float ni = -inf();

    std::vector<float> logits = {1.0f, 3.0f, 2.0f, 3.0f};
    m1engine::top_k_filter(logits, 2);
    // Value-threshold semantics: both tied 3.0 entries survive k=2.
    CHECK(logits[0] == ni);
    CHECK(logits[1] == 3.0f);
    CHECK(logits[2] == ni);
    CHECK(logits[3] == 3.0f);

    std::vector<float> one = {5.0f, 1.0f, 4.0f};
    m1engine::top_k_filter(one, 1);
    CHECK(one[0] == 5.0f);
    CHECK(one[1] == ni);
    CHECK(one[2] == ni);

    // k <= 0 and k >= size are no-ops.
    std::vector<float> untouched = {1.0f, nan_value(), 2.0f};
    const std::vector<float> before = untouched;
    m1engine::top_k_filter(untouched, 0);
    m1engine::top_k_filter(untouched, -3);
    m1engine::top_k_filter(untouched, 99);
    CHECK(std::memcmp(untouched.data(), before.data(),
                      untouched.size() * sizeof(float)) == 0);
}

void test_top_p() {
    const float ni = -inf();
    const std::vector<float> base = {std::log(0.5f), std::log(0.3f),
                                     std::log(0.15f), std::log(0.05f)};

    std::vector<float> logits = base;
    m1engine::top_p_filter(logits, 0.8f);
    // 0.5 + 0.3 reaches 0.8 exactly: the crossing element (index 1)
    // is included and selection stops there.
    CHECK(logits[0] == base[0]);
    CHECK(logits[1] == base[1]);
    CHECK(logits[2] == ni);
    CHECK(logits[3] == ni);

    logits = base;
    m1engine::top_p_filter(logits, 0.5f);
    CHECK(logits[0] == base[0]);
    CHECK(logits[1] == ni);
    CHECK(logits[2] == ni);
    CHECK(logits[3] == ni);

    logits = base;
    m1engine::top_p_filter(logits, 0.81f);
    CHECK(logits[0] == base[0]);
    CHECK(logits[1] == base[1]);
    CHECK(logits[2] == base[2]);
    CHECK(logits[3] == ni);

    logits = base;
    m1engine::top_p_filter(logits, 1e-9f);
    CHECK(logits[0] == base[0]);
    CHECK(logits[1] == ni);
    CHECK(logits[2] == ni);
    CHECK(logits[3] == ni);

    // Disabled thresholds leave the buffer untouched.
    for (float p : {1.0f, 1.5f, 0.0f, -0.25f, nan_value()}) {
        logits = base;
        m1engine::top_p_filter(logits, p);
        CHECK(std::memcmp(logits.data(), base.data(),
                          base.size() * sizeof(float)) == 0);
    }

    // Equal probabilities break ties by ascending index.
    std::vector<float> tied = {0.0f, 0.0f, 0.0f, 0.0f};
    m1engine::top_p_filter(tied, 0.5f);
    CHECK(tied[0] == 0.0f);
    CHECK(tied[1] == 0.0f);
    CHECK(tied[2] == ni);
    CHECK(tied[3] == ni);

    // NaN entries are excluded like -inf.
    std::vector<float> with_nan = {nan_value(), 0.0f, 0.0f};
    m1engine::top_p_filter(with_nan, 0.9f);
    CHECK(with_nan[0] == ni);
    CHECK(with_nan[1] == 0.0f);
    CHECK(with_nan[2] == 0.0f);
}

void test_penalties() {
    // Positive logits divide, non-positive logits multiply.
    m1engine::SamplingParams params;
    params.repeat_penalty = 2.0f;
    params.repeat_last_n = 64;
    std::vector<float> logits = {2.0f, -2.0f, 1.0f, -1.0f};
    const std::vector<token_id> prev01 = {0, 1};
    const std::vector<token_id> prev012 = {0, 1, 2};
    const std::vector<token_id> prev000 = {0, 0, 0};
    const std::vector<token_id> prev99 = {99};
    m1engine::apply_penalties(logits, prev01, params);
    CHECK(logits[0] == 1.0f);
    CHECK(logits[1] == -4.0f);
    CHECK(logits[2] == 1.0f);
    CHECK(logits[3] == -1.0f);

    // Window scoping: only the last repeat_last_n tokens count.
    params.repeat_last_n = 2;
    logits = {2.0f, 2.0f, 2.0f};
    m1engine::apply_penalties(logits, prev012, params);
    CHECK(logits[0] == 2.0f);
    CHECK(logits[1] == 1.0f);
    CHECK(logits[2] == 1.0f);

    // Duplicates in the window are penalized once.
    params.repeat_last_n = 64;
    logits = {2.0f, 2.0f};
    m1engine::apply_penalties(logits, prev000, params);
    CHECK(logits[0] == 1.0f);
    CHECK(logits[1] == 2.0f);

    // Out-of-range ids are skipped.
    logits = {2.0f};
    m1engine::apply_penalties(logits, prev99, params);
    CHECK(logits[0] == 2.0f);

    // penalty == 1.0 and repeat_last_n <= 0 are bit-identical no-ops.
    logits = {1.5f, -0.5f, 0.0f};
    const std::vector<float> before = logits;
    params.repeat_penalty = 1.0f;
    m1engine::apply_penalties(logits, prev012, params);
    CHECK(std::memcmp(logits.data(), before.data(),
                      logits.size() * sizeof(float)) == 0);
    params.repeat_penalty = 2.0f;
    params.repeat_last_n = 0;
    m1engine::apply_penalties(logits, prev012, params);
    CHECK(std::memcmp(logits.data(), before.data(),
                      logits.size() * sizeof(float)) == 0);
}

void test_greedy() {
    m1engine::SamplingParams greedy;
    greedy.temperature = 0.0f;

    // Tie resolves to the lowest index.
    m1engine::Rng rng(1);
    const std::vector<float> tied_logits = {1.0f, 3.0f, 3.0f, 2.0f};
    auto result = m1engine::sample(tied_logits, greedy, {}, rng);
    CHECK(result.is_ok() && result.value() == 1);

    // Filters and seed are ignored under greedy, and the RNG stream
    // does not advance.
    greedy.top_k = 1;
    greedy.top_p = 0.01f;
    m1engine::Rng rng_greedy(42);
    const std::vector<float> greedy_logits = {0.0f, 5.0f, 5.0f};
    result = m1engine::sample(greedy_logits, greedy, {}, rng_greedy);
    CHECK(result.is_ok() && result.value() == 1);
    m1engine::Rng fresh(42);
    CHECK(rng_greedy.next_float() == fresh.next_float());

    // Penalties apply before the argmax and can flip it.
    greedy.top_k = 0;
    greedy.top_p = 1.0f;
    greedy.repeat_penalty = 4.0f;
    greedy.repeat_last_n = 64;
    const std::vector<float> flip_logits = {2.0f, 1.0f};
    const std::vector<token_id> prev0 = {0};
    result = m1engine::sample(flip_logits, greedy, prev0, rng);
    CHECK(result.is_ok() && result.value() == 1);

    // NaN and -inf entries are skipped by the argmax.
    greedy.repeat_penalty = 1.0f;
    const std::vector<float> nan_logits = {nan_value(), 1.0f, 0.0f};
    result = m1engine::sample(nan_logits, greedy, {}, rng);
    CHECK(result.is_ok() && result.value() == 1);
    const std::vector<float> neginf_logits = {-inf(), 0.0f};
    result = m1engine::sample(neginf_logits, greedy, {}, rng);
    CHECK(result.is_ok() && result.value() == 1);
}

m1engine::SamplingParams single_token_params(float temperature) {
    m1engine::SamplingParams params;
    params.temperature = temperature;
    return params;
}

void test_edges_and_filters() {
    // A single-token vocabulary always yields that token.
    for (float temperature : {0.0f, 0.7f, 1.0f, 2.5f}) {
        for (std::uint64_t seed : {0ULL, 1ULL, 99ULL}) {
            m1engine::Rng rng(seed);
            const std::vector<float> single = {42.0f};
            auto result = m1engine::sample(single,
                                           single_token_params(temperature),
                                           {}, rng);
            CHECK(result.is_ok() && result.value() == 0);
        }
    }

    // top_k = 1 always yields the argmax for temperature > 0.
    m1engine::SamplingParams top1;
    top1.top_k = 1;
    for (std::uint64_t seed : {0ULL, 3ULL, 123ULL}) {
        m1engine::Rng rng(seed);
        const std::vector<float> top1_logits = {0.0f, 5.0f, 1.0f};
        auto result = m1engine::sample(top1_logits, top1, {}, rng);
        CHECK(result.is_ok() && result.value() == 1);
    }

    // k > vocab is a clamped no-op (uniform draw still possible).
    m1engine::SamplingParams big_k;
    big_k.top_k = 1000;
    std::vector<m1engine::token_id> seq = draw_sequence(
        {0.0f, 0.0f, 0.0f, 0.0f}, big_k, 42, 20);
    CHECK(seq == draw_sequence({0.0f, 0.0f, 0.0f, 0.0f}, {}, 42, 20));

    // A tiny top_p keeps only the top token.
    m1engine::SamplingParams tiny_p;
    tiny_p.top_p = 1e-9f;
    for (std::uint64_t seed : {0ULL, 8ULL}) {
        m1engine::Rng rng(seed);
        const std::vector<float> logits202 = {2.0f, 0.0f, -2.0f};
        auto result = m1engine::sample(logits202, tiny_p, {}, rng);
        CHECK(result.is_ok() && result.value() == 0);
    }

    // p <= 0 and p >= 1 both disable the nucleus filter.
    for (float p : {0.0f, 1.0f}) {
        m1engine::SamplingParams params;
        params.top_p = p;
        m1engine::Rng rng(0);
        std::vector<m1engine::LogprobEntry> logprobs;
        const std::vector<float> logits202 = {2.0f, 0.0f, -2.0f};
        auto result = m1engine::sample(logits202, params, {}, rng, &logprobs);
        CHECK(result.is_ok());
        CHECK(logprobs.size() == 3);
    }
}

void test_errors() {
    m1engine::Rng rng(0);
    const m1engine::SamplingParams params;

    auto empty = m1engine::sample({}, params, {}, rng);
    CHECK(!empty.is_ok());
    CHECK(empty.error().code == m1engine::StatusCode::InvalidArgument);

    const std::vector<float> all_neg_inf_logits = {-inf(), -inf()};
    auto all_neg_inf = m1engine::sample(all_neg_inf_logits, params, {}, rng);
    CHECK(!all_neg_inf.is_ok());
    CHECK(all_neg_inf.error().code == m1engine::StatusCode::InvalidArgument);

    const std::vector<float> all_nan_logits = {nan_value(), nan_value()};
    auto all_nan = m1engine::sample(all_nan_logits, params, {}, rng);
    CHECK(!all_nan.is_ok());
    CHECK(all_nan.error().code == m1engine::StatusCode::InvalidArgument);

    m1engine::SamplingParams negative_temp;
    negative_temp.temperature = -1.0f;
    const std::vector<float> two_logits = {1.0f, 2.0f};
    auto bad_temp = m1engine::sample(two_logits, negative_temp, {}, rng);
    CHECK(!bad_temp.is_ok());
    CHECK(bad_temp.error().code == m1engine::StatusCode::InvalidArgument);

    m1engine::SamplingParams nan_temp;
    nan_temp.temperature = nan_value();
    auto nan_result = m1engine::sample(two_logits, nan_temp, {}, rng);
    CHECK(!nan_result.is_ok());
    CHECK(nan_result.error().code ==
          m1engine::StatusCode::InvalidArgument);

    // Greedy over all -inf is also an error.
    m1engine::SamplingParams greedy;
    greedy.temperature = 0.0f;
    const std::vector<float> one_neg_inf = {-inf()};
    auto greedy_bad = m1engine::sample(one_neg_inf, greedy, {}, rng);
    CHECK(!greedy_bad.is_ok());
    CHECK(greedy_bad.error().code ==
          m1engine::StatusCode::InvalidArgument);
}

void test_logprobs() {
    m1engine::Rng rng(0);
    std::vector<m1engine::LogprobEntry> logprobs;
    const std::vector<float> logits202 = {2.0f, 0.0f, -2.0f};
    auto result = m1engine::sample(logits202, {}, {}, rng, &logprobs);
    CHECK(result.is_ok());
    CHECK(logprobs.size() == 3);
    if (logprobs.size() == 3) {
        // Sorted by logprob descending, then token ascending.
        CHECK(logprobs[0].token == 0);
        CHECK(logprobs[1].token == 1);
        CHECK(logprobs[2].token == 2);
        CHECK(near(logprobs[0].logprob, std::log(0.8668133f), 1e-4f));
        double sum = 0.0;
        for (const auto& entry : logprobs) {
            sum += static_cast<double>(std::exp(entry.logprob));
        }
        CHECK(std::fabs(sum - 1.0) <= 1e-5);
    }

    // Filtered-out tokens are absent from the logprobs.
    m1engine::SamplingParams top1;
    top1.top_k = 1;
    result = m1engine::sample(logits202, top1, {}, rng, &logprobs);
    CHECK(result.is_ok());
    CHECK(logprobs.size() == 1);
    if (logprobs.size() == 1) {
        CHECK(logprobs[0].token == 0);
        CHECK(near(logprobs[0].logprob, 0.0f, 1e-6f));
    }

    // Greedy logprobs come from the unscaled penalized softmax.
    m1engine::SamplingParams greedy;
    greedy.temperature = 0.0f;
    const std::vector<float> zeros = {0.0f, 0.0f};
    result = m1engine::sample(zeros, greedy, {}, rng, &logprobs);
    CHECK(result.is_ok() && result.value() == 0);
    CHECK(logprobs.size() == 2);
    if (logprobs.size() == 2) {
        CHECK(near(logprobs[0].logprob, std::log(0.5f), 1e-6f));
        CHECK(near(logprobs[1].logprob, std::log(0.5f), 1e-6f));
        CHECK(logprobs[0].token == 0);
        CHECK(logprobs[1].token == 1);
    }

    // An error leaves a previously filled buffer empty.
    result = m1engine::sample({}, {}, {}, rng, &logprobs);
    CHECK(!result.is_ok());
    CHECK(logprobs.empty());
}

void test_sampler_class() {
    m1engine::SamplingParams params;
    params.seed = 7;

    const std::vector<float> uniform4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> logits202 = {2.0f, 0.0f, -2.0f};
    m1engine::Sampler a(params);
    m1engine::Sampler b(params);
    CHECK(a.last_logprobs().empty());
    for (int i = 0; i < 20; ++i) {
        auto ra = a.sample(uniform4);
        auto rb = b.sample(uniform4);
        CHECK(ra.is_ok() && rb.is_ok());
        if (ra.is_ok() && rb.is_ok()) {
            CHECK(ra.value() == rb.value());
        }
        CHECK(a.last_logprobs().empty());
    }

    // reseed() restarts the stream from the new seed.
    m1engine::Sampler c(params);
    std::vector<m1engine::token_id> first_run;
    for (int i = 0; i < 5; ++i) {
        auto r = c.sample(uniform4);
        CHECK(r.is_ok());
        if (r.is_ok()) {
            first_run.push_back(r.value());
        }
    }
    c.reseed(7);
    CHECK(c.params().seed == 7);
    for (std::size_t i = 0; i < first_run.size(); ++i) {
        auto r = c.sample(uniform4);
        CHECK(r.is_ok() && r.value() == first_run[i]);
    }

    // want_logprobs gates Sampler storage; cleared on every call.
    params.want_logprobs = true;
    m1engine::Sampler with_logprobs(params);
    auto r = with_logprobs.sample(logits202);
    CHECK(r.is_ok());
    CHECK(with_logprobs.last_logprobs().size() == 3);
    params.want_logprobs = false;
    with_logprobs.set_params(params);
    r = with_logprobs.sample(logits202);
    CHECK(r.is_ok());
    CHECK(with_logprobs.last_logprobs().empty());
}

void test_caller_logits_unchanged() {
    std::vector<float> logits = {2.0f, 0.0f, -2.0f, 1.0f};
    const std::vector<float> before = logits;
    m1engine::SamplingParams params;
    params.temperature = 0.7f;
    params.top_k = 2;
    params.top_p = 0.9f;
    params.repeat_penalty = 1.5f;
    params.repeat_last_n = 64;
    m1engine::Rng rng(3);
    std::vector<m1engine::LogprobEntry> logprobs;
    const std::vector<token_id> prev01 = {0, 1};
    auto result = m1engine::sample(logits, params, prev01, rng, &logprobs);
    CHECK(result.is_ok());
    CHECK(std::memcmp(logits.data(), before.data(),
                      logits.size() * sizeof(float)) == 0);
}

}  // namespace

int main() {
    test_rng_golden();
    test_distribution_goldens();
    test_top_k();
    test_top_p();
    test_penalties();
    test_greedy();
    test_edges_and_filters();
    test_errors();
    test_logprobs();
    test_sampler_class();
    test_caller_logits_unchanged();

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all sampler checks passed\n";
    return 0;
}
