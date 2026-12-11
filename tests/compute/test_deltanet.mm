// Checks for the FP32 gated DeltaNet state and step: CPU-vs-Metal
// agreement on the documented recurrence plus depthwise conv, on a
// non-square small config over multiple steps; snapshot/restore,
// reset, size arithmetic, validation, and a long-run finiteness loop.
// Objective-C++ because MetalContext (which the header only
// forward-declares) is an ObjC++-side type, as in the GEMV test.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "m1engine/compute/deltanet.hpp"
#include "m1engine/core/status.hpp"
#include "m1engine/metal/context.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* expression, int line) {
    if (!condition) {
        std::printf("FAIL (line %d): %s\n", line, expression);
        ++failures;
    }
}

#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)

using namespace m1engine;

constexpr float kSentinel = 12345.0f;

// Deterministic xorshift32 source for synthetic data.
struct Rng {
    std::uint32_t state;
    explicit Rng(std::uint32_t seed) : state(seed != 0 ? seed : 0x9e3779b9u) {}
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float unit_half() {  // in [-0.5, 0.5)
        return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f) - 0.5f;
    }
};

// Plain-C++ reference implementing the documented conv and recurrence
// with serial float loops, mirroring the kernel's per-element order
// (differences are FMA contraction only).
struct CpuRef {
    DeltaNetConfig config{};
    std::vector<float> state;      // [layer][head][key][value]
    std::vector<float> conv_hist;  // [layer][branch][channel][slot]

    explicit CpuRef(DeltaNetConfig cfg)
        : config(cfg),
          state(static_cast<std::size_t>(cfg.state_floats()), 0.0f),
          conv_hist(static_cast<std::size_t>(cfg.conv_floats()), 0.0f) {}

    [[nodiscard]] std::uint32_t q_channels() const {
        return config.heads * config.key_dim;
    }
    [[nodiscard]] std::uint32_t v_channels() const {
        return config.heads * config.value_dim;
    }

    void step(std::uint32_t layer, const std::vector<float>& q,
              const std::vector<float>& k, const std::vector<float>& v,
              const std::vector<float>& beta,
              const std::vector<float>& alpha,
              const std::vector<float>& conv_weights,
              std::vector<float>& out) {
        const std::uint32_t kernel = config.conv_kernel;
        const std::uint32_t hist = kernel - 1;
        const std::uint32_t qc = q_channels();
        const std::uint32_t vc = v_channels();
        std::vector<float> q_conv(qc), k_conv(qc), v_conv(vc);
        float* conv_outs[3] = {q_conv.data(), k_conv.data(), v_conv.data()};
        const float* raws[3] = {q.data(), k.data(), v.data()};
        const std::uint32_t channels[3] = {qc, qc, vc};
        std::uint64_t weight_base = 0;
        std::uint64_t hist_branch_base = 0;
        const std::uint64_t layer_hist =
            static_cast<std::uint64_t>(layer) * config.conv_channels() * hist;
        for (int branch = 0; branch < 3; ++branch) {
            const std::uint32_t ch = channels[branch];
            float* hist_base_ptr =
                conv_hist.data() + layer_hist + hist_branch_base;
            for (std::uint32_t c = 0; c < ch; ++c) {
                const std::uint64_t w =
                    weight_base + static_cast<std::uint64_t>(c) * kernel;
                float* h = hist_base_ptr + static_cast<std::uint64_t>(c) * hist;
                float acc = conv_weights[w + kernel - 1] * raws[branch][c];
                for (std::uint32_t slot = 0; slot < hist; ++slot) {
                    const std::uint32_t lag = slot + 1;
                    acc += conv_weights[w + (kernel - 1 - lag)] * h[slot];
                }
                conv_outs[branch][c] = acc;
                for (std::uint32_t slot = hist; slot > 1; --slot) {
                    h[slot - 1] = h[slot - 2];
                }
                if (hist > 0) {
                    h[0] = raws[branch][c];
                }
            }
            weight_base += static_cast<std::uint64_t>(ch) * kernel;
            hist_branch_base += static_cast<std::uint64_t>(ch) * hist;
        }

        const std::uint32_t kd = config.key_dim;
        const std::uint32_t vd = config.value_dim;
        out.assign(static_cast<std::size_t>(config.heads) * vd, 0.0f);
        std::vector<float> delta(vd);
        for (std::uint32_t head = 0; head < config.heads; ++head) {
            float* s = state.data() +
                       (static_cast<std::uint64_t>(layer) * config.heads +
                        head) *
                           kd * vd;
            const float* qh = q_conv.data() + static_cast<std::size_t>(head) * kd;
            const float* kh = k_conv.data() + static_cast<std::size_t>(head) * kd;
            const float* vh = v_conv.data() + static_cast<std::size_t>(head) * vd;
            const std::uint64_t elems = static_cast<std::uint64_t>(kd) * vd;
            for (std::uint64_t e = 0; e < elems; ++e) {
                s[e] *= alpha[head];
            }
            for (std::uint32_t j = 0; j < vd; ++j) {
                float p = 0.0f;
                for (std::uint32_t i = 0; i < kd; ++i) {
                    p += s[static_cast<std::uint64_t>(i) * vd + j] * kh[i];
                }
                delta[j] = beta[head] * (vh[j] - p);
            }
            for (std::uint32_t i = 0; i < kd; ++i) {
                for (std::uint32_t j = 0; j < vd; ++j) {
                    s[static_cast<std::uint64_t>(i) * vd + j] += kh[i] * delta[j];
                }
            }
            float* oh = out.data() + static_cast<std::size_t>(head) * vd;
            for (std::uint32_t j = 0; j < vd; ++j) {
                float o = 0.0f;
                for (std::uint32_t i = 0; i < kd; ++i) {
                    o += s[static_cast<std::uint64_t>(i) * vd + j] * qh[i];
                }
                oh[j] = o;
            }
        }
    }
};

struct StepInput {
    std::vector<float> q, k, v, beta, alpha;
};

[[nodiscard]] StepInput make_input(Rng& rng, const DeltaNetConfig& config,
                                   float scale) {
    StepInput in;
    in.q.assign(static_cast<std::size_t>(config.heads) * config.key_dim, 0.0f);
    in.k.assign(in.q.size(), 0.0f);
    in.v.assign(static_cast<std::size_t>(config.heads) * config.value_dim,
                0.0f);
    for (float& x : in.q) {
        x = rng.unit_half() * scale;
    }
    for (float& x : in.k) {
        x = rng.unit_half() * scale;
    }
    for (float& x : in.v) {
        x = rng.unit_half() * scale;
    }
    in.beta.assign(config.heads, 0.0f);
    in.alpha.assign(config.heads, 0.0f);
    for (std::uint32_t h = 0; h < config.heads; ++h) {
        // beta in (0, 1], alpha in [0.3, 1] for the general sweep.
        in.beta[h] = 0.05f + (rng.unit_half() + 0.5f) * 0.95f;
        in.alpha[h] = 0.3f + (rng.unit_half() + 0.5f) * 0.7f;
    }
    return in;
}

[[nodiscard]] std::vector<float> make_conv_weights(Rng& rng,
                                                   const DeltaNetConfig& config) {
    const std::size_t n = static_cast<std::size_t>(
                              config.conv_channels() * config.conv_kernel);
    std::vector<float> weights(n);
    for (float& w : weights) {
        w = rng.unit_half() * 0.6f;
    }
    return weights;
}

bool matches(const std::vector<float>& got, const std::vector<float>& want,
             const char* label) {
    if (got.size() != want.size()) {
        std::printf("%s: size %zu vs %zu\n", label, got.size(), want.size());
        return false;
    }
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double diff =
            std::fabs(static_cast<double>(got[i]) - want[i]);
        const double tol = 1e-4 + 1e-3 * std::fabs(static_cast<double>(want[i]));
        if (!(diff <= tol) || !std::isfinite(got[i])) {
            std::printf("%s[%zu]: got %.9g want %.9g (diff %.3g tol %.3g)\n",
                        label, i, static_cast<double>(got[i]),
                        static_cast<double>(want[i]), diff, tol);
            return false;
        }
    }
    return true;
}

bool all_sentinel(const std::vector<float>& y, float sentinel) {
    for (const float v : y) {
        if (v != sentinel) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<DeltaNetState> make_state(MetalContext& context,
                                          const DeltaNetConfig& config) {
    auto created = deltanet_create(context, config);
    CHECK(created.has_value());
    if (!created) {
        return nullptr;
    }
    return std::move(*created);
}

void report(const char* name, int failures_before) {
    if (failures == failures_before) {
        std::printf("PASS: %s\n", name);
    }
}

// Default-config size arithmetic (documented in the header): computed
// here from the field values, never from a copied constant alone.
void test_default_sizes() {
    const int before = failures;
    const DeltaNetConfig config{};
    CHECK(config.layers == 30);
    CHECK(config.heads == 32);
    CHECK(config.key_dim == 128);
    CHECK(config.value_dim == 128);
    CHECK(config.conv_kernel == 4);
    const std::uint64_t expect_state =
        30ull * 32 * 128 * 128 * static_cast<std::uint64_t>(sizeof(float));
    const std::uint64_t expect_conv =
        30ull * (2ull * 32 * 128 + 32 * 128) * 3ull *
        static_cast<std::uint64_t>(sizeof(float));
    CHECK(expect_state == 62914560ull);
    CHECK(expect_conv == 4423680ull);
    CHECK(config.state_bytes() == expect_state);
    CHECK(config.conv_state_bytes() == expect_conv);
    CHECK(config.snapshot_bytes() == expect_state + expect_conv);
    CHECK(config.snapshot_bytes() == 67338240ull);
    // Live state plus one snapshot copy: ~2x the 60 MiB state.
    CHECK(config.state_bytes() + config.snapshot_bytes() > 120ull << 20);
    report("default size arithmetic", before);
}

void test_create_validation(MetalContext& context) {
    const int before = failures;
    const DeltaNetConfig base{2, 3, 16, 24, 4};
    const auto expect_bad = [&](DeltaNetConfig config) {
        auto created = deltanet_create(context, config);
        CHECK(!created.has_value());
        CHECK(created.status().code == StatusCode::InvalidArgument);
    };
    DeltaNetConfig config = base;
    config.layers = 0;
    expect_bad(config);
    config = base;
    config.layers = 257;
    expect_bad(config);
    config = base;
    config.heads = 0;
    expect_bad(config);
    config = base;
    config.heads = 257;
    expect_bad(config);
    config = base;
    config.key_dim = 0;
    expect_bad(config);
    config = base;
    config.key_dim = 1025;
    expect_bad(config);
    config = base;
    config.value_dim = 0;
    expect_bad(config);
    config = base;
    config.value_dim = 1025;
    expect_bad(config);
    config = base;
    config.conv_kernel = 0;
    expect_bad(config);
    config = base;
    config.conv_kernel = 33;
    expect_bad(config);
    // Would exceed the 2^28 state-element cap.
    config = DeltaNetConfig{256, 256, 1024, 1024, 4};
    expect_bad(config);

    auto state = make_state(context, base);
    if (state != nullptr) {
        CHECK(state->state_bytes() == base.state_bytes());
        CHECK(state->snapshot_bytes() == base.snapshot_bytes());
        CHECK(state->steps() == 0);
    }
    report("create validation", before);
}

// Multi-step correctness vs the CPU reference on a non-square config,
// interleaving both layers.
void test_steps_vs_reference(MetalContext& context) {
    const int before = failures;
    const DeltaNetConfig config{2, 3, 16, 24, 4};
    auto state = make_state(context, config);
    if (state == nullptr) {
        return;
    }
    CpuRef ref(config);
    Rng rng(0xC0FFEE11u);
    std::vector<std::vector<float>> weights_per_layer;
    for (std::uint32_t l = 0; l < config.layers; ++l) {
        weights_per_layer.push_back(make_conv_weights(rng, config));
    }
    const std::uint32_t kSteps = 14;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
        const std::uint32_t layer = step % config.layers;
        StepInput in = make_input(rng, config, 1.0f);
        if (step == 5) {
            // Exercise the alpha = 0 boundary mid-run on every head.
            for (float& a : in.alpha) {
                a = 0.0f;
            }
        }
        if (step == 7) {
            for (float& b : in.beta) {
                b = 1.0f;
            }
        }
        std::vector<float> want;
        ref.step(layer, in.q, in.k, in.v, in.beta, in.alpha,
                 weights_per_layer[layer], want);
        std::vector<float> got(static_cast<std::size_t>(config.heads) *
                                   config.value_dim,
                               kSentinel);
        const Status status = deltanet_step(*state, layer, in.q, in.k, in.v,
                                            in.beta, in.alpha,
                                            weights_per_layer[layer], got);
        CHECK(status.is_ok());
        CHECK(matches(got, want, "step"));
    }
    CHECK(state->steps() == kSteps);
    report("steps vs CPU reference (non-square, multi-step)", before);
}

// Successful step inputs kept for reuse across branches.
struct BranchCase {
    DeltaNetConfig config{2, 3, 16, 24, 4};
    std::vector<std::vector<float>> weights_per_layer;
    std::vector<StepInput> prime;
    std::vector<std::pair<std::uint32_t, StepInput>> branch_steps;
};

BranchCase make_branch_case() {
    BranchCase bc;
    Rng rng(0xBADA5511u);
    for (std::uint32_t l = 0; l < bc.config.layers; ++l) {
        bc.weights_per_layer.push_back(make_conv_weights(rng, bc.config));
    }
    for (int i = 0; i < 3; ++i) {
        bc.prime.push_back(make_input(rng, bc.config, 1.0f));
    }
    const std::uint32_t layers_seq[3] = {0, 1, 0};
    for (int i = 0; i < 3; ++i) {
        bc.branch_steps.emplace_back(layers_seq[i],
                                     make_input(rng, bc.config, 1.0f));
    }
    return bc;
}

std::vector<std::vector<float>> run_inputs(
    DeltaNetState& state, const BranchCase& bc,
    const std::vector<std::pair<std::uint32_t, StepInput>>& steps) {
    std::vector<std::vector<float>> outputs;
    for (const auto& [layer, in] : steps) {
        std::vector<float> out(static_cast<std::size_t>(bc.config.heads) *
                                   bc.config.value_dim,
                               kSentinel);
        const Status status =
            deltanet_step(state, layer, in.q, in.k, in.v, in.beta, in.alpha,
                          bc.weights_per_layer[layer], out);
        CHECK(status.is_ok());
        outputs.push_back(std::move(out));
    }
    return outputs;
}

void test_snapshot_restore_reset(MetalContext& context) {
    const int before = failures;
    const BranchCase bc = make_branch_case();
    auto state = make_state(context, bc.config);
    if (state == nullptr) {
        return;
    }
    // Prime both layers.
    for (std::size_t i = 0; i < bc.prime.size(); ++i) {
        const std::uint32_t layer =
            static_cast<std::uint32_t>(i % bc.config.layers);
        std::vector<float> out(static_cast<std::size_t>(bc.config.heads) *
                                   bc.config.value_dim,
                               kSentinel);
        CHECK(deltanet_step(*state, layer, bc.prime[i].q, bc.prime[i].k,
                            bc.prime[i].v, bc.prime[i].beta, bc.prime[i].alpha,
                            bc.weights_per_layer[layer], out)
                  .is_ok());
    }

    std::vector<std::byte> snapshot(bc.config.snapshot_bytes());
    CHECK(deltanet_snapshot(*state, snapshot).is_ok());

    // Wrong-size snapshots are rejected and write nothing.
    {
        std::vector<std::byte> wrong(bc.config.snapshot_bytes() - 1,
                                     std::byte{0xAB});
        const std::vector<std::byte> sentinel = wrong;
        CHECK(deltanet_snapshot(*state, wrong).code ==
              StatusCode::InvalidArgument);
        CHECK(std::memcmp(wrong.data(), sentinel.data(), wrong.size()) == 0);
        std::vector<std::byte> too_big(bc.config.snapshot_bytes() + 1,
                                       std::byte{0xCD});
        const std::vector<std::byte> sentinel_big = too_big;
        CHECK(deltanet_snapshot(*state, too_big).code ==
              StatusCode::InvalidArgument);
        CHECK(std::memcmp(too_big.data(), sentinel_big.data(),
                          too_big.size()) == 0);
        // Wrong-size restore likewise.
        CHECK(deltanet_restore(*state, wrong).code ==
              StatusCode::InvalidArgument);
    }

    // Branch A from the snapshot point; record outputs.
    const std::vector<std::vector<float>> branch_a =
        run_inputs(*state, bc, bc.branch_steps);

    // Restore must be byte-exact: snapshot again equals the original.
    CHECK(deltanet_restore(*state, snapshot).is_ok());
    std::vector<std::byte> snapshot2(bc.config.snapshot_bytes());
    CHECK(deltanet_snapshot(*state, snapshot2).is_ok());
    CHECK(std::memcmp(snapshot.data(), snapshot2.data(), snapshot.size()) ==
          0);

    // Branch B replays the same inputs: outputs must be identical.
    const std::vector<std::vector<float>> branch_b =
        run_inputs(*state, bc, bc.branch_steps);
    CHECK(branch_a.size() == branch_b.size());
    for (std::size_t i = 0; i < branch_a.size() && i < branch_b.size(); ++i) {
        CHECK(std::memcmp(branch_a[i].data(), branch_b[i].data(),
                          branch_a[i].size() * sizeof(float)) == 0);
    }

    // Reset: snapshot is all zero, and stepping afterwards matches a
    // fresh state bit for bit on the same inputs.
    CHECK(deltanet_reset(*state).is_ok());
    std::vector<std::byte> zeros(bc.config.snapshot_bytes(), std::byte{0xFF});
    CHECK(deltanet_snapshot(*state, zeros).is_ok());
    for (const std::byte byte : zeros) {
        CHECK(byte == std::byte{0});
    }
    auto fresh = make_state(context, bc.config);
    if (fresh != nullptr) {
        const std::vector<std::vector<float>> from_reset =
            run_inputs(*state, bc, bc.branch_steps);
        const std::vector<std::vector<float>> from_fresh =
            run_inputs(*fresh, bc, bc.branch_steps);
        CHECK(from_reset.size() == from_fresh.size());
        for (std::size_t i = 0;
             i < from_reset.size() && i < from_fresh.size(); ++i) {
            CHECK(std::memcmp(from_reset[i].data(), from_fresh[i].data(),
                              from_reset[i].size() * sizeof(float)) == 0);
        }
    }
    report("snapshot/restore byte-exact + reset", before);
}

void test_step_validation(MetalContext& context) {
    const int before = failures;
    const DeltaNetConfig config{2, 3, 16, 24, 4};
    auto state = make_state(context, config);
    if (state == nullptr) {
        return;
    }
    Rng rng(0xFEEDBEEFu);
    const std::vector<float> weights = make_conv_weights(rng, config);
    const StepInput in = make_input(rng, config, 1.0f);
    const std::size_t out_size =
        static_cast<std::size_t>(config.heads) * config.value_dim;

    // One good step so the state is non-trivial, then prove failed
    // steps leave both state and out untouched.
    {
        std::vector<float> out(out_size, kSentinel);
        CHECK(deltanet_step(*state, 0, in.q, in.k, in.v, in.beta, in.alpha,
                            weights, out)
                  .is_ok());
    }
    std::vector<std::byte> before_bytes(config.snapshot_bytes());
    CHECK(deltanet_snapshot(*state, before_bytes).is_ok());

    const auto expect_bad = [&](std::uint32_t layer,
                                std::span<const float> q,
                                std::span<const float> k,
                                std::span<const float> v,
                                std::span<const float> beta,
                                std::span<const float> alpha,
                                std::span<const float> conv_w,
                                std::span<float> out) {
        CHECK(deltanet_step(*state, layer, q, k, v, beta, alpha, conv_w, out)
                  .code == StatusCode::InvalidArgument);
        CHECK(all_sentinel(
            std::vector<float>(out.begin(), out.end()), kSentinel));
    };

    std::vector<float> out(out_size, kSentinel);
    // Bad layer.
    expect_bad(config.layers, in.q, in.k, in.v, in.beta, in.alpha, weights,
               out);
    // Wrong span sizes.
    std::vector<float> short_q(in.q.size() - 1, 0.0f);
    expect_bad(0, short_q, in.k, in.v, in.beta, in.alpha, weights, out);
    std::vector<float> short_v(in.v.size() - 1, 0.0f);
    expect_bad(0, in.q, in.k, short_v, in.beta, in.alpha, weights, out);
    std::vector<float> short_beta(in.beta.size() - 1, 0.5f);
    expect_bad(0, in.q, in.k, in.v, short_beta, in.alpha, weights, out);
    std::vector<float> short_alpha(in.alpha.size() - 1, 0.5f);
    expect_bad(0, in.q, in.k, in.v, in.beta, short_alpha, weights, out);
    std::vector<float> short_w(weights.size() - 1, 0.0f);
    expect_bad(0, in.q, in.k, in.v, in.beta, in.alpha, short_w, out);
    std::vector<float> short_out(out_size - 1, kSentinel);
    expect_bad(0, in.q, in.k, in.v, in.beta, in.alpha, weights, short_out);
    CHECK(all_sentinel(short_out, kSentinel));

    // beta / alpha range violations.
    const auto with_value = [](std::vector<float> values, std::size_t index,
                               float value) {
        values[index] = value;
        return values;
    };
    for (const float bad_beta : {0.0f, -0.25f, 1.5f,
                                 std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity()}) {
        const std::vector<float> b = with_value(in.beta, 1, bad_beta);
        expect_bad(0, in.q, in.k, in.v, b, in.alpha, weights, out);
    }
    for (const float bad_alpha : {-0.25f, 1.5f,
                                  std::numeric_limits<float>::quiet_NaN()}) {
        const std::vector<float> a = with_value(in.alpha, 1, bad_alpha);
        expect_bad(0, in.q, in.k, in.v, in.beta, a, weights, out);
    }
    // Non-finite q and conv weights.
    const std::vector<float> nan_q =
        with_value(in.q, 2, std::numeric_limits<float>::quiet_NaN());
    expect_bad(0, nan_q, in.k, in.v, in.beta, in.alpha, weights, out);
    const std::vector<float> inf_w =
        with_value(weights, 3, std::numeric_limits<float>::infinity());
    expect_bad(0, in.q, in.k, in.v, in.beta, in.alpha, inf_w, out);

    // The state survived every rejected call.
    std::vector<std::byte> after_bytes(config.snapshot_bytes());
    CHECK(deltanet_snapshot(*state, after_bytes).is_ok());
    CHECK(std::memcmp(before_bytes.data(), after_bytes.data(),
                      before_bytes.size()) == 0);
    report("step validation (state/out untouched on failure)", before);
}

// alpha = 0 with conv_kernel = 1: after arbitrary different histories
// the next output must depend only on the current step, so two states
// primed differently agree bit for bit, and both match the reference.
void test_alpha_zero(MetalContext& context) {
    const int before = failures;
    const DeltaNetConfig config{1, 2, 8, 12, 1};
    auto state_a = make_state(context, config);
    auto state_b = make_state(context, config);
    if (state_a == nullptr || state_b == nullptr) {
        return;
    }
    Rng rng(0xA17A0001u);
    const std::vector<float> weights = make_conv_weights(rng, config);
    CpuRef ref(config);
    const std::size_t out_size =
        static_cast<std::size_t>(config.heads) * config.value_dim;
    const auto run = [&](DeltaNetState& state, CpuRef* ref_ptr,
                         const StepInput& in) {
        std::vector<float> out(out_size, kSentinel);
        CHECK(deltanet_step(state, 0, in.q, in.k, in.v, in.beta, in.alpha,
                            weights, out)
                  .is_ok());
        if (ref_ptr != nullptr) {
            std::vector<float> want;
            ref_ptr->step(0, in.q, in.k, in.v, in.beta, in.alpha, weights,
                          want);
            CHECK(matches(out, want, "alpha0-ref"));
        }
        return out;
    };
    // Prime A and the reference with different histories; B stays fresh
    // but the reference tracks A, so B is compared against A directly.
    for (int i = 0; i < 3; ++i) {
        StepInput in = make_input(rng, config, 1.0f);
        (void)run(*state_a, &ref, in);
        StepInput other = make_input(rng, config, 1.0f);
        std::vector<float> scratch(out_size, kSentinel);
        CHECK(deltanet_step(*state_b, 0, other.q, other.k, other.v,
                            other.beta, other.alpha, weights, scratch)
                  .is_ok());
    }
    StepInput probe = make_input(rng, config, 1.0f);
    for (float& a : probe.alpha) {
        a = 0.0f;
    }
    const std::vector<float> out_a = run(*state_a, &ref, probe);
    const std::vector<float> out_b = run(*state_b, nullptr, probe);
    CHECK(std::memcmp(out_a.data(), out_b.data(),
                      out_a.size() * sizeof(float)) == 0);
    report("alpha=0 depends only on the current step", before);
}

// Long-run finiteness on a tiny config. 100,000 synchronous steps are
// run as-is; the elapsed time is printed by the test.
void test_long_run(MetalContext& context) {
    const int before = failures;
    const DeltaNetConfig config{1, 1, 8, 8, 4};
    auto state = make_state(context, config);
    if (state == nullptr) {
        return;
    }
    Rng rng(0x10CCAFE1u);
    const std::vector<float> weights = make_conv_weights(rng, config);
    const std::vector<float> beta{0.5f};
    const std::vector<float> alpha{0.9f};
    constexpr std::uint32_t kSteps = 100000;
    std::vector<float> q(config.key_dim), k(config.key_dim),
        v(config.value_dim), out(config.value_dim);
    const auto started = std::chrono::steady_clock::now();
    bool finite = true;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
        for (float& x : q) {
            x = rng.unit_half() * 0.5f;
        }
        for (float& x : k) {
            x = rng.unit_half() * 0.5f;
        }
        for (float& x : v) {
            x = rng.unit_half() * 0.5f;
        }
        const Status status = deltanet_step(*state, 0, q, k, v, beta, alpha,
                                            weights, out);
        if (!status.is_ok()) {
            std::printf("long-run step %u failed: %d\n", step,
                        static_cast<int>(status.code));
            finite = false;
            break;
        }
        for (const float value : out) {
            if (!std::isfinite(value)) {
                std::printf("long-run non-finite output at step %u\n", step);
                finite = false;
                break;
            }
        }
        if (!finite) {
            break;
        }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      started)
            .count();
    std::printf("long-run: %u steps in %.2fs (%.0f steps/s)\n", kSteps,
                seconds, seconds > 0.0 ? kSteps / seconds : 0.0);
    CHECK(finite);
    CHECK(state->steps() == kSteps);
    report("100k-step finiteness", before);
}

}  // namespace

int main() {
    auto created = MetalContext::create();
    CHECK(created.has_value());
    if (!created) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created);

    test_default_sizes();
    test_create_validation(*context);
    test_steps_vs_reference(*context);
    test_snapshot_restore_reset(*context);
    test_step_validation(*context);
    test_alpha_zero(*context);
    test_long_run(*context);

    if (failures == 0) {
        std::printf("all deltanet checks passed\n");
        return 0;
    }
    std::printf("%d deltanet check(s) failed\n", failures);
    return 1;
}
