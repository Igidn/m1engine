#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "m1engine/core/status.hpp"

namespace m1engine {

class MetalContext;

// ---------------------------------------------------------------------------
// FP32 gated DeltaNet recurrent state and single-token step.
//
// Recurrence (the contract kernels and tests implement exactly), per
// layer and head, after the short depthwise convolution below has
// produced post-conv q and k (key_dim each) and v (value_dim) from raw
// inputs, with per-head scalars beta in (0, 1] and alpha in [0, 1]
// (alpha = 0 zeroes the carried state before the update, so the output
// then depends only on the current step):
//
//   S <- alpha * S
//   p = S^T k                      (value_dim; p_j = sum_i S[i][j] * k_i)
//   delta = beta * (v - p)         (value_dim)
//   S <- S + k (outer) delta       (S[i][j] += k_i * delta_j)
//   o = S^T q                      (value_dim; o_j = sum_i S[i][j] * q_i)
//
// State layout is row-major [layer][head][key][value], all FP32:
// element (l, h, i, j) is at flat index
// (((l * heads) + h) * key_dim + i) * value_dim + j.
//
// Short depthwise causal convolution (applied inside deltanet_step):
// q, k and v each have their own per-channel kernel of conv_kernel
// taps; there is no cross-channel mixing. For channel c of a branch,
// with raw inputs x_t (current) and retained history, the output is
//
//   y_t = sum_{lag=0}^{conv_kernel-1} w[c][conv_kernel-1-lag] * x_{t-lag}
//
// where w[c][0] multiplies the oldest retained sample and
// w[c][conv_kernel-1] the current one; samples before the start of the
// sequence read as zero (the history is zero-initialised). After each
// step the history shifts so the current raw input becomes the most
// recent retained sample. conv_kernel = 1 is a per-channel scale with
// no history at all.
//
// Conv weight layout passed to deltanet_step, a single span:
//   [branch][channel][tap], branches in q, k, v order. q and k have
//   heads * key_dim channels each, v has heads * value_dim channels,
//   so the span size is (2 * heads * key_dim + heads * value_dim) *
//   conv_kernel. Channel c of a branch is head (c / dim), element
//   (c % dim), where dim is key_dim for q/k and value_dim for v.
//
// Conv (history) state layout, per layer: [branch][channel][slot]
// with branches in q, k, v order, and slot 0 the most recent previous
// raw input, slot conv_kernel-2 the oldest retained one. Its size is
// 3 branches x (heads*dim) x (conv_kernel-1) floats per layer, with
// the per-branch dim as above: (2 * heads * key_dim +
// heads * value_dim) * (conv_kernel - 1) floats per layer. It is zero
// for conv_kernel = 1.
//
// Sizes, computed from the config (never hardcoded):
//   state floats  = layers * heads * key_dim * value_dim
//   conv floats   = layers * (2*heads*key_dim + heads*value_dim)
//                   * (conv_kernel - 1)
//   snapshot bytes = 4 * (state floats + conv floats), laid out as the
//   recurrent state bytes first, then the conv state bytes, both in
//   the layouts above.
//
// At the default config (30 layers, 32 heads, key_dim = value_dim =
// 128, conv_kernel = 4):
//   state = 30 * 32 * 128 * 128 * 4 B = 62,914,560 B (60 MiB)
//   conv  = 30 * (2*32*128 + 32*128) * 3 * 4 B = 4,423,680 B (~4.2 MiB)
//   snapshot = 67,338,240 B. Keeping one snapshot copy of the live
//   state therefore holds about twice the 60 MiB recurrent state plus
//   its conv history (~126 MiB class in total).
//
// Buffer ownership and allocation: deltanet_create allocates the
// recurrent state, the conv history, and every scratch buffer the
// step path needs (raw inputs, beta/alpha, conv weights, post-conv
// q/k/v, delta, and output), all as shared Metal buffers owned by the
// DeltaNetState. deltanet_step performs no allocation: it copies the
// host spans into that preallocated scratch and encodes two kernel
// dispatches into one synchronous command batch (conv, then the
// recurrence step), waiting for completion before returning, so `out`
// holds its final values and the state update is visible when the call
// returns Ok. A DeltaNetState is used from a single thread (the graph
// thread); it is not thread-safe.
//
// Non-finite input policy: deltanet_step rejects any non-finite
// (NaN or infinite) value in q, k, v, beta, alpha, or conv_weights as
// InvalidArgument before encoding anything; the state, the conv
// history, and `out` are then untouched. Finite inputs can still
// overflow to non-finite outputs through the recurrence itself; those
// are propagated as computed, not checked per step.
//
// Validation (nothing is encoded and `out` is untouched on failure):
//   layer >= layers                                             -> InvalidArgument
//   q/k size != heads*key_dim, v/out != heads*value_dim,
//   beta/alpha size != heads,
//   conv_weights size != (2*heads*key_dim + heads*value_dim)
//                        * conv_kernel                         -> InvalidArgument
//   beta outside (0, 1], alpha outside [0, 1], any non-finite
//   input value                                                 -> InvalidArgument
// Snapshot and restore require out/in size exactly snapshot_bytes();
// any other size is InvalidArgument and nothing is read or written.
// ---------------------------------------------------------------------------

struct DeltaNetConfig {
    std::uint32_t layers = 30;
    std::uint32_t heads = 32;
    std::uint32_t key_dim = 128;
    std::uint32_t value_dim = 128;
    std::uint32_t conv_kernel = 4;

    // Element counts. Saturating: a product beyond uint64_t range
    // reports UINT64_MAX; configs that pass create-time validation
    // never saturate (see the caps in deltanet_create).
    [[nodiscard]] constexpr std::uint64_t state_floats() const noexcept {
        return mul_sat(mul_sat(mul_sat(layers, heads), key_dim), value_dim);
    }
    [[nodiscard]] constexpr std::uint64_t conv_channels() const noexcept {
        // Per layer: q channels + k channels + v channels.
        return add_sat(mul_sat(2, mul_sat(heads, key_dim)),
                       mul_sat(heads, value_dim));
    }
    [[nodiscard]] constexpr std::uint64_t conv_floats() const noexcept {
        return mul_sat(mul_sat(layers, conv_channels()),
                       conv_kernel > 0 ? conv_kernel - 1 : 0);
    }
    [[nodiscard]] constexpr std::uint64_t state_bytes() const noexcept {
        return mul_sat(state_floats(), sizeof(float));
    }
    [[nodiscard]] constexpr std::uint64_t conv_state_bytes() const noexcept {
        return mul_sat(conv_floats(), sizeof(float));
    }
    [[nodiscard]] constexpr std::uint64_t snapshot_bytes() const noexcept {
        return add_sat(state_bytes(), conv_state_bytes());
    }

private:
    [[nodiscard]] static constexpr std::uint64_t mul_sat(
        std::uint64_t a, std::uint64_t b) noexcept {
        if (a != 0 && b > UINT64_MAX / a) {
            return UINT64_MAX;
        }
        return a * b;
    }
    [[nodiscard]] static constexpr std::uint64_t add_sat(
        std::uint64_t a, std::uint64_t b) noexcept {
        return b > UINT64_MAX - a ? UINT64_MAX : a + b;
    }
};

// FP32 recurrent state (plus conv history) for DeltaNetConfig.
// Owns the Metal buffers; created only by deltanet_create.
class DeltaNetState {
public:
    ~DeltaNetState();

    DeltaNetState(const DeltaNetState&) = delete;
    DeltaNetState& operator=(const DeltaNetState&) = delete;
    DeltaNetState(DeltaNetState&&) = delete;
    DeltaNetState& operator=(DeltaNetState&&) = delete;

    [[nodiscard]] const DeltaNetConfig& config() const noexcept;
    [[nodiscard]] std::uint64_t state_bytes() const noexcept;
    [[nodiscard]] std::uint64_t conv_state_bytes() const noexcept;
    [[nodiscard]] std::uint64_t snapshot_bytes() const noexcept;
    // Successful deltanet_step calls (failed validation not counted).
    [[nodiscard]] std::uint64_t steps() const noexcept;

private:
    DeltaNetState();

    struct Impl;
    std::unique_ptr<Impl> impl_;
    DeltaNetConfig config_{};

    friend Result<std::unique_ptr<DeltaNetState>> deltanet_create(
        MetalContext&, DeltaNetConfig);
    friend Status deltanet_step(DeltaNetState&, std::uint32_t,
                                std::span<const float>, std::span<const float>,
                                std::span<const float>, std::span<const float>,
                                std::span<const float>, std::span<const float>,
                                std::span<float>);
    friend Status deltanet_snapshot(const DeltaNetState&,
                                    std::span<std::byte>);
    friend Status deltanet_restore(DeltaNetState&,
                                   std::span<const std::byte>);
    friend Status deltanet_reset(DeltaNetState&);
};

// Validates the config and allocates all state and scratch buffers
// (zero-initialised). Caps, chosen so the default (: 15,728,640 FP32
// state elements) sits far inside them: layers in [1, 256], heads in
// [1, 256], key_dim and value_dim in [1, 1024], conv_kernel in
// [1, 32], and at most 2^28 recurrent state elements and 2^28 conv
// history elements (1 GiB FP32 each).
// Out-of-range values report InvalidArgument; buffer allocation
// failure reports OutOfMemory; a missing kernel reports Unsupported.
[[nodiscard]] Result<std::unique_ptr<DeltaNetState>> deltanet_create(
    MetalContext& context, DeltaNetConfig config);

// One recurrent step for `layer` (see the recurrence at the top of
// this header). q and k are raw (pre-conv) spans of heads*key_dim,
// v is raw heads*value_dim, beta and alpha are per-head spans of
// heads, conv_weights is one span laid out as documented above, and
// out receives heads*value_dim post-recurrence values.
[[nodiscard]] Status deltanet_step(DeltaNetState& state, std::uint32_t layer,
                                   std::span<const float> q,
                                   std::span<const float> k,
                                   std::span<const float> v,
                                   std::span<const float> beta,
                                   std::span<const float> alpha,
                                   std::span<const float> conv_weights,
                                   std::span<float> out);

// Copies recurrent state bytes followed by conv state bytes into
// `out`. `out` must be exactly state.snapshot_bytes().
[[nodiscard]] Status deltanet_snapshot(const DeltaNetState& state,
                                       std::span<std::byte> out);

// Inverse of deltanet_snapshot. `in` must be exactly
// state.snapshot_bytes(); on failure the state is untouched.
[[nodiscard]] Status deltanet_restore(DeltaNetState& state,
                                      std::span<const std::byte> in);

// Zeroes the recurrent state and the conv history, returning the
// state to its just-created contents.
[[nodiscard]] Status deltanet_reset(DeltaNetState& state);

}  // namespace m1engine
