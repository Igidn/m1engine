// FP32 gated DeltaNet: depthwise short conv, then one recurrent step.
//
// Two kernels, dispatched back to back in one command batch by the
// host (conv first; dispatch order inside one encoder makes the step
// kernel see the conv output):
//
//   m1engine_deltanet_conv
//     Per-channel causal depthwise convolution over raw q/k/v. One
//     thread per channel of the stepped layer (q channels, then k,
//     then v). Each thread reads its channel's raw current input, its
//     retained history, and its conv_kernel taps, writes the post-conv
//     value, and shifts its own history by one sample. No threadgroup
//     memory is used.
//
//   m1engine_deltanet_step
//     The recurrence for every head of the stepped layer: one
//     threadgroup per head. A 128x128 FP32 head is 64 KB and must
//     never be materialized in threadgroup memory (the limit is
//     32 KB), so this kernel declares NO threadgroup arrays at all:
//     the state stays in its device buffer and threads stream its
//     elements through registers, strided three ways (decay over all
//     key*value elements, prediction/output with one lane per value
//     element summing serially over key, and the outer-product update
//     over all elements). The only cross-lane value, delta, passes
//     through a device scratch buffer. Threadgroup memory use is
//     therefore 0 bytes of explicit arrays, independent of head size.
//
//     Per head, in order (see the host header for the contract):
//       S <- alpha * S
//       p_j = sum_i S[i][j] * k_i          (serial over i, per lane j)
//       delta_j = beta * (v_j - p_j)       (device scratch)
//       S[i][j] += k_i * delta_j           (strided over i, j)
//       o_j = sum_i S[i][j] * q_i          (serial over i, per lane j)
//     threadgroup barriers (device memory flags) separate the phases
//     because different phases assign different lanes to a state
//     element.
//
// Buffers, conv kernel:
//   buffer(0): conv history, device float*
//   buffer(1): raw q,  buffer(2): raw k,  buffer(3): raw v
//   buffer(4): conv weights
//   buffer(5): post-conv q out, buffer(6): post-conv k out,
//   buffer(7): post-conv v out
//   buffer(8): constant M1DeltanetConvParams
//
// Buffers, step kernel:
//   buffer(0): recurrent state, device float*
//   buffer(1): post-conv q, buffer(2): post-conv k, buffer(3): post-conv v
//   buffer(4): beta per head, buffer(5): alpha per head
//   buffer(6): delta scratch (heads * value_dim), device float*
//   buffer(7): output (heads * value_dim), device float*
//   buffer(8): constant M1DeltanetStepParams
//
// Both kernels index with 64-bit arithmetic so large configs cannot
// wrap a 32-bit offset.

#include <metal_stdlib>

using namespace metal;

struct M1DeltanetConvParams {
    uint layer;
    uint heads;
    uint key_dim;
    uint value_dim;
    uint conv_kernel;
    uint q_channels;    // heads * key_dim
    uint k_channels;    // heads * key_dim
    uint v_channels;    // heads * value_dim
    uint total_channels;
};

struct M1DeltanetStepParams {
    uint layer;
    uint heads;
    uint key_dim;
    uint value_dim;
};

kernel void m1engine_deltanet_conv(
    device float* conv_state [[buffer(0)]],
    device const float* raw_q [[buffer(1)]],
    device const float* raw_k [[buffer(2)]],
    device const float* raw_v [[buffer(3)]],
    device const float* conv_weights [[buffer(4)]],
    device float* out_q [[buffer(5)]],
    device float* out_k [[buffer(6)]],
    device float* out_v [[buffer(7)]],
    constant M1DeltanetConvParams& params [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= params.total_channels) {
        return;
    }
    const uint taps = params.conv_kernel;
    const uint history = taps - 1;  // 0 when conv_kernel == 1

    // Resolve branch, channel within the branch, and the base offsets
    // of the raw input, weights, history, and output for this thread.
    uint channel = gid;
    ulong weight_base = 0;
    ulong history_branch_base = 0;  // within one layer's history slice
    device float* out_ptr = nullptr;
    device const float* raw_ptr = nullptr;
    if (gid < params.q_channels) {
        channel = gid;
        raw_ptr = raw_q;
        out_ptr = out_q;
        weight_base = 0;
        history_branch_base = 0;
    } else if (gid < params.q_channels + params.k_channels) {
        channel = gid - params.q_channels;
        raw_ptr = raw_k;
        out_ptr = out_k;
        weight_base = ulong(params.q_channels) * taps;
        history_branch_base = ulong(params.q_channels) * history;
    } else {
        channel = gid - params.q_channels - params.k_channels;
        raw_ptr = raw_v;
        out_ptr = out_v;
        weight_base =
            ulong(params.q_channels + params.k_channels) * taps;
        history_branch_base =
            ulong(params.q_channels + params.k_channels) * history;
    }

    const float current = raw_ptr[channel];
    const ulong weights = weight_base + ulong(channel) * taps;
    // History for this channel: history_base + slot, slot 0
    // most recent previous sample. Per layer stride is
    // total_channels * (taps - 1) floats.
    const ulong history_base =
        ulong(params.layer) * ulong(params.total_channels) * history +
        history_branch_base + ulong(channel) * history;

    // y = sum_lag w[taps-1-lag] * x_{t-lag}; lag 0 is current.
    float acc = conv_weights[weights + (taps - 1)] * current;
    for (uint slot = 0; slot < history; ++slot) {
        const uint lag = slot + 1;
        acc += conv_weights[weights + (taps - 1 - lag)] *
               conv_state[history_base + slot];
    }
    out_ptr[channel] = acc;

    // Shift history: descending so each old slot is read before it is
    // overwritten. Only this thread touches this channel's history.
    for (uint slot = history; slot > 1; --slot) {
        conv_state[history_base + slot - 1] =
            conv_state[history_base + slot - 2];
    }
    if (history > 0) {
        conv_state[history_base] = current;
    }
}

kernel void m1engine_deltanet_step(
    device float* state [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device const float* alpha [[buffer(5)]],
    device float* delta [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant M1DeltanetStepParams& params [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    const ulong kd = params.key_dim;
    const ulong vd = params.value_dim;
    const ulong head_base =
        (ulong(params.layer) * params.heads + head) * kd * vd;
    const ulong elems = kd * vd;
    const float a = alpha[head];
    const float b = beta[head];
    device const float* q_head = q + ulong(head) * kd;
    device const float* k_head = k + ulong(head) * kd;
    device const float* v_head = v + ulong(head) * vd;
    device float* delta_head = delta + ulong(head) * vd;
    device float* out_head = out + ulong(head) * vd;

    // Phase 1: decay, strided over every state element of this head.
    for (ulong e = lid; e < elems; e += tg_size) {
        state[head_base + e] *= a;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Phase 2: prediction p = S^T k and delta, one lane per value
    // element (strided), each lane summing key_dim serially.
    for (ulong j = lid; j < vd; j += tg_size) {
        float p = 0.0f;
        for (ulong i = 0; i < kd; ++i) {
            p += state[head_base + i * vd + j] * k_head[i];
        }
        delta_head[j] = b * (v_head[j] - p);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Phase 3: outer-product update, strided over every element.
    for (ulong e = lid; e < elems; e += tg_size) {
        const ulong i = e / vd;
        const ulong j = e % vd;
        state[head_base + e] += k_head[i] * delta_head[j];
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Phase 4: output o = S^T q, one lane per value element.
    for (ulong j = lid; j < vd; j += tg_size) {
        float o = 0.0f;
        for (ulong i = 0; i < kd; ++i) {
            o += state[head_base + i * vd + j] * q_head[i];
        }
        out_head[j] = o;
    }
}
