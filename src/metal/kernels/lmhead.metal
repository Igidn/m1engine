// Hyper-connection collapse for the LM head stage.
//
// m1engine_collapse_hc reduces the 4 residual streams of a
// hyper-connection group to a single hidden vector:
//   out[d] = sum_i weights[i] * streams[i * hidden + d]
// Streams are stream-major (stream 0 first) and weights[i] is the mix
// coefficient of stream i; the host passes the uniform 1/4 weights
// explicitly when the caller supplied none. Weights may be negative
// (ordinary mix coefficients); the host validates finiteness before
// dispatch, so the kernel performs no checks.
//
// Buffers:
//   buffer(0): streams, 4 * hidden floats, stream-major
//   buffer(1): weights, exactly 4 floats
//   buffer(2): out, hidden floats
//   buffer(3): constant M1CollapseParams (below)
//
// Parallelization: one thread per output element, grid-strided by the
// total thread count the host dispatched, so any hidden width works
// with any grid size. No intermediate buffer is formed; the four
// products are accumulated in a register in stream order 0,1,2,3.

#include <metal_stdlib>

using namespace metal;

struct M1CollapseParams {
    uint hidden;  // floats per stream (and in out)
    uint stride;  // total threads in the grid (grid-stride step)
};

kernel void m1engine_collapse_hc(device const float* streams [[buffer(0)]],
                                 device const float* weights [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant M1CollapseParams& params [[buffer(3)]],
                                 uint tid [[thread_position_in_grid]]) {
    const uint hidden = params.hidden;
    for (uint d = tid; d < hidden; d += params.stride) {
        float acc = weights[0] * streams[d];
        acc += weights[1] * streams[hidden + d];
        acc += weights[2] * streams[2 * hidden + d];
        acc += weights[3] * streams[3 * hidden + d];
        out[d] = acc;
    }
}
