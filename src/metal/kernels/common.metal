// Shared Metal kernel header for the engine.
//
// Everything in this file is meant to be compiled into the single
// engine metallib and shared by later kernels: the page size used by
// the memory arena, a small alignment helper, and one trivial kernel
// that exercises the full pipeline today. Host-side structs are not
// duplicated here; kernel argument buffers stay defined per kernel.

#include <metal_stdlib>

using namespace metal;

// Host page size on Apple silicon; the arena allocates in these units.
[[maybe_unused]] constant uint m1engine_k_page_size = 4096;

// Rounds `value` up to the next multiple of `alignment`
// (alignment must be a non-zero power of two).
inline uint m1engine_align_up(uint value, uint alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

// Trivial bounds-checked kernel used to prove device, queue, library,
// and pipeline creation end to end. Adds 0.0f to each element, so the
// buffer contents are unchanged when it runs.
kernel void m1engine_common_noop(device float* data [[buffer(0)]],
                                 constant uint& count [[buffer(1)]],
                                 uint tid [[thread_position_in_grid]]) {
    if (tid < count) {
        data[tid] += 0.0f;
    }
}
