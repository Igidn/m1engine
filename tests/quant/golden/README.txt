Golden dequantization vectors
=============================

One `<TYPE>.bin` per supported quant type, seven blocks each. Layout
(all little-endian): uint32 num_blocks, uint32 block_bytes,
uint32 block_values, then the input block bytes, then that many
float32 expected outputs produced by the reference dequantizer.

How they were produced
----------------------
By `generate.py` in this directory, which builds a standalone C
program from the scalar (generic, non-SIMD) reference
dequantize_row_* functions, the get_scale_min_k4 helper, and the
grid/codebook tables of a local checkout of the public llama.cpp
reference project (MIT licensed), with minimal stub block structs.
The fp16->fp32 conversion inside the reference functions is the
reference ggml_compute_fp16_to_fp32 extracted verbatim from
ggml-impl.h, so subnormal scales are covered by ground truth that
shares no conversion code with the engine. Inputs are seeded
pseudo-random bytes (splitmix64; see the seed and the per-type
stream derivation in generate.py). Scale fields are then pinned,
one pattern per block (seven blocks cycle every pattern at every
scale offset; Q4_K/Q5_K dmin is offset by one step), to fp16
subnormal-min, subnormal-max, smallest-normal, zero, negative,
max-normal and -0 bit patterns, and BF16 exponents of all-ones are
cleared, so every expected output is finite. The generator program
itself is not
committed; regenerate with:

    python3 generate.py [path-to-reference-checkout]

(default checkout path /tmp/llama.cpp). The vectors are independent
of the engine implementation under test: the C++ test loads them and
compares the CPU dequantizer bit-for-bit.
