#!/usr/bin/env python3
"""Regenerate the golden dequantization vectors in this directory.

The vectors are produced independently of the engine's own code: this
script extracts the scalar (generic, non-SIMD) reference
dequantize_row_* functions, the get_scale_min_k4 helper, and the
grid/codebook tables from a local checkout of the public llama.cpp
reference project (MIT licensed), stitches them into a small standalone
C program with minimal stub block structs, fills seven blocks per
type with seeded pseudo-random bytes (splitmix64, seed fixed below;
scale fields are then pinned, one pattern per block, to subnormal-min,
subnormal-max, smallest-normal, zero, negative, max-normal and -0
fp16 bit patterns -- cycling every pattern at every scale offset,
with Q4_K/Q5_K dmin offset by one step -- and BF16 exponents of
all-ones are cleared), runs the reference dequantizers, and writes
one binary file per type. fp16 scale decoding inside the reference
functions uses ggml_compute_fp16_to_fp32 extracted verbatim from the
reference ggml-impl.h, so subnormal scales are covered by ground
truth that shares no conversion code with the engine.

Output file format (<TYPE>.bin), all little-endian:
    uint32 num_blocks (7), uint32 block_bytes, uint32 block_values,
    then num_blocks * block_bytes of input block bytes,
    then num_blocks * block_values float32 expected outputs.

Usage: python3 generate.py [path-to-reference-checkout]
The reference checkout defaults to /tmp/llama.cpp. The generated C
program is built in a temporary directory; only the .bin files are
written here. The engine test compares its CPU dequantizer against
these files bit-for-bit.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

# (file stem, block_bytes, block_values, reference function or "bf16")
TYPES = [
    ("IQ2_XXS", 66, 256, "dequantize_row_iq2_xxs"),
    ("IQ2_XS", 74, 256, "dequantize_row_iq2_xs"),
    ("IQ2_S", 82, 256, "dequantize_row_iq2_s"),
    ("IQ3_S", 110, 256, "dequantize_row_iq3_s"),
    ("IQ4_XS", 136, 256, "dequantize_row_iq4_xs"),
    ("IQ4_NL", 18, 32, "dequantize_row_iq4_nl"),
    ("Q4_K", 144, 256, "dequantize_row_q4_K"),
    ("Q5_K", 176, 256, "dequantize_row_q5_K"),
    ("Q6_K", 210, 256, "dequantize_row_q6_K"),
    ("Q8_0", 34, 32, "dequantize_row_q8_0"),
    ("BF16", 2, 1, "bf16"),
]

TABLES = [
    ("uint8_t", "kmask_iq2xs", 8),
    ("uint8_t", "ksigns_iq2xs", 128),
    ("uint64_t", "iq2xxs_grid", 256),
    ("uint64_t", "iq2xs_grid", 512),
    ("uint64_t", "iq2s_grid", 1024),
    ("uint32_t", "iq3s_grid", 512),
    ("int8_t", "kvalues_iq4nl", 16),
]

SEED = 0x4D31454E47494E45  # fixed across runs; part of the format


def extract_table(header_text, name):
    m = re.search(
        r"GGML_TABLE_BEGIN\([^,]+,\s*" + name + r"\s*,[^)]+\)\s*(.*?)\s*GGML_TABLE_END\(\)",
        header_text,
        re.S,
    )
    if not m:
        raise SystemExit(f"table {name} not found in reference header")
    return m.group(1).strip()


def extract_by_prefix(c_text, prefix):
    start = c_text.index(prefix)
    brace = c_text.index("{", start)
    depth = 0
    for i in range(brace, len(c_text)):
        if c_text[i] == "{":
            depth += 1
        elif c_text[i] == "}":
            depth -= 1
            if depth == 0:
                return c_text[start : i + 1]
    raise SystemExit(f"function at {prefix!r} has unbalanced braces")


def extract_function(c_text, name):
    start = c_text.index(f"void {name}(")
    brace = c_text.index("{", start)
    depth = 0
    for i in range(brace, len(c_text)):
        if c_text[i] == "{":
            depth += 1
        elif c_text[i] == "}":
            depth -= 1
            if depth == 0:
                return c_text[start : i + 1]
    raise SystemExit(f"function {name} has unbalanced braces")


def extract_helper(c_text, name):
    start = c_text.index(f"static inline void {name}(")
    brace = c_text.index("{", start)
    depth = 0
    for i in range(brace, len(c_text)):
        if c_text[i] == "{":
            depth += 1
        elif c_text[i] == "}":
            depth -= 1
            if depth == 0:
                return c_text[start : i + 1]
    raise SystemExit(f"helper {name} has unbalanced braces")


PRELUDE = r"""
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGML_RESTRICT restrict
#define QK_K 256
#define QK4_NL 32
#define QK8_0 32

typedef uint16_t ggml_half;
typedef uint16_t ggml_fp16_t;

/* binary16 -> binary32 uses ggml_compute_fp16_to_fp32 and its
 * fp32_from_bits/fp32_to_bits helpers, extracted verbatim from the
 * reference ggml-impl.h at generation time (see main()). */
#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)

static void bf16_to_fp32_row(const uint16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint32_t bits = (uint32_t) x[i] << 16;
        memcpy(&y[i], &bits, sizeof(float));
    }
}

typedef struct { uint16_t d; int8_t qs[32]; } block_q8_0;
typedef struct { uint16_t d; uint8_t qs[16]; } block_iq4_nl;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; } block_q4_K;
typedef struct { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; } block_q5_K;
typedef struct { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; } block_q6_K;
typedef struct { uint16_t d; uint16_t qs[32]; } block_iq2_xxs;
typedef struct { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; } block_iq2_xs;
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; } block_iq2_s;
typedef struct { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; } block_iq3_s;
typedef struct { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; } block_iq4_xs;

_Static_assert(sizeof(block_q8_0) == 34, "q8_0 size");
_Static_assert(sizeof(block_iq4_nl) == 18, "iq4_nl size");
_Static_assert(sizeof(block_q4_K) == 144, "q4_K size");
_Static_assert(sizeof(block_q5_K) == 176, "q5_K size");
_Static_assert(sizeof(block_q6_K) == 210, "q6_K size");
_Static_assert(sizeof(block_iq2_xxs) == 66, "iq2_xxs size");
_Static_assert(sizeof(block_iq2_xs) == 74, "iq2_xs size");
_Static_assert(sizeof(block_iq2_s) == 82, "iq2_s size");
_Static_assert(sizeof(block_iq3_s) == 110, "iq3_s size");
_Static_assert(sizeof(block_iq4_xs) == 136, "iq4_xs size");
"""

MAIN = r"""
static uint64_t rng_state;
static uint64_t rng_next(void) {
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void put_u16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

static void put_u32(FILE * f, uint32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    fwrite(b, 1, 4, f);
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen <outdir>\n"); return 1; }
    const char * dir = argv[1];
    const struct { const char * name; int bytes; int values; int kind; } types[] = {
__TYPE_ROWS__
    };
    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
        const int nb = 7; /* one block per scale pattern (see below) */
        const int bb = types[t].bytes;
        const int bv = types[t].values;
        uint8_t * in = malloc((size_t) nb * bb);
        float * out = malloc((size_t) nb * bv * sizeof(float));
        rng_state = SEED_VALUE + 0x100000001B3ULL * (uint64_t) (t + 1);
        for (int i = 0; i < nb * bb; ++i) in[i] = (uint8_t) (rng_next() & 0xff);
        /* Pin scale fields to a cycle of fp16 bit patterns covering
         * subnormal-min (0x0001), subnormal-max (0x03ff), smallest
         * normal (0x0400), zero, negative (-1.0), max normal (0x7bff)
         * and -0. nb equals the pattern count, so every pattern
         * appears at every scale offset; dmin is offset by one step
         * so the patterns also cycle there. */
        static const uint16_t scale_patterns[] = {
            0x0001, 0x03ff, 0x0400, 0x0000, 0xbc00, 0x7bff, 0x8000,
        };
        const int npat = (int) (sizeof(scale_patterns) / sizeof(scale_patterns[0]));
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = in + (size_t) b * bb;
            uint16_t d = scale_patterns[b % npat];
            switch (types[t].kind) {
                case 0: case 1: case 2: case 3: case 4: case 5: case 9:
                    put_u16(blk, d); break;
                case 6: case 7: /* Q4_K, Q5_K: d and dmin */
                    put_u16(blk, d);
                    put_u16(blk + 2, scale_patterns[(b + 1) % npat]);
                    break;
                case 8: /* Q6_K: d at offset 208 */
                    put_u16(blk + 208, d); break;
                case 10: /* BF16: keep every exponent finite */
                    break;
            }
            if (types[t].kind == 10) {
                uint16_t u;
                memcpy(&u, blk, 2);
                if (((u >> 7) & 0x7f) == 0x7f) u = (uint16_t) (u & ~0x0080u);
                put_u16(blk, u);
            }
        }
        switch (types[t].kind) {
            case 0: dequantize_row_iq2_xxs((const block_iq2_xxs *) in, out, nb * bv); break;
            case 1: dequantize_row_iq2_xs((const block_iq2_xs *) in, out, nb * bv); break;
            case 2: dequantize_row_iq2_s((const block_iq2_s *) in, out, nb * bv); break;
            case 3: dequantize_row_iq3_s((const block_iq3_s *) in, out, nb * bv); break;
            case 4: dequantize_row_iq4_xs((const block_iq4_xs *) in, out, nb * bv); break;
            case 5: dequantize_row_iq4_nl((const block_iq4_nl *) in, out, nb * bv); break;
            case 6: dequantize_row_q4_K((const block_q4_K *) in, out, nb * bv); break;
            case 7: dequantize_row_q5_K((const block_q5_K *) in, out, nb * bv); break;
            case 8: dequantize_row_q6_K((const block_q6_K *) in, out, nb * bv); break;
            case 9: dequantize_row_q8_0((const block_q8_0 *) in, out, nb * bv); break;
            case 10: bf16_to_fp32_row((const uint16_t *) in, out, nb * bv); break;
        }
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s.bin", dir, types[t].name);
        FILE * f = fopen(path, "wb");
        if (!f) { perror(path); return 1; }
        put_u32(f, (uint32_t) nb);
        put_u32(f, (uint32_t) bb);
        put_u32(f, (uint32_t) bv);
        fwrite(in, 1, (size_t) nb * bb, f);
        fwrite(out, sizeof(float), (size_t) nb * bv, f);
        fclose(f);
        free(in);
        free(out);
    }
    return 0;
}
"""


def main():
    ref_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/llama.cpp")
    header = (ref_root / "ggml/src/ggml-common.h").read_text()
    quants = (ref_root / "ggml/src/ggml-quants.c").read_text()
    impl = (ref_root / "ggml/src/ggml-impl.h").read_text()

    parts = [PRELUDE]
    # The reference fp16->fp32 algorithm, extracted verbatim (incl.
    # subnormal handling) instead of a hand-written conversion.
    for prefix in (
        "static inline float fp32_from_bits(",
        "static inline uint32_t fp32_to_bits(",
        "static inline float ggml_compute_fp16_to_fp32(",
    ):
        parts.append(extract_by_prefix(impl, prefix))
    for ctype, name, size in TABLES:
        body = extract_table(header, name)
        parts.append(f"static const {ctype} {name}[{size}] = {{\n{body}\n}};")
    parts.append(extract_helper(quants, "get_scale_min_k4"))
    for _, _, _, fn in TYPES:
        if fn != "bf16":
            parts.append(extract_function(quants, fn))
    rows = ",\n".join(
        f'        {{"{name}", {bb}, {bv}, {i}}}'
        for i, (name, bb, bv, _) in enumerate(TYPES)
    )
    main_c = MAIN.replace("__TYPE_ROWS__", rows).replace(
        "SEED_VALUE", f"0x{SEED:016X}ULL"
    )
    parts.append(main_c)
    program = "\n\n".join(parts)

    out_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "gen.c"
        exe = Path(tmp) / "gen"
        src.write_text(program)
        subprocess.run(
            ["cc", "-O2", "-std=c11", str(src), "-o", str(exe), "-lm"],
            check=True,
        )
        subprocess.run([str(exe), str(out_dir)], check=True)
    print(f"wrote {len(TYPES)} golden files to {out_dir}")


if __name__ == "__main__":
    main()
