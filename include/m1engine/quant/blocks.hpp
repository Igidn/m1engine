#pragma once

#include <cstddef>
#include <cstdint>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"

namespace m1engine {

// ---------------------------------------------------------------------------
// Quantized block codecs.
//
// Exact byte layouts, block sizes, and dequantization arithmetic for the
// eleven quant types shipped in the engine's GGUF files. The layouts and
// the grid/codebook constant tables follow the public GGUF quant
// definitions as implemented by the llama.cpp reference project (MIT);
// the constant tables are facts of the on-disk format, reimplemented
// here faithfully rather than copied as source files.
//
// CPU dequantization mirrors, operation for operation and in the same
// order, the scalar (generic, non-SIMD) reference dequantize_row_*
// functions of that project. The portable scalar path is the reference:
// architecture-specific variants may contract multiply-adds differently
// (FMA), so they are not used as the bit-exactness anchor. On the CPU
// path every operation below is a plain float multiply/subtract in the
// reference order, which makes the output bit-exact against goldens
// produced by that scalar reference for all eleven types, IQ types
// included.
//
// Blocks are little-endian as stored. The host is little-endian arm64,
// but multi-byte fields are still decoded with explicit little-endian
// loads (memcpy + byte assembly) so nothing depends on struct padding
// or host aliasing rules.
//
// Metal dequantization (src/metal/kernels/dequant.metal) implements the
// same formulas with the same operation order. Metal is not required to
// be bit-exact against the CPU path: the compiler may contract a
// multiply and a subtract into an FMA, so Metal results are compared
// with a relative tolerance (see the kernel file), not bit equality.
// ---------------------------------------------------------------------------

// Size of one quantization block: how many float values it expands to
// (`values`) and how many bytes it occupies on disk (`bytes`).
// {0, 0} for QuantType::Unknown and for any out-of-enum value.
struct BlockLayout {
    std::uint32_t values = 0;
    std::uint32_t bytes = 0;
};

// Layout of a single block of `type`.
[[nodiscard]] BlockLayout block_layout(QuantType type) noexcept;

// Bytes occupied by one block of `type` (0 when unsupported).
[[nodiscard]] std::uint32_t block_bytes(QuantType type) noexcept;

// Number of float values one block of `type` expands to (0 when
// unsupported).
[[nodiscard]] std::uint32_t block_values(QuantType type) noexcept;

// Short name of a quant type: "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S",
// "IQ4_XS", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", or
// "Unknown" for QuantType::Unknown / out-of-enum values.
[[nodiscard]] const char* quant_name(QuantType type) noexcept;

// True for the eleven real quant types above; false for
// QuantType::Unknown and any out-of-enum value.
[[nodiscard]] bool quant_is_supported(QuantType type) noexcept;

// Dequantizes `n` values (n / block_values(type) whole blocks) from
// `src` into `dst`.
//
// Validation, in this order:
//   * unsupported `type`                      -> Unsupported
//   * null `src` or `dst`                     -> InvalidArgument
//   * n == 0 or n % block_values(type) != 0   -> InvalidArgument
//   * src_bytes != (n / block_values) *
//     block_bytes(type), exactly              -> InvalidArgument
// On any error nothing is written to `dst`. No exceptions escape this
// API; failures are reported as Status values with literal messages.
[[nodiscard]] Status dequantize_row_cpu(QuantType type, const void* src,
                                        std::size_t src_bytes, float* dst,
                                        std::size_t n);

}  // namespace m1engine
