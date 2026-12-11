// Checks for the quant block codecs: block layouts for all eleven
// types, bit-exact CPU dequantization against golden vectors produced
// independently by the reference dequantizers (see golden/README.txt),
// hand-computed spot checks, argument validation, and Metal kernel
// results against the same goldens within a relative tolerance.
// Objective-C++ because the Metal test uses MetalContext, an
// ObjC++-only header.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/metal/context.hpp"
#include "m1engine/quant/blocks.hpp"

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

struct Golden {
    std::uint32_t blocks = 0;
    std::vector<std::uint8_t> input;
    std::vector<float> expected;
};

std::uint32_t read_u32_le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) |
           (static_cast<std::uint32_t>(p[3]) << 24);
}

// Loads one golden file: uint32 num_blocks, uint32 block_bytes,
// uint32 block_values, input bytes, then float32 expected outputs.
bool load_golden(QuantType type, Golden& out) {
    const std::string path = std::string(M1ENGINE_QUANT_GOLDEN_DIR) + "/" +
                             quant_name(type) + ".bin";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        std::printf("cannot open golden file %s\n", path.c_str());
        return false;
    }
    std::vector<std::uint8_t> bytes;
    std::uint8_t chunk[4096];
    std::size_t got = 0;
    while ((got = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
        bytes.insert(bytes.end(), chunk, chunk + got);
    }
    std::fclose(f);
    if (bytes.size() < 12) {
        return false;
    }
    const std::uint32_t blocks = read_u32_le(bytes.data());
    const std::uint32_t bb = read_u32_le(bytes.data() + 4);
    const std::uint32_t bv = read_u32_le(bytes.data() + 8);
    const BlockLayout layout = block_layout(type);
    if (blocks == 0 || bb != layout.bytes || bv != layout.values) {
        std::printf("golden header mismatch for %s\n", quant_name(type));
        return false;
    }
    const std::size_t in_bytes = static_cast<std::size_t>(blocks) * bb;
    const std::size_t out_bytes = static_cast<std::size_t>(blocks) * bv * 4;
    if (bytes.size() != 12 + in_bytes + out_bytes) {
        std::printf("golden size mismatch for %s\n", quant_name(type));
        return false;
    }
    out.blocks = blocks;
    out.input.assign(bytes.begin() + 12, bytes.begin() + 12 + in_bytes);
    out.expected.resize(static_cast<std::size_t>(blocks) * bv);
    std::memcpy(out.expected.data(), bytes.data() + 12 + in_bytes, out_bytes);
    return true;
}

struct TypeCase {
    QuantType type;
    const char* name;
    std::uint32_t values;
    std::uint32_t bytes;
};

constexpr TypeCase kCases[] = {
    {QuantType::IQ2_XXS, "IQ2_XXS", 256, 66},
    {QuantType::IQ2_XS, "IQ2_XS", 256, 74},
    {QuantType::IQ2_S, "IQ2_S", 256, 82},
    {QuantType::IQ3_S, "IQ3_S", 256, 110},
    {QuantType::IQ4_XS, "IQ4_XS", 256, 136},
    {QuantType::IQ4_NL, "IQ4_NL", 32, 18},
    {QuantType::Q4_K, "Q4_K", 256, 144},
    {QuantType::Q5_K, "Q5_K", 256, 176},
    {QuantType::Q6_K, "Q6_K", 256, 210},
    {QuantType::Q8_0, "Q8_0", 32, 34},
    {QuantType::BF16, "BF16", 1, 2},
};

void put_u16_le(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

void test_layouts() {
    for (const TypeCase& c : kCases) {
        CHECK(block_layout(c.type).values == c.values);
        CHECK(block_layout(c.type).bytes == c.bytes);
        CHECK(block_values(c.type) == c.values);
        CHECK(block_bytes(c.type) == c.bytes);
        CHECK(std::strcmp(quant_name(c.type), c.name) == 0);
        CHECK(quant_is_supported(c.type));
    }
    CHECK(block_layout(QuantType::Unknown).values == 0);
    CHECK(block_layout(QuantType::Unknown).bytes == 0);
    CHECK(block_values(QuantType::Unknown) == 0);
    CHECK(block_bytes(QuantType::Unknown) == 0);
    CHECK(std::strcmp(quant_name(QuantType::Unknown), "Unknown") == 0);
    CHECK(!quant_is_supported(QuantType::Unknown));
    const auto bogus = static_cast<QuantType>(99);
    CHECK(block_layout(bogus).values == 0);
    CHECK(block_layout(bogus).bytes == 0);
    CHECK(std::strcmp(quant_name(bogus), "Unknown") == 0);
    CHECK(!quant_is_supported(bogus));
}

void test_errors() {
    std::vector<std::uint8_t> in(34, 0);
    std::vector<float> out(32, 0.0f);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size(), out.data(),
                             out.size())
              .is_ok());
    CHECK(dequantize_row_cpu(QuantType::Unknown, in.data(), in.size(),
                             out.data(), out.size())
              .code == StatusCode::Unsupported);
    CHECK(dequantize_row_cpu(static_cast<QuantType>(99), in.data(), in.size(),
                             out.data(), out.size())
              .code == StatusCode::Unsupported);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, nullptr, in.size(), out.data(),
                             out.size())
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size(), nullptr,
                             out.size())
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size(), out.data(),
                             0)
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size(), out.data(),
                             33)
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size() - 1,
                             out.data(), out.size())
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size() + 1,
                             out.data(), out.size())
              .code == StatusCode::InvalidArgument);
    // Two blocks require exactly two blocks of source bytes.
    std::vector<std::uint8_t> in2(68, 0);
    std::vector<float> out2(64, 0.0f);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in2.data(), 34, out2.data(), 64)
              .code == StatusCode::InvalidArgument);
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in2.data(), 68, out2.data(), 64)
              .is_ok());

    // On error nothing is written to dst.
    constexpr float kSentinel = 12345.0f;
    std::vector<float> guard(32, kSentinel);
    const auto untouched = [&guard]() {
        for (float v : guard) {
            if (v != kSentinel) {
                return false;
            }
        }
        return true;
    };
    CHECK(dequantize_row_cpu(QuantType::Unknown, in.data(), in.size(),
                             guard.data(), guard.size())
              .code == StatusCode::Unsupported);
    CHECK(untouched());
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size() + 1,
                             guard.data(), guard.size())
              .code == StatusCode::InvalidArgument);
    CHECK(untouched());
    CHECK(dequantize_row_cpu(QuantType::Q8_0, in.data(), in.size(),
                             guard.data(), 33)
              .code == StatusCode::InvalidArgument);
    CHECK(untouched());
    CHECK(dequantize_row_cpu(QuantType::Q8_0, nullptr, in.size(),
                             guard.data(), guard.size())
              .code == StatusCode::InvalidArgument);
    CHECK(untouched());
}

void test_hand_checks() {
    // Q8_0: fp16 scale 0.5 (0x3800), quants 2, -4, 127, -128, 0, 1.
    {
        std::vector<std::uint8_t> blk(34, 0);
        put_u16_le(blk.data(), 0x3800);
        const std::int8_t qs[6] = {2, -4, 127, -128, 0, 1};
        for (int i = 0; i < 6; ++i) {
            blk[2 + i] = static_cast<std::uint8_t>(qs[i]);
        }
        std::vector<float> out(32, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::Q8_0, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == 1.0f);
        CHECK(out[1] == -2.0f);
        CHECK(out[2] == 63.5f);
        CHECK(out[3] == -64.0f);
        CHECK(out[4] == 0.0f);
        CHECK(out[5] == 0.5f);
    }

    // Q8_0 fp16 subnormal scales: value is frac * 2^-24 exactly.
    // (Regression coverage: subnormals were once decoded at half
    // scale because the normalized exponent was off by one.)
    {
        const struct {
            std::uint16_t bits;
            float expected;  // for quant q = 1
        } cases[] = {
            {0x0001, std::ldexp(1.0f, -24)},     // subnormal-min
            {0x03ff, std::ldexp(1023.0f, -24)},  // subnormal-max
            {0x0400, std::ldexp(1.0f, -14)},     // smallest normal
            {0x8001, -std::ldexp(1.0f, -24)},    // negative subnormal-min
        };
        for (const auto& c : cases) {
            std::vector<std::uint8_t> blk(34, 0);
            put_u16_le(blk.data(), c.bits);
            blk[2] = 1;  // first quant = 1
            std::vector<float> out(32, 0.0f);
            CHECK(dequantize_row_cpu(QuantType::Q8_0, blk.data(), blk.size(),
                                     out.data(), out.size())
                      .is_ok());
            CHECK(out[0] == c.expected);
            CHECK(out[1] == 0.0f);
        }
    }

    // BF16: bit patterns shifted into the high half of a float.
    {
        const std::uint16_t bits_in[] = {0x3f80, 0xc020, 0x7f80, 0x0001,
                                         0x8000};
        constexpr std::size_t n = 5;
        std::vector<std::uint8_t> in(n * 2);
        for (std::size_t i = 0; i < n; ++i) {
            put_u16_le(in.data() + 2 * i, bits_in[i]);
        }
        std::vector<float> out(n, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::BF16, in.data(), in.size(),
                                 out.data(), n)
                  .is_ok());
        CHECK(out[0] == 1.0f);
        CHECK(out[1] == -2.5f);
        CHECK(std::isinf(out[2]) && out[2] > 0);
        // Smallest bf16 subnormal and negative zero, by bit definition.
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t expect_bits =
                static_cast<std::uint32_t>(bits_in[i]) << 16;
            std::uint32_t got_bits = 0;
            std::memcpy(&got_bits, &out[i], sizeof(got_bits));
            CHECK(got_bits == expect_bits);
        }
        CHECK(out[4] == 0.0f && std::signbit(out[4]));
    }

    // IQ4_NL: scale 2.0 (0x4000); codebook -104, -127, 1, 113.
    {
        std::vector<std::uint8_t> blk(18, 0);
        put_u16_le(blk.data(), 0x4000);
        blk[2] = 0x01;  // low nibble 1 -> -104, high nibble 0 -> -127
        blk[3] = 0xf8;  // low nibble 8 -> 1, high nibble 15 -> 113
        std::vector<float> out(32, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ4_NL, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == -208.0f);
        CHECK(out[16] == -254.0f);
        CHECK(out[1] == 2.0f);
        CHECK(out[17] == 226.0f);
    }

    // Q4_K: d=1.0, dmin=0.5; sub-block 0 scale 2, min 3.
    {
        std::vector<std::uint8_t> blk(144, 0);
        put_u16_le(blk.data(), 0x3c00);      // d = 1.0
        put_u16_le(blk.data() + 2, 0x3800);  // dmin = 0.5
        blk[4] = 2;                          // scales[0]: sc0 = 2
        blk[8] = 3;                          // scales[4]: m0 = 3
        blk[16] = 5;                         // qs[0]: low nibble 5
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::Q4_K, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == 1.0f * 2.0f * 5.0f - 0.5f * 3.0f);  // 8.5
        CHECK(out[1] == -1.5f);
        CHECK(out[32] == 0.0f);   // second sub-block has scale/min 0
        CHECK(out[128] == 0.0f);  // later sub-blocks too
    }

    // Q4_K with a subnormal dmin: d=0, dmin=2^-24 (0x0001), sub-block
    // 0 min 63, quants all zero, so y[0] = -(63 * 2^-24) exactly.
    {
        std::vector<std::uint8_t> blk(144, 0);
        put_u16_le(blk.data(), 0x0000);      // d = 0
        put_u16_le(blk.data() + 2, 0x0001);  // dmin = 2^-24
        blk[8] = 63;                         // scales[4]: m0 = 63
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::Q4_K, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == -std::ldexp(63.0f, -24));
        CHECK(out[1] == -std::ldexp(63.0f, -24));
        CHECK(out[32] == 0.0f);  // sub-block 1 min is 0
    }

    // Q5_K: d=1.0, dmin=0.5; sub-block 0 scale 1, min 2.
    {
        std::vector<std::uint8_t> blk(176, 0);
        put_u16_le(blk.data(), 0x3c00);
        put_u16_le(blk.data() + 2, 0x3800);
        blk[4] = 1;   // sc0 = 1
        blk[8] = 2;   // m0 = 2
        blk[48] = 3;  // qs[0] low nibble 3, qh[0] = 0
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::Q5_K, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == 2.0f);   // 1*3 - 0.5*2
        CHECK(out[1] == -1.0f);
        CHECK(out[32] == 0.0f);
    }

    // Q6_K: d=1.0 at offset 208; scales[0] = 1, all quants zero (-32).
    {
        std::vector<std::uint8_t> blk(210, 0);
        put_u16_le(blk.data() + 208, 0x3c00);
        blk[192] = 1;  // scales[0]
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::Q6_K, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        CHECK(out[0] == -32.0f);   // segment 0, scale[0]
        CHECK(out[15] == -32.0f);
        CHECK(out[16] == 0.0f);    // segment 0, scale[1] = 0
        CHECK(out[32] == 0.0f);    // segment 1, scale[2] = 0
        CHECK(out[128] == 0.0f);   // second chunk, scales zero
    }

    // IQ2_XXS all-zero block with d=1: db = 0.125, grid byte 8, sign +,
    // so every output is exactly 1.0.
    {
        std::vector<std::uint8_t> blk(66, 0);
        put_u16_le(blk.data(), 0x3c00);
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ2_XXS, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        bool all_one = true;
        for (float v : out) {
            all_one = all_one && (v == 1.0f);
        }
        CHECK(all_one);
    }

    // IQ2_XS all-zero block with d=1: same closed form.
    {
        std::vector<std::uint8_t> blk(74, 0);
        put_u16_le(blk.data(), 0x3c00);
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ2_XS, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        bool all_one = true;
        for (float v : out) {
            all_one = all_one && (v == 1.0f);
        }
        CHECK(all_one);
    }

    // IQ2_S all-zero block with d=1: db = 0.125, grid index 0 (every
    // grid byte 8), sign +, so every output is exactly 1.0.
    {
        std::vector<std::uint8_t> blk(82, 0);
        put_u16_le(blk.data(), 0x3c00);
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ2_S, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        bool all_one = true;
        for (float v : out) {
            all_one = all_one && (v == 1.0f);
        }
        CHECK(all_one);
    }

    // IQ3_S all-zero block with d=1: db = 1, grid byte 1, sign +, so
    // every output is exactly 1.0.
    {
        std::vector<std::uint8_t> blk(110, 0);
        put_u16_le(blk.data(), 0x3c00);
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ3_S, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        bool all_one = true;
        for (float v : out) {
            all_one = all_one && (v == 1.0f);
        }
        CHECK(all_one);
    }

    // IQ4_XS all-zero block with d=1: dl = -32, nibble 0 -> -127, so
    // every output is exactly 4064.
    {
        std::vector<std::uint8_t> blk(136, 0);
        put_u16_le(blk.data(), 0x3c00);
        std::vector<float> out(256, 0.0f);
        CHECK(dequantize_row_cpu(QuantType::IQ4_XS, blk.data(), blk.size(),
                                 out.data(), out.size())
                  .is_ok());
        bool all_4064 = true;
        for (float v : out) {
            all_4064 = all_4064 && (v == 4064.0f);
        }
        CHECK(all_4064);
    }
}

struct DequantParams {
    std::uint32_t type_id;
    std::uint32_t block_index;
};

// Runs the Metal block kernel over every golden block of one type and
// compares against the golden outputs with a 1e-5 relative tolerance
// (Metal may contract multiply-subtract into FMA, unlike the CPU path).
bool test_metal_type(MetalContext& context, QuantType type,
                     const Golden& golden) {
    @autoreleasepool {
        auto pipeline = context.pipeline({"m1engine_dequantize_block_row"});
        if (!pipeline) {
            return false;
        }
        const BlockLayout layout = block_layout(type);
        auto* device = (__bridge id<MTLDevice>)context.device_native();
        id<MTLBuffer> src = [device newBufferWithBytes:golden.input.data()
                                                 length:golden.input.size()
                                                options:MTLResourceStorageModeShared];
        std::vector<float> dst(golden.expected.size(), 0.0f);
        id<MTLBuffer> dst_buf =
            [device newBufferWithBytes:dst.data()
                                length:dst.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
        if (src == nil || dst_buf == nil) {
            return false;
        }
        for (std::uint32_t block = 0; block < golden.blocks; ++block) {
            auto batch = context.begin();
            if (!batch) {
                return false;
            }
            id<MTLCommandBuffer> command =
                (__bridge id<MTLCommandBuffer>)batch->native;
            id<MTLComputeCommandEncoder> encoder =
                [command computeCommandEncoder];
            if (encoder == nil) {
                return false;
            }
            [encoder setComputePipelineState:
                          (__bridge id<MTLComputePipelineState>)pipeline->native];
            [encoder setBuffer:src offset:0 atIndex:0];
            [encoder setBuffer:dst_buf offset:0 atIndex:1];
            DequantParams params{static_cast<std::uint32_t>(type), block};
            [encoder setBytes:&params length:sizeof(params) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(layout.values, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(layout.values, 1, 1)];
            [encoder endEncoding];
            encoder = nil;
            if (!context.submit(*batch) || !context.wait(*batch)) {
                return false;
            }
        }
        std::memcpy(dst.data(), dst_buf.contents,
                    dst.size() * sizeof(float));
        for (std::size_t i = 0; i < dst.size(); ++i) {
            const float expect = golden.expected[i];
            const float tol = 1e-5f * (1.0f + std::fabs(expect));
            if (!(std::fabs(dst[i] - expect) <= tol)) {
                std::printf("metal %s element %zu: got %g want %g\n",
                            quant_name(type), i, dst[i], expect);
                return false;
            }
        }
        return true;
    }
}

}  // namespace

int main() {
    test_layouts();
    test_errors();
    test_hand_checks();

    // Golden vectors: CPU must match bit-for-bit for every type.
    std::vector<Golden> goldens;
    goldens.reserve(11);
    for (const TypeCase& c : kCases) {
        Golden golden;
        CHECK(load_golden(c.type, golden));
        std::vector<float> out(golden.expected.size(), 0.0f);
        CHECK(dequantize_row_cpu(c.type, golden.input.data(),
                                 golden.input.size(), out.data(), out.size())
                  .is_ok());
        const bool bit_exact =
            std::memcmp(out.data(), golden.expected.data(),
                        out.size() * sizeof(float)) == 0;
        if (!bit_exact) {
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (std::memcmp(&out[i], &golden.expected[i],
                                sizeof(float)) != 0) {
                    std::printf("golden %s first mismatch at %zu: got %a "
                                "want %a\n",
                                c.name, i, out[i], golden.expected[i]);
                    break;
                }
            }
        }
        CHECK(bit_exact);
        goldens.push_back(std::move(golden));
    }

    // Metal path on the same inputs (required on this machine).
    auto created = MetalContext::create();
    CHECK(created.has_value());
    if (!created) {
        std::printf("device: <unavailable>\n");
        return 1;
    }
    auto context = std::move(*created);
    for (std::size_t i = 0; i < 11; ++i) {
        CHECK(test_metal_type(*context, kCases[i].type, goldens[i]));
    }

    if (failures == 0) {
        std::printf("all dequant checks passed\n");
        return 0;
    }
    std::printf("%d dequant check(s) failed\n", failures);
    return 1;
}
