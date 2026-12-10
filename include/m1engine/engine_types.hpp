#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <dispatch/dispatch.h>

namespace m1engine {

using token_id = std::uint32_t;
using seq_id = std::uint32_t;
using layer_id = std::uint16_t;
using expert_id = std::uint16_t;

inline constexpr std::size_t kPageSize = 4096;
inline constexpr std::size_t kNumTrunkLayers = 40;
inline constexpr std::size_t kExpertsPerLayer = 256;
inline constexpr std::size_t kExpertIndexEntries = kNumTrunkLayers * kExpertsPerLayer;
inline constexpr std::size_t kNumQsaLayers = 10;
inline constexpr std::size_t kQsaKvHeads = 2;
inline constexpr std::size_t kQsaKvHeadDim = 256;

// Quant types present in the shipped Ora 2.6 bpw GGUF. The packer maps these
// to the GGUF type IDs; kernels dispatch on this enum.
enum class QuantType : std::uint16_t {
    Unknown = 0,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_S,
    IQ4_XS,
    IQ4_NL,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_0,
    BF16,
};

// One entry in expert_index.bin. Trunk experts are not a uniform stride:
// per-expert size ranges from 824 KB to 984 KB depending on the layer.
struct ExpertRecord {
    std::uint64_t offset = 0;     // 4 KiB-aligned offset in experts_4k.bin
    std::uint32_t bytes = 0;      // padded length
    QuantType quant_type = QuantType::Unknown;
    std::uint16_t flags = 0;
};

struct alignas(64) ExpertSlot {
    std::uint32_t global_expert_id = 0;  // layer * 256 + expert
    QuantType quant_type = QuantType::Unknown;
    std::uint64_t file_offset = 0;
    std::uint32_t bytes = 0;
    std::uint32_t lru_clock = 0;
    std::atomic<bool> ready{false};
    bool pinned = false;
};

// Per-token KV blocks. QSA's 4-token compression applies only to the pooled
// indexer keys; the attention KV cache remains per token.
struct PagedKVBlock {
    std::uint32_t logical_block_id = 0;
    std::uint32_t layer_idx = 0;         // 0..9
    std::int32_t ram_slot_idx = -1;      // >= 0 resident, -1 on swap
    std::uint64_t nvme_byte_offset = 0;
    std::uint32_t lru_clock = 0;
};

struct NVMeReadJob {
    int fd = -1;                          // opened with F_NOCACHE
    std::uint64_t file_offset = 0;        // multiple of 4096
    std::uint32_t length_bytes = 0;       // multiple of 4096
    void* dst_shared_ptr = nullptr;       // 4 KiB-aligned shared buffer
    dispatch_group_t completion_group = nullptr;
};

}  // namespace m1engine
