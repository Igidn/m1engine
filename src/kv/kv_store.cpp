#include "m1engine/kv/kv_store.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "m1engine/io/manifest.hpp"

namespace m1engine {
namespace {

constexpr std::uint64_t kPageBytes = 4096;

// Doubled E2M1 values (the reference convention: actual E2M1 value x2).
constexpr std::array<std::int8_t, 16> kE2M1Doubled = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <typename T>
[[nodiscard]] Result<T> fail(StatusCode code, std::string_view message) {
    return Result<T>::error(Status::error(code, message));
}

[[nodiscard]] std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

// --- UE4M3 scales, byte-compatible with the reference ggml NVFP4 code ----
// The encoder stores the true value clamped to the unsigned E4M3 range
// (code 0x7F is reserved/never produced; 0x7E is the largest finite code).
// The decoder follows the reference convention of returning half the true
// value, which pairs with the doubled E2M1 table to reproduce the encoded
// magnitudes exactly.
[[nodiscard]] float ue4m3_decode(std::uint8_t x) noexcept {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int mantissa = x & 0x7;
    const float raw =
        (exp == 0) ? std::ldexp(static_cast<float>(mantissa), -9)
                   : std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exp - 7);
    return raw * 0.5f;
}

[[nodiscard]] std::uint8_t ue4m3_encode(float x) noexcept {
    if (!(x > 0.0f)) {
        return 0;
    }
    if (x > 448.0f) {
        x = 448.0f;
    }
    std::uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(x));
    std::memcpy(&bits, &x, sizeof(bits));
    const int fp32_exp = static_cast<int>((bits >> 23) & 0xFF) - 127;
    const int fp32_mantissa = static_cast<int>((bits >> 20) & 0x7);
    int ue_exp = fp32_exp + 7;
    if (ue_exp <= 0) {
        int mantissa = static_cast<int>(x * 512.0f + 0.5f);
        if (mantissa > 7) {
            mantissa = 7;
        }
        if (mantissa < 1) {
            return 0;
        }
        return static_cast<std::uint8_t>(mantissa);
    }
    if (ue_exp >= 15) {
        return 0x7E;
    }
    int mantissa = fp32_mantissa + static_cast<int>((bits >> 19) & 1u);
    if (mantissa > 7) {
        mantissa = 0;
        ++ue_exp;
        if (ue_exp >= 15) {
            return 0x7E;
        }
    }
    return static_cast<std::uint8_t>((ue_exp << 3) | mantissa);
}

[[nodiscard]] std::uint8_t best_e2m1_index(float x, float scale) noexcept {
    std::uint8_t best_index = 0;
    float best_err = std::fabs(static_cast<float>(kE2M1Doubled[0]) * scale - x);
    for (std::uint8_t i = 1; i < 16; ++i) {
        const float err = std::fabs(static_cast<float>(kE2M1Doubled[i]) * scale - x);
        if (err < best_err) {
            best_index = i;
            best_err = err;
        }
    }
    return best_index;
}

void quantize_nvfp4_block(const float* block, std::byte* out) noexcept {
    // out: [0,4) UE4M3 scales (one per 16-element sub-block), [4,36) nibbles.
    for (std::uint32_t s = 0; s < kNvfp4BlockElems / kNvfp4SubBlockElems; ++s) {
        const float* sub = block + s * kNvfp4SubBlockElems;
        float amax = 0.0f;
        for (std::uint32_t j = 0; j < kNvfp4SubBlockElems; ++j) {
            amax = std::max(amax, std::fabs(sub[j]));
        }
        const std::uint8_t ue = ue4m3_encode(amax / 6.0f);
        out[s] = static_cast<std::byte>(ue);
        const float scale = ue4m3_decode(ue);
        for (std::uint32_t j = 0; j < kNvfp4SubBlockElems / 2; ++j) {
            const std::uint8_t lo = best_e2m1_index(sub[j], scale);
            const std::uint8_t hi = best_e2m1_index(sub[kNvfp4SubBlockElems / 2 + j], scale);
            out[4 + s * (kNvfp4SubBlockElems / 2) + j] =
                static_cast<std::byte>(lo | static_cast<std::uint8_t>(hi << 4));
        }
    }
}

void dequantize_nvfp4_block(const std::byte* block, float* out) noexcept {
    for (std::uint32_t s = 0; s < kNvfp4BlockElems / kNvfp4SubBlockElems; ++s) {
        const float scale = ue4m3_decode(static_cast<std::uint8_t>(block[s]));
        float* sub = out + s * kNvfp4SubBlockElems;
        for (std::uint32_t j = 0; j < kNvfp4SubBlockElems / 2; ++j) {
            const auto packed = static_cast<std::uint8_t>(
                block[4 + s * (kNvfp4SubBlockElems / 2) + j]);
            sub[j] = static_cast<float>(kE2M1Doubled[packed & 0xF]) * scale;
            sub[kNvfp4SubBlockElems / 2 + j] =
                static_cast<float>(kE2M1Doubled[packed >> 4]) * scale;
        }
    }
}

// pwrite the whole buffer, retrying on EINTR/short writes.
[[nodiscard]] Status pwrite_all(int fd, const void* buffer, std::size_t bytes,
                                std::uint64_t offset) noexcept {
    const auto* cursor = static_cast<const std::byte*>(buffer);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n =
            ::pwrite(fd, cursor + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Status::error(StatusCode::IoError, "swap write failed");
        }
        if (n == 0) {
            return Status::error(StatusCode::IoError, "swap write failed");
        }
        done += static_cast<std::size_t>(n);
    }
    return Status::ok();
}

}  // namespace

// --- FP16 helpers -----------------------------------------------------------

std::uint16_t kv_float_to_half(float value) noexcept {
    std::uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp_field = (bits >> 23) & 0xFFu;
    std::uint32_t frac = bits & 0x7FFFFFu;

    if (exp_field == 0xFFu) {
        // Infinity keeps its sign; NaN becomes a canonical quiet NaN.
        return static_cast<std::uint16_t>(sign | 0x7C00u | (frac != 0 ? 0x0200u : 0u));
    }
    if (exp_field == 0) {
        // Zero or a float subnormal: far below the smallest FP16 subnormal
        // rounding threshold, so the result is a signed zero.
        return static_cast<std::uint16_t>(sign);
    }

    const std::int32_t half_exp = static_cast<std::int32_t>(exp_field) - 112;  // biased
    if (half_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (half_exp < -10) {
        // Below 2^-25 in magnitude: the largest value with this exponent
        // field is < 2^-25 (half_exp == -11 tops out just under 2^-25),
        // which is the halfway point between zero and the smallest FP16
        // subnormal (2^-24), so round-to-nearest-even yields signed zero.
        // This also keeps the subnormal shift below in uint32 range:
        // half_exp == -10 gives shift 24, the widest the path ever needs
        // (there 2^-25 itself is an exact tie and rounds to even zero,
        // while anything larger rounds up to the smallest subnormal).
        return static_cast<std::uint16_t>(sign);
    }

    if (half_exp <= 0) {
        // FP16 subnormal (or zero): round the 24-bit significand
        // (implicit leading 1 restored) into the 10-bit field, ties to even.
        // A carry out of the rounding naturally yields the smallest normal.
        const std::uint32_t significand = frac | 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - half_exp);
        std::uint32_t mantissa = significand >> shift;
        const std::uint32_t remainder = significand & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (mantissa & 1u) != 0)) {
            ++mantissa;
        }
        return static_cast<std::uint16_t>(sign | mantissa);
    }

    // Normal FP16: round the low 13 fraction bits, ties to even; a mantissa
    // carry bumps the exponent (possibly into infinity, which is the
    // round-to-nearest result for values just above the largest finite).
    std::uint32_t mantissa = frac >> 13;
    const std::uint32_t remainder = frac & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (mantissa & 1u) != 0)) {
        ++mantissa;
        if (mantissa == 0x400u) {
            mantissa = 0;
            if (half_exp + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7C00u);
            }
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint32_t>(half_exp + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(half_exp) << 10) | mantissa);
}

float kv_half_to_float(std::uint16_t value) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(value) & 0x8000u) << 16;
    const std::uint32_t exp = (value >> 10) & 0x1Fu;
    std::uint32_t frac = value & 0x3FFu;

    std::uint32_t bits = sign;
    if (exp == 0) {
        if (frac == 0) {
            float result = 0.0f;
            std::memcpy(&result, &bits, sizeof(result));
            return result;  // signed zero
        }
        // Subnormal: normalize the 10-bit fraction into a float normal.
        int e = -1;
        while ((frac & 0x400u) == 0) {
            frac <<= 1;
            ++e;
        }
        frac &= 0x3FFu;
        bits |= static_cast<std::uint32_t>(127 - 15 - e) << 23;
        bits |= frac << 13;
    } else if (exp == 0x1F) {
        bits |= 0x7F800000u;
        bits |= frac << 13;  // NaN payload rides along; inf has frac == 0
    } else {
        bits |= (exp + 112) << 23;
        bits |= frac << 13;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

Status kv_quantize_nvfp4_row(std::span<const float> in, std::span<std::byte> out) {
    if (in.size() % kNvfp4BlockElems != 0 ||
        out.size() != in.size() / kNvfp4BlockElems * kNvfp4BlockBytes) {
        return Status::error(StatusCode::InvalidArgument, "nvfp4 row size mismatch");
    }
    for (std::size_t block = 0; block < in.size() / kNvfp4BlockElems; ++block) {
        quantize_nvfp4_block(in.data() + block * kNvfp4BlockElems,
                             out.data() + block * kNvfp4BlockBytes);
    }
    return Status::ok();
}

Status kv_dequantize_nvfp4_row(std::span<const std::byte> in, std::span<float> out) {
    if (in.size() % kNvfp4BlockBytes != 0 ||
        out.size() != in.size() / kNvfp4BlockBytes * kNvfp4BlockElems) {
        return Status::error(StatusCode::InvalidArgument, "nvfp4 row size mismatch");
    }
    for (std::size_t block = 0; block < in.size() / kNvfp4BlockBytes; ++block) {
        dequantize_nvfp4_block(in.data() + block * kNvfp4BlockBytes,
                               out.data() + block * kNvfp4BlockElems);
    }
    return Status::ok();
}

Status kv_quantize_fp16_row(std::span<const float> in, std::span<std::byte> out) {
    if (out.size() != in.size() * 2) {
        return Status::error(StatusCode::InvalidArgument, "fp16 row size mismatch");
    }
    for (std::size_t i = 0; i < in.size(); ++i) {
        const std::uint16_t half = kv_float_to_half(in[i]);
        out[2 * i] = static_cast<std::byte>(half & 0xFFu);
        out[2 * i + 1] = static_cast<std::byte>(half >> 8);
    }
    return Status::ok();
}

Status kv_dequantize_fp16_row(std::span<const std::byte> in, std::span<float> out) {
    if (in.size() % 2 != 0 || out.size() != in.size() / 2) {
        return Status::error(StatusCode::InvalidArgument, "fp16 row size mismatch");
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto lo = static_cast<std::uint16_t>(in[2 * i]);
        const auto hi = static_cast<std::uint16_t>(in[2 * i + 1]);
        out[i] = kv_half_to_float(static_cast<std::uint16_t>(lo | (hi << 8)));
    }
    return Status::ok();
}

// --- KVStore ----------------------------------------------------------------

KVStore::~KVStore() {
    if (write_fd_ >= 0) {
        (void)::close(write_fd_);
        write_fd_ = -1;
    }
}

Result<std::unique_ptr<KVStore>> KVStore::create(const Manifest& manifest, Arena& arena,
                                                 Pager& pager, KVConfig config) {
    try {
        if (config.qsa_layers == 0 || config.kv_heads == 0 || config.head_dim == 0 ||
            config.hot_pool_bytes == 0 || config.swap_bytes == 0 ||
            config.swap_bytes % kPageBytes != 0) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "invalid kv config");
        }
        if (config.nvfp4 && config.head_dim % kNvfp4BlockElems != 0) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "head_dim must be a multiple of 64 for nvfp4");
        }
        // Architecture cross-check only when the manifest states a value.
        const auto& arch = manifest.architecture();
        if ((arch.qsa_layers && *arch.qsa_layers != config.qsa_layers) ||
            (arch.kv_heads && *arch.kv_heads != config.kv_heads) ||
            (arch.head_dim && *arch.head_dim != config.head_dim)) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "kv config disagrees with manifest architecture");
        }

        const std::uint64_t per_side = config.nvfp4
            ? std::uint64_t(config.kv_heads) * (config.head_dim / kNvfp4BlockElems) *
                  kNvfp4BlockBytes
            : std::uint64_t(config.kv_heads) * config.head_dim * 2;
        const std::uint64_t record = per_side * 2;
        if (record == 0 || record > std::numeric_limits<std::uint32_t>::max() / 2) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "kv record size out of range");
        }
        const std::uint64_t slots_total = config.hot_pool_bytes / record;
        const std::uint64_t slots_per_layer = slots_total / config.qsa_layers;
        if (slots_per_layer == 0) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "hot pool too small for one slot per layer");
        }
        const std::uint64_t swap_stride = align_up_u64(record, kPageBytes);
        const std::uint64_t swap_slots = config.swap_bytes / swap_stride;
        if (swap_slots == 0 || swap_slots > std::numeric_limits<std::int64_t>::max()) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::InvalidArgument, "swap file too small for one record");
        }

        auto store = std::unique_ptr<KVStore>(new KVStore());
        store->config_ = config;
        store->k_bytes_ = static_cast<std::uint32_t>(per_side);
        store->v_bytes_ = static_cast<std::uint32_t>(per_side);
        store->record_bytes_ = static_cast<std::uint32_t>(record);
        store->swap_stride_ = static_cast<std::uint32_t>(swap_stride);
        store->slots_per_layer_ = static_cast<std::uint32_t>(slots_per_layer);
        store->pager_ = &pager;

        // Carve the hot pool once; arena bump allocation has no free.
        auto region = arena.allocate(RegionKind::KvHot, config.hot_pool_bytes);
        if (!region) {
            return Result<std::unique_ptr<KVStore>>::error(region.status());
        }
        store->hot_pool_ = region->bytes;
        std::memset(store->hot_pool_.data(), 0, config.hot_pool_bytes);

        // Per-layer free lists (reverse order so pop_back yields 0,1,2,...).
        store->hot_free_.resize(config.qsa_layers);
        for (std::uint32_t layer = 0; layer < config.qsa_layers; ++layer) {
            auto& free_list = store->hot_free_[layer];
            free_list.reserve(static_cast<std::size_t>(slots_per_layer));
            for (std::uint64_t slot = slots_per_layer; slot-- > 0;) {
                free_list.push_back(static_cast<std::int32_t>(slot));
            }
        }
        store->swap_free_.reserve(static_cast<std::size_t>(swap_slots));
        for (std::uint64_t slot = swap_slots; slot-- > 0;) {
            store->swap_free_.push_back(static_cast<std::int64_t>(slot));
        }
        // Block ids are never reused; pre-size the registry to the hot
        // capacity (swap-only lifecycles grow it past that on demand).
        store->entries_.reserve(static_cast<std::size_t>(slots_per_layer * config.qsa_layers));

        // Aligned staging page for pager reads during swap_in.
        void* staging = std::aligned_alloc(kPageBytes, static_cast<std::size_t>(swap_stride));
        if (staging == nullptr) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::OutOfMemory, "failed to allocate swap staging buffer");
        }
        store->staging_buffer_.reset(staging);

        // Swap file: own O_RDWR descriptor for synchronous pwrite
        // swap-outs (the pager/file APIs are read-only), sized sparse to
        // config.swap_bytes. Created/truncated BEFORE the pager opens
        // its read-only handle so the open cannot miss the file.
        const std::string swap_path = manifest.paths().kv_swap.string();
        const int write_fd = ::open(swap_path.c_str(), O_RDWR | O_CREAT, 0644);
        if (write_fd < 0) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::IoError, "failed to open kv swap file for writing");
        }
        store->write_fd_ = write_fd;
        // Best effort: bypass the page cache like the read side does.
        (void)::fcntl(write_fd, F_NOCACHE, 1);
        if (::ftruncate(write_fd, static_cast<off_t>(config.swap_bytes)) != 0) {
            return fail<std::unique_ptr<KVStore>>(
                StatusCode::IoError, "failed to size kv swap file");
        }
        auto read_file = pager.open(swap_path);
        if (!read_file) {
            return Result<std::unique_ptr<KVStore>>::error(read_file.status());
        }
        store->pager_file_ = std::move(*read_file);

        store->stats_.hot_slots_total = slots_per_layer * config.qsa_layers;
        store->stats_.swap_slots_total = swap_slots;
        return Result<std::unique_ptr<KVStore>>::ok(std::move(store));
    } catch (const std::bad_alloc&) {
        return fail<std::unique_ptr<KVStore>>(StatusCode::OutOfMemory,
                                              "out of memory in kv store create");
    } catch (...) {
        return fail<std::unique_ptr<KVStore>>(StatusCode::Internal,
                                              "unexpected failure in kv store create");
    }
}

Result<KVBlockId> KVStore::alloc(layer_id layer, seq_id seq, std::uint32_t token_index) {
    std::lock_guard lock(mutex_);
    if (layer >= config_.qsa_layers) {
        return fail<KVBlockId>(StatusCode::InvalidArgument, "kv layer out of range");
    }
    const std::uint64_t key =
        (static_cast<std::uint64_t>(layer) << 32) | static_cast<std::uint64_t>(seq);
    auto table_it = tables_.find(key);
    const std::uint32_t table_size =
        table_it == tables_.end() ? 0 : static_cast<std::uint32_t>(table_it->second.size());
    if (token_index != table_size) {
        return fail<KVBlockId>(StatusCode::InvalidArgument,
                               "kv token_index must append at the block table end");
    }
    auto& free_list = hot_free_[layer];
    if (free_list.empty()) {
        return fail<KVBlockId>(StatusCode::OutOfMemory, "kv hot pool exhausted for layer");
    }
    if (entries_.size() >= std::numeric_limits<std::uint32_t>::max()) {
        return fail<KVBlockId>(StatusCode::OutOfMemory, "kv block id space exhausted");
    }

    // Registry/table growth is the only allocating step; roll the hot
    // slot back on failure so no exception escapes and no slot leaks.
    const std::int32_t local_slot = free_list.back();
    const std::int32_t global_slot =
        static_cast<std::int32_t>(static_cast<std::uint64_t>(layer) * slots_per_layer_ +
                                  static_cast<std::uint64_t>(local_slot));
    Entry entry;
    entry.layer = layer;
    entry.seq = seq;
    entry.token_index = token_index;
    entry.state = BlockState::Resident;
    entry.hot_slot = global_slot;
    const auto id = KVBlockId{static_cast<std::uint32_t>(entries_.size() + 1)};
    bool entry_pushed = false;
    try {
        if (table_it == tables_.end()) {
            table_it = tables_.emplace(key, std::vector<KVBlockId>{}).first;
            table_it->second.reserve(64);
        }
        entries_.push_back(entry);
        entry_pushed = true;
        table_it->second.push_back(id);
    } catch (const std::bad_alloc&) {
        if (entry_pushed) {
            entries_.pop_back();
        }
        return fail<KVBlockId>(StatusCode::OutOfMemory, "out of memory in kv alloc");
    } catch (...) {
        if (entry_pushed) {
            entries_.pop_back();
        }
        return fail<KVBlockId>(StatusCode::Internal, "unexpected failure in kv alloc");
    }
    free_list.pop_back();

    std::memset(record_ptr(global_slot), 0, record_bytes_);
    ++stats_.allocs;
    ++stats_.resident_blocks;
    ++stats_.hot_slots_used;
    return Result<KVBlockId>::ok(id);
}

Result<KVPageView> KVStore::get(layer_id layer, KVBlockId id) {
    std::lock_guard lock(mutex_);
    if (!id || id.value > entries_.size()) {
        return fail<KVPageView>(StatusCode::NotFound, "kv block id not found");
    }
    const Entry& entry = entries_[id.value - 1];
    if (entry.state != BlockState::Resident) {
        return fail<KVPageView>(StatusCode::InvalidArgument, "kv block is not resident");
    }
    if (entry.layer != layer) {
        return fail<KVPageView>(StatusCode::InvalidArgument, "kv block layer mismatch");
    }
    const std::byte* record = record_ptr(entry.hot_slot);
    KVPageView view;
    view.k = std::span<const std::byte>(record, k_bytes_);
    view.v = std::span<const std::byte>(record + k_bytes_, v_bytes_);
    return Result<KVPageView>::ok(view);
}

Status KVStore::append(layer_id layer, KVBlockId id, std::span<const float> k,
                       std::span<const float> v) {
    std::lock_guard lock(mutex_);
    if (!id || id.value > entries_.size()) {
        return Status::error(StatusCode::NotFound, "kv block id not found");
    }
    Entry& entry = entries_[id.value - 1];
    if (entry.state != BlockState::Resident) {
        return Status::error(StatusCode::InvalidArgument, "kv block is not resident");
    }
    if (entry.layer != layer) {
        return Status::error(StatusCode::InvalidArgument, "kv block layer mismatch");
    }
    const std::size_t row_floats = static_cast<std::size_t>(config_.kv_heads) *
                                   static_cast<std::size_t>(config_.head_dim);
    if (k.size() != row_floats || v.size() != row_floats) {
        return Status::error(StatusCode::InvalidArgument, "kv append row size mismatch");
    }
    std::byte* record = record_ptr(entry.hot_slot);
    const Status k_status = config_.nvfp4
        ? kv_quantize_nvfp4_row(k, std::span<std::byte>(record, k_bytes_))
        : kv_quantize_fp16_row(k, std::span<std::byte>(record, k_bytes_));
    if (!k_status) {
        return k_status;
    }
    const Status v_status = config_.nvfp4
        ? kv_quantize_nvfp4_row(v, std::span<std::byte>(record + k_bytes_, v_bytes_))
        : kv_quantize_fp16_row(v, std::span<std::byte>(record + k_bytes_, v_bytes_));
    if (!v_status) {
        return v_status;
    }
    if (entry.swap_slot >= 0) {
        entry.swap_dirty = true;
    }
    return Status::ok();
}

Status KVStore::swap_out(layer_id layer, KVBlockId id) {
    std::lock_guard lock(mutex_);
    if (!id || id.value > entries_.size()) {
        return Status::error(StatusCode::NotFound, "kv block id not found");
    }
    Entry& entry = entries_[id.value - 1];
    if (entry.layer != layer) {
        return Status::error(StatusCode::InvalidArgument, "kv block layer mismatch");
    }
    if (entry.state == BlockState::Swapped) {
        return Status::ok();  // idempotent
    }
    if (entry.state == BlockState::Loading) {
        return Status::error(StatusCode::InvalidArgument, "kv block swap_in in flight");
    }
    if (entry.state != BlockState::Resident) {
        return Status::error(StatusCode::InvalidArgument, "kv block already freed");
    }

    const bool has_clean_copy = entry.swap_slot >= 0 && !entry.swap_dirty;
    if (!has_clean_copy) {
        std::int64_t slot = entry.swap_slot;
        const bool new_slot = slot < 0;
        const std::uint64_t offset =
            new_slot ? static_cast<std::uint64_t>(swap_free_.empty() ? 0 : swap_free_.back()) *
                           swap_stride_
                     : static_cast<std::uint64_t>(slot) * swap_stride_;
        if (new_slot) {
            if (swap_free_.empty()) {
                return Status::error(StatusCode::OutOfMemory, "kv swap file exhausted");
            }
            slot = swap_free_.back();
            // Register the offset->id mapping before writing (under the
            // lock, so no concurrent swap_in can observe it early); a
            // failed write removes it again below.
            try {
                swap_by_offset_[offset] = id.value - 1;
            } catch (const std::bad_alloc&) {
                return Status::error(StatusCode::OutOfMemory, "out of memory in kv swap_out");
            } catch (...) {
                return Status::error(StatusCode::Internal, "unexpected failure in kv swap_out");
            }
        }
        // Write the whole swap page (record + zero padding) synchronously.
        std::memset(staging_buffer_.get(), 0, swap_stride_);
        std::memcpy(staging_buffer_.get(), record_ptr(entry.hot_slot), record_bytes_);
        const Status written =
            pwrite_all(write_fd_, staging_buffer_.get(), swap_stride_, offset);
        if (!written) {
            if (new_slot) {
                swap_by_offset_.erase(offset);
            }
            return written;  // stays resident; slot not consumed
        }
        if (new_slot) {
            swap_free_.pop_back();
            entry.swap_slot = slot;
            ++stats_.swap_slots_used;
        }
        entry.swap_dirty = false;
        stats_.swap_bytes_written += swap_stride_;
    }

    hot_free_[entry.layer].push_back(
        entry.hot_slot - static_cast<std::int32_t>(
                             static_cast<std::uint64_t>(entry.layer) * slots_per_layer_));
    entry.hot_slot = -1;
    entry.state = BlockState::Swapped;
    ++stats_.swap_outs;
    --stats_.resident_blocks;
    ++stats_.swapped_blocks;
    --stats_.hot_slots_used;
    return Status::ok();
}

Result<KVBlockId> KVStore::swap_in(layer_id layer, std::uint64_t nvme_offset) {
    // Shared outcome slot for the pager dispatcher callback. The handler
    // (on the pager dispatcher thread) touches ONLY this state -- never
    // the KV mutex -- so lock ordering stays simple: the swap_in thread
    // holds staging_mutex_ (then mutex_) without the handler ever
    // contending for either. `active` guards late callbacks after
    // unregistration: a dispatcher snapshot may still invoke the handler
    // after unregister returns, and that call must be a harmless no-op.
    struct SwapInFlight {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        bool active = true;
        std::uint64_t tag = 0;
        ReadResult result{};
    };
    std::shared_ptr<SwapInFlight> flight;
    try {
        flight = std::make_shared<SwapInFlight>();
    } catch (const std::bad_alloc&) {
        return fail<KVBlockId>(StatusCode::OutOfMemory, "out of memory in kv swap_in");
    }
    flight->tag = next_swap_tag_.fetch_add(1, std::memory_order_relaxed);

    std::uint32_t entry_index = 0;
    std::int32_t local_slot = -1;
    std::int32_t global_slot = -1;
    KVBlockId id{};
    {
        std::lock_guard lock(mutex_);
        if (layer >= config_.qsa_layers || nvme_offset % swap_stride_ != 0 ||
            nvme_offset >= static_cast<std::uint64_t>(config_.swap_bytes)) {
            return fail<KVBlockId>(StatusCode::InvalidArgument, "kv swap offset invalid");
        }
        const auto found = swap_by_offset_.find(nvme_offset);
        if (found == swap_by_offset_.end()) {
            return fail<KVBlockId>(StatusCode::NotFound, "no kv block at swap offset");
        }
        Entry& entry = entries_[found->second];
        if (entry.layer != layer) {
            return fail<KVBlockId>(StatusCode::InvalidArgument, "kv block layer mismatch");
        }
        id = KVBlockId{static_cast<std::uint32_t>(found->second + 1)};
        if (entry.state == BlockState::Resident) {
            return Result<KVBlockId>::ok(id);  // already in: no-op
        }
        if (entry.state == BlockState::Loading) {
            return fail<KVBlockId>(StatusCode::InvalidArgument,
                                   "kv swap_in already in flight for block");
        }
        if (entry.state != BlockState::Swapped) {
            return fail<KVBlockId>(StatusCode::InvalidArgument, "kv block already freed");
        }
        // Hot-slot check BEFORE any IO: a failed swap_in due to a full
        // hot partition submits no read and moves no byte counters.
        auto& free_list = hot_free_[entry.layer];
        if (free_list.empty()) {
            return fail<KVBlockId>(StatusCode::OutOfMemory, "kv hot pool exhausted for layer");
        }
        // Reserve the slot and mark Loading under the lock, then drop it
        // for the read so get()/stats() on other blocks do not stall.
        local_slot = free_list.back();
        free_list.pop_back();
        global_slot =
            static_cast<std::int32_t>(static_cast<std::uint64_t>(entry.layer) * slots_per_layer_ +
                                      static_cast<std::uint64_t>(local_slot));
        entry.state = BlockState::Loading;
        entry_index = found->second;
    }

    // Serialize staging-buffer use among swap_in calls. No path holds
    // mutex_ while taking staging_mutex_; the commit below takes
    // mutex_ while holding staging_mutex_ (documented lock order).
    std::unique_lock staging_lock(staging_mutex_);

    const auto restore_swapped = [&] {
        std::lock_guard lock(mutex_);
        hot_free_[layer].push_back(local_slot);
        Entry& entry = entries_[entry_index];
        if (entry.state == BlockState::Loading) {
            entry.state = BlockState::Swapped;
        }
    };
    const auto deactivate = [&] {
        std::lock_guard lock(flight->mutex);
        flight->active = false;
    };

    const std::uint64_t handler_id = pager_->register_result_handler(
        [flight](const ReadResult& result) {
            {
                std::lock_guard lock(flight->mutex);
                if (!flight->active || flight->done || result.tag != flight->tag) {
                    return false;
                }
                flight->result = result;
                flight->done = true;
            }
            flight->cv.notify_all();
            return true;
        });
    if (handler_id == 0) {
        deactivate();
        restore_swapped();
        return fail<KVBlockId>(StatusCode::OutOfMemory, "failed to register kv swap handler");
    }

    ReadOp op;
    op.fd = pager_file_.fd();
    op.offset = nvme_offset;
    op.bytes = swap_stride_;
    op.dst = staging_buffer_.get();
    op.tag = flight->tag;
    const Status submitted = pager_->submit(std::span<const ReadOp>(&op, 1));
    if (!submitted) {
        deactivate();
        pager_->unregister_result_handler(handler_id);
        restore_swapped();
        return Result<KVBlockId>::error(submitted);
    }

    ReadResult result;
    {
        std::unique_lock lock(flight->mutex);
        flight->cv.wait(lock, [&flight] { return flight->done; });
        result = flight->result;
    }
    pager_->unregister_result_handler(handler_id);
    deactivate();

    std::lock_guard lock(mutex_);
    Entry& entry = entries_[entry_index];
    if (!result.status || result.bytes < record_bytes_) {
        hot_free_[layer].push_back(local_slot);
        if (entry.state == BlockState::Loading) {
            entry.state = BlockState::Swapped;
        }
        if (!result.status) {
            return fail<KVBlockId>(StatusCode::IoError, "kv swap read failed");
        }
        return fail<KVBlockId>(StatusCode::IoError, "kv swap read returned a short page");
    }
    // The entry is still Loading here: get() rejects it, append()/
    // swap_out() reject it, free() no-ops on it, and a concurrent
    // swap_in of the same block was rejected above.
    std::memcpy(record_ptr(global_slot), staging_buffer_.get(), record_bytes_);
    entry.hot_slot = global_slot;
    entry.state = BlockState::Resident;
    entry.swap_dirty = false;  // contents match the retained swap copy
    ++stats_.swap_ins;
    ++stats_.resident_blocks;
    --stats_.swapped_blocks;
    ++stats_.hot_slots_used;
    stats_.swap_bytes_read += swap_stride_;
    return Result<KVBlockId>::ok(id);
}

void KVStore::free(KVBlockId id) {
    std::lock_guard lock(mutex_);
    if (!id || id.value > entries_.size()) {
        return;
    }
    Entry& entry = entries_[id.value - 1];
    if (entry.state == BlockState::Freed || entry.state == BlockState::Loading) {
        // Loading: a swap_in is in flight on another thread; freeing
        // now would corrupt its commit. No-op until the load settles
        // (see the header threading note).
        return;
    }
    if (entry.state == BlockState::Resident) {
        hot_free_[entry.layer].push_back(
            entry.hot_slot - static_cast<std::int32_t>(
                                 static_cast<std::uint64_t>(entry.layer) * slots_per_layer_));
        entry.hot_slot = -1;
        --stats_.resident_blocks;
        --stats_.hot_slots_used;
    } else {
        --stats_.swapped_blocks;
    }
    if (entry.swap_slot >= 0) {
        swap_by_offset_.erase(static_cast<std::uint64_t>(entry.swap_slot) * swap_stride_);
        swap_free_.push_back(entry.swap_slot);
        entry.swap_slot = -1;
        --stats_.swap_slots_used;
    }
    entry.swap_dirty = false;
    entry.state = BlockState::Freed;

    const std::uint64_t key =
        (static_cast<std::uint64_t>(entry.layer) << 32) | static_cast<std::uint64_t>(entry.seq);
    const auto table_it = tables_.find(key);
    if (table_it != tables_.end() && entry.token_index < table_it->second.size()) {
        table_it->second[entry.token_index] = KVBlockId{};
    }
    ++stats_.frees;
}

std::span<const KVBlockId> KVStore::block_table(layer_id layer, seq_id seq) const {
    std::lock_guard lock(mutex_);
    if (layer >= config_.qsa_layers) {
        return {};
    }
    const std::uint64_t key =
        (static_cast<std::uint64_t>(layer) << 32) | static_cast<std::uint64_t>(seq);
    const auto it = tables_.find(key);
    if (it == tables_.end()) {
        return {};
    }
    return std::span<const KVBlockId>(it->second);
}

Result<std::uint64_t> KVStore::swap_offset(layer_id layer, KVBlockId id) const {
    std::lock_guard lock(mutex_);
    if (!id || id.value > entries_.size()) {
        return fail<std::uint64_t>(StatusCode::NotFound, "kv block id not found");
    }
    const Entry& entry = entries_[id.value - 1];
    if (entry.state == BlockState::Freed) {
        return fail<std::uint64_t>(StatusCode::InvalidArgument, "kv block already freed");
    }
    if (entry.layer != layer) {
        return fail<std::uint64_t>(StatusCode::InvalidArgument, "kv block layer mismatch");
    }
    if (entry.swap_slot < 0) {
        return fail<std::uint64_t>(StatusCode::InvalidArgument, "kv block has no swap copy");
    }
    return Result<std::uint64_t>::ok(static_cast<std::uint64_t>(entry.swap_slot) *
                                     swap_stride_);
}

KVStats KVStore::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

}  // namespace m1engine
