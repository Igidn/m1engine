#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "m1engine/engine_types.hpp"
#include "m1engine/io/pager.hpp"

namespace {

using m1engine::File;
using m1engine::Pager;
using m1engine::PagerConfig;
using m1engine::ReadOp;
using m1engine::ReadResult;
using m1engine::StatusCode;

constexpr std::uint64_t kBlock = 4096;
constexpr std::uint64_t kBlocks = 1024;  // 4 MiB file
constexpr std::size_t kRoundTripOps = 10000;

[[noreturn]] void fail_here(const char* expr, const char* section, int line) {
    std::fprintf(stderr, "FAIL [%s] line %d: %s\n", section, line, expr);
    std::exit(1);
}

#define CHECK(section, cond)                          \
    do {                                              \
        if (!(cond)) {                                \
            fail_here(#cond, section, __LINE__);      \
        }                                             \
    } while (0)

std::string g_temp_path;

void cleanup_temp() {
    if (!g_temp_path.empty()) {
        (void)::unlink(g_temp_path.c_str());
    }
}

std::uint8_t pattern_byte(std::uint64_t block, std::uint64_t index) noexcept {
    std::uint32_t v = static_cast<std::uint32_t>((block + 1) * 2654435761u) ^
                      static_cast<std::uint32_t>(index * 131u) ^
                      static_cast<std::uint32_t>(block * 17u) ^
                      static_cast<std::uint32_t>(index >> 3);
    v ^= v >> 16;
    v ^= v >> 8;
    return static_cast<std::uint8_t>(v);
}

bool block_matches(const void* dst, std::uint64_t block) {
    const auto* bytes = static_cast<const unsigned char*>(dst);
    for (std::uint64_t i = 0; i < kBlock; ++i) {
        if (bytes[i] != pattern_byte(block, i)) {
            return false;
        }
    }
    return true;
}

using Buffer = std::unique_ptr<void, decltype(&std::free)>;

Buffer make_buffer(std::size_t bytes = 4096) {
    void* raw = aligned_alloc(4096, bytes);
    if (raw != nullptr) {
        std::memset(raw, 0, bytes);
    }
    return Buffer(raw, &std::free);
}

struct TempFile {
    std::string path;
    ~TempFile() {
        if (!path.empty()) {
            (void)::unlink(path.c_str());
        }
    }
};

std::string make_temp_path(const char* section) {
    const char* dir = std::getenv("TMPDIR");
    std::string tmpl = (dir != nullptr && dir[0] != '\0') ? dir : "/tmp";
    tmpl += "/m1engine_pager_XXXXXX";
    std::vector<char> mutable_path(tmpl.begin(), tmpl.end());
    mutable_path.push_back('\0');
    const int fd = ::mkstemp(mutable_path.data());
    CHECK(section, fd >= 0);
    g_temp_path = mutable_path.data();
    std::atexit(cleanup_temp);
    unsigned char block[kBlock];
    for (std::uint64_t b = 0; b < kBlocks; ++b) {
        for (std::uint64_t i = 0; i < kBlock; ++i) {
            block[i] = pattern_byte(b, i);
        }
        std::uint64_t written = 0;
        while (written < kBlock) {
            const ssize_t n =
                ::write(fd, block + written, static_cast<std::size_t>(kBlock - written));
            CHECK(section, n > 0);
            written += static_cast<std::uint64_t>(n);
        }
    }
    CHECK(section, ::close(fd) == 0);
    return std::string(mutable_path.data());
}

bool collect(Pager& pager, std::size_t expected, std::vector<ReadResult>& out) {
    std::size_t guard = 0;
    while (out.size() < expected) {
        ReadResult chunk[256];
        auto got = pager.wait(chunk, 5000);
        if (!got) {
            return false;
        }
        for (const ReadResult& r : *got) {
            out.push_back(r);
        }
        if (++guard > 100000) {
            return false;
        }
    }
    return out.size() == expected;
}

ReadResult result_for_tag(const std::vector<ReadResult>& results, std::uint64_t tag) {
    for (const ReadResult& r : results) {
        if (r.tag == tag) {
            return r;
        }
    }
    return ReadResult{tag, m1engine::Status::error(StatusCode::Internal, "missing"), 0};
}

}  // namespace

int main() {
    TempFile temp;
    temp.path = make_temp_path("setup");

    // --- File open / move / close semantics -------------------------------
    {
        const char* section = "file";
        auto missing = File::open_nocache("/tmp/m1engine_pager_missing_9f3a71.bin");
        CHECK(section, !missing);
        CHECK(section, missing.status().code == StatusCode::NotFound);

        auto empty = File::open_nocache("");
        CHECK(section, !empty);
        CHECK(section, empty.status().code == StatusCode::InvalidArgument);

        auto via_free = m1engine::open_nocache(temp.path);
        CHECK(section, via_free);
        CHECK(section, static_cast<bool>(*via_free));
        CHECK(section, via_free->fd() >= 0);

        File moved = std::move(*via_free);
        CHECK(section, !(*via_free));
        CHECK(section, via_free->fd() == -1);
        CHECK(section, moved.fd() >= 0);
        CHECK(section, moved.close().is_ok());
        CHECK(section, moved.close().is_ok());  // double close is safe
        CHECK(section, !moved);

        File target;
        auto again = File::open_nocache(temp.path);
        CHECK(section, again);
        target = std::move(*again);
        CHECK(section, target.fd() >= 0);
        CHECK(section, !(*again));
        std::printf("PASS: file open/move/close\n");
    }

    // --- Config validation -------------------------------------------------
    {
        const char* section = "config";
        PagerConfig bad_depth;
        bad_depth.depth = 0;
        CHECK(section, !Pager::create(bad_depth));

        PagerConfig bad_bytes;
        bad_bytes.max_inflight_bytes = 0;
        CHECK(section, !Pager::create(bad_bytes));

        PagerConfig unaligned;
        unaligned.max_inflight_bytes = 4097;
        CHECK(section, !Pager::create(unaligned));
        std::printf("PASS: config validation\n");
    }

    // --- Round-trip under caps ---------------------------------------------
    std::vector<Buffer> buffers;
    buffers.reserve(kRoundTripOps);
    std::vector<std::uint64_t> expected_block(kRoundTripOps);
    std::vector<ReadOp> ops;
    ops.reserve(kRoundTripOps);
    {
        const char* section = "round-trip";
        PagerConfig config;
        config.depth = 8;
        config.max_inflight_bytes = 256ull << 10;
        auto pager = Pager::create(config);
        CHECK(section, pager);

        auto file = (*pager)->open(temp.path);
        CHECK(section, file);
        CHECK(section, file->fd() >= 0);

        std::mt19937 rng(0xC0FFEEu);
        std::uniform_int_distribution<std::uint64_t> pick(0, kBlocks - 1);
        for (std::size_t i = 0; i < kRoundTripOps; ++i) {
            buffers.push_back(make_buffer());
            CHECK(section, buffers.back() != nullptr);
            const std::uint64_t block = pick(rng);
            expected_block[i] = block;
            ReadOp op;
            op.fd = file->fd();
            op.offset = block * kBlock;
            op.bytes = static_cast<std::uint32_t>(kBlock);
            op.dst = buffers.back().get();
            op.tag = static_cast<std::uint64_t>(i);
            ops.push_back(op);
        }

        CHECK(section, (*pager)->submit(ops).is_ok());
        CHECK(section, (*pager)->drain().is_ok());

        std::vector<ReadResult> results;
        CHECK(section, collect(**pager, kRoundTripOps, results));
        for (std::size_t i = 0; i < kRoundTripOps; ++i) {
            const ReadResult r =
                result_for_tag(results, static_cast<std::uint64_t>(i));
            CHECK(section, r.status.is_ok());
            CHECK(section, r.bytes == kBlock);
            CHECK(section, block_matches(buffers[i].get(), expected_block[i]));
        }

        const auto stats = (*pager)->stats();
        CHECK(section, stats.submitted == kRoundTripOps);
        CHECK(section, stats.completed == kRoundTripOps);
        CHECK(section, stats.failed == 0);
        CHECK(section, stats.bytes_in == kRoundTripOps * kBlock);
        CHECK(section, stats.bytes_out == kRoundTripOps * kBlock);
        CHECK(section, stats.in_flight == 0);
        CHECK(section, stats.in_flight_bytes == 0);
        CHECK(section, stats.peak_depth > 0);
        CHECK(section, stats.peak_depth <= config.depth);
        std::printf("PASS: round-trip (%zu ops, peak_depth=%u)\n", kRoundTripOps,
                    stats.peak_depth);

        // --- Alignment / validation atomicity ------------------------------
        {
            const char* vsection = "validation";
            const std::uint64_t before = (*pager)->stats().submitted;
            auto scratch = make_buffer();
            CHECK(vsection, scratch != nullptr);
            const int fd = file->fd();

            auto expect_invalid = [&](const ReadOp& op) {
                const ReadOp batch[1] = {op};
                const auto st = (*pager)->submit(batch);
                CHECK(vsection, !st.is_ok());
                CHECK(vsection, st.code == StatusCode::InvalidArgument);
                CHECK(vsection, (*pager)->stats().submitted == before);
            };

            ReadOp base;
            base.fd = fd;
            base.offset = 0;
            base.bytes = static_cast<std::uint32_t>(kBlock);
            base.dst = scratch.get();
            base.tag = 77;

            ReadOp bad = base;
            bad.offset = 2048;
            expect_invalid(bad);

            bad = base;
            bad.bytes = 1000;
            expect_invalid(bad);

            bad = base;
            bad.bytes = 0;
            expect_invalid(bad);

            bad = base;
            bad.dst = static_cast<unsigned char*>(scratch.get()) + 16;
            expect_invalid(bad);

            bad = base;
            bad.dst = nullptr;
            expect_invalid(bad);

            bad = base;
            bad.fd = -1;
            expect_invalid(bad);

            bad = base;
            bad.bytes = static_cast<std::uint32_t>((256ull << 10) + kBlock);
            expect_invalid(bad);

            // A batch mixing a valid op with an invalid one submits nothing.
            const ReadOp mixed[2] = {base, bad};
            const auto st = (*pager)->submit(mixed);
            CHECK(vsection, !st.is_ok());
            CHECK(vsection, st.code == StatusCode::InvalidArgument);
            CHECK(vsection, (*pager)->stats().submitted == before);
            std::printf("PASS: validation atomicity\n");
        }

        // --- EOF / partial reads, then reuse -------------------------------
        {
            const char* esection = "eof";
            const std::uint64_t failed_before = (*pager)->stats().failed;
            auto buf_a = make_buffer();
            auto buf_b = make_buffer(static_cast<std::size_t>(3 * kBlock));
            CHECK(esection, buf_a != nullptr && buf_b != nullptr);
            CHECK(esection, (*pager)->submit(std::span<const ReadOp>{}).is_ok());

            ReadOp at_eof;
            at_eof.fd = file->fd();
            at_eof.offset = kBlocks * kBlock;
            at_eof.bytes = static_cast<std::uint32_t>(kBlock);
            at_eof.dst = buf_a.get();
            at_eof.tag = 9001;

            ReadOp crossing;
            crossing.fd = file->fd();
            crossing.offset = (kBlocks - 2) * kBlock;
            crossing.bytes = static_cast<std::uint32_t>(3 * kBlock);
            crossing.dst = buf_b.get();
            crossing.tag = 9002;

            const ReadOp batch[2] = {at_eof, crossing};
            CHECK(esection, (*pager)->submit(batch).is_ok());
            CHECK(esection, (*pager)->drain().is_ok());
            std::vector<ReadResult> results;
            CHECK(esection, collect(**pager, 2, results));

            const ReadResult ra = result_for_tag(results, 9001);
            CHECK(esection, !ra.status.is_ok());
            CHECK(esection, ra.status.code == StatusCode::IoError);
            CHECK(esection, ra.bytes == 0);

            const ReadResult rb = result_for_tag(results, 9002);
            CHECK(esection, !rb.status.is_ok());
            CHECK(esection, rb.status.code == StatusCode::IoError);
            CHECK(esection, rb.bytes == 2 * kBlock);
            CHECK(esection, block_matches(buf_b.get(), kBlocks - 2));
            CHECK(esection,
                    block_matches(static_cast<unsigned char*>(buf_b.get()) + kBlock,
                                  kBlocks - 1));

            CHECK(esection, (*pager)->stats().failed == failed_before + 2);

            // Pager remains usable after failed operations.
            auto buf_c = make_buffer();
            CHECK(esection, buf_c != nullptr);
            ReadOp good;
            good.fd = file->fd();
            good.offset = 5 * kBlock;
            good.bytes = static_cast<std::uint32_t>(kBlock);
            good.dst = buf_c.get();
            good.tag = 9003;
            const ReadOp one[1] = {good};
            CHECK(esection, (*pager)->submit(one).is_ok());
            CHECK(esection, (*pager)->drain().is_ok());
            std::vector<ReadResult> more;
            CHECK(esection, collect(**pager, 1, more));
            CHECK(esection, more[0].status.is_ok());
            CHECK(esection, block_matches(buf_c.get(), 5));
            std::printf("PASS: eof/partial + reuse after failure\n");
        }

        // --- Reversed-order batch (dispatch sorts internally) --------------
        {
            const char* ssection = "reversed";
            constexpr std::size_t n = 100;
            std::vector<Buffer> bufs;
            std::vector<std::uint64_t> exp_offset(n);
            std::vector<ReadOp> reversed;
            for (std::size_t i = 0; i < n; ++i) {
                bufs.push_back(make_buffer());
                CHECK(ssection, bufs.back() != nullptr);
                const std::uint64_t block = static_cast<std::uint64_t>(n - i);
                exp_offset[i] = block;
                ReadOp op;
                op.fd = file->fd();
                op.offset = block * kBlock;
                op.bytes = static_cast<std::uint32_t>(kBlock);
                op.dst = bufs.back().get();
                op.tag = static_cast<std::uint64_t>(i);
                reversed.push_back(op);
            }
            CHECK(ssection, (*pager)->submit(reversed).is_ok());
            CHECK(ssection, (*pager)->drain().is_ok());
            std::vector<ReadResult> results;
            CHECK(ssection, collect(**pager, n, results));
            for (std::size_t i = 0; i < n; ++i) {
                const ReadResult r =
                    result_for_tag(results, static_cast<std::uint64_t>(i));
                CHECK(ssection, r.status.is_ok());
                CHECK(ssection, r.bytes == kBlock);
                CHECK(ssection, block_matches(bufs[i].get(), exp_offset[i]));
            }
            std::printf("PASS: reversed-order batch\n");
        }

        // --- drain idempotence + wait timeouts on an idle pager ------------
        {
            const char* wsection = "wait/drain";
            CHECK(wsection, (*pager)->drain().is_ok());
            CHECK(wsection, (*pager)->drain().is_ok());

            ReadResult out[4];
            auto timed = (*pager)->wait(out, 1);
            CHECK(wsection, timed);
            CHECK(wsection, timed->empty());

            auto polled = (*pager)->wait(out, 0);
            CHECK(wsection, polled);
            CHECK(wsection, polled->empty());
            CHECK(wsection, polled->data() == out);

            auto empty_out = (*pager)->wait(std::span<ReadResult>{}, 100);
            CHECK(wsection, empty_out);
            CHECK(wsection, empty_out->empty());
            std::printf("PASS: drain idempotence + wait timeout/poll\n");
        }

        // --- Result-handler demultiplexing -----------------------------------
        {
            const char* dsection = "demux";
            struct Claimed {
                std::mutex mutex;
                int claims = 0;
                std::uint64_t tag = 0;
            };
            auto claimed = std::make_shared<Claimed>();
            CHECK(dsection, (*pager)->register_result_handler({}) == 0);
            const std::uint64_t handler_id = (*pager)->register_result_handler(
                [claimed](const ReadResult& r) {
                    if (r.tag != 4242) {
                        return false;
                    }
                    std::lock_guard lock(claimed->mutex);
                    ++claimed->claims;
                    claimed->tag = r.tag;
                    return true;
                });
            CHECK(dsection, handler_id != 0);

            auto buf_x = make_buffer();
            auto buf_y = make_buffer();
            CHECK(dsection, buf_x != nullptr && buf_y != nullptr);
            ReadOp op_x;
            op_x.fd = file->fd();
            op_x.offset = 0;
            op_x.bytes = static_cast<std::uint32_t>(kBlock);
            op_x.dst = buf_x.get();
            op_x.tag = 4242;
            ReadOp op_y = op_x;
            op_y.offset = kBlock;
            op_y.dst = buf_y.get();
            op_y.tag = 4243;
            const ReadOp batch[2] = {op_x, op_y};
            CHECK(dsection, (*pager)->submit(batch).is_ok());
            CHECK(dsection, (*pager)->drain().is_ok());
            {
                std::lock_guard lock(claimed->mutex);
                CHECK(dsection, claimed->claims == 1 && claimed->tag == 4242);
            }
            CHECK(dsection, block_matches(buf_x.get(), 0));
            // The unclaimed result stays deliverable via wait().
            std::vector<ReadResult> rest;
            CHECK(dsection, collect(**pager, 1, rest));
            CHECK(dsection, rest[0].tag == 4243 && rest[0].status.is_ok());
            CHECK(dsection, block_matches(buf_y.get(), 1));

            // After unregistration the same tag goes to wait() again.
            (*pager)->unregister_result_handler(handler_id);
            (*pager)->unregister_result_handler(handler_id);  // unknown id: no-op
            const ReadOp one[1] = {op_x};
            CHECK(dsection, (*pager)->submit(one).is_ok());
            CHECK(dsection, (*pager)->drain().is_ok());
            std::vector<ReadResult> again;
            CHECK(dsection, collect(**pager, 1, again));
            CHECK(dsection, again[0].tag == 4242 && again[0].status.is_ok());
            {
                std::lock_guard lock(claimed->mutex);
                CHECK(dsection, claimed->claims == 1);
            }

            // A throwing handler is caught and treated as not handling.
            const std::uint64_t thrower = (*pager)->register_result_handler(
                [](const ReadResult&) -> bool { throw 7; });
            CHECK(dsection, thrower != 0);
            ReadOp op_z = op_x;
            op_z.tag = 4244;
            const ReadOp zbatch[1] = {op_z};
            CHECK(dsection, (*pager)->submit(zbatch).is_ok());
            CHECK(dsection, (*pager)->drain().is_ok());
            (*pager)->unregister_result_handler(thrower);
            std::vector<ReadResult> zres;
            CHECK(dsection, collect(**pager, 1, zres));
            CHECK(dsection, zres[0].tag == 4244 && zres[0].status.is_ok());
            std::printf("PASS: result-handler demultiplexing\n");
        }
    }
    buffers.clear();
    ops.clear();

    // --- Caps/backpressure: batch larger than both caps ---------------------
    {
        const char* section = "caps";
        PagerConfig config;
        config.depth = 4;
        config.max_inflight_bytes = 64ull << 10;
        config.policy = m1engine::IOPolicy::Background;
        auto pager = Pager::create(config);
        CHECK(section, pager);
        auto file = (*pager)->open(temp.path);
        CHECK(section, file);

        constexpr std::size_t n = 64;
        std::vector<Buffer> bufs;
        std::vector<ReadOp> batch;
        std::vector<std::uint64_t> exp_block(n);
        for (std::size_t i = 0; i < n; ++i) {
            bufs.push_back(make_buffer());
            CHECK(section, bufs.back() != nullptr);
            const std::uint64_t block = static_cast<std::uint64_t>((i * 37) % kBlocks);
            exp_block[i] = block;
            ReadOp op;
            op.fd = file->fd();
            op.offset = block * kBlock;
            op.bytes = static_cast<std::uint32_t>(kBlock);
            op.dst = bufs.back().get();
            op.tag = static_cast<std::uint64_t>(i);
            batch.push_back(op);
        }
        // 256 KiB of requests against a 64 KiB cap and depth 4, from this
        // single thread: must complete in waves without deadlock.
        CHECK(section, (*pager)->submit(batch).is_ok());
        CHECK(section, (*pager)->drain().is_ok());
        std::vector<ReadResult> results;
        CHECK(section, collect(**pager, n, results));
        for (std::size_t i = 0; i < n; ++i) {
            const ReadResult r =
                result_for_tag(results, static_cast<std::uint64_t>(i));
            CHECK(section, r.status.is_ok());
            CHECK(section, block_matches(bufs[i].get(), exp_block[i]));
        }
        const auto stats = (*pager)->stats();
        CHECK(section, stats.submitted == n);
        CHECK(section, stats.completed == n);
        CHECK(section, stats.failed == 0);
        CHECK(section, stats.peak_depth <= config.depth);
        CHECK(section, stats.peak_depth > 0);
        std::printf("PASS: caps/backpressure waves (peak_depth=%u)\n", stats.peak_depth);
    }

    // --- Destructor without drain -------------------------------------------
    {
        const char* section = "dtor-without-drain";
        std::vector<Buffer> bufs;
        for (int i = 0; i < 32; ++i) {
            bufs.push_back(make_buffer());
            CHECK(section, bufs.back() != nullptr);
        }
        {
            PagerConfig config;
            config.depth = 4;
            config.max_inflight_bytes = 64ull << 10;
            auto pager = Pager::create(config);
            CHECK(section, pager);
            auto file = (*pager)->open(temp.path);
            CHECK(section, file);
            std::vector<ReadOp> batch;
            for (std::size_t i = 0; i < bufs.size(); ++i) {
                ReadOp op;
                op.fd = file->fd();
                op.offset = static_cast<std::uint64_t>(i) * kBlock;
                op.bytes = static_cast<std::uint32_t>(kBlock);
                op.dst = bufs[i].get();
                op.tag = static_cast<std::uint64_t>(i);
                batch.push_back(op);
            }
            CHECK(section, (*pager)->submit(batch).is_ok());
            // No drain: leaving the scope must stop and join cleanly.
        }
        std::printf("PASS: destructor without drain\n");
    }

    std::printf("PASS: all pager tests\n");
    return 0;
}
