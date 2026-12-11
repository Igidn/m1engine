#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "m1engine/core/status.hpp"
#include "m1engine/engine_types.hpp"
#include "m1engine/kv/kv_store.hpp"

namespace m1engine {

class MetalContext;

// ---------------------------------------------------------------------------
// QSA indexer (host CPU) and paged attention (Metal).
//
// Geometry defaults: 16 query heads, 2 KV heads, head_dim 256; the indexer
// is a compressed multi-query/single-key (MQA) scorer with 4 index query
// heads, 1 shared index key head, and index_dim 128. Indexer keys are
// pooled over groups of `group_size` tokens (default 4): group g covers
// tokens [g*group_size, (g+1)*group_size). The 4-token compression applies
// ONLY to the pooled indexer keys; attention KV stays per-token with one
// KVStore record per token, so 2 KV heads x 256 dims are attended per
// token when no selection restriction is supplied.
//
// Indexer scoring (deterministic, host CPU, float arithmetic):
//   pooled_key(g) = mean of the per-token index key rows in group g
//   score(g)      = mean over index query heads h of
//                   (index_q[h] . pooled_key(g)) / sqrt(index_dim)
// A group is a scored candidate only when it is COMPLETE at the current
// position: its last token index (g+1)*group_size - 1 is <= position and
// the group lies inside the supplied token count. Tokens after the last
// complete group (the unaligned tail, which also includes the partial
// group containing `position`) are never scored; qsa_select_blocks adds
// them back separately.
//
// Selection: the top `top_groups` complete groups by score descending
// (default 512 groups, i.e. 2,048 tokens at the default group size).
// Ties are broken by the LOWER group id first. Non-finite scores (NaN or
// +/-infinity, from non-finite inputs or overflow) sort after every
// finite score; among non-finite scores the lower group id comes first.
// Non-finite groups are still selectable when the cap exceeds the number
// of finite groups. Selected group ids are stored sorted ASCENDING in
// QSAIndex::selected_groups, giving a stable gather order regardless of
// score rank.
//
// qsa_select_blocks(index, n_tokens, position) returns, in ascending
// order with no duplicates: every token of every selected group, plus
// every tail token from tail_start through min(n_tokens, position+1)-1,
// where tail_start = complete_groups(n_tokens, position) * group_size
// and complete_groups = min(n_tokens, position+1) / group_size (integer
// division). Every returned token is <= position and < n_tokens. A
// selected group that is not complete at the supplied (n_tokens,
// position), a non-ascending or duplicated selection, or a config whose
// group_size disagrees with the index is InvalidArgument.
//
// Attention (Metal, synchronous like the GEMV dispatch): one threadgroup
// per (query row, query head). Query head h reads KV head h / gqa_group
// where gqa_group = q_heads / kv_heads (default 8: KV head 0 serves query
// heads 0..7, KV head 1 serves 8..15). Scores use scale 1/sqrt(head_dim)
// and an online softmax (running maximum with accumulator rescaling) over
// the selected tokens in the order supplied. Causality: a query row at
// position p attends only tokens whose block-table index is <= p; masked
// tokens contribute nothing, and a row with no attendable token produces
// zeros for that head. Thread lanes own head_dim elements strided across
// the threadgroup; each token's dot product is a threadgroup reduction
// and the softmax accumulator lives in the output buffer (zeroed by the
// kernel, rescaled per token, divided by the softmax denominator at the
// end), so no dense [tokens x heads x dim] KV buffer is ever built. The
// host stages the selected tokens' raw stored bytes (one KVStore::get
// per selected token) into contiguous Metal buffers; that staging copy
// is the stand-in for a device-side gather ring at this stage.
//
// KV bytes are dequantized on-GPU per element from the stored layout:
// NVFP4 (36 bytes per 64 elements per head: four UE4M3 scale bytes, then
// packed E2M1 nibbles with element j in the low nibble and element j+8 in
// the high nibble of each packed byte, mirroring the host helpers in
// kv_store.hpp) or FP16 (little-endian half per element). QSAConfig::
// nvfp4 must match the KVStore mode; kv_heads and head_dim must match the
// store's KVConfig. Mismatches are InvalidArgument, validated together
// with the config before any block is touched.
//
// Error contract for attention calls (nothing is written to `out` and no
// command buffer is encoded when validation or gathering fails):
//   1. QSAConfig problems                          -> InvalidArgument
//   2. config/store geometry or mode mismatch    -> InvalidArgument
//   3. q/out shape problems, any overlap between the q and out spans
//      (the kernel zeroes its output accumulator before reading q, so
//      q and out must not alias), token_indices not strictly ascending,
//      a token index outside the block table or after the last query
//      position                                  -> InvalidArgument
//   4. KVStore::get failures, propagated as-is: unknown or zero
//      (tombstone) block id -> NotFound; swapped, freed, loading, or
//      wrong-layer block -> InvalidArgument. All selected blocks are
//      gathered BEFORE anything is encoded, so a swapped/missing block
//      fails the whole call with `out` untouched. A stored view whose
//      byte size disagrees with the configured mode is InvalidArgument.
// An empty effective token set (empty block table with empty
// token_indices) is not an error: `out` is zero-filled and Ok returned.
//
// A QSA owner resolves both attention pipelines at create time (a missing
// kernel fails there, mirroring Compute) and is used from a single
// thread. The free qsa_attention/qsa_decode/qsa_prefill functions take
// the owner plus an explicit QSAConfig; the QSA member functions without
// a config argument use the config stored at create time (the default
// geometry when create(ctx) without a config was used). qsa_decode is a
// single query row at `position`; qsa_prefill is one or more query rows
// starting at `position0` (row r sits at position0 + r). Both are thin
// wrappers over the shared qsa_attention core: they differ only in how
// many query rows the `q` span is validated to hold (decode requires
// exactly one row). The q and out spans must not overlap in any of
// these entry points.
// ---------------------------------------------------------------------------

struct QSAConfig {
    std::uint32_t q_heads = 16;
    std::uint32_t kv_heads = 2;
    std::uint32_t head_dim = 256;
    std::uint32_t index_q_heads = 4;
    std::uint32_t index_kv_heads = 1;  // MQA: one shared index key head
    std::uint32_t index_dim = 128;
    std::uint32_t group_size = 4;      // tokens per indexer group
    std::uint32_t top_groups = 512;    // scored groups kept (2048 tokens)
    bool nvfp4 = true;                 // must match the KVStore mode
};

// Validates a QSAConfig: nonzero q_heads/kv_heads/head_dim/index_q_heads/
// index_dim/group_size, q_heads divisible by kv_heads, index_kv_heads
// exactly 1 (the compressed MQA indexer has one shared key head), and
// head_dim a multiple of 64 in NVFP4 mode (matching the KV store rule).
// top_groups may be zero (empty scored selection). InvalidArgument on
// any violation.
[[nodiscard]] Status qsa_validate_config(const QSAConfig& config);

// Query heads served by one KV head: q_heads / kv_heads (8 by default).
// Precondition: qsa_validate_config(config) passed (kv_heads != 0).
[[nodiscard]] std::uint32_t qsa_gqa_group(const QSAConfig& config) noexcept;

struct QSAIndex {
    std::vector<std::uint32_t> selected_groups;  // ascending group ids
    // Score of every complete group at build time, in group order
    // (empty when there are no complete groups). Non-finite where the
    // inputs produced a non-finite score.
    std::vector<float> group_scores;
    std::uint32_t n_tokens = 0;    // token count supplied at build time
    std::uint32_t position = 0;    // query position supplied at build time
    std::uint32_t group_size = 4;  // group size the index was built with
};

// Builds the scored selection from RAW per-token index keys.
// index_q holds index_q_heads * index_dim floats (one row per index
// query head); index_k holds n_tokens * index_dim floats (the single
// shared index key head, one row per token). Only complete groups at
// `position` are scored and pooled (see the contract above).
[[nodiscard]] Result<QSAIndex> qsa_build_index(const QSAConfig& config,
                                               std::span<const float> index_q,
                                               std::span<const float> index_k,
                                               std::uint32_t n_tokens,
                                               std::uint32_t position);

// Same selection from ALREADY-POOLED group keys: pooled_k holds
// complete_groups * index_dim floats, one row per complete group in
// group order, where complete_groups = min(n_tokens, position+1) /
// config.group_size. Use this when the caller pools keys itself (or
// generates pooled keys directly, e.g. for very long sequences).
[[nodiscard]] Result<QSAIndex> qsa_build_index_pooled(const QSAConfig& config,
                                                      std::span<const float> index_q,
                                                      std::span<const float> pooled_k,
                                                      std::uint32_t n_tokens,
                                                      std::uint32_t position);

// Default-config (QSAConfig{}) overloads of the two builders above.
[[nodiscard]] Result<QSAIndex> qsa_build_index(std::span<const float> index_q,
                                               std::span<const float> index_k,
                                               std::uint32_t n_tokens,
                                               std::uint32_t position);
[[nodiscard]] Result<QSAIndex> qsa_build_index_pooled(std::span<const float> index_q,
                                                      std::span<const float> pooled_k,
                                                      std::uint32_t n_tokens,
                                                      std::uint32_t position);

// Token indices to attend for a query at `position` over `n_tokens`
// present tokens: all selected-group tokens plus the unaligned tail,
// ascending, duplicate-free, every entry <= position and < n_tokens
// (see the contract above). InvalidArgument when the index or config
// disagrees with (n_tokens, position) as documented above.
[[nodiscard]] Result<std::vector<std::uint32_t>> qsa_select_blocks(
    const QSAIndex& index, const QSAConfig& config, std::uint32_t n_tokens,
    std::uint32_t position);

// Same, taking the group size recorded in the index itself.
[[nodiscard]] Result<std::vector<std::uint32_t>> qsa_select_blocks(
    const QSAIndex& index, std::uint32_t n_tokens, std::uint32_t position);

// Out-parameter form of the config overload: on success `out` receives
// the selection; on failure `out` is left untouched.
[[nodiscard]] Status qsa_select_blocks(const QSAIndex& index,
                                       const QSAConfig& config,
                                       std::uint32_t n_tokens,
                                       std::uint32_t position,
                                       std::vector<std::uint32_t>& out);

// One attention request. `q` and `out` hold num_queries * q_heads *
// head_dim floats in row-major (query row, query head, element) order,
// where num_queries is inferred from q.size(). `position` is the
// position of the FIRST query row; row r sits at position + r. The q
// and out spans must not overlap at all (including out.data() ==
// q.data()); overlapping spans are InvalidArgument and `out` is left
// untouched.
// `block_table` is KVStore::block_table(layer, seq) for the sequence
// being attended, in token order. `token_indices` lists the block-table
// positions to attend, strictly ascending; an empty span attends every
// position in the block table (the causal mask still applies per row).
struct QSARequest {
    layer_id layer = 0;
    std::span<const KVBlockId> block_table;
    std::span<const float> q;
    std::span<float> out;
    std::span<const std::uint32_t> token_indices{};
    std::uint32_t position = 0;
};

struct QSAStats {
    std::uint64_t attention_calls = 0;
    std::uint64_t decode_calls = 0;
    std::uint64_t prefill_calls = 0;
    std::uint64_t command_batches = 0;
    std::uint64_t dispatches = 0;
    std::uint64_t bytes_copied_in = 0;
    std::uint64_t bytes_copied_out = 0;
};

class QSA {
public:
    // Resolves both paged-attention pipelines (NVFP4 and FP16) against
    // the context's library up front; a missing kernel fails here rather
    // than at first use. `context` is borrowed and must outlive the QSA.
    [[nodiscard]] static Result<std::unique_ptr<QSA>> create(MetalContext& context);

    // As above, additionally validating and storing `config` as the
    // default used by the config-free member entry points.
    [[nodiscard]] static Result<std::unique_ptr<QSA>> create(MetalContext& context,
                                                             QSAConfig config);

    ~QSA();

    QSA(const QSA&) = delete;
    QSA& operator=(const QSA&) = delete;
    QSA(QSA&&) = delete;
    QSA& operator=(QSA&&) = delete;

    // Config-free entry points using the stored default config; see the
    // free functions for the full contract. `q` folds into QSARequest.
    // In every entry point the q and out spans must not overlap
    // (InvalidArgument otherwise); decode additionally requires exactly
    // one query row in q.
    [[nodiscard]] Result<void> attention(KVStore& store, const QSARequest& request);
    [[nodiscard]] Result<void> decode(KVStore& store, layer_id layer,
                                      std::span<const KVBlockId> block_table,
                                      std::span<const float> q, std::span<float> out,
                                      std::span<const std::uint32_t> token_indices,
                                      std::uint32_t position);
    [[nodiscard]] Result<void> prefill(KVStore& store, layer_id layer,
                                       std::span<const KVBlockId> block_table,
                                       std::span<const float> q, std::span<float> out,
                                       std::span<const std::uint32_t> token_indices,
                                       std::uint32_t position0);

    [[nodiscard]] QSAStats stats() const;
    [[nodiscard]] const QSAConfig& config() const noexcept { return config_; }

private:
    QSA();
    friend Result<void> qsa_attention(QSA& qsa, KVStore& store,
                                    const QSARequest& request,
                                    const QSAConfig& config);
    friend Result<void> qsa_decode(QSA& qsa, KVStore& store, layer_id layer,
                                   std::span<const KVBlockId> block_table,
                                   std::span<const float> q, std::span<float> out,
                                   const QSAConfig& config,
                                   std::span<const std::uint32_t> token_indices,
                                   std::uint32_t position);
    friend Result<void> qsa_prefill(QSA& qsa, KVStore& store, layer_id layer,
                                    std::span<const KVBlockId> block_table,
                                    std::span<const float> q,
                                    std::span<float> out, const QSAConfig& config,
                                    std::span<const std::uint32_t> token_indices,
                                    std::uint32_t position0);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    QSAConfig config_{};
};

// Shared attention core: computes `out` from the request's query rows
// over the selected block-table tokens (see QSARequest and the error
// contract above). The q and out spans must not overlap; any overlap
// is InvalidArgument with `out` untouched. Synchronous: `out` holds
// final values on Ok.
[[nodiscard]] Result<void> qsa_attention(QSA& qsa, KVStore& store,
                                         const QSARequest& request,
                                         const QSAConfig& config);

// Single query row (q/out each q_heads*head_dim floats) at `position`;
// thin wrapper over qsa_attention with num_queries == 1. A q span that
// is not exactly one query row (including a multi-row q) is
// InvalidArgument with `out` untouched, as is any overlap between the
// q and out spans.
[[nodiscard]] Result<void> qsa_decode(QSA& qsa, KVStore& store, layer_id layer,
                                      std::span<const KVBlockId> block_table,
                                      std::span<const float> q, std::span<float> out,
                                      const QSAConfig& config,
                                      std::span<const std::uint32_t> token_indices,
                                      std::uint32_t position);

// Query chunk: q/out hold rows * q_heads * head_dim floats, row r at
// position0 + r; thin wrapper over qsa_attention. The q and out spans
// must not overlap; any overlap is InvalidArgument with `out`
// untouched.
[[nodiscard]] Result<void> qsa_prefill(QSA& qsa, KVStore& store, layer_id layer,
                                       std::span<const KVBlockId> block_table,
                                       std::span<const float> q,
                                       std::span<float> out, const QSAConfig& config,
                                       std::span<const std::uint32_t> token_indices,
                                       std::uint32_t position0);

}  // namespace m1engine
