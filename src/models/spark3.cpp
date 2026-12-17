#include "models.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-iswa.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

void llama_model_spark3::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK, hparams.n_lora_q);
    ml.get_key_or_arr(LLM_KV_ATTENTION_KV_SOURCE_MAP, hparams.kv_source_impl, hparams.n_layer(), false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer(), true);

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL, hparams.indexer_kpool, false);
    const bool qsa = hparams.indexer_n_head || hparams.indexer_head_size || hparams.indexer_top_k || hparams.indexer_kpool;
    if (qsa && (!hparams.indexer_n_head || !hparams.indexer_head_size ||
            hparams.indexer_head_size < hparams.n_rot_full || hparams.indexer_head_size > INT32_MAX / 2 ||
            !hparams.indexer_top_k || hparams.indexer_kpool < 2 || hparams.indexer_kpool > INT32_MAX ||
            hparams.indexer_top_k % hparams.indexer_kpool ||
            uint64_t(hparams.indexer_n_head) * hparams.indexer_head_size > INT32_MAX)) {
        throw std::runtime_error("invalid Spark3 QSA indexer dimensions or block budget");
    }

    if (!hparams.is_swa_any() || std::all_of(hparams.is_swa_impl.begin(), hparams.is_swa_impl.begin() + hparams.n_layer(),
            [](uint32_t swa) { return swa != 0; })) {
        throw std::runtime_error("Spark3 requires both full and sliding attention layers");
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    const auto & sections = hparams.rope_sections;
    if (sections != std::array<int, 4>{} &&
            (sections[0] <= 0 || sections[1] <= 0 || sections[2] <= 0 || sections[3] != 0 ||
             int64_t(sections[0]) + sections[1] + sections[2] != hparams.n_rot_full / 2)) {
        throw std::runtime_error("invalid Spark3 mRoPE sections");
    }

    if (hparams.n_swa == 0 || hparams.n_swa > INT32_MAX) {
        throw std::runtime_error("invalid Spark3 sliding window");
    }
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t src = hparams.kv_source(il);
        if (src > il || (src != il && (hparams.is_swa(il) || hparams.is_swa(src) || !hparams.has_kv(src)))) {
            throw std::runtime_error("invalid Spark3 CED layer mapping");
        }
        const uint32_t head_dim = hparams.n_embd_head_k(il);
        const uint32_t n_rot = hparams.n_rot(il);
        const uint32_t n_head_kv = hparams.n_head_kv(il);
        if (head_dim != hparams.n_embd_head_v(il) || n_rot == 0 || n_rot > head_dim || n_rot % 2 != 0 ||
            n_head_kv == 0 || hparams.n_head(il) == 0 || hparams.n_head(il) % n_head_kv != 0 ||
            (!hparams.has_kv(il) && n_head_kv != hparams.n_head_kv(src))) {
            throw std::runtime_error("invalid Spark3 attention dimensions");
        }
    }

    type = LLM_TYPE_UNKNOWN;
    if (hparams.n_layer() == 32 && hparams.n_embd == 2048) {
        type = LLM_TYPE_1_7B;
    } else if (hparams.n_layer() == 40) {
        if (hparams.n_embd == 2560) {
            type = LLM_TYPE_4B;
        } else if (hparams.n_embd == 4096) {
            type = LLM_TYPE_9B;
        }
    }
}

void llama_model_spark3::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    for (int il = 0; il < n_layer; ++il) {
        auto & layer = layers[il];

        const int64_t n_head = hparams.n_head(il);
        const int64_t n_kv = hparams.n_head_kv(il);
        const int64_t head_dim = hparams.n_embd_head_k(il);
        const int64_t n_ff = hparams.n_ff(il);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", il), {n_embd}, 0);
        if (hparams.n_lora_q) {
            layer.wq_a = create_tensor(tn(LLM_TENSOR_ATTN_Q_A, "weight", il), {n_embd, hparams.n_lora_q}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", il), {hparams.n_lora_q}, 0);
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q_B, "weight", il), {hparams.n_lora_q, head_dim * n_head}, 0);
        } else {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), {n_embd, head_dim * n_head}, 0);
        }
        if (hparams.has_kv(il)) {
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", il), {n_embd, head_dim * n_kv}, 0);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", il), {n_embd, head_dim * n_kv}, 0);
        }
        if (hparams.indexer_kpool && !hparams.is_swa(il)) {
            const int64_t dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), {n_embd, dim * hparams.indexer_n_head}, 0);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), {dim}, 0);
            if (hparams.has_kv(il)) {
                layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), {n_embd, dim}, 0);
                layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), {dim}, 0);
            }
        }
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), {n_embd, n_head}, TENSOR_NOT_REQUIRED);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), {head_dim * n_head, n_embd}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", il), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd, n_ff}, 0);
        layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", il), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {n_ff, n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_spark3::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

namespace {

struct spark3_tail : llm_graph_input_i {
    const llama_kv_cache_context * swa;
    llama_pos start = -1;
    llm_attn_mask mask = {};

    // Only a fresh, contiguous text prompt can skip the prefix. Check the
    // entire batch before the first early exit, including later ubatches.
    llama_pos tail_start(const llm_graph_params & params) const {
        const auto & u = params.ubatch;
        const auto & cp = params.cparams;
        if (u.n_tokens_remaining < 0 || !u.data || u.data->batch_idxs.empty() || cp.n_seq_max != 1) {
            return -1;
        }
        if (u.data->batch_idxs.front() != 0) {
            return swa->get_seq_keep_from(0);
        }
        const llama_pos start = int32_t(u.n_tokens) + u.n_tokens_remaining - 1 - int32_t(params.model->hparams.n_swa);
        if (start <= 0 || u.pos[0] != 0 || !cp.causal_attn || cp.training || cp.cb_eval || cp.embeddings ||
            cp.embeddings_nextn || cp.embeddings_layer_inp_dev || cp.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            std::any_of(cp.embeddings_layer_inp.begin(), cp.embeddings_layer_inp.end(), [](bool e) { return e; })) {
            return -1;
        }
        llama_pos pos = 0;
        for (const auto & part : swa->get_ubatches()) {
            if (!part.token || part.embd || part.embd_state || part.embd_row || part.attn_scope ||
                !part.data || !part.data->embd_state_row.empty()) {
                return -1;
            }
            for (uint32_t i = 0; i < part.n_tokens; ++i) {
                if (part.pos[i] != pos++ || part.n_seq_id[i] != 1 || part.seq_id[i][0] != 0) {
                    return -1;
                }
            }
        }
        return start;
    }

    // The cache already includes the current ubatch. Check every required
    // position, including on graph reuse after a rollback or state restore.
    bool valid_history(const llm_graph_params & params) const {
        const auto & u = params.ubatch;
        if (!u.data || u.data->batch_idxs.empty() || u.data->batch_idxs.front() != 0 ||
            params.cparams.n_seq_max != 1 || !u.token || u.embd || u.seq_id[0][0] != 0) {
            return true;
        }
        const auto * full = params.model->hparams.indexer_kpool ?
            static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_mla() :
            static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_base();
        const auto & history = full->get_cells(0).seq_pos_get(0);
        if (u.pos[0] == 0) {
            // Automatic positions restart at zero if a rollback emptied only SWA.
            return history.size() == u.n_tokens;
        }
        // An image spans many cells at one time position. Compare the required
        // suffix with the full cache instead of assuming contiguous time IDs.
        const auto & positions = swa->get_cells(0).seq_pos_get(0);
        auto it = positions.lower_bound({u.pos[0], 0});
        auto ref = history.lower_bound({u.pos[0], 0});
        for (uint32_t i = 1; i < params.model->hparams.n_swa; ++i) {
            if (ref == history.begin()) {
                return u.pos[0] < int32_t(i);
            }
            if (it == positions.begin() || (--it)->first != (--ref)->first) {
                return false;
            }
        }
        return true;
    }

    void set_input(const llama_ubatch * batch) override {
        if (start < 0 || !mask.raw || !mask.raw->buffer) {
            return;
        }
        swa->set_input_attn_mask(mask, batch, true);
        const auto truncate = [&](auto * data, auto drop) {
            for (const auto & cell : swa->get_cells(0).seq_pos_get(0)) {
                if (cell.first >= start) {
                    break;
                }
                for (uint32_t i = 0; i < batch->n_tokens; ++i) {
                    if (batch->pos[i] >= start) {
                        data[size_t(i)*mask.n_kv + cell.second] = drop;
                    }
                }
            }
        };
        if (mask.raw->type == GGML_TYPE_F16) {
            truncate(static_cast<ggml_fp16_t *>(mask.raw->data), ggml_fp32_to_fp16(-INFINITY));
        } else {
            truncate(static_cast<float *>(mask.raw->data), -INFINITY);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        swa = params.model->hparams.indexer_kpool ?
            static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_swa() :
            static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_swa();
        return start < 0 && tail_start(params) < 0 && valid_history(params);
    }
};

// The DSA+SWA cache provides three contexts. Spark3 stores independent K and V in
// both attention contexts, whereas the standard DSA graph input assumes K-only MLA.
struct spark3_input : llm_graph_input_i {
    llm_graph_input_attn_kv full;
    llm_graph_input_attn_kv swa;
    const llama_kv_cache_context * index;
    ggml_tensor * index_idxs;
    ggml_tensor * members = nullptr;
    ggml_tensor * pos     = nullptr;
    ggml_tensor * visible = nullptr;
    ggml_tensor * tail    = nullptr;
    ggml_tensor * pool_rows = nullptr;
    int64_t prefix = 0;

    int64_t reusable_blocks() const {
        // Keep a nonempty suffix for new groups and padding.
        return std::min(index->pooled_prefix(), members->ne[1] - 16);
    }

    spark3_input(ggml_context * ctx, const llama_ubatch & batch, const llama_hparams & hp,
                 const llama_cparams & cp, const llama_kv_cache_dsa_iswa_context * mem) :
        full(hp, cp, mem->get_dsa()->get_mla()), swa(hp, cp, mem->get_swa()), index(mem->get_dsa()->get_lid()) {
        for (auto * input : { &full, &swa }) {
            input->self_k_idxs = input->mctx->build_input_k_idxs(ctx, batch);
            input->self_v_idxs = input->mctx->build_input_v_idxs(ctx, batch);
            auto & mask = input->self_attn_mask;
            mask.n_kv = input->mctx->get_n_kv();
            mask.raw = ggml_new_tensor_2d(ctx, cp.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, mask.n_kv, batch.n_tokens);
            ggml_set_input(mask.raw);
        }
        index_idxs = index->build_input_k_idxs(ctx, batch);

        const int64_t ratio = hp.indexer_kpool;
        const int64_t n_kv = full.mctx->get_n_kv();
        if (n_kv > hp.indexer_top_k) {
            // A single sequence has at most floor(n_kv / ratio) complete groups.
            const int64_t extra = cp.n_seq_max > 1 ? cp.n_seq_max : 0;
            const int64_t blocks = GGML_PAD(n_kv / ratio + extra, 16);
            members = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ratio, blocks);
            pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, blocks * hp.n_pos_per_embd());
            visible = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, blocks, batch.n_tokens);
            tail    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ratio, batch.n_tokens);
            for (auto * t : { members, pos, visible, tail }) {
                ggml_set_input(t);
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * mem = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);
        full.mctx = mem->get_dsa()->get_mla();
        swa.mctx  = mem->get_swa();
        index     = mem->get_dsa()->get_lid();
        return (!pool_rows || prefix == reusable_blocks()) &&
               index_idxs->ne[0] == params.ubatch.n_tokens &&
               full.self_attn_mask.n_kv == full.mctx->get_n_kv() &&
               swa.self_attn_mask.n_kv  == swa.mctx->get_n_kv();
    }

    // For a single contiguous text sequence, cell, position and rank
    // coincide. Verify the layout on every use, including after rollback.
    bool set_contiguous_pool(const llama_ubatch * batch) const {
        if (full.cparams.n_seq_max != 1 || !batch->token || batch->embd || batch->seq_id[0][0] != 0) {
            return false;
        }
        for (auto * t : { members, pos, visible, tail }) {
            if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
                return false;
            }
        }
        const auto & cells = full.mctx->get_cells(0);
        const uint32_t n = cells.seq_n_cells(0);
        if (n > full.mctx->get_n_kv()) {
            return false;
        }
        for (uint32_t i = 0; i < batch->n_tokens; ++i) {
            if (batch->pos[i] < 0 || uint32_t(batch->pos[i]) >= n) {
                return false;
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            if (cells.is_empty(i) || cells.pos_get(i) != llama_pos(i) || !cells.seq_has(i, 0)) {
                return false;
            }
        }

        const int64_t ratio = members->ne[0], blocks = members->ne[1];
        auto * ids = static_cast<int32_t *>(members->data);
        auto * p = static_cast<int32_t *>(pos->data);
        auto * mask = static_cast<ggml_fp16_t *>(visible->data);
        auto * extra = static_cast<int32_t *>(tail->data);
        const int64_t complete = n / ratio;
        std::iota(ids, ids + complete * ratio, 0);
        std::fill(ids + complete * ratio, ids + blocks * ratio, 0);
        std::fill_n(p, pos->ne[0], 0);
        for (int64_t b = 0; b < complete; ++b) {
            p[b] = b * ratio;
            if (pos->ne[0] == 4 * blocks) {
                const auto & ext = cells.ext_get(p[b]);
                p[blocks + b] = ext.y;
                p[2 * blocks + b] = ext.x;
                p[3 * blocks + b] = p[b];
            }
        }

        // A completed group is ranked immediately. A row list counts every
        // entry, so pad a partial tail with invalid cells, not repeated keys.
        const auto hidden = ggml_fp32_to_fp16(-INFINITY);
        for (uint32_t i = 0; i < batch->n_tokens; ++i) {
            const int64_t end = int64_t(batch->pos[i]) + 1;
            const int64_t count = end / ratio;
            std::fill_n(mask, count, ggml_fp32_to_fp16(0.0f));
            std::fill(mask + count, mask + blocks, hidden);
            const int64_t rem = end % ratio;
            std::iota(extra, extra + rem, int32_t(end - rem));
            std::fill(extra + rem, extra + ratio, -1);
            mask += blocks;
            extra += ratio;
        }
        return true;
    }

    // Reuse the same row-list op as Qwen4 QSA. Each query is its own
    // stream: its eight heads share a list, but adjacent queries generally
    // pick different blocks. Only the gather indices and mask are materialized.
    ggml_tensor * selected_rows(ggml_context * ctx, ggml_tensor * picks, ggml_tensor * score,
                                ggml_tensor * query_tail, ggml_type type, int64_t n_kv) const {
        const int64_t width = GGML_PAD(picks->ne[0] * members->ne[0] + query_tail->ne[0], 256);
        ggml_tensor * args[] = { picks, score, members, query_tail };
        auto * rows = ggml_custom_4d(ctx, type, width, picks->ne[1], 1, 1, args, 4,
                nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
        const int32_t config[] = { int32_t(n_kv), 1 };
        std::memcpy(&rows->op_params[GGML_INTERNAL_OP_PARAMS], config, sizeof(config));
        return rows;
    }

    // M-RoPE compresses the time axis of an image. Count individual patches
    // for the causal sliding window, including images split across ubatches.
    void set_image_window(const llama_ubatch * batch) const {
        auto * mask = swa.self_attn_mask.raw;
        if (!mask->buffer || !batch->is_pos_2d() || !swa.cparams.causal_attn) {
            return;
        }
        const size_t window = swa.hparams.n_swa;
        for (uint32_t s = 0; s < batch->n_seqs_unq; ++s) {
            const auto id = batch->seq_id_unq[s];
            const auto & cells = swa.mctx->get_cells(id);
            if (cells.seq_n_cells(id) <= window) {
                continue;
            }
            const auto order = cells.seq_multimodal_tail(id, window + batch->n_tokens - 1);
            if (order.empty()) {
                continue;
            }
            const auto fill = [&](auto * data, auto drop) {
                size_t end = order.size();
                for (int64_t i = batch->n_tokens - 1; i >= 0; --i) {
                    const auto * ids = batch->seq_id[i];
                    if (std::find(ids, ids + batch->n_seq_id[i], id) == ids + batch->n_seq_id[i]) {
                        continue;
                    }
                    GGML_ASSERT(end > 0);
                    // Shared queries have identical histories, so only write the row once.
                    if (ids[0] == id) {
                        auto * row = data + i * mask->ne[0];
                        std::fill_n(row, mask->ne[0], drop);
                        for (size_t j = end - std::min(end, window); j < end; ++j) {
                            row[order[j]] = 0;
                        }
                    }
                    --end;
                }
            };
            if (mask->type == GGML_TYPE_F16) {
                fill(static_cast<ggml_fp16_t *>(mask->data), ggml_fp32_to_fp16(-INFINITY));
            } else {
                fill(static_cast<float *>(mask->data), -INFINITY);
            }
        }
    }

    void set_input(const llama_ubatch * batch) override {
        full.set_input(batch);
        swa.set_input(batch);
        set_image_window(batch);
        index->set_input_k_idxs(index_idxs, batch);
        if (pool_rows) {
            std::vector<int32_t> rows(pool_rows->ne[0]);
            std::iota(rows.begin(), rows.end(), int32_t(prefix));
            ggml_backend_tensor_set(pool_rows, rows.data(), 0, ggml_nbytes(pool_rows));
            // Unified KV can use other sequence IDs even with n_seq_max == 1.
            if (batch->n_seqs_unq == 1 && batch->seq_id_unq[0] == 0) {
                index->mark_pool_write();
            }
        }
        if (!members || !members->buffer || set_contiguous_pool(batch)) {
            return;
        }

        const int64_t ratio = members->ne[0];
        const int64_t blocks = members->ne[1];
        full.mctx->set_input_kpool(members, pos, visible, tail, batch, ratio);

        // The generic pool keeps the current group in the tail and repeats the
        // last cell for missing members. Spark3 ranks a group as soon as it fills.
        std::vector<int32_t> cells(ggml_nelements(members)), extra(ggml_nelements(tail));
        ggml_backend_tensor_get(members, cells.data(), 0, ggml_nbytes(members));
        ggml_backend_tensor_get(tail, extra.data(), 0, ggml_nbytes(tail));
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        for (int64_t i = 0; i < tail->ne[1]; ++i) {
            auto * row = extra.data() + i * ratio;
            if (row[ratio - 1] == row[ratio - 2]) {
                std::fill(std::unique(row, row + ratio), row + ratio, -1);
                continue;
            }
            int64_t b = 0;
            while (b < blocks && !std::equal(row, row + ratio, cells.data() + b * ratio)) {
                ++b;
            }
            GGML_ASSERT(b < blocks);
            ggml_backend_tensor_set(visible, &zero, (i * blocks + b) * sizeof(zero), sizeof(zero));
            std::fill_n(row, ratio, -1);
        }
        ggml_backend_tensor_set(tail, extra.data(), 0, ggml_nbytes(tail));
    }
};

ggml_tensor * qsa_scores(ggml_context * ctx, ggml_backend_dev_t device, ggml_tensor * q, ggml_tensor * keys, ggml_tensor * visible) {
    const int64_t dim = q->ne[0], heads = q->ne[1], queries = q->ne[2], blocks = keys->ne[1];
    auto * weights = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, queries), 1.0f / sqrtf(float(dim)));
    auto * fused = ggml_lightning_indexer(ctx, q, ggml_reshape_3d(ctx, keys, dim, 1, blocks), weights, visible);
    if (device && ggml_backend_dev_supports_op(device, fused)) {
        return fused;
    }

    auto * dots = ggml_mul_mat(ctx, keys, ggml_reshape_2d(ctx, q, dim, heads * queries));
    dots = ggml_reshape_3d(ctx, ggml_relu(ctx, dots), blocks, heads, queries);
    dots = ggml_cont(ctx, ggml_permute(ctx, dots, 1, 0, 2, 3));
    auto * score = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, dots), blocks, queries);
    score = ggml_scale(ctx, score, 1.0f / sqrtf(float(dim)));
    return ggml_add(ctx, score, ggml_cast(ctx, visible, GGML_TYPE_F32));
}

bool spark3_arc140t(ggml_backend_dev_t dev) {
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU &&
           std::strncmp(ggml_backend_dev_name(dev), "Vulkan", 6) == 0 &&
           std::strstr(ggml_backend_dev_description(dev), "Arc(TM) 140T GPU");
}

// K=1024 selects with Vulkan radix. Its tie order is lane first, then iteration.
// Lay out consecutive block IDs in that order. The first 512 IDs are sentinels.
ggml_tensor * spark3_radix_blocks(ggml_context * ctx, ggml_tensor * score) {
    constexpr int64_t lanes = 1024;
    constexpr int64_t k = 512;
    const int64_t blocks = score->ne[0], queries = score->ne[1];
    const int64_t width = GGML_PAD(k + blocks, lanes);
    const auto pad = [&](int64_t n, float value) {
        return ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, queries), value);
    };
    auto * padded = ggml_concat(ctx, pad(k, INFINITY), score, 0);
    if (width > k + blocks) {
        padded = ggml_concat(ctx, padded, pad(width - k - blocks, -INFINITY), 0);
    }
    auto * rows = ggml_reshape_3d(ctx, padded, width / lanes, lanes, queries);
    auto * interleaved = ggml_cont_2d(ctx, ggml_permute(ctx, rows, 1, 0, 2, 3), width, queries);
    auto * wide = ggml_top_k(ctx, interleaved, lanes);

    // Undo the transpose: original ID = lane * stride + iteration - k.
    const float stride = float(width / lanes);
    auto * idx = ggml_cast(ctx, wide, GGML_TYPE_F32);
    auto * col = ggml_floor(ctx, ggml_scale(ctx, idx, 1.0f / lanes));
    auto * ids = ggml_add(ctx, ggml_scale_bias(ctx, idx, stride, -k), ggml_scale(ctx, col, float(1 - width)));

    // Compact by ID only. The 512 real IDs are nonnegative and all sentinels are negative.
    auto * keep = ggml_top_k(ctx, ids, k);
    auto * result = ggml_get_rows(ctx, ggml_reshape_3d(ctx, ids, 1, lanes, queries), keep);
    return ggml_cast(ctx, ggml_reshape_2d(ctx, result, k, queries), GGML_TYPE_I32);
}

// Resolve cutoff ties by block order without perturbing close but unequal scores.
ggml_tensor * spark3_top_blocks(ggml_context * ctx, ggml_backend_dev_t device, ggml_tensor * score, int64_t k,
                                bool offload_kqv) {
    const int64_t blocks = score->ne[0], queries = score->ne[1];
    if (k == blocks) {
        return ggml_top_k(ctx, score, k);
    }
    // The Arc 140T Vulkan N-ary selector keeps earlier columns on cutoff ties
    // for K=512. The fused indexer accumulates from +0 with positive weights.
    // Radix selection needs an explicit permutation to preserve those ties.
    if (offload_kqv && k == 512 && blocks <= 65536 && score->op == GGML_OP_LIGHTNING_INDEXER &&
            spark3_arc140t(device) && !getenv("LLAMA_SPARK3_DISABLE_SINGLE_TOP_K")) {
        if (((queries == 512 && blocks >= 4096) || (queries == 1 && blocks >= 8192)) &&
                blocks <= 16384 && !getenv("LLAMA_SPARK3_DISABLE_RADIX")) {
            return spark3_radix_blocks(ctx, score);
        }
        auto * picks = ggml_top_k(ctx, score, k);
        if (ggml_backend_dev_supports_op(device, picks)) {
            return picks;
        }
    }
    // Visible scores are nonnegative. Map -inf to -1 so two hidden
    // blocks compare equal when fewer than k blocks are visible.
    auto * finite = ggml_clamp(ctx, score, -1.0f, std::numeric_limits<float>::max());
    auto * rows = ggml_reshape_3d(ctx, finite, 1, blocks, queries);
    ggml_tensor * delta = nullptr;
    if (device && blocks > 2048) {
        // Avoid sorting the whole history. The minimum of an unordered
        // top-k is the same cutoff for every choice among tied blocks.
        auto * picks = ggml_top_k(ctx, score, k);
        auto * values = ggml_reshape_2d(ctx, ggml_get_rows(ctx, rows, picks), k, queries);
        auto * neg_min = ggml_pool_1d(ctx, ggml_scale(ctx, values, -1.0f), GGML_OP_POOL_MAX, k, k, 0);
        if (ggml_backend_dev_supports_op(device, neg_min)) {
            delta = ggml_add(ctx, finite, neg_min);
        }
    }
    if (!delta) {
        auto * sorted = ggml_argsort(ctx, score, GGML_SORT_ORDER_DESC);
        auto * kth = ggml_view_2d(ctx, sorted, 1, queries, sorted->nb[1], (k - 1) * sorted->nb[0]);
        auto * threshold = ggml_get_rows(ctx, rows, kth);
        delta = ggml_sub(ctx, finite, ggml_reshape_2d(ctx, threshold, 1, queries));
    }
    auto * groups = ggml_sgn(ctx, delta);
    auto * order = ggml_arange(ctx, 0, blocks, 1);
    return ggml_top_k(ctx, ggml_sub(ctx, ggml_scale(ctx, groups, blocks), order), k);
}
} // namespace

llama_model_spark3::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    auto * inp = build_inp_embd(model.tok_embd);
    auto * pos = build_inp_pos();
    const int source = hparams.kv_source(n_layer - 1);
    int last_kv = source;
    bool shared = source < n_layer - 1;
    for (int il = source + 1; il < n_layer; ++il) {
        if (hparams.is_swa(il)) {
            last_kv = il;
        } else if (hparams.kv_source(il) != uint32_t(source)) {
            shared = false;
        }
    }
    const bool kv_only = shared && last_kv > source && !params.n_outputs && !cparams.embeddings &&
        !cparams.embeddings_nextn && !cparams.training && !cparams.cb_eval && !cparams.embeddings_layer_inp_dev &&
        std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool v) { return v; });
    int stop = kv_only ? last_kv : -1;
    bool last_query_only = false;
    auto * dense = hparams.indexer_kpool ? nullptr : build_attn_inp_kv_iswa();
    spark3_input * qsa = nullptr;
    std::vector<ggml_tensor *> pooled(n_layer);
    if (!dense) {
        auto input = std::make_unique<spark3_input>(ctx0, ubatch, hparams, cparams,
                static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx));
        qsa = input.get();
        res->add_input(std::move(input));
    }

    llm_attn_mask late;
    if (shared && last_kv > source) {
        auto tail = std::make_unique<spark3_tail>();
        tail->swa = dense ? dense->mctx->get_swa() : qsa->swa.mctx;
        if (!tail->valid_history(params)) {
            throw std::runtime_error("Spark3: incomplete SWA history, clear the sequence and replay the prompt");
        }
        tail->start = tail->tail_start(params);
        if (tail->start >= 0 && ubatch.pos[0] == 0) {
            // Keep the prefix for early SWA layers until the batch finishes.
            // On abort, discard the incomplete sequence in all three caches.
            tail->swa->set_seq_keep_from(0, tail->start);
            if (dense) {
                dense->mctx->get_base()->set_seq_keep_from(0, 0);
            } else {
                qsa->full.mctx->set_seq_keep_from(0, 0);
                qsa->index->set_seq_keep_from(0, 0);
            }
        }
        if (tail->start >= 0 && kv_only && ubatch.n_tokens_remaining > int32_t(hparams.n_swa)) {
            stop = source;
            LLAMA_LOG_DEBUG("spark3: CED early exit layer=%d remaining=%d\n", stop, ubatch.n_tokens_remaining);
        }
        if ((tail->start >= 0 && stop != source) || (ubatch.data && ubatch.data->batch_idxs.empty())) {
            late.n_kv = tail->swa->get_n_kv();
            late.raw = ggml_new_tensor_2d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, late.n_kv, n_tokens);
            ggml_set_input(late.raw);
            tail->mask = late;
        }
        if (tail->start >= 0 && !ubatch.n_tokens_remaining) {
            last_query_only = qsa && n_tokens > 1 && params.n_outputs == 1 && ubatch.output[n_tokens - 1];
            LLAMA_LOG_INFO("spark3: CED tail source=%d start=%d tokens=%d\n", source, tail->start, tail->start + int(hparams.n_swa) + 1);
        }
        res->add_input(std::move(tail));
    }

    auto * out_ids = stop < 0 && !last_query_only ? build_inp_out_ids() : nullptr;

    // Spark3 uses interleaved T/H/W for both attention types when M-RoPE is enabled.
    // SWA rotates more pairs, e.g. 256 dimensions give 43 T, 43 H and 42 W pairs.
    const auto interleaved_sections = [](int n_rot) -> std::array<int, 4> {
        const int pairs = n_rot / 2;
        return { (pairs + 2) / 3, (pairs + 1) / 3, pairs / 3, 0 };
    };
    const bool mrope = hparams.use_mrope();
    const auto sections_swa = interleaved_sections(hparams.n_rot_swa);
    if (mrope && hparams.rope_sections != interleaved_sections(hparams.n_rot_full)) {
        // IMROPE assigns unclaimed interleaved channels to its fourth axis.
        auto * pos_thw = ggml_view_1d(ctx0, pos, 3 * n_tokens, 0);
        auto * pos_t   = ggml_view_1d(ctx0, pos, n_tokens, 0);
        pos = ggml_concat(ctx0, pos_thw, pos_t, 0);
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        res->t_layer_inp[il] = inp;

        const int64_t head_dim = hparams.n_embd_head_k(il);
        const int64_t n_head = hparams.n_head(il);
        const int64_t n_kv = hparams.n_head_kv(il);
        const bool swa = hparams.is_swa(il);
        const auto apply_rope = [&](ggml_tensor * x, ggml_tensor * positions) {
            if (!mrope) {
                return ggml_rope_ext(ctx0, x, positions, nullptr, hparams.n_rot(il), GGML_ROPE_TYPE_NEOX,
                        n_ctx_orig, model.get_rope_freq_base(cparams, il), model.get_rope_freq_scale(cparams, il),
                        ext_factor, attn_factor, beta_fast, beta_slow);
            }
            auto rope_sections = swa ? sections_swa : hparams.rope_sections;
            return ggml_rope_multi(ctx0, x, positions, nullptr, hparams.n_rot(il),
                    rope_sections.data(), GGML_ROPE_TYPE_IMROPE,
                    n_ctx_orig, model.get_rope_freq_base(cparams, il), model.get_rope_freq_scale(cparams, il),
                    ext_factor, attn_factor, beta_fast, beta_slow);
        };

        // The last CED layer reads shared KV. Only its query and residual need the output row.
        const bool trim = last_query_only && il == n_layer - 1;
        const int64_t n_queries = trim ? 1 : n_tokens;
        const auto query_rows = [&](ggml_tensor * x) {
            if (!trim) {
                return x;
            }
            // Give sliced masks and indices aligned storage for Vulkan.
            return ggml_cont(ctx0, ggml_view_2d(ctx0, x, x->ne[0], 1, x->nb[1], (n_tokens - 1) * x->nb[1]));
        };
        if (trim) {
            inp = query_rows(inp);
            const int64_t axes = pos->ne[0] / n_tokens;
            auto * last = ggml_view_2d(ctx0, pos, 1, axes, n_tokens * pos->nb[0], (n_tokens - 1) * pos->nb[0]);
            pos = ggml_cont_1d(ctx0, last, axes);
        }
        auto * norm = build_norm(inp, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q;
        if (layer.wq_a) {
            q = build_lora_mm(layer.wq_a, norm);
            q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            q = build_lora_mm(layer.wq_b, q);
        } else {
            q = build_lora_mm(layer.wq, norm);
        }
        q = apply_rope(ggml_reshape_3d(ctx0, q, head_dim, n_head, n_queries), pos);
        cb(q, "Qcur_rope", il);

        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
        if (hparams.has_kv(il)) {
            k = build_lora_mm(layer.wk, norm);
            k = apply_rope(ggml_reshape_3d(ctx0, k, head_dim, n_kv, n_tokens), pos);
            cb(k, "Kcur_rope", il);
            v = ggml_reshape_3d(ctx0, build_lora_mm(layer.wv, norm), head_dim, n_kv, n_tokens);
        }

        const float scale = 1.0f / sqrtf(float(head_dim));
        ggml_tensor * cur;
        const bool use_tail = late.raw && swa && il > source;
        if (dense) {
            const auto saved = dense->self_attn_mask_swa;
            if (use_tail) {
                dense->self_attn_mask_swa = late;
            }
            cur = build_attn(dense, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
            dense->self_attn_mask_swa = saved;
            if (il == stop) {
                return;
            }
        } else {
            const auto & attn = swa ? qsa->swa : qsa->full;
            const auto * cache = attn.mctx;
            if (il != stop) {
                ggml_build_forward_expand(gf, q);
            }
            if (k) {
                ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn.get_k_idxs(), il));
                ggml_build_forward_expand(gf, cache->cpy_v(ctx0, v, attn.get_v_idxs(), il));
            }
            if (il == stop && swa) {
                return;
            }
            ggml_tensor * kv_rows = nullptr;
            auto * mask = query_rows(use_tail ? late.raw : attn.self_attn_mask.raw);
            if (!swa) {
                const int64_t dim = hparams.indexer_head_size;
                const int64_t heads = hparams.indexer_n_head;
                const int64_t ratio = hparams.indexer_kpool;
                if (layer.index_k_proj) {
                    // Pooled DSA reserves a second half for gates. QSA uses an unweighted mean.
                    auto * raw = ggml_pad(ctx0, build_lora_mm(layer.index_k_proj, norm), dim, 0, 0, 0);
                    raw = ggml_reshape_3d(ctx0, raw, 2 * dim, 1, n_tokens);
                    ggml_build_forward_expand(gf, qsa->index->cpy_k(ctx0, raw, qsa->index_idxs, il));
                }
                if (il == stop) {
                    return;
                }
                if (qsa->members) {
                    const int64_t blocks = qsa->members->ne[1];
                    if (layer.index_k_proj) {
                        auto * raw = qsa->index->get_k(ctx0, il);
                        raw = ggml_view_2d(ctx0, raw, dim, raw->ne[2], raw->nb[2], 0);
                        // Cache only source layers and only on full single-token graphs.
                        auto * cache = n_tokens == 1 && stop < 0 && !cparams.cb_eval && !cparams.training ?
                                qsa->index->pooled_keys(il) : nullptr;
                        const int64_t prefix = cache ? qsa->reusable_blocks() : 0;
                        const int64_t count = blocks - prefix;
                        auto * ids = ggml_view_1d(ctx0, qsa->members, ratio * count, prefix * qsa->members->nb[1]);
                        auto * rows = ggml_get_rows(ctx0, raw, ids);
                        // Pool consecutive rows directly without transposing the entire index cache.
                        auto * keys = ggml_pool_2d(ctx0, rows, GGML_OP_POOL_AVG, 1, ratio, 1, ratio, 0, 0);
                        const auto dev = model.dev_layer(il);
                        if (!dev || !ggml_backend_dev_supports_op(dev, keys)) {
                            auto * groups = ggml_reshape_3d(ctx0, rows, dim, ratio, count);
                            keys = ggml_mean(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, groups, 1, 0, 2, 3)));
                        }
                        keys = build_norm(ggml_reshape_2d(ctx0, keys, dim, count), layer.index_k_norm, nullptr, LLM_NORM_RMS, il);
                        auto * positions = qsa->pos;
                        if (prefix) {
                            const int axes = hparams.n_pos_per_embd();
                            positions = ggml_view_2d(ctx0, positions, count, axes, blocks * positions->nb[0], prefix * positions->nb[0]);
                            positions = ggml_cont_1d(ctx0, positions, count * axes);
                        }
                        keys = apply_rope(ggml_reshape_3d(ctx0, keys, dim, 1, count), positions);
                        pooled[il] = ggml_reshape_2d(ctx0, keys, dim, count);
                        if (cache) {
                            if (!qsa->pool_rows) {
                                qsa->prefix = prefix;
                                qsa->pool_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, count);
                                ggml_set_input(qsa->pool_rows);
                                LLAMA_LOG_DEBUG("spark3: pooled index prefix=%lld refresh=%lld\n", (long long) prefix, (long long) count);
                            }
                            auto * dst = ggml_view_2d(ctx0, cache, dim, blocks, cache->nb[1], 0);
                            pooled[il] = ggml_set_rows(ctx0, dst, pooled[il], qsa->pool_rows);
                        }
                    }
                    auto * iq = build_lora_mm(layer.index_q_proj, norm);
                    iq = build_norm(ggml_reshape_3d(ctx0, iq, dim, heads, n_queries), layer.index_q_norm, nullptr, LLM_NORM_RMS, il);
                    iq = apply_rope(iq, pos);
                    auto * visible = query_rows(qsa->visible);
                    auto * tail = query_rows(qsa->tail);
                    auto * score = qsa_scores(ctx0, model.dev_layer(il), iq, pooled[hparams.kv_source(il)], visible);
                    auto * picks = spark3_top_blocks(ctx0, model.dev_layer(il), score, hparams.indexer_top_k / ratio, cparams.offload_kqv);
                    // On integrated Vulkan GPUs a dense mask still scans the entire
                    // history. Keep the dense path for short contexts and any masks
                    // whose visibility is not fully described by the causal pools.
                    auto * dev = model.dev_layer(il);
                    if (dev && cparams.flash_attn && cparams.fused_kv_rows && cparams.offload_kqv &&
                            cparams.n_seq_max == 1 && cparams.causal_attn && !hparams.use_alibi &&
                            !ubatch.attn_scope && !ubatch.embd && n_head == 8 && n_kv == 1 && head_dim == 256 &&
                            mask->ne[0] > GGML_PAD(hparams.indexer_top_k + ratio, 256) &&
                            ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU &&
                            std::strncmp(ggml_backend_dev_name(dev), "Vulkan", 6) == 0) {
                        auto * ids = qsa->selected_rows(ctx0, picks, score, tail, GGML_TYPE_I32, mask->ne[0]);
                        auto * sel = qsa->selected_rows(ctx0, picks, score, tail, mask->type, mask->ne[0]);
                        if (ggml_backend_dev_supports_op(dev, ids) && ggml_backend_dev_supports_op(dev, sel)) {
                            kv_rows = ids;
                            mask = ggml_reshape_4d(ctx0, sel, sel->ne[0], 1, 1, n_queries);
                            res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, ids, il});
                            res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel, il});
                        }
                    }
                    if (!kv_rows) {
                        mask = ggml_top_k_mask(ctx0, mask, picks, score, qsa->members, tail);
                    }
                    cb(mask, "kq_mask_qsa", il);
                }
            }
            auto * keys = cache->get_k(ctx0, il);
            auto * values = cache->get_v(ctx0, il);
#ifdef _WIN32
            // One stream per token lets the eight query heads share the same KV tile.
            if (swa && n_queries == 512 && hparams.n_swa == 512 && n_layer == 32 && hparams.n_embd == 2048 &&
                    n_head == 8 && n_kv == 1 && head_dim == 256 &&
                    cparams.flash_attn && cparams.offload_kqv && cparams.n_seq_max == 1 && !cparams.cb_eval && !cparams.training &&
                    keys->type == GGML_TYPE_F16 && values->type == GGML_TYPE_F16 && keys->ne[2] == 1024 &&
                    keys->ne[3] == 1 && values->ne[3] == 1 && mask->ne[0] == 1024 &&
                    spark3_arc140t(model.dev_layer(il))) {
                const auto broadcast = [&](ggml_tensor * x) {
                    return ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], x->ne[2], n_queries, x->nb[1], x->nb[2], 0, 0);
                };
                keys = broadcast(keys);
                values = broadcast(values);
                mask = ggml_reshape_4d(ctx0, mask, mask->ne[0], 1, 1, n_queries);
            }
#endif
            cur = build_attn_mha(q, keys, values, mask,
                    kv_rows, nullptr, nullptr, nullptr, nullptr, 0, scale, il);
            cb(cur, "kqv_out", il);
        }
        if (layer.wqkv_gate) {
            auto * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, norm));
            cur = ggml_reshape_3d(ctx0, cur, head_dim, n_head, n_queries);
            cur = ggml_mul(ctx0, cur, ggml_reshape_3d(ctx0, gate, 1, n_head, n_queries));
            cur = ggml_reshape_2d(ctx0, cur, head_dim * n_head, n_queries);
        }
        cur = build_lora_mm(layer.wo, cur);

        if (il == n_layer - 1 && out_ids) {
            cur = ggml_get_rows(ctx0, cur, out_ids);
            inp = ggml_get_rows(ctx0, inp, out_ids);
        }

        auto * ffn_inp = ggml_add(ctx0, inp, cur);
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up, nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
        inp = build_cvec(ggml_add(ctx0, ffn_inp, cur), il);
        cb(inp, "l_out", il);
    }

    auto * cur = build_norm(inp, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
