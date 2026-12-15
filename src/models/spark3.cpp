#include "models.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-iswa.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <limits>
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
        if (u.pos[0] == 0) {
            // After a deep rollback SWA can be empty while full KV still
            // holds a prefix. Automatic positions then restart at zero.
            const auto * full = params.model->hparams.indexer_kpool ?
                static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_mla() :
                static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_base();
            return full->get_cells(0).seq_n_cells(0) == u.n_tokens;
        }
        const auto & positions = swa->get_cells(0).seq_pos_get(0);
        const llama_pos first = std::max(0, u.pos[0] - int32_t(params.model->hparams.n_swa) + 1);
        auto it = positions.lower_bound({ first, 0 });
        for (llama_pos pos = first; pos < u.pos[0]; ++pos, ++it) {
            if (it == positions.end() || it->first != pos) {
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
            const int64_t blocks = GGML_PAD(n_kv / ratio + cp.n_seq_max, 16);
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
        return index_idxs->ne[0] == params.ubatch.n_tokens &&
               full.self_attn_mask.n_kv == full.mctx->get_n_kv() &&
               swa.self_attn_mask.n_kv  == swa.mctx->get_n_kv();
    }

    void set_input(const llama_ubatch * batch) override {
        full.set_input(batch);
        swa.set_input(batch);
        index->set_input_k_idxs(index_idxs, batch);
        if (!members || !members->buffer) {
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

// Resolve cutoff ties by block order without perturbing close but unequal scores.
ggml_tensor * spark3_top_blocks(ggml_context * ctx, ggml_tensor * score, int64_t k) {
    const int64_t blocks = score->ne[0], queries = score->ne[1];
    if (k == blocks) {
        return ggml_top_k(ctx, score, k);
    }
    auto * sorted = ggml_argsort(ctx, score, GGML_SORT_ORDER_DESC);
    auto * kth = ggml_view_2d(ctx, sorted, 1, queries, sorted->nb[1], (k - 1) * sorted->nb[0]);
    // Invisible blocks score -inf. Use -1 for the comparison so identical infinities give a zero difference.
    auto * finite = ggml_clamp(ctx, score, -1.0f, std::numeric_limits<float>::max());
    auto * threshold = ggml_get_rows(ctx, ggml_reshape_3d(ctx, finite, 1, blocks, queries), kth);
    auto * groups = ggml_sgn(ctx, ggml_sub(ctx, finite, ggml_reshape_2d(ctx, threshold, 1, queries)));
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
    auto * out_ids = stop < 0 ? build_inp_out_ids() : nullptr;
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
            LLAMA_LOG_INFO("spark3: CED tail source=%d start=%d tokens=%d\n", source, tail->start, tail->start + int(hparams.n_swa) + 1);
        }
        res->add_input(std::move(tail));
    }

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

        auto * norm = build_norm(inp, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q;
        if (layer.wq_a) {
            q = build_lora_mm(layer.wq_a, norm);
            q = build_norm(q, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            q = build_lora_mm(layer.wq_b, q);
        } else {
            q = build_lora_mm(layer.wq, norm);
        }
        q = apply_rope(ggml_reshape_3d(ctx0, q, head_dim, n_head, n_tokens), pos);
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
            auto * mask = use_tail ? late.raw : attn.self_attn_mask.raw;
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
                        auto * ids = ggml_reshape_1d(ctx0, qsa->members, ratio * blocks);
                        auto * rows = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, raw, ids), dim, ratio, blocks);
                        auto * keys = ggml_mean(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, rows, 1, 0, 2, 3)));
                        keys = build_norm(ggml_reshape_2d(ctx0, keys, dim, blocks), layer.index_k_norm, nullptr, LLM_NORM_RMS, il);
                        keys = apply_rope(ggml_reshape_3d(ctx0, keys, dim, 1, blocks), qsa->pos);
                        pooled[il] = ggml_reshape_2d(ctx0, keys, dim, blocks);
                    }
                    auto * iq = build_lora_mm(layer.index_q_proj, norm);
                    iq = build_norm(ggml_reshape_3d(ctx0, iq, dim, heads, n_tokens), layer.index_q_norm, nullptr, LLM_NORM_RMS, il);
                    iq = apply_rope(iq, pos);
                    auto * score = qsa_scores(ctx0, model.dev_layer(il), iq, pooled[hparams.kv_source(il)], qsa->visible);
                    auto * picks = spark3_top_blocks(ctx0, score, hparams.indexer_top_k / ratio);
                    mask = ggml_top_k_mask(ctx0, mask, picks, score, qsa->members, qsa->tail);
                    cb(mask, "kq_mask_qsa", il);
                }
            }
            cur = build_attn_mha(q, cache->get_k(ctx0, il), cache->get_v(ctx0, il), mask,
                    nullptr, nullptr, nullptr, nullptr, nullptr, 0, scale, il);
            cb(cur, "kqv_out", il);
        }
        if (layer.wqkv_gate) {
            auto * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, norm));
            cur = ggml_reshape_3d(ctx0, cur, head_dim, n_head, n_tokens);
            cur = ggml_mul(ctx0, cur, ggml_reshape_3d(ctx0, gate, 1, n_head, n_tokens));
            cur = ggml_reshape_2d(ctx0, cur, head_dim * n_head, n_tokens);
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
                LLM_FFN_GELU_ERF, LLM_FFN_PAR, il);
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
