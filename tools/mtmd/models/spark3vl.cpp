#include "models.h"

ggml_cgraph * mtmd_graph_spark3vl::build() {
    GGML_ASSERT(model.patch_bias && model.position_embeddings && model.post_ln_w);
    GGML_ASSERT(hparams.n_merge == 2 && d_head % 4 == 0);

    // Keep patches and absolute positions in the same 2x2 raster order.
    const auto group_patches = [&](ggml_tensor * x) {
        x = ggml_cont_4d(ctx0, x, n_embd * 2, n_patches_x / 2, n_patches_y, 1);
        x = ggml_reshape_4d(ctx0, x, n_embd * 2, n_patches_x / 2, 2, n_patches_y / 2);
        x = ggml_permute(ctx0, x, 0, 2, 1, 3);
        return ggml_cont_3d(ctx0, x, n_embd, n_patches, 1);
    };

    auto * patches = build_inp_temporal_merge();
    patches = group_patches(ggml_permute(ctx0, patches, 1, 2, 0, 3));
    patches = ggml_add(ctx0, patches, model.patch_bias);
    cb(patches, "patch_bias", -1);

    auto * absolute = group_patches(resize_position_embeddings(GGML_SCALE_MODE_BICUBIC));
    auto * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * n_patches);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // The converter packs adjacent Q/K pairs into split halves for axial RoPE.
    int sections[4] = { d_head/4, d_head/4, d_head/4, d_head/4 };
    auto * hidden = build_vit(patches, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op, absolute,
        [&](ggml_tensor * x, const mtmd_layer &) {
            return ggml_rope_multi(ctx0, x, positions, nullptr, d_head/2, sections,
                GGML_ROPE_TYPE_VISION, 32768, 10000, 1, 0, 1, 32, 1);
        });

    // build_vit applies the merger LayerNorm to each patch before grouping.
    auto * merged = ggml_reshape_3d(ctx0, hidden, n_embd * 4, n_patches / 4, 1);
    auto * embeddings = build_ffn(merged,
        model.mm_0_w, model.mm_0_b,
        nullptr, nullptr,
        model.mm_1_w, model.mm_1_b,
        FFN_GELU_ERF, -1);

    ggml_build_forward_expand(gf, embeddings);
    return gf;
}
