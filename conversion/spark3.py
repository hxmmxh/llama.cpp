from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from .base import MmprojModel, ModelBase, TextModel, gguf
from .qwen3vl import Qwen3VLVisionModel

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("Spark3ForCausalLM")
class Spark3Model(TextModel):
    model_arch = gguf.MODEL_ARCH.SPARK3

    def __init__(self, dir_model, *args, **kwargs):
        raw = kwargs.pop("hparams", None) or ModelBase.load_hparams(dir_model, False)
        hparams = {**(raw.get("text_config") or {}), **raw}
        hparams.pop("text_config", None)

        self.layer_types = hparams.get("layer_types")
        n_layers = hparams["num_hidden_layers"]
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(n_layers)
            ]
        fields = ("n_heads", "kv_heads", "head_dim", "budget", "compress_ratio")
        indexer = {key: hparams.get(f"indexer_{key}") for key in fields}
        self.qsa = any(v is not None for v in indexer.values())
        if self.qsa:
            if any(type(v) is not int or v <= 0 for v in indexer.values()):
                raise ValueError("Spark3 QSA requires five positive integer indexer parameters")
            if indexer["kv_heads"] != 1 or indexer["compress_ratio"] < 2 or indexer["budget"] % indexer["compress_ratio"]:
                raise ValueError("Spark3 QSA requires one index KV head and a compression ratio >= 2 dividing the budget")
            self.layer_types = ["full_attention" if t == "qwen_sparse_attention" else t for t in self.layer_types]
        if len(self.layer_types) != n_layers or set(self.layer_types) != {"full_attention", "sliding_attention"}:
            raise ValueError("Spark3 requires a mix of full and sliding attention with one type per layer")

        source = hparams.get("kv_source_layer_ids")
        if isinstance(source, list):
            if len(source) != 1:
                raise ValueError("Spark3 CED requires exactly one source layer")
            source = source[0]
        if source is not None and (
            type(source) is not int or not 0 <= source < n_layers or self.layer_types[source] != "full_attention"
        ):
            raise ValueError("Spark3 CED source must be a valid full-attention layer")
        # Only full-attention layers after the CED source share its KV.
        self.kv_source_map = [
            source if source is not None and i > source and layer == "full_attention" else i
            for i, layer in enumerate(self.layer_types)
        ]
        self.kv_consumers = {i for i, src in enumerate(self.kv_source_map) if src != i}
        if hparams.get("kv_consumer_layers") is not None and set(hparams["kv_consumer_layers"]) != self.kv_consumers:
            raise ValueError("Spark3 CED consumers must be all full-attention layers after the source")

        if hparams.get("hidden_act", "gelu") != "gelu" or hparams.get("gate_attn_act_mode", "sigmoid") != "sigmoid":
            raise ValueError("Spark3 requires GELU and sigmoid gating")
        if hparams.get("attention_bias") or hparams.get("mlp_bias"):
            raise ValueError("Spark3 requires bias-free text projections")
        rope = hparams.get("rope_parameters") or hparams.get("rope_scaling")
        if rope is None:
            rope = {
                "full_attention": {"rope_theta": 10_000 if self.qsa else 5_000_000, "partial_rotary_factor": 0.25},
                "sliding_attention": {"rope_theta": 10_000, "partial_rotary_factor": 1.0},
            }
        if "qwen_sparse_attention" in rope:
            rope = dict(rope)
            sparse = rope.pop("qwen_sparse_attention")
            if rope.setdefault("full_attention", sparse) != sparse:
                raise ValueError("Conflicting Spark3 full and sparse RoPE parameters")
        if "full_attention" not in rope and "sliding_attention" not in rope:
            rope = {kind: rope for kind in set(self.layer_types)}
        if set(self.layer_types) - rope.keys():
            raise ValueError("Spark3 is missing RoPE parameters for an attention type")

        # The standard full-attention sections identify interleaved M-RoPE.
        # Spark3 derives the SWA split from its rotary width.
        self.mrope_section = rope["full_attention"].get("mrope_section")
        self.rope = {}
        for kind in ("full_attention", "sliding_attention"):
            if kind not in rope:
                continue
            params = rope[kind]
            rope_type = params.get("rope_type", params.get("type", "default"))
            if rope_type not in ("default", "mrope"):
                raise ValueError(f"Unsupported Spark3 RoPE type for {kind}")
            theta = float(params.get("rope_theta", hparams.get("rope_theta", 10_000)))
            dims = int(hparams["head_dim"] * params.get("partial_rotary_factor", hparams.get("partial_rotary_factor", 1.0)))
            sections = params.get("mrope_section")
            if not math.isfinite(theta) or theta <= 0 or not 0 < dims <= hparams["head_dim"] or dims % 2:
                raise ValueError(f"Invalid Spark3 RoPE dimensions or frequency base for {kind}")
            if sections is not None and (
                not isinstance(sections, (list, tuple)) or len(sections) != 3
                or any(type(n) is not int or n <= 0 for n in sections) or 2 * sum(sections) != dims
            ):
                raise ValueError(f"Invalid Spark3 mRoPE sections for {kind}")
            if self.mrope_section is None:
                if sections is not None or params.get("mrope_interleaved") or rope_type == "mrope":
                    raise ValueError("Spark3 mRoPE requires full-attention sections")
            elif params.get("mrope_interleaved", True) is not True:
                raise ValueError(f"Spark3 requires interleaved mRoPE for {kind}")
            elif kind == "sliding_attention" and sections is not None:
                pairs = dims // 2
                if tuple(sections) != ((pairs + 2) // 3, (pairs + 1) // 3, pairs // 3):
                    raise ValueError(f"Unexpected Spark3 sliding mRoPE sections for {dims} rotary dimensions")
            if self.qsa and kind == "full_attention" and dims > indexer["head_dim"]:
                raise ValueError("Spark3 QSA rotary dimension exceeds the index head dimension")
            self.rope[kind] = theta, dims
        # Use the resolved RoPE configuration below, including its separate SWA settings.
        hparams.pop("rope_scaling", None)
        hparams["rope_parameters"] = {"full_attention": {}, "sliding_attention": {}}
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

        self.factorized_q = hparams.get("apply_q_lora", "model.layers.0.self_attn.q_a_proj.weight" in self.model_tensors)
        rank = hparams.get("q_lora_rank")
        if self.factorized_q and (type(rank) is not int or rank <= 0):
            raise ValueError("Spark3 factorized Q requires a positive q_lora_rank")
        if self.qsa:
            for i, kind in enumerate(self.layer_types):
                if kind == "sliding_attention":
                    continue
                prefix = f"model.layers.{i}.self_attn."
                fused = prefix + "indexer.index_qk_proj.weight" in self.model_tensors
                split = prefix + "index_q_proj.weight" in self.model_tensors
                if fused == split:
                    raise ValueError(f"Spark3 QSA layer {i} requires either fused QK or separate projections")
                for axis in ("q",) if i in self.kv_consumers else ("q", "k"):
                    if split and prefix + f"index_{axis}_proj.weight" not in self.model_tensors:
                        raise ValueError(f"Missing Spark3 QSA {axis} projection in layer {i}")
                    scale = prefix + f"index_{axis}_norm.weight"
                    offset = prefix + f"indexer.{axis}_norm"
                    if (scale in self.model_tensors) == (offset in self.model_tensors):
                        raise ValueError(f"Spark3 QSA layer {i} requires exactly one of {scale} and {offset}")

        if not hparams.get("tie_word_embeddings", False) and "lm_head.weight" not in self.model_tensors:
            raise ValueError("Spark3 untied checkpoint requires lm_head.weight")
        if hparams.get("headwise_attn_output_gate", True):
            for i in range(n_layers):
                if f"model.layers.{i}.self_attn.g_proj.weight" not in self.model_tensors:
                    raise ValueError(f"Spark3 layer {i} is missing its attention gate")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("draft_model.") or name.endswith("rotary_emb.inv_freq"):
            return None

        # Hulk2 checkpoints keep the native decoder and packed MLP layout.
        if name == "language_model.embedding.word_embeddings.weight":
            name = "model.embed_tokens.weight"
        elif name == "language_model.output_layer.weight":
            name = "lm_head.weight"
        elif name == "language_model.decoder.final_layernorm.weight":
            name = "model.norm.weight"
        elif name.startswith("language_model.decoder.layers."):
            name = name.replace("language_model.decoder.", "model.", 1)
            name = name.replace(".pre_mlp_layernorm.", ".post_attention_layernorm.")
            name = name.replace(".self_attention.", ".self_attn.")
            name = name.replace(".self_attn.gate_proj.", ".self_attn.g_proj.")
            name = name.replace(".qsa_indexer.", ".indexer.")

        name = name.replace(".mlp.linear_fc2.", ".mlp.down_proj.")
        name = name.replace(".self_attn.indexer.linear_q.", ".self_attn.index_q_proj.")
        name = name.replace(".self_attn.indexer.linear_k.", ".self_attn.index_k_proj.")
        # Normalize Spark3 HF names before validation and the shared GGUF name mapping.
        name = name.replace(".self_attn.q_down_proj.", ".self_attn.q_a_proj.")
        name = name.replace(".self_attn.q_up_proj.", ".self_attn.q_b_proj.")
        name = name.replace(".self_attn.q_down_layernorm.", ".self_attn.q_a_layernorm.")
        name = name.replace(".self_attn.indexer.q_layernorm.", ".self_attn.index_q_norm.")
        name = name.replace(".self_attn.indexer.k_layernorm.", ".self_attn.index_k_norm.")
        return super().filter_tensors((name, gen))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        writer = self.gguf_writer
        writer.add_vocab_size(self.hparams["vocab_size"])
        writer.add_q_lora_rank(self.hparams["q_lora_rank"] if self.factorized_q else 0)
        writer.add_sliding_window(self.hparams.get("sliding_window", 512))
        writer.add_sliding_window_pattern([kind == "sliding_attention" for kind in self.layer_types])
        if self.qsa:
            writer.add_indexer_head_count(self.hparams["indexer_n_heads"])
            writer.add_indexer_key_length(self.hparams["indexer_head_dim"])
            writer.add_indexer_top_k(self.hparams["indexer_budget"])
            writer.add_indexer_kpool(self.hparams["indexer_compress_ratio"])
        if self.kv_consumers:
            writer.add_kv_source_map(self.kv_source_map)

        theta, dims = self.rope["full_attention"]
        writer.add_rope_freq_base(theta)
        writer.add_rope_dimension_count(dims)
        theta_swa, dims_swa = self.rope["sliding_attention"]
        writer.add_rope_freq_base_swa(theta_swa)
        writer.add_rope_dimension_count_swa(dims_swa)
        if self.mrope_section is not None:
            writer.add_rope_dimension_sections([*self.mrope_section, 0])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name.endswith(".mlp.linear_fc1.weight"):
            width = self.hparams["intermediate_size"]
            if tuple(data_torch.shape) != (2 * width, self.hparams["hidden_size"]):
                raise ValueError(f"Invalid Spark3 packed MLP shape for {name}")
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid, ".weight"), data_torch[:width]
            yield self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid, ".weight"), data_torch[width:]
            return
        if name.endswith((".indexer.q_norm", ".indexer.k_norm")):
            # Native QSA norms store an FP32 offset. GGUF stores the absolute scale.
            name = name.replace(".indexer.", ".index_") + ".weight"
            data_torch = data_torch.float() + 1.0
        if name.endswith(".self_attn.q_k_v_proj.weight"):
            q_dim = self.hparams["num_attention_heads"] * self.hparams["head_dim"]
            kv_dim = self.hparams["num_key_value_heads"] * self.hparams["head_dim"]
            consumer = bid in self.kv_consumers
            widths = (q_dim, q_dim + 2 * kv_dim) if consumer else (q_dim + 2 * kv_dim,)
            if self.factorized_q or data_torch.shape[0] not in widths:
                raise ValueError(f"Invalid Spark3 fused QKV weights for {name}")
            yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid, ".weight"), data_torch[:q_dim]
            if not consumer:
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid, ".weight"), data_torch[q_dim:q_dim + kv_dim]
                yield self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid, ".weight"), data_torch[q_dim + kv_dim:]
            return
        if name.endswith(".indexer.index_qk_proj.weight"):
            dim = self.hparams["indexer_head_dim"]
            n_q = self.hparams["indexer_n_heads"] * dim
            if tuple(data_torch.shape) != (n_q + dim, self.hparams["hidden_size"]):
                raise ValueError(f"Invalid Spark3 QSA projection shape for {name}")
            yield self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_Q_PROJ, bid, ".weight"), data_torch[:n_q]
            if bid not in self.kv_consumers:
                yield self.format_tensor_name(gguf.MODEL_TENSOR.INDEXER_K_PROJ, bid, ".weight"), data_torch[n_q:]
            return
        if bid in self.kv_consumers and name.endswith((
            ".self_attn.index_k_norm.weight", ".self_attn.index_k_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
        )):
            return
        if name == "lm_head.weight" and self.hparams.get("tie_word_embeddings", False):
            return
        if name.endswith(".self_attn.g_proj.weight") and not self.hparams.get("headwise_attn_output_gate", True):
            return
        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("Spark3ForCausalLM")
class Spark3VisionModel(Qwen3VLVisionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.hparams_vision
        if not cfg:
            raise ValueError("Spark3 requires vision_config for mmproj")
        if cfg.get("temporal_patch_size", 2) != 2 or cfg.get("in_channels", 3) != 3 or cfg.get("spatial_merge_size", 2) != 2:
            raise ValueError("Spark3 requires two RGB frames and a 2x2 spatial merge")
        if cfg.get("rope_theta", 10000) != 10000 or cfg.get("rope_alpha", 1) != 1:
            raise ValueError("Unsupported Spark3 vision RoPE scaling")
        if cfg["num_heads"] <= 0 or cfg["hidden_size"] % (4 * cfg["num_heads"]) or cfg["out_hidden_size"] != self.n_embd_text:
            raise ValueError("Invalid Spark3 vision head or output dimensions")
        side = math.isqrt(cfg["num_position_embeddings"])
        if not side or side * side != cfg["num_position_embeddings"] or tuple(cfg.get("base_grid") or (side, side)) != (side, side):
            raise ValueError("Spark3 requires a square base position grid")
        cfg["image_size"] = side * cfg["patch_size"]
        self.preprocessor_config.setdefault("image_mean", [0.5] * 3)
        self.preprocessor_config.setdefault("image_std", [0.5] * 3)

    def set_gguf_parameters(self):
        MmprojModel.set_gguf_parameters(self)
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.SPARK3)
        self.gguf_writer.add_vision_spatial_merge_size(2)
        self.gguf_writer.add_vision_attention_layernorm_eps(self.hparams.get("layer_norm_eps", 1e-6))
        size = self.preprocessor_config.get("size", {})
        self.gguf_writer.add_vision_min_pixels(self.preprocessor_config.get("min_pixels", size.get("shortest_edge", 56 * 56)))
        self.gguf_writer.add_vision_max_pixels(self.preprocessor_config.get("max_pixels", size.get("longest_edge", 28 * 28 * 1280)))

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        name = name.removeprefix("model.")
        if name.startswith("projector."):
            name = name.replace("projector.", "visual.merger.", 1)
        if name.startswith("visual.blocks.") and ".attn." not in name:
            name = name.replace(".proj.", ".attn.proj.").replace(".qkv.", ".attn.qkv.")
        if name in ("visual.patch_embed.weight", "visual.patch_embed.bias"):
            name = name.replace("patch_embed.", "patch_embed.proj.")
        if name == "visual.pos_embed":
            name += ".weight"
        name = name.replace(".mlp.0.", ".mlp.linear_fc1.").replace(".mlp.2.", ".mlp.linear_fc2.")
        name = name.replace("visual.merger.mlp.", "visual.merger.")
        return super().filter_tensors((name, gen))

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        cfg = self.hparams
        dim = cfg["hidden_size"]
        if name == "visual.patch_embed.proj.weight":
            patch = cfg["patch_size"]
            if tuple(data_torch.shape) != (dim, 3 * 2 * patch**2):
                raise ValueError(f"Invalid Spark3 dual-frame patch projection: {data_torch.shape}")
            data_torch = data_torch.reshape(dim, 3, 2, patch, patch)
        elif name == "visual.pos_embed.weight":
            data_torch = data_torch.reshape(cfg["num_position_embeddings"], dim)
        elif ".attn.qkv." in name:
            import torch

            # Convert adjacent even/odd RoPE pairs to ggml's split halves for Q and K only.
            heads = cfg["num_heads"]
            qk = data_torch[:2 * dim].reshape(2, heads, dim // heads // 2, 2, *data_torch.shape[1:])
            qk = qk.transpose(2, 3).reshape(2 * dim, *data_torch.shape[1:])
            data_torch = torch.cat((qk, data_torch[2 * dim:]), dim=0)
        yield from super().modify_tensors(data_torch, name, bid)
