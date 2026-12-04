"""Checkpoint key translation, block layouts and curve-shape discovery (no inference stack)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from modoforge_runtime_common.block_layout import block_layout
from modoforge_runtime_common.comfy_quant import WeightFiles, declared_quantization, group_entries, side_tensor_roles
from modoforge_runtime_common.lora import read_safetensors_header
from modoforge_video_generation_minimax_h3_runtime.providers import weights


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], metadata: dict | None = None) -> None:
    header: dict = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_transformer_block_keys_map_to_diffusers_names() -> None:
    translate = weights.translate_transformer
    assert translate("blocks.3.attn.qkv_proj") == (
        "transformer_blocks.3.attn.to_q", "transformer_blocks.3.attn.to_k", "transformer_blocks.3.attn.to_v",
    )
    assert translate("blocks.3.attn.qkv_proj.weight") == (
        "transformer_blocks.3.attn.to_q.weight", "transformer_blocks.3.attn.to_k.weight",
        "transformer_blocks.3.attn.to_v.weight",
    )
    assert translate("blocks.3.attn.out_proj") == ("transformer_blocks.3.attn.to_out.0",)
    assert translate("blocks.3.attn.q_norm.weight") == ("transformer_blocks.3.attn.norm_q.weight",)
    assert translate("blocks.3.mlp.fc1") == ("transformer_blocks.3.ff.net.0.proj",)
    assert translate("blocks.3.mlp.fc2.weight") == ("transformer_blocks.3.ff.net.2.weight",)
    assert translate("blocks.3.norm2.weight") == ("transformer_blocks.3.norm2.weight",)
    assert translate("blocks.3.adaln_proj.linear.bias") == ("transformer_blocks.3.adaln_proj.linear.bias",)
    assert translate("token_refiner.blocks.1.mlp.fc1.weight") == ("token_refiner.refiner_blocks.1.ff.net.0.proj.weight",)
    assert translate("token_refiner.blocks.0.attn.qkv_proj") == (
        "token_refiner.refiner_blocks.0.attn.to_q", "token_refiner.refiner_blocks.0.attn.to_k",
        "token_refiner.refiner_blocks.0.attn.to_v",
    )


def test_transformer_trunk_keys_and_unknowns() -> None:
    translate = weights.translate_transformer
    assert translate("adaln_t_table") == ("time_embedder.table",)
    assert translate("video_patch_proj.weight") == ("proj_in.weight",)
    assert translate("audio_patch_proj.bias") == ("audio_proj_in.bias",)
    assert translate("condition_proj.weight") == ("context_embedder.weight",)
    assert translate("final_layer.norm.weight") == ("norm_out.norm.weight",)
    assert translate("final_layer.adaln_proj.linear.weight") == ("norm_out.linear.weight",)
    assert translate("final_layer.video_out.weight") == ("proj_out.weight",)
    assert translate("final_layer.audio_out.bias") == ("audio_proj_out.bias",)
    assert translate("final_layer.video_out") == ("proj_out",)
    assert translate("condition_proj") == ("context_embedder",)
    assert translate("rope.inv_freq") == ("rope.inv_freq",)
    assert translate("blocks.3.attn.comfy_attention.config") == ()
    assert translate("something.else") == ()


def test_swiglu_rows_are_swapped_only_for_fc1() -> None:
    assert weights.reorder_transformer("blocks.7.mlp.fc1") == ((14336, 28672), (0, 14336))
    assert weights.reorder_transformer("token_refiner.blocks.0.mlp.fc1.weight") == ((14336, 28672), (0, 14336))
    assert weights.reorder_transformer("blocks.7.mlp.fc2") is None
    assert weights.reorder_transformer("blocks.7.attn.qkv_proj") is None


def test_text_encoder_keys_map_to_transformers_names() -> None:
    translate = weights.translate_text_encoder
    # Comfy-Org layout
    assert translate("model.layers.12.self_attn.q_proj") == ("model.language_model.layers.12.self_attn.q_proj",)
    assert translate("model.layers.12.input_layernorm.weight") == ("model.language_model.layers.12.input_layernorm.weight",)
    assert translate("model.embed_tokens.weight") == ("model.language_model.embed_tokens.weight",)
    # The NVFP4 file quantizes the embedding table: its module prefix maps like any quantized Linear's.
    assert translate("model.embed_tokens") == ("model.language_model.embed_tokens",)
    assert translate("visual.blocks.2.attn.qkv.weight") == ("model.visual.blocks.2.attn.qkv.weight",)
    assert translate("model.norm.weight") == ()
    assert translate("lm_head.weight") == ()
    # official transformers layout: same targets, layers past the conditioning tap are dropped
    assert translate("model.language_model.layers.12.self_attn.q_proj.weight") == (
        "model.language_model.layers.12.self_attn.q_proj.weight",
    )
    assert translate("model.language_model.embed_tokens.weight") == ("model.language_model.embed_tokens.weight",)
    assert translate("model.visual.blocks.2.attn.qkv.weight") == ("model.visual.blocks.2.attn.qkv.weight",)
    assert translate("model.language_model.norm.weight") == ()
    assert translate("model.language_model.layers.49.mlp.up_proj.weight") != ()
    assert translate("model.language_model.layers.50.mlp.up_proj.weight") == ()
    assert translate("model.layers.63.mlp.up_proj.weight") == ()
    assert translate("model.layers.2.mlp.up_proj.weight", keep_layers=2) == ()
    assert weights.text_encoder_layer_index("model.layers.49.mlp.up_proj.weight") == 49
    assert weights.text_encoder_layer_index("model.language_model.layers.63.mlp.up_proj.weight") == 63
    assert weights.text_encoder_layer_index("visual.blocks.49.attn.qkv.weight") is None


def test_official_shards_layout_stops_at_the_conditioning_tap(tmp_path: Path) -> None:
    """The 64-layer official checkpoint budgets and loads like Comfy-Org's 50-layer cut."""
    first, second = tmp_path / "model-00001-of-00002.safetensors", tmp_path / "model-00002-of-00002.safetensors"
    _write_sized(first, {
        "model.language_model.embed_tokens.weight": 40,
        **{f"model.language_model.layers.{index}.mlp.up_proj.weight": 10 for index in range(0, 3)},
        "model.visual.blocks.0.attn.qkv.weight": 7,
    })
    _write_sized(second, {
        **{f"model.language_model.layers.{index}.mlp.up_proj.weight": 10 for index in range(3, 6)},
        "model.language_model.norm.weight": 5,
        "lm_head.weight": 40,
    })
    header = WeightFiles([first, second]).header
    layout = weights.text_encoder_layout(header, keep_layers=4)
    assert layout.blocks == 4 and layout.block_bytes == (10, 10, 10, 10)
    assert set(layout.trunk_keys) == {"model.language_model.embed_tokens.weight", "model.visual.blocks.0.attn.qkv.weight"}
    assert layout.trunk_bytes == 47 and layout.total_bytes == 47 + 40
    # the full stack is still visible when nothing is cut
    assert weights.text_encoder_layout(header, keep_layers=6).blocks == 6


def _write_sized(path: Path, sizes: dict[str, int]) -> None:
    header: dict = {}
    offset = 0
    for name, size in sizes.items():
        header[name] = {"dtype": "BF16", "shape": [size // 2], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def test_curve_and_layer_count_are_read_from_headers(tmp_path: Path) -> None:
    transformer = tmp_path / "pruned.safetensors"
    _write_safetensors(transformer, {"adaln_t_table": ("F32", [1025, 8]), "rope.inv_freq": ("F32", [16])})
    header, _ = read_safetensors_header(transformer)
    assert weights.transformer_curve(header) == {"rank": 8, "grid": 1025}
    with pytest.raises(ValueError, match="not a pruned"):
        weights.transformer_curve({"rope.inv_freq": {"shape": [16]}})

    encoder = tmp_path / "te.safetensors"
    _write_safetensors(
        encoder,
        {f"model.layers.{index}.mlp.up_proj.weight": ("I8", [4, 4]) for index in range(3)}
        | {"model.embed_tokens.weight": ("BF16", [4, 4])},
        metadata={"minimax_h3_te": json.dumps({"num_hidden_layers": 3})},
    )
    header, _ = read_safetensors_header(encoder)
    layout = block_layout(header, weights.text_encoder_layer_index)
    assert layout.blocks == 3 and layout.trunk_keys == ("model.embed_tokens.weight",)


def test_header_declared_w4a8_modules_map_like_comfy_quant_ones(tmp_path: Path) -> None:
    """Sulphur-3's W4A8 file names its quantized modules in the header and carries no ``comfy_quant`` tensors."""
    path = tmp_path / "s3_w4a8.safetensors"
    modules = ("blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1", "token_refiner.blocks.1.attn.out_proj")
    sides = {"weight": "I8", "weight_s_rel": "U8", "weight_s_channel": "F32", "weight_codebook": "F32"}
    descriptor = {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}
    _write_safetensors(
        path,
        {"adaln_t_table": ("F32", [1025, 8]), "blocks.0.norm1.weight": ("BF16", [4])}
        | {f"{module}.{role}": (dtype, [4, 4]) for module in modules for role, dtype in sides.items()},
        metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": dict.fromkeys(modules, descriptor)})},
    )
    files = WeightFiles([path])
    declared = declared_quantization(files.metadata())
    assert declared == dict.fromkeys(modules, descriptor)
    groups, plain = group_entries(files.keys(), declared)
    assert plain == ("adaln_t_table", "blocks.0.norm1.weight")
    assert {module: tuple(members) for module, members in groups.items()} == dict.fromkeys(modules, tuple(sides))
    assert all(side_tensor_roles(declared[module]) == tuple(sides)[1:] for module in modules)
    assert [weights.translate_transformer(module) for module in modules] == [
        ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k", "transformer_blocks.0.attn.to_v"),
        ("transformer_blocks.0.ff.net.0.proj",),
        ("token_refiner.refiner_blocks.1.attn.to_out.0",),
    ]
    assert weights.reorder_transformer("blocks.0.mlp.fc1") == ((14336, 28672), (0, 14336))
    # A block's side tensors stream with it; the refiner's stay in the trunk.
    layout = block_layout(files.header, weights.transformer_block_index)
    assert layout.blocks == 1 and len(layout.block_keys[0]) == 1 + 2 * len(sides)
    assert weights.transformer_curve(files.header) == {"rank": 8, "grid": 1025}


def test_transformer_block_index_separates_refiner_and_trunk() -> None:
    header = {
        "adaln_t_table": {"data_offsets": [0, 100]},
        "token_refiner.blocks.0.mlp.fc1.weight": {"data_offsets": [100, 150]},
        "blocks.0.attn.qkv_proj.weight": {"data_offsets": [150, 450]},
        "blocks.0.attn.qkv_proj.weight_scale": {"data_offsets": [450, 460]},
        "blocks.1.attn.qkv_proj.weight": {"data_offsets": [460, 760]},
    }
    layout = block_layout(header, weights.transformer_block_index)
    assert layout.trunk_keys == ("adaln_t_table", "token_refiner.blocks.0.mlp.fc1.weight")
    assert layout.trunk_bytes == 150 and layout.block_bytes == (310, 300)
    assert layout.block_keys[0] == ("blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale")


def test_official_transformer_shards_index_their_main_stack() -> None:
    header = {
        "proj_in.weight": {"data_offsets": [0, 100]},
        "token_refiner.refiner_blocks.0.ff.net.2.weight": {"data_offsets": [100, 150]},
        "transformer_blocks.0.attn.to_q.weight": {"data_offsets": [150, 450]},
        "transformer_blocks.1.attn.to_q.weight": {"data_offsets": [450, 750]},
    }
    layout = block_layout(header, weights.diffusers_transformer_block_index)
    assert layout.trunk_keys == ("proj_in.weight", "token_refiner.refiner_blocks.0.ff.net.2.weight")
    assert layout.block_bytes == (300, 300)
