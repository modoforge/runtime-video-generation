from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from modoforge_runtime_common.lora import LoraRecord, LoraSource
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.providers import canvas, lora

# -- canvas -----------------------------------------------------------------

def test_frame_grid_snapping_and_duration_window() -> None:
    assert canvas.snap_num_frames(120) == 124
    assert canvas.snap_num_frames(124) == 124
    assert canvas.snap_num_frames(125) == 141
    assert canvas.frames_for_duration(5) == 124
    assert canvas.frames_for_duration(15) == 362
    assert canvas.resolve_num_frames(num_frames=None, duration=None) == 124
    assert canvas.resolve_num_frames(num_frames=200, duration=None) == 209
    # The grid point above 15 s is past what the pipeline generates: the longest durations get the last one within it.
    assert canvas.MAX_NUM_FRAMES == 345
    assert canvas.resolve_num_frames(num_frames=None, duration=14) == 345
    assert canvas.resolve_num_frames(num_frames=None, duration=15) == 345
    assert canvas.resolve_num_frames(num_frames=340, duration=None) == 345
    with pytest.raises(InvalidArgumentError):
        canvas.resolve_num_frames(num_frames=50, duration=None)
    with pytest.raises(InvalidArgumentError, match="362 frames is 15.08s") as raised:
        canvas.resolve_num_frames(num_frames=346, duration=None)
    assert raised.value.reason == "duration_out_of_range"
    with pytest.raises(InvalidArgumentError):
        canvas.resolve_num_frames(num_frames=None, duration=15.1)
    with pytest.raises(InvalidArgumentError):
        canvas.resolve_num_frames(num_frames=None, duration=16.5)
    with pytest.raises(InvalidArgumentError):
        canvas.resolve_num_frames(num_frames=124, duration=5)


def test_default_canvas_and_validation() -> None:
    assert canvas.default_canvas((16, 9)) == (768, 1344)
    assert canvas.default_canvas((9, 16)) == (1344, 768)
    assert canvas.default_canvas((1, 1)) == (768, 768)
    assert canvas.validate_canvas(None, None) is None
    assert canvas.validate_canvas(544, 960) == (544, 960)
    with pytest.raises(InvalidArgumentError):
        canvas.validate_canvas(768, None)
    with pytest.raises(InvalidArgumentError):
        canvas.validate_canvas(770, 1344)


def test_pika_buckets() -> None:
    assert canvas.pika_bucket(768, 1344) == ("768p", "16:9")
    assert canvas.pika_bucket(416, 960) == ("480p", "21:9")
    assert canvas.pika_canvas("480p", "9:16") == (832, 480)
    with pytest.raises(InvalidArgumentError):
        canvas.pika_bucket(544, 960)
    for buckets in canvas.PIKA_BUCKETS.values():
        assert len(buckets) == 11
        for width, height in buckets.values():
            assert width % 32 == 0 and height % 32 == 0


def test_reference_parsing_and_limits() -> None:
    reference = canvas.parse_reference("video:/abs/a.mp4")
    assert reference.kind == "video" and reference.path == Path("/abs/a.mp4")
    with pytest.raises(InvalidArgumentError):
        canvas.parse_reference("/abs/a.mp4")
    with pytest.raises(InvalidArgumentError):
        canvas.parse_reference("gif:/abs/a.gif")
    image = canvas.H3Reference("image", Path("/a.png"))
    audio = canvas.H3Reference("audio", Path("/a.wav"))
    canvas.validate_references((image, audio))
    with pytest.raises(InvalidArgumentError):
        canvas.validate_references(())
    with pytest.raises(InvalidArgumentError):
        canvas.validate_references((audio,))
    with pytest.raises(InvalidArgumentError):
        canvas.validate_references(tuple([image] * 10))
    with pytest.raises(InvalidArgumentError):
        canvas.validate_references(tuple([image] * 9) + tuple([canvas.H3Reference("video", Path("/v.mp4"))] * 3) + (audio,))


# -- lora ---------------------------------------------------------------------

def test_lora_selection_parsing() -> None:
    assert lora.parse_lora_selection("fal:0.7") == lora.LoraSelection("fal", 0.7)
    assert lora.parse_lora_selection("fal") == lora.LoraSelection("fal", 1.0)
    parsed = lora.parse_lora_selections(["a:0.5", {"id": "b", "scale": 0.25}, {"id": "c"}])
    assert [item.scale for item in parsed] == [0.5, 0.25, 1.0]
    assert lora.parse_lora_selections(None) == ()
    with pytest.raises(InvalidArgumentError):
        lora.parse_lora_selections(["a", "a"])
    with pytest.raises(InvalidArgumentError):
        lora.parse_lora_selections(["a", "b", "c", "d", "e"])
    with pytest.raises(InvalidArgumentError):
        lora.parse_lora_selection("a:x")


def test_target_classification_and_analysis() -> None:
    assert lora.classify_target("diffusion_model.blocks.3.attn.qkv_proj") == "attention"
    assert lora.classify_target("transformer.transformer_blocks.3.ff.net.0.proj") == "mlp"
    assert lora.classify_target("transformer.transformer_blocks.3.adaln_proj.linear") == "adaln"
    assert lora.classify_target("transformer.norm_out.linear") == "adaln"
    assert lora.classify_target("transformer.time_embedder.linear_1") == "time_embedder"
    assert lora.classify_target("transformer.proj_in") == "other"
    header = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": {"dtype": "BF16", "shape": [32, 5376]},
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": {"dtype": "BF16", "shape": [21504, 32]},
        "diffusion_model.blocks.7.attn.qkv_proj.lora_A.weight": {"dtype": "BF16", "shape": [32, 5376]},
        "diffusion_model.blocks.7.attn.qkv_proj.lora_B.weight": {"dtype": "BF16", "shape": [21504, 32]},
    }
    analysis = lora.analyze_lora(header)
    assert analysis.format == "comfy" and analysis.rank == 32
    assert analysis.targets == ("attention",)
    assert analysis.details == {"module_count": 2, "block_count": 2}


def test_comfy_layout_normalization_matches_lightx2v_export_rules() -> None:
    rng = np.random.default_rng(3)
    # fal style: shared A (rank 32-like), B stacked [q;k;v] rows, no alpha.
    shared_a = rng.normal(size=(2, 6)).astype(np.float32)
    stacked_b = rng.normal(size=(9, 2)).astype(np.float32)
    # lightx2v export: concat A (3r rows), block-diagonal B, alpha multiplied by 3.
    concat_a = rng.normal(size=(6, 6)).astype(np.float32)
    block_b = np.zeros((9, 6), dtype=np.float32)
    for index in range(3):
        block_b[index * 3:(index + 1) * 3, index * 2:(index + 1) * 2] = rng.normal(size=(3, 2))
    fc1_a = rng.normal(size=(2, 6)).astype(np.float32)
    fc1_b = rng.normal(size=(8, 2)).astype(np.float32)
    normalized = lora.normalize_state_dict(
        {
            "diffusion_model.blocks.2.attn.qkv_proj.lora_A.weight": shared_a,
            "diffusion_model.blocks.2.attn.qkv_proj.lora_B.weight": stacked_b,
            "diffusion_model.blocks.5.attn.qkv_proj.lora_A.weight": concat_a,
            "diffusion_model.blocks.5.attn.qkv_proj.lora_B.weight": block_b,
            "diffusion_model.blocks.5.attn.qkv_proj.alpha": np.array(3.0, dtype=np.float32),
            "diffusion_model.blocks.5.mlp.fc1.lora_A.weight": fc1_a,
            "diffusion_model.blocks.5.mlp.fc1.lora_B.weight": fc1_b,
            "diffusion_model.blocks.5.mlp.fc1.alpha": np.array(1.0, dtype=np.float32),
            "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_A.weight": shared_a,
            "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_B.weight": stacked_b,
        },
        {},
    )
    b2 = "transformer.transformer_blocks.2.attn."
    b5 = "transformer.transformer_blocks.5."
    assert set(normalized) == {
        f"{b2}{name}.lora_{kind}.weight" for name in ("to_q", "to_k", "to_v") for kind in ("A", "B")
    } | {
        f"{b5}attn.{name}.lora_{kind}.weight" for name in ("to_q", "to_k", "to_v") for kind in ("A", "B")
    } | {f"{b5}ff.net.0.proj.lora_{kind}.weight" for kind in ("A", "B")} | {
        f"transformer.token_refiner.refiner_blocks.1.attn.to_out.0.lora_{kind}.weight" for kind in ("A", "B")
    }
    np.testing.assert_array_equal(normalized[f"{b2}to_k.lora_A.weight"], shared_a)
    np.testing.assert_array_equal(normalized[f"{b2}to_v.lora_B.weight"], stacked_b[6:9])
    # Block-diagonal split keeps each head's own rank-2 factors and folds alpha 3 / rank 6 = 0.5.
    np.testing.assert_array_equal(normalized[f"{b5}attn.to_k.lora_A.weight"], concat_a[2:4])
    np.testing.assert_allclose(normalized[f"{b5}attn.to_k.lora_B.weight"], block_b[3:6, 2:4] * 0.5)
    # Full product is preserved: (B_block @ A_concat)[k rows] == B_k @ A_k.
    np.testing.assert_allclose(
        normalized[f"{b5}attn.to_k.lora_B.weight"] @ normalized[f"{b5}attn.to_k.lora_A.weight"],
        (block_b @ concat_a)[3:6] * 0.5, atol=1e-6,
    )
    # SwiGLU rows swap [gate;value] -> [value;gate]; alpha 1 / rank 2 = 0.5.
    np.testing.assert_allclose(normalized[f"{b5}ff.net.0.proj.lora_B.weight"][:4], fc1_b[4:] * 0.5)
    np.testing.assert_allclose(normalized[f"{b5}ff.net.0.proj.lora_B.weight"][4:], fc1_b[:4] * 0.5)
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({"diffusion_model.blocks.0.mlp.mystery.lora_A.weight": shared_a, "diffusion_model.blocks.0.mlp.mystery.lora_B.weight": stacked_b}, {})
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": shared_a}, {})
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": shared_a,
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": np.zeros((10, 2), dtype=np.float32),
        }, {})


def test_peft_layout_normalization_strips_default_and_folds_metadata_alpha() -> None:
    lora_a = np.ones((4, 6), dtype=np.float32)
    lora_b = np.ones((7, 4), dtype=np.float32)
    # lightx2v native dump: no prefix, ``.default`` adapter segment, alpha 8 at rank 128 style metadata.
    turbo = lora.normalize_state_dict(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": lora_a,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": lora_b,
            "token_refiner.refiner_blocks.1.ff.net.2.lora_A.default.weight": lora_a,
            "token_refiner.refiner_blocks.1.ff.net.2.lora_B.default.weight": lora_b,
        },
        {"format": "pt", "key_format": "minimax-h3-diffusers", "alpha": "1"},
    )
    assert set(turbo) == {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
        "transformer.token_refiner.refiner_blocks.1.ff.net.2.lora_A.weight",
        "transformer.token_refiner.refiner_blocks.1.ff.net.2.lora_B.weight",
    }
    np.testing.assert_allclose(turbo["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"], lora_b * 0.25)
    # Turbo 8-step v1.2: an alpha per module, which wins over the metadata one, also on its AdaLN projections.
    per_module = lora.normalize_state_dict(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": lora_a,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": lora_b,
            "transformer_blocks.0.attn.to_q.alpha": np.array(4.0, dtype=np.float32),
            "transformer_blocks.0.adaln_proj.linear.lora_A.default.weight": lora_a[:2],
            "transformer_blocks.0.adaln_proj.linear.lora_B.default.weight": lora_b[:, :2],
            "transformer_blocks.0.adaln_proj.linear.alpha": np.array(4.0, dtype=np.float32),
            "norm_out.linear.lora_A.default.weight": lora_a[:2],
            "norm_out.linear.lora_B.default.weight": lora_b[:, :2],
            "norm_out.linear.alpha": np.array(1.0, dtype=np.float32),
        },
        {"format": "pt", "key_format": "minimax-h3-diffusers", "alpha": "128"},
    )
    assert len(per_module) == 6 and not any(key.endswith(".alpha") for key in per_module)
    np.testing.assert_array_equal(per_module["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"], lora_b)
    np.testing.assert_allclose(per_module["transformer.transformer_blocks.0.adaln_proj.linear.lora_B.weight"], lora_b[:, :2] * 2.0)
    np.testing.assert_allclose(per_module["transformer.norm_out.linear.lora_B.weight"], lora_b[:, :2] * 0.5)
    # Pika: no alpha metadata -> alpha == rank, weights untouched; already-prefixed keys stay.
    pika = lora.normalize_state_dict(
        {"transformer.transformer_blocks.3.attn.to_v.lora_A.weight": lora_a, "transformer.transformer_blocks.3.attn.to_v.lora_B.weight": lora_b},
        {"format": "pt"},
    )
    np.testing.assert_array_equal(pika["transformer.transformer_blocks.3.attn.to_v.lora_B.weight"], lora_b)
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({"lora_unet_blocks_0.lora_down.weight": lora_a, "lora_unet_blocks_0.lora_up.weight": lora_b}, {})


def test_model_compatibility_rules() -> None:
    record = LoraRecord(
        id="x", display_name="x", role="composable", category="style", workflows=("fl2va",),
        source=LoraSource(repo="a/b", revision="r", filename="x.safetensors"),
    )
    lora.check_model_compatibility(record=record, analysis={"targets": ["attention", "mlp"]}, workflow="fl2va", pruned=True)
    with pytest.raises(InvalidArgumentError):
        lora.check_model_compatibility(record=record, analysis={"targets": ["attention"]}, workflow="ref2va", pruned=False)
    # A pruned model holds the time embedder and the AdaLN projections in curve form.
    for target in ("time_embedder", "adaln"):
        with pytest.raises(InvalidArgumentError) as pruned:
            lora.check_model_compatibility(record=record, analysis={"targets": ["attention", target]}, workflow="fl2va", pruned=True)
        assert pruned.value.reason == "lora_pruned_incompatible"
        lora.check_model_compatibility(record=record, analysis={"targets": ["attention", target]}, workflow="fl2va", pruned=False)
    with pytest.raises(InvalidArgumentError):
        lora.check_model_compatibility(record=record, analysis={"targets": ["other"]}, workflow="fl2va", pruned=False)


def test_pruned_fusion_bias_survives_diffusers_adapter_loading() -> None:
    pytest.importorskip("torch.nn")
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("peft")
    from modoforge_video_generation_minimax_h3_runtime.providers.curve_transformer import curve_transformer_class

    transformer = curve_transformer_class()(
        hidden_size=16, num_attention_heads=2, attention_head_dim=8, num_layers=1, num_refiner_layers=1,
        ffn_dim=32, time_embed_dim=8, adaln_curve={"rank": 2, "grid": 5}, stack_dtype=torch.float32,
    )
    inputs = torch.tensor([[0.5, -1.5]])
    state = {}
    expected = {}
    for source, target in (
        ("blocks.0.adaln_proj.linear", "transformer_blocks.0.adaln_proj.linear"),
        ("final_layer.adaln_proj.linear", "norm_out.linear"),
        ("blocks.0.attn.out_proj", "transformer_blocks.0.attn.to_out.0"),
    ):
        linear = transformer.get_submodule(target)
        x = inputs.repeat(1, linear.in_features // 2)
        prefix = f"diffusion_model.{source}."
        a = state[prefix + "lora_A.weight"] = torch.ones(2, linear.in_features)
        b = state[prefix + "lora_B.weight"] = torch.ones(linear.out_features, 2, dtype=torch.bfloat16)
        state[prefix + "alpha"] = torch.tensor(1.0)
        output = linear(x) + 0.5 * (x @ a.T @ b.float().T)
        if "adaln" in source:
            delta = state[prefix + "diff_b"] = torch.linspace(-2, 2, linear.out_features)
            output = output + delta
        expected[target] = x, output
    transformer.load_lora_adapter(lora.normalize_state_dict(state, {}), adapter_name="fusion", low_cpu_mem_usage=True)
    for target, (x, output) in expected.items():
        torch.testing.assert_close(transformer.get_submodule(target)(x), output)
