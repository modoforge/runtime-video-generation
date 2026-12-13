"""Modules this runtime puts into the diffusers transformer (requires torch)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch.nn")
torch = pytest.importorskip("torch")


def test_row_feed_forward_equals_the_whole_sequence_and_keeps_parameter_names() -> None:
    from modoforge_video_generation_minimax_h3_runtime.providers.feed_forward import (
        FEED_FORWARD_ROWS,
        RowFeedForward,
    )

    torch.manual_seed(0)
    whole = torch.nn.Module()
    whole.net = torch.nn.ModuleList([
        torch.nn.Linear(6, 12), torch.nn.SiLU(), torch.nn.Linear(12, 6),
    ])
    states = torch.randn(2, FEED_FORWARD_ROWS // 2 + 150, 6)
    expected = whole.net[2](whole.net[1](whole.net[0](states)))
    rows_seen: list[tuple[int, ...]] = []
    whole.net[0].register_forward_hook(
        lambda _module, args, _output: rows_seen.append(tuple(args[0].shape)),
    )

    feed_forward = RowFeedForward(whole)
    output = feed_forward(states)

    assert rows_seen == [(FEED_FORWARD_ROWS, 6), (300, 6)]
    assert output.shape == expected.shape and torch.allclose(output, expected, atol=1e-6)
    assert [name for name, _ in feed_forward.named_parameters()] == [
        "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
    ]


def test_curve_block_projects_in_float32_and_keeps_the_stack_dtype() -> None:
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    from modoforge_runtime_common.block_layout import cast_parameters
    from modoforge_video_generation_minimax_h3_runtime.providers.curve_transformer import (
        curve_transformer_class,
    )

    torch.manual_seed(0)
    transformer_class = curve_transformer_class()
    model = transformer_class(
        num_attention_heads=4,
        attention_head_dim=96,
        hidden_size=384,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=512,
        text_dim=64,
        freq_dim=64,
        time_embed_hidden_dim=64,
        time_embed_dim=32,
        adaln_curve={"rank": 8, "grid": 1025},
        stack_dtype=torch.bfloat16,
    )
    cast_parameters(model, torch.bfloat16, keep_fp32=tuple(transformer_class._keep_in_fp32_modules))
    block = model.transformer_blocks[0]
    states = torch.randn(1, 16, 384, dtype=torch.bfloat16)
    rows = torch.zeros(16, dtype=torch.long)
    positions = torch.stack(
        [torch.zeros(16), torch.arange(16) // 4, torch.arange(16) % 4], dim=-1,
    ).long()
    with torch.no_grad():
        temb = model.time_embedder(torch.tensor([0.5]))
        modulation = block.adaln_proj(temb)
        output = block(states, temb, rows, model.rope(positions))

    assert "stack_dtype" not in model.config
    assert block.adaln_proj.linear.weight.dtype == temb.dtype == torch.float32
    assert {part.dtype for part in modulation} == {torch.bfloat16}
    assert block.attn.to_q.weight.dtype == output.dtype == torch.bfloat16
