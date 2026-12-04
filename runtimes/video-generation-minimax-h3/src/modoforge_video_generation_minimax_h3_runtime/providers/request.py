"""Validated generation request shared by the engine and the component store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modoforge_video_generation_minimax_h3_runtime.providers.canvas import H3Reference
from modoforge_video_generation_minimax_h3_runtime.providers.lora import LoraSelection


@dataclass(frozen=True)
class H3GenerationRequest:
    """One validated generation, independent of the weights that run it."""

    prompt: str
    output: Path
    workflow: str
    num_frames: int
    canvas: tuple[int, int] | None
    seed: int | None
    image: Path | None = None
    last_image: Path | None = None
    references: tuple[H3Reference, ...] = ()
    loras: tuple[LoraSelection, ...] = ()
    num_inference_steps: int | None = None


__all__ = ["H3GenerationRequest"]
