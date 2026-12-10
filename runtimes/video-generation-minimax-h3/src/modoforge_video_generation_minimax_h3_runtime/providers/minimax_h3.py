"""MiniMaxAI's pipeline: Euler over the step count a request asks for, or the preset default."""

from __future__ import annotations

from modoforge_video_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    INFERENCE_STEP_RANGE,
    PROVIDER_BASE,
)
from modoforge_video_generation_minimax_h3_runtime.providers.base import H3Provider


class MiniMaxH3Provider(H3Provider):
    name = PROVIDER_BASE
    pipeline_collection = "minimax-h3"

    def resolve_inference_steps(self, requested: int | None, *, default_steps: int) -> int:
        steps = requested if requested is not None else default_steps
        lowest, highest = INFERENCE_STEP_RANGE
        if type(steps) is not int or not lowest <= steps <= highest:
            raise InvalidArgumentError(
                f"num_inference_steps must be between {lowest} and {highest}", reason="inference_steps_invalid",
            )
        return steps


__all__ = ["MiniMaxH3Provider"]
