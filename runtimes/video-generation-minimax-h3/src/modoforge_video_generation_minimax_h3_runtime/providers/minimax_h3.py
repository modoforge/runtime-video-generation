"""MiniMaxAI's pipeline: Euler over the step count a request asks for, or the one a Turbo adapter fixes."""

from __future__ import annotations

from modoforge_video_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    DEFAULT_INFERENCE_STEPS,
    INFERENCE_STEP_RANGE,
    PROVIDER_BASE,
)
from modoforge_video_generation_minimax_h3_runtime.providers.base import H3Provider


class MiniMaxH3Provider(H3Provider):
    name = PROVIDER_BASE
    pipeline_collection = "minimax-h3"

    def resolve_inference_steps(self, requested: int | None, *, adapter_steps: int | None) -> int | None:
        if adapter_steps is not None:
            if requested is not None and requested != adapter_steps:
                raise InvalidArgumentError(
                    f"the Turbo adapter fixes num_inference_steps={adapter_steps}; change --turbo-steps instead",
                    reason="inference_steps_fixed",
                )
            return adapter_steps
        steps = DEFAULT_INFERENCE_STEPS if requested is None else requested
        lowest, highest = INFERENCE_STEP_RANGE
        if not lowest <= steps <= highest:
            raise InvalidArgumentError(
                f"num_inference_steps must be between {lowest} and {highest}", reason="inference_steps_invalid",
            )
        return steps


__all__ = ["MiniMaxH3Provider"]
