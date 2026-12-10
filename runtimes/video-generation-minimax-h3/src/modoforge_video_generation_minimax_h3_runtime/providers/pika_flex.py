"""Pika's pipeline: its adapter on a fixed six-step stochastic schedule, on validated canvas buckets."""

from __future__ import annotations

from modoforge_video_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.manifest import PROVIDER_PIKA
from modoforge_video_generation_minimax_h3_runtime.providers.base import H3Provider
from modoforge_video_generation_minimax_h3_runtime.providers.canvas import pika_bucket
from modoforge_video_generation_minimax_h3_runtime.providers.components import PIKA_COLLECTION


class PikaFlexProvider(H3Provider):
    name = PROVIDER_PIKA
    pipeline_collection = PIKA_COLLECTION

    def resolve_inference_steps(self, requested: int | None, *, default_steps: int) -> int:
        if requested is not None and (type(requested) is not int or requested != default_steps):
            raise InvalidArgumentError(
                "Pika H3 Flex runs a fixed six-step schedule; num_inference_steps must equal 6",
                reason="inference_steps_fixed",
            )
        return default_steps

    def validate_request_canvas(self, canvas: tuple[int, int] | None) -> None:
        if canvas is None:
            raise InvalidArgumentError(
                "Pika H3 Flex requires an explicit height and width from its bucket table",
                reason="pika_canvas_required",
            )
        pika_bucket(*canvas)


__all__ = ["PikaFlexProvider"]
