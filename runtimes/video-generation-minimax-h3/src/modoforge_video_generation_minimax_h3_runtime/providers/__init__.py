"""MiniMax-H3 provider registry."""

from __future__ import annotations

from modoforge_video_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    PROVIDER_BASE,
    PROVIDER_PIKA,
)
from modoforge_video_generation_minimax_h3_runtime.providers.base import (
    H3Engine,
    H3Provider,
)
from modoforge_video_generation_minimax_h3_runtime.providers.minimax_h3 import (
    MiniMaxH3Provider,
)
from modoforge_video_generation_minimax_h3_runtime.providers.pika_flex import (
    PikaFlexProvider,
)
from modoforge_video_generation_minimax_h3_runtime.providers.request import (
    H3GenerationRequest,
)

_PROVIDER_CLASSES: dict[str, type[H3Provider]] = {
    PROVIDER_BASE: MiniMaxH3Provider,
    PROVIDER_PIKA: PikaFlexProvider,
}


def get_h3_provider(name: str) -> H3Provider:
    provider_class = _PROVIDER_CLASSES.get(name)
    if provider_class is None:
        raise InvalidArgumentError(
            f"unknown MiniMax-H3 provider: {name!r}; supported: {sorted(_PROVIDER_CLASSES)}",
            reason="unknown_provider",
        )
    return provider_class()


__all__ = [
    "H3Engine", "H3GenerationRequest", "H3Provider", "MiniMaxH3Provider", "PikaFlexProvider",
    "get_h3_provider",
]
