"""Frame-grid, canvas and reference arithmetic shared by every MiniMax-H3 sampler."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from modoforge_video_generation_minimax_h3_runtime.errors import InvalidArgumentError

FPS = 24
FRAME_STRIDE = 17
FRAME_OFFSET = 5
MIN_DURATION_SECONDS = 5.0
MAX_DURATION_SECONDS = 15.0
# The last ``17 * n + 5`` frame count within the longest duration: 345 frames, 14.375 s.
MAX_NUM_FRAMES = FRAME_STRIDE * ((round(MAX_DURATION_SECONDS * FPS) - FRAME_OFFSET) // FRAME_STRIDE) + FRAME_OFFSET
CANVAS_MULTIPLE = 32
DEFAULT_SHORT_EDGE = 768
DEFAULT_MAX_PIXELS = 1_032_192
DEFAULT_ASPECT = (16, 9)

ReferenceKind = Literal["image", "video", "audio"]
REFERENCE_KINDS: tuple[str, ...] = ("image", "video", "audio")
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIO = 3
MAX_REFERENCES = 12

# Pika H3 Flex validated buckets: (width, height) per aspect ratio label and tier.
PIKA_BUCKETS = {
    "480p": {
        "21:9": (960, 416), "16:9": (832, 480), "3:2": (704, 480), "4:3": (640, 480),
        "5:4": (608, 480), "1:1": (480, 480), "4:5": (480, 608), "3:4": (480, 640),
        "2:3": (480, 704), "9:16": (480, 832), "9:21": (416, 960),
    },
    "768p": {
        "21:9": (1536, 672), "16:9": (1344, 768), "3:2": (1152, 768), "4:3": (1024, 768),
        "5:4": (960, 768), "1:1": (768, 768), "4:5": (768, 960), "3:4": (768, 1024),
        "2:3": (768, 1152), "9:16": (768, 1344), "9:21": (672, 1536),
    },
}


@dataclass(frozen=True)
class H3Reference:
    kind: str
    path: Path


def snap_num_frames(num_frames: int) -> int:
    """Round up to the next ``17 * n + 5`` the video VAE decodes."""
    if num_frames < 1:
        raise InvalidArgumentError("num_frames must be positive", reason="num_frames_invalid")
    n = max(0, math.ceil((num_frames - FRAME_OFFSET) / FRAME_STRIDE))
    return FRAME_STRIDE * n + FRAME_OFFSET


def frames_for_duration(seconds: float) -> int:
    if seconds <= 0:
        raise InvalidArgumentError("duration must be positive", reason="duration_invalid")
    return snap_num_frames(round(seconds * FPS))


def resolve_num_frames(*, num_frames: int | None, duration: float | None) -> int:
    """Resolve the frame count from an explicit count or a duration, then validate the window."""
    if num_frames is not None and duration is not None:
        raise InvalidArgumentError(
            "pass either num_frames or duration, not both", reason="frame_count_conflict",
        )
    if num_frames is not None:
        resolved = snap_num_frames(num_frames)
    else:
        seconds = MIN_DURATION_SECONDS if duration is None else duration
        resolved = frames_for_duration(seconds)
        # A duration within the window never rounds past the longest clip.
        if seconds <= MAX_DURATION_SECONDS:
            resolved = min(resolved, MAX_NUM_FRAMES)
    if not (MIN_DURATION_SECONDS * FPS <= resolved <= MAX_NUM_FRAMES):
        raise InvalidArgumentError(
            f"{resolved} frames is {resolved / FPS:.2f}s; MiniMax-H3 generates between "
            f"{MIN_DURATION_SECONDS:.0f} and {MAX_DURATION_SECONDS:.0f} seconds, {MAX_NUM_FRAMES} frames at most",
            reason="duration_out_of_range",
        )
    return resolved


def default_canvas(
    aspect: tuple[int, int] = DEFAULT_ASPECT,
    *,
    short_edge: int = DEFAULT_SHORT_EDGE,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    multiple: int = CANVAS_MULTIPLE,
) -> tuple[int, int]:
    """Return ``(height, width)`` for an aspect ratio on the model's canvas rule."""
    aspect_w, aspect_h = aspect
    if aspect_w <= 0 or aspect_h <= 0:
        raise InvalidArgumentError("aspect ratio must be positive", reason="aspect_invalid")
    if aspect_w >= aspect_h:
        height = short_edge
        width = short_edge * aspect_w / aspect_h
    else:
        width = short_edge
        height = short_edge * aspect_h / aspect_w
    scale = min(1.0, math.sqrt(max_pixels / (width * height)))
    height = max(multiple, int(round(height * scale / multiple)) * multiple)
    width = max(multiple, int(round(width * scale / multiple)) * multiple)
    return height, width


def validate_canvas(height: int | None, width: int | None) -> tuple[int, int] | None:
    if (height is None) != (width is None):
        raise InvalidArgumentError(
            "height and width must be passed together", reason="canvas_incomplete",
        )
    if height is None or width is None:
        return None
    if height <= 0 or width <= 0 or height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise InvalidArgumentError(
            f"height and width must be positive multiples of {CANVAS_MULTIPLE}; got {height}x{width}",
            reason="canvas_invalid",
        )
    return height, width


def pika_bucket(height: int, width: int) -> tuple[str, str]:
    """Return ``(tier, aspect_label)`` for a canvas, or raise when it is not a Pika bucket."""
    for tier, buckets in PIKA_BUCKETS.items():
        for label, (bucket_width, bucket_height) in buckets.items():
            if (bucket_height, bucket_width) == (height, width):
                return tier, label
    raise InvalidArgumentError(
        f"{width}x{height} is not a Pika H3 Flex bucket; use one of the 480p/768p canvases",
        reason="pika_canvas_invalid",
        hint="see PIKA_BUCKETS for the validated (width x height) table",
    )


def pika_canvas(tier: str, aspect_label: str) -> tuple[int, int]:
    try:
        width, height = PIKA_BUCKETS[tier][aspect_label]
    except KeyError as exc:
        raise InvalidArgumentError(
            f"unknown Pika bucket {tier!r} {aspect_label!r}", reason="pika_canvas_invalid",
        ) from exc
    return height, width


def parse_reference(value: str) -> H3Reference:
    kind, separator, raw_path = value.partition(":")
    if not separator or kind not in REFERENCE_KINDS or not raw_path:
        raise InvalidArgumentError(
            f"reference must be kind:path with kind in {REFERENCE_KINDS}; got {value!r}",
            reason="reference_invalid",
        )
    return H3Reference(kind=kind, path=Path(raw_path))


def validate_references(references: tuple[H3Reference, ...]) -> None:
    if not references:
        raise InvalidArgumentError(
            "ref2va requires at least one reference", reason="reference_required",
        )
    counts = {kind: 0 for kind in REFERENCE_KINDS}
    for reference in references:
        if reference.kind not in counts:
            raise InvalidArgumentError(
                f"unknown reference kind {reference.kind!r}", reason="reference_invalid",
            )
        counts[reference.kind] += 1
    if len(references) > MAX_REFERENCES:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCES} references; got {len(references)}",
            reason="reference_limit",
        )
    if counts["image"] > MAX_REFERENCE_IMAGES:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_IMAGES} image references", reason="reference_limit",
        )
    if counts["video"] > MAX_REFERENCE_VIDEOS:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_VIDEOS} video references", reason="reference_limit",
        )
    if counts["audio"] > MAX_REFERENCE_AUDIO:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_AUDIO} audio references", reason="reference_limit",
        )
    if counts["image"] + counts["video"] == 0:
        raise InvalidArgumentError(
            "audio references must be paired with an image or video reference",
            reason="reference_audio_alone",
        )


__all__ = [
    "CANVAS_MULTIPLE", "DEFAULT_ASPECT", "DEFAULT_MAX_PIXELS", "DEFAULT_SHORT_EDGE", "FPS",
    "FRAME_OFFSET", "FRAME_STRIDE", "H3Reference", "MAX_DURATION_SECONDS", "MAX_NUM_FRAMES", "MAX_REFERENCES",
    "MAX_REFERENCE_AUDIO", "MAX_REFERENCE_IMAGES", "MAX_REFERENCE_VIDEOS",
    "MIN_DURATION_SECONDS", "PIKA_BUCKETS", "REFERENCE_KINDS", "ReferenceKind",
    "default_canvas", "frames_for_duration", "parse_reference", "pika_bucket", "pika_canvas",
    "resolve_num_frames", "snap_num_frames", "validate_canvas", "validate_references",
]
