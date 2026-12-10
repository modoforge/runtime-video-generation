"""Check the manifest's component memory declarations against the downloaded weights.

Run with the runtime's Python:

    python scripts/validate_memory_manifest.py                  every downloaded component, file headers only
    python scripts/validate_memory_manifest.py --print          also print what the files amount to
    python scripts/validate_memory_manifest.py --activations    run the check requests and compare each phase
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import diffusers
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modoforge_runtime_common.block_stream import stream_diffusers_model  # noqa: E402
from modoforge_runtime_common.memory_audit import PhasePeaks, audit  # noqa: E402
from modoforge_video_generation_minimax_h3_runtime.manifest import (  # noqa: E402
    COMPONENTS,
    DEFAULT_MODEL,
    FORMAT_COMFY,
    MODELS_BY_ID,
    PROVIDER_BASE,
    component_catalog,
)
from modoforge_video_generation_minimax_h3_runtime.providers import get_h3_provider  # noqa: E402
from modoforge_video_generation_minimax_h3_runtime.providers.weights import (  # noqa: E402
    load_comfy_transformer,
    load_text_encoder,
    load_transformer,
)
from modoforge_video_generation_minimax_h3_runtime.runtime import RUNTIME  # noqa: E402

PROMPT = "A red fox trots past a weathered wooden signpost in a snowy pine forest at golden hour"
# The reference request of the manifest: 480p 16:9, 5 s.
REFERENCE_CANVAS = (480, 832)
# The reference clip and one twice as long: the estimates have to follow the clip length too.
CHECK_DURATIONS = (5, 10)
# Label -> the mapping holding its declaration; a precision a component also runs in is labelled ``component:precision``.
DECLARATIONS = {name: spec for name, spec in COMPONENTS.items() if "memory" in spec} | {
    f"{name}:{precision}": entry
    for name, spec in COMPONENTS.items() for precision, entry in spec.get("precisions", {}).items()
}


def bind(label: str) -> Any | None:
    component_id, _, precision = label.partition(":")
    catalog = component_catalog(RUNTIME.models_root)
    if not catalog.ready(component_id):
        return None
    paths, directory = catalog.weight_files(component_id), catalog.directory(component_id)
    spec = COMPONENTS[component_id]
    if spec["kind"] == "vae":
        dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        return stream_diffusers_model(diffusers.AutoencoderKLMiniMaxH3, directory, paths, compute_dtype=dtype, device="cpu")
    if spec["kind"] == "audio_vae":
        return stream_diffusers_model(
            diffusers.AutoencoderKLMiniMaxH3Audio, directory, paths, compute_dtype=torch.float32, device="cpu",
        )
    if spec["kind"] == "text_encoder":
        if not catalog.ready("text_encoder-config"):
            return None
        return load_text_encoder(paths, catalog.directory("text_encoder-config"), device="cpu", dtype=torch.bfloat16)
    if spec["format"] == FORMAT_COMFY:
        return load_comfy_transformer(paths[0], device="cpu", dtype=torch.bfloat16)
    return load_transformer(paths, directory, device="cpu", dtype=torch.bfloat16)


def measure(model: str, device: str) -> PhasePeaks:
    # Activations do not depend on the step count, so the check requests run on the 4-step Turbo adapter.
    engine = get_h3_provider(PROVIDER_BASE).create_engine(
        model=model, component_options={"sampler_preset": "lightx2v-turbo-4step"}, device=device, memory_plan="auto", attention_backend="sdpa",
    )
    try:
        engine.preload()
        peaks = PhasePeaks(engine.store.residency)
        height, width = REFERENCE_CANVAS
        with tempfile.TemporaryDirectory() as directory:
            for duration in CHECK_DURATIONS:
                engine.generate(
                    prompt=PROMPT, output=Path(directory) / "clip.mp4", height=height, width=width,
                    duration=duration, seed=0,
                )
        peaks.close()
        return peaks
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(audit(
        None, declarations=DECLARATIONS, models=MODELS_BY_ID, default_model=DEFAULT_MODEL, bind=bind, measure=measure,
    ))
