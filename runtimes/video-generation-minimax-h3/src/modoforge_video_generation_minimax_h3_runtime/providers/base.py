"""Provider contract and shared engine for the MiniMax-H3 pipelines."""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_video_generation_minimax_h3_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    COMPONENTS,
    KIND,
    MODELS_BY_ID,
    WORKFLOW_FL2VA,
    component_catalog,
)
from modoforge_video_generation_minimax_h3_runtime.providers.canvas import (
    H3Reference,
    parse_reference,
    resolve_num_frames,
    validate_canvas,
    validate_references,
)
from modoforge_video_generation_minimax_h3_runtime.providers.components import (
    H3ComponentStore,
)
from modoforge_video_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    check_model_compatibility,
    lora_catalog,
    parse_lora_selections,
)
from modoforge_video_generation_minimax_h3_runtime.providers.request import (
    H3GenerationRequest,
)
from modoforge_video_generation_minimax_h3_runtime.runtime import RUNTIME


class H3Provider(ABC):
    """One diffusers pipeline over the shared component store.

    A subclass names its pipeline collection and fixes what a request may ask of the sampler
    and the canvas; component loading, LoRA handling and encoding are shared.
    """

    name: str
    pipeline_collection: str

    @abstractmethod
    def resolve_inference_steps(self, requested: int | None, *, adapter_steps: int | None) -> int | None:
        """Model evaluations to ask the pipeline for; ``None`` leaves it its own schedule.

        ``adapter_steps`` are the ones the model's sampler adapter fixes, ``None`` without an adapter.
        """

    def validate_request_canvas(self, canvas: tuple[int, int] | None) -> None:
        del canvas

    def generate(
        self,
        *,
        model: str | None,
        component_options: Mapping[str, Any],
        device: str,
        prompt: str,
        output: Path,
        memory_plan: str,
        attention_backend: str,
        shared_gpu_memory: int = 0,
        loras: tuple[str, ...] | None = None,
        image: Path | None = None,
        last_image: Path | None = None,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        duration: float | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        selections = parse_lora_selections(loras)
        engine = self.create_engine(
            model=model, component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, attention_backend=attention_backend, loras=selections,
        )
        try:
            engine.preload()
            return engine.generate(
                prompt=prompt, output=output, image=image, last_image=last_image,
                references=references, height=height, width=width, duration=duration,
                num_frames=num_frames, num_inference_steps=num_inference_steps, seed=seed,
                loras=selections,
            )
        finally:
            engine.close()

    def create_engine(
        self,
        *,
        model: str | None,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        attention_backend: str,
        shared_gpu_memory: int = 0,
        loras: tuple[LoraSelection, ...] = (),
        store: H3ComponentStore | None = None,
    ) -> H3Engine:
        """An engine over one of this provider's models; its default model when ``model`` is ``None``."""
        if store is None:
            store = H3ComponentStore(models_root=RUNTIME.models_root, catalog=lora_catalog())
        return H3Engine(
            provider=self, model=model or str(RUNTIME.provider_metadata(KIND, self.name)["default_model"]),
            component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, attention_backend=attention_backend, loras=loras, store=store,
        )

    def health_check(self) -> tuple[bool, str]:
        missing = [
            name for name in ("torch", "diffusers", "transformers", "safetensors", "av")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            return False, f"missing: {', '.join(missing)}"
        catalog = component_catalog(RUNTIME.models_root)
        ready = [model_id for model_id in RUNTIME.model_ids(KIND, self.name) if catalog.model_ready(model_id)]
        if not ready:
            return False, "no model has its weights; run `models pull --model <model>`"
        return True, f"models ready: {', '.join(ready)}"


class H3Engine:
    """A model's selected components preloaded with composable LoRAs, shared by CLI and Server."""

    def __init__(
        self,
        *,
        provider: H3Provider,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        attention_backend: str,
        loras: tuple[LoraSelection, ...],
        store: H3ComponentStore,
        shared_gpu_memory: int = 0,
    ) -> None:
        models = RUNTIME.model_ids(KIND, provider.name)
        if model not in models:
            raise InvalidArgumentError(
                f"provider {provider.name!r} has no model {model!r}; its models: {list(models)}",
                reason="unsupported_model",
            )
        # The options as completed by the model's defaults, and the components they select by role.
        self.component_options, self.components = component_catalog(RUNTIME.models_root).select(model, component_options)
        spec = MODELS_BY_ID[model]
        self.provider = provider
        self.model = model
        self.workflow = str(spec["workflow"])
        self.pruned = bool(spec["pruned"])
        self.text_to_video = "text_to_video" in spec["supported_modes"]
        adapter = self.components.get("sampler_adapter")
        self.adapter_steps: int | None = COMPONENTS[adapter]["steps"] if adapter else None
        self.device = device
        self.memory_plan = memory_plan
        self.shared_gpu_memory = shared_gpu_memory
        self.attention_backend = attention_backend
        self.loras = loras
        self.store = store
        self.placement: dict[str, Any] = {}
        self.preloaded = False
        self.closed = False

    @property
    def dtype_name(self) -> str:
        return "bfloat16"

    def preload(self) -> None:
        component_catalog(RUNTIME.models_root).require(self.model, self.components.values())
        self._check_loras(self.loras)
        self.store.load_components(
            model=self.model, components=self.components, device=self.device, memory_plan=self.memory_plan,
            shared_gpu_memory=self.shared_gpu_memory, attention_backend=self.attention_backend,
            collection=self.provider.pipeline_collection,
        )
        self.store.attach_loras(self.loras)
        self.placement = self.store.plan_placement()
        self.preloaded = True

    def warm(self) -> None:
        """Load the transformer ahead of the first request; a single generation loads each component on first use."""
        self.store.warm()

    def generate(
        self,
        *,
        prompt: str,
        output: Path,
        image: Path | None = None,
        last_image: Path | None = None,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        duration: float | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        if not self.preloaded:
            raise InvalidArgumentError("engine is not preloaded", reason="engine_not_ready")
        request = self.build_request(
            prompt=prompt, output=output, image=image, last_image=last_image,
            references=references, height=height, width=width, duration=duration,
            num_frames=num_frames, num_inference_steps=num_inference_steps, seed=seed,
            loras=loras,
        )
        result = self.store.run(request)
        return {
            "provider": self.provider.name,
            "model": self.model,
            **self.component_options,
            "components": self.components,
            "workflow": self.workflow,
            "output_path": str(request.output),
            "num_frames": request.num_frames,
            "fps": 24,
            "height": request.canvas[0] if request.canvas else None,
            "width": request.canvas[1] if request.canvas else None,
            "num_inference_steps": request.num_inference_steps,
            "seed": request.seed,
            "loras": [{"id": selection.id, "scale": selection.scale} for selection in request.loras],
            **(result or {}),
        }

    def validate_generation_options(
        self,
        *,
        image: Path | None = None,
        last_image: Path | None = None,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        duration: float | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> None:
        self.build_request(
            prompt="", output=Path("/dev/null"), image=image, last_image=last_image,
            references=references, height=height, width=width, duration=duration,
            num_frames=num_frames, num_inference_steps=num_inference_steps, seed=seed,
            loras=loras,
        )

    def build_request(
        self,
        *,
        prompt: str,
        output: Path,
        image: Path | None,
        last_image: Path | None,
        references: tuple[str, ...] | None,
        height: int | None,
        width: int | None,
        duration: float | None,
        num_frames: int | None,
        num_inference_steps: int | None,
        seed: int | None,
        loras: tuple[Any, ...] | None,
    ) -> H3GenerationRequest:
        parsed_references = tuple(
            reference if isinstance(reference, H3Reference) else parse_reference(str(reference))
            for reference in (references or ())
        )
        if self.workflow == WORKFLOW_FL2VA:
            if parsed_references:
                raise InvalidArgumentError("references require a ref2va model", reason="workflow_mismatch")
            if image is None and last_image is None and not self.text_to_video:
                raise InvalidArgumentError(
                    f"model {self.model!r} needs a first or last keyframe; it has no text-only mode",
                    reason="keyframe_required",
                )
        else:
            if image is not None or last_image is not None:
                raise InvalidArgumentError("keyframes require an fl2va model", reason="workflow_mismatch")
            validate_references(parsed_references)
        canvas = validate_canvas(height, width)
        self.provider.validate_request_canvas(canvas)
        selections = parse_lora_selections(loras) if loras is not None else self.loras
        unknown = sorted(
            {selection.id for selection in selections} - {selection.id for selection in self.loras}
        )
        if unknown:
            raise InvalidArgumentError(
                f"LoRAs {unknown} were not preloaded; restart with --lora to add them",
                reason="lora_not_preloaded",
            )
        if seed is not None and seed < 0:
            raise InvalidArgumentError("seed must be non-negative", reason="seed_invalid")
        return H3GenerationRequest(
            prompt=prompt,
            output=Path(output),
            workflow=self.workflow,
            num_frames=resolve_num_frames(num_frames=num_frames, duration=duration),
            canvas=canvas,
            seed=seed,
            image=Path(image) if image is not None else None,
            last_image=Path(last_image) if last_image is not None else None,
            references=parsed_references,
            loras=selections,
            num_inference_steps=self.provider.resolve_inference_steps(
                num_inference_steps, adapter_steps=self.adapter_steps,
            ),
        )

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.store.close()

    def _check_loras(self, selections: tuple[LoraSelection, ...]) -> None:
        catalog = self.store.catalog
        for selection in selections:
            record, _status = catalog.record(selection.id)
            if record.role != "composable":
                raise InvalidArgumentError(
                    f"LoRA {selection.id!r} has role {record.role!r}; only composable LoRAs "
                    "can be selected with --lora",
                    reason="lora_role_invalid",
                )
            if not catalog.downloaded(record):
                raise MissingDependencyError(
                    f"LoRA {selection.id!r} is not downloaded; run `loras pull --id {selection.id}`",
                    reason="lora_not_downloaded",
                )
            marker = catalog.marker(record.id) or {}
            check_model_compatibility(
                record=record, analysis=marker.get("analysis") or {},
                workflow=self.workflow, pruned=self.pruned,
            )


__all__ = ["H3Engine", "H3Provider"]
