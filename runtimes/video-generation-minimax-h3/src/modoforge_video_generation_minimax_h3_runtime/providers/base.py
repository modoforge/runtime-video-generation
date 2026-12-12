"""Provider contract and shared engine for the MiniMax-H3 pipelines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_common.component_engine import (
    ComponentEngineBase,
    check_component_runtime_health,
    validate_seed,
)
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    COMPONENTS,
    DEFAULT_INFERENCE_STEPS,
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

INFERENCE_MODULES = ("torch", "diffusers", "transformers", "safetensors", "av")


class H3Provider(ABC):
    """One diffusers pipeline over the shared component store.

    A subclass names its pipeline collection and fixes what a request may ask of the sampler
    and the canvas; component loading, LoRA handling and encoding are shared.
    """

    name: str
    pipeline_collection: str

    @abstractmethod
    def resolve_inference_steps(self, requested: int | None, *, default_steps: int) -> int:
        """Resolve the effective evaluation count from the request and sampler default."""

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

    def health_check(self, *, environment_only: bool = False) -> tuple[bool, str]:
        return check_component_runtime_health(
            INFERENCE_MODULES,
            environment_only=environment_only,
            catalog=component_catalog(RUNTIME.models_root),
            model_ids=RUNTIME.model_ids(KIND, self.name),
        )


class H3Engine(ComponentEngineBase):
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
        super().__init__(
            provider=provider, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, loras=loras, store=store, shared_gpu_memory=shared_gpu_memory,
        )
        spec = MODELS_BY_ID[model]
        self.workflow = str(spec["workflow"])
        self.pruned = bool(spec["pruned"])
        self.text_to_video = "text_to_video" in spec["supported_modes"]
        adapter = self.components.get("sampler_adapter")
        self.default_steps: int = COMPONENTS[adapter]["steps"] if adapter else DEFAULT_INFERENCE_STEPS
        self.attention_backend = attention_backend

    def _component_catalog(self) -> Any:
        return component_catalog(RUNTIME.models_root)

    def _load_components_kwargs(self) -> dict[str, Any]:
        return {
            "attention_backend": self.attention_backend,
            "collection": self.provider.pipeline_collection,
        }

    def _check_lora_compatibility(self, *, record: Any, analysis: Mapping[str, Any]) -> None:
        check_model_compatibility(
            record=record, analysis=analysis, workflow=self.workflow, pruned=self.pruned,
        )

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
        self._require_preloaded()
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
        selections = self._resolve_request_loras(loras, parse_lora_selections)
        validate_seed(seed)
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
                num_inference_steps, default_steps=self.default_steps,
            ),
        )


__all__ = ["H3Engine", "H3Provider"]
