"""The single owner of MiniMax-H3 weights: component loading, adapters, sampling, encoding.

Everything heavy (torch, diffusers, transformers, PyAV) is imported inside methods so
the runtime CLI and tests import this module without the inference stack. The engine
never touches pipelines directly; it calls this store.

Loading only builds module shells bound to their weight files. The conditioner, the
transformer, the video VAE and the audio VAE are units of one ``PhaseResidency``: each
reaches the device when the pipeline first runs it and gives room back when a later phase
needs it, so the device holds one phase at a time unless it has room for more.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_stream import stream_diffusers_model
from modoforge_runtime_common.lora import LoraCatalog, read_safetensors_header
from modoforge_runtime_common.phase_residency import PhaseResidency

from modoforge_video_generation_minimax_h3_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_video_generation_minimax_h3_runtime.manifest import (
    COMPONENTS,
    FORMAT_COMFY,
    MODELS_BY_ID,
    REFERENCE_FRAMES,
    REFERENCE_PIXELS,
    UNIT_DEMANDS,
    WORKFLOW_FL2VA,
    WORKFLOW_REF2VA,
    component_catalog,
    request_activations,
    unit_declarations,
)
from modoforge_video_generation_minimax_h3_runtime.providers.canvas import (
    DEFAULT_MAX_PIXELS,
    FPS,
)
from modoforge_video_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    normalize_state_dict,
)
from modoforge_video_generation_minimax_h3_runtime.providers.request import (
    H3GenerationRequest,
)
from modoforge_video_generation_minimax_h3_runtime.providers.weights import (
    load_comfy_transformer,
    load_text_encoder,
    load_transformer,
)

SAMPLER_ADAPTER_PREFIX = "sampler:"
STYLE_ADAPTER_PREFIX = "style:"
# diffusers workflow of the keyframe partition for a request without a keyframe.
WORKFLOW_T2VA = "t2va"
PIKA_COLLECTION = "pika-h3-flex"


def _frame_size(frame: Any) -> tuple[int, int]:
    """``(width, height)`` of one decoded frame, PIL image or ``(C, H, W)`` array alike."""
    if hasattr(frame, "shape"):
        height, width = (int(dim) for dim in frame.shape[-2:])
        return width, height
    width, height = frame.size
    return int(width), int(height)


class H3ComponentStore:
    """Loads a model's selected components into shared diffusers components and runs requests against them."""

    def __init__(self, *, models_root: Path, catalog: LoraCatalog) -> None:
        self.models_root = Path(models_root)
        self.catalog = catalog
        self.model: str | None = None
        self.workflow: str | None = None
        self.device: str | None = None
        self.collection: str | None = None
        self.residency: PhaseResidency | None = None
        # role -> component id, as the component catalogue's ``select`` returns them.
        self.components: dict[str, str] = {}
        # diffusers workflow -> pipeline; every pipeline shares the same components.
        self.pipelines: dict[str, Any] = {}
        self.manager: Any = None
        self.transformer: Any = None
        self.text_encoder: Any = None
        # Adapter name -> weight, the sampler adapter first.
        self.adapters: dict[str, float] = {}

    def load_components(
        self,
        *,
        model: str,
        components: Mapping[str, str],
        device: str,
        memory_plan: str,
        attention_backend: str,
        collection: str,
        shared_gpu_memory: int = 0,
    ) -> None:
        torch = self._import("torch")
        diffusers = self._import("diffusers")
        transformers = self._import("transformers")
        catalog = component_catalog(self.models_root)
        directories = {role: catalog.directory(name) for role, name in components.items()}
        transformer_id, text_encoder_id = components["transformer"], components["text_encoder"]
        spec = MODELS_BY_ID[model]
        workflow = str(spec["workflow"])
        dtype = torch.bfloat16
        self.model, self.workflow, self.device, self.collection = model, workflow, device, collection
        self.components = dict(components)
        self.text_encoder = load_text_encoder(
            catalog.weight_files(text_encoder_id), directories["text_encoder_config"], device=device, dtype=dtype,
        )
        transformer_files = catalog.weight_files(transformer_id)
        if COMPONENTS[transformer_id]["format"] == FORMAT_COMFY:
            self.transformer = load_comfy_transformer(transformer_files[0], device=device, dtype=dtype)
        else:
            self.transformer = load_transformer(transformer_files, directories["transformer"], device=device, dtype=dtype)
        # Beside a pruned transformer the VAE runs in bf16 (diffusers pins its fp32-sensitive parts); beside an official one in float32.
        vae = stream_diffusers_model(
            diffusers.AutoencoderKLMiniMaxH3, directories["vae"], catalog.weight_files(components["vae"]),
            compute_dtype=dtype if COMPONENTS[transformer_id]["pruned"] else torch.float32, device=device,
        )
        audio_vae = stream_diffusers_model(
            diffusers.AutoencoderKLMiniMaxH3Audio, directories["audio_vae"],
            catalog.weight_files(components["audio_vae"]), compute_dtype=torch.float32, device=device,
        )
        # A server is admitted on the reference request; every request is then admitted on its own canvas and length.
        estimates = request_activations(self.components, pixels=REFERENCE_PIXELS, num_frames=REFERENCE_FRAMES)
        declarations = unit_declarations(self.components)
        self.residency = PhaseResidency(device=device, plan=memory_plan, shared_gpu_memory=shared_gpu_memory)
        for name, module in (
            ("text_encoder", self.text_encoder), ("transformer", self.transformer), ("vae", vae), ("audio_vae", audio_vae),
        ):
            self.residency.add(
                name, module, demand=UNIT_DEMANDS[name], activation_bytes=estimates[name], declaration=declarations[name],
            )
        tokenizer = transformers.AutoTokenizer.from_pretrained(directories["tokenizer"])
        processor = transformers.AutoProcessor.from_pretrained(directories["processor"])
        scheduler = diffusers.MiniMaxH3Scheduler.from_pretrained(directories["scheduler"])
        audio_scheduler = diffusers.MiniMaxH3Scheduler.from_pretrained(directories["audio_scheduler"])
        sampler_adapter = components.get("sampler_adapter")
        sigma_shift = COMPONENTS[sampler_adapter].get("sigma_shift") if sampler_adapter else None
        if sigma_shift is not None:
            scheduler.set_shift(sigma_shift["video"])
            audio_scheduler.set_shift(sigma_shift["audio"])

        self.manager = diffusers.ComponentsManager()
        shared = {
            "transformer_ref" if workflow == WORKFLOW_REF2VA else "transformer": self.transformer,
            "text_encoder": self.text_encoder, "tokenizer": tokenizer, "processor": processor,
            "vae": vae, "audio_vae": audio_vae, "scheduler": scheduler, "audio_scheduler": audio_scheduler,
        }
        # A keyframe model that also runs text-only serves two diffusers workflows: ``t2va`` when a
        # request carries no keyframe and ``fl2va`` otherwise.
        workflows = (WORKFLOW_T2VA, workflow) if "text_to_video" in spec["supported_modes"] else (workflow,)
        self.pipelines = {}
        for name in workflows:
            pipeline = diffusers.ModularPipeline.from_pretrained(
                directories["pipeline_index"], workflow=name, components_manager=self.manager, collection=collection,
            )
            pipeline.update_components(**shared)
            self.pipelines[name] = pipeline
        if attention_backend != "sdpa":
            self.transformer.set_attention_backend(attention_backend)
        self.adapters = {}
        if sampler_adapter is not None:
            self._load_adapter(f"{SAMPLER_ADAPTER_PREFIX}{sampler_adapter}", catalog.weight_files(sampler_adapter)[0], 1.0)

    def plan_placement(self) -> dict[str, Any]:
        """Residency the reference request gets on this device; fails when the requested memory plan cannot hold it."""
        return self.residency.preview()

    def warm(self) -> None:
        """Load the transformer now, so a server is ready (and has failed, if it must) before its first request."""
        self.residency.activate("transformer")

    def attach_loras(self, selections: Sequence[LoraSelection]) -> None:
        """Load the composable LoRAs beside the model's sampler adapter and weight every adapter."""
        for selection in selections:
            record, _status = self.catalog.record(selection.id)
            self._load_adapter(f"{STYLE_ADAPTER_PREFIX}{record.id}", self.catalog.file_path(record), selection.scale)
        # PEFT creates adapters beside the transformer's device stubs; they belong wherever the unit is.
        self.residency.settle()
        self._apply_adapter_weights()

    def _load_adapter(self, name: str, path: Path, weight: float) -> None:
        state, metadata = self._load_state_dict(path)
        if expected := metadata.get("pruned_table_sha256"):
            files = self.transformer.block_streamer.files
            if "adaln_t_table" not in files.header or hashlib.sha256(
                files.get_tensor("adaln_t_table").float().numpy().tobytes()
            ).hexdigest() != expected:
                raise InvalidArgumentError(f"{path.name} requires a matching AdaLN curve", reason="lora_curve_mismatch")
        state_dict = normalize_state_dict(state, metadata)
        del state
        # Adapters live on the shared transformer; loading through any one pipeline is enough.
        pipeline = next(iter(self.pipelines.values()))
        try:
            pipeline.load_lora_weights(state_dict, adapter_name=name)
        except Exception as exc:
            raise ProviderExecutionError(f"failed to load adapter {name!r}: {exc}", reason="lora_load_failed") from exc
        self.adapters[name] = weight

    def _apply_adapter_weights(self) -> None:
        if self.adapters:
            for pipeline in self.pipelines.values():
                pipeline.set_adapters(list(self.adapters), list(self.adapters.values()))

    def run(self, request: H3GenerationRequest) -> dict[str, Any]:
        torch = self._import("torch")
        text_only = self.workflow == WORKFLOW_FL2VA and request.image is None and request.last_image is None
        workflow = WORKFLOW_T2VA if text_only else self.workflow
        pipeline = self.pipelines[workflow]
        kwargs: dict[str, Any] = {
            "prompt": request.prompt,
            "num_frames": request.num_frames,
            "output": ["videos", "audio", "sampling_rate"],
        }
        if request.canvas is not None:
            kwargs["height"], kwargs["width"] = request.canvas
        if self.collection != PIKA_COLLECTION:
            # The scheduler counts sigma grid points, terminal zero included: N model evaluations take N + 1.
            kwargs["num_inference_steps"] = request.num_inference_steps + 1
        generator = torch.Generator(device="cpu")
        seed = request.seed if request.seed is not None else int.from_bytes(os.urandom(4), "little")
        kwargs["generator"] = generator
        if request.image is not None:
            kwargs["image"] = self._load_image(request.image)
        if request.last_image is not None:
            kwargs["last_image"] = self._load_image(request.last_image)
        if request.references:
            kwargs["references"] = [self._decode_reference(reference) for reference in request.references]
        if request.loras:
            scales = {f"{STYLE_ADAPTER_PREFIX}{selection.id}": selection.scale for selection in request.loras}
            self.adapters = {name: scales.get(name, weight) for name, weight in self.adapters.items()}
            self._apply_adapter_weights()
        # Without a canvas the pipeline's largest default counts.
        pixels = request.canvas[0] * request.canvas[1] if request.canvas else DEFAULT_MAX_PIXELS
        estimates = request_activations(self.components, pixels=pixels, num_frames=request.num_frames)

        def attempt() -> Any:
            # A request run again after it ran out of device memory starts from the same noise.
            generator.manual_seed(seed)
            try:
                return pipeline(**kwargs)
            except Exception as exc:
                raise ProviderExecutionError(f"MiniMax-H3 generation failed: {exc}", reason="generation_failed") from exc

        results = self.residency.run(lambda _environment: estimates, attempt)
        self._encode_output(results, request.output)
        width, height = _frame_size(results["videos"][0][0])
        return {
            "seed": seed, "audio_sample_rate": int(results["sampling_rate"]), "workflow": workflow,
            "width": width, "height": height, "warnings": list(self.residency.warnings),
        }

    def _encode_output(self, results: Any, output: Path) -> None:
        from diffusers.utils.export_utils import encode_video

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_temp = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=".mp4", dir=output.parent)
        os.close(fd)
        temp = Path(raw_temp)
        try:
            encode_video(
                results["videos"][0], fps=FPS, output_path=str(temp),
                audio=results["audio"][0], audio_sample_rate=int(results["sampling_rate"]),
            )
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)

    def _decode_reference(self, reference: Any) -> Any:
        if self.collection == PIKA_COLLECTION:
            from diffusers.modular_pipelines.pika_h3_flex import (
                PikaH3FlexAudioReference as Audio,
            )
            from diffusers.modular_pipelines.pika_h3_flex import (
                PikaH3FlexImageReference as Image,
            )
            from diffusers.modular_pipelines.pika_h3_flex import (
                PikaH3FlexVideoReference as Video,
            )
        else:
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3AudioReference as Audio,
            )
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3ImageReference as Image,
            )
            from diffusers.modular_pipelines.minimax_h3 import (
                MiniMaxH3VideoReference as Video,
            )
        classes = {"image": Image, "video": Video, "audio": Audio}
        path = Path(reference.path)
        if not path.is_file():
            raise InvalidArgumentError(f"reference file does not exist: {path}", reason="reference_missing")
        return classes[reference.kind].from_file(str(path))

    @staticmethod
    def _load_image(path: Path) -> Any:
        from PIL import Image

        path = Path(path)
        if not path.is_file():
            raise InvalidArgumentError(f"keyframe does not exist: {path}", reason="keyframe_missing")
        return Image.open(path).convert("RGB")

    def close(self) -> None:
        self.pipelines = {}
        self.manager = None
        self.transformer = None
        self.text_encoder = None
        self.residency = None
        self.adapters = {}
        try:
            torch = self._import("torch")
        except MissingDependencyError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _import(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            raise MissingDependencyError(
                f"{name} is required for MiniMax-H3 inference", reason=f"{name}_missing",
            ) from exc

    def _load_state_dict(self, path: Path) -> tuple[dict[str, Any], dict[str, str]]:
        safetensors = self._import("safetensors.torch")
        _header, metadata = read_safetensors_header(path)
        return dict(safetensors.load_file(str(path))), metadata


__all__ = ["PIKA_COLLECTION", "H3ComponentStore"]
