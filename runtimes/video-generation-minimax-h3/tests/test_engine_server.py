"""Engine, component store, and HTTP server tests for MiniMax-H3 video runtime."""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_common.lora import LoraCatalog, LoraRecord, LoraSource
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.video_generation.server import create_app
from modoforge_runtime_server_common.video_generation.service import EngineSession
from modoforge_video_generation_minimax_h3_runtime import manifest
from modoforge_video_generation_minimax_h3_runtime.commands import server as server_command
from modoforge_video_generation_minimax_h3_runtime.param import PARAMS
from modoforge_video_generation_minimax_h3_runtime.providers import (
    components as store_module,
    get_h3_provider,
)
from modoforge_video_generation_minimax_h3_runtime.providers.canvas import H3Reference
from modoforge_video_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    analyze_lora,
)
from modoforge_video_generation_minimax_h3_runtime.providers.request import H3GenerationRequest

DEFAULT_MODEL = "minimax-h3-fl2va-pruned"
ATTENTION_KEYS = (
    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight",
    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight",
)
TIME_EMBEDDER_KEYS = (
    "transformer.time_embedder.linear_1.lora_A.weight",
    "transformer.time_embedder.linear_1.lora_B.weight",
)
ADALN_KEYS = (
    "transformer.transformer_blocks.0.adaln_proj.linear.lora_A.weight",
    "transformer.transformer_blocks.0.adaln_proj.linear.lora_B.weight",
)
SAMPLER = LoraRecord(
    id="two-step",
    display_name="Two step",
    role="sampler",
    category="style",
    workflows=manifest.WORKFLOWS,
    source=LoraSource(repo="org/repo", revision="abc", filename="sampler.safetensors"),
)
SHARED = {
    "vae": "vae",
    "audio_vae": "audio_vae",
    "tokenizer": "tokenizer",
    "processor": "processor",
    "text_encoder_config": "text_encoder-config",
}
BASE_PIPELINE = {
    "scheduler": "scheduler",
    "audio_scheduler": "audio_scheduler",
    "pipeline_index": "pipeline-index",
}
PIKA_PIPELINE = {
    "scheduler": "pika-scheduler",
    "audio_scheduler": "pika-audio_scheduler",
    "pipeline_index": "pika-pipeline-index",
}
DEFAULT_COMPONENTS = {
    "transformer": "transformer-fl2va-comfy-w6a8",
    "text_encoder": "text_encoder-comfy-int8",
    **SHARED,
    **BASE_PIPELINE,
}


class FakeStore:
    def __init__(self, catalog: LoraCatalog) -> None:
        self.catalog = catalog
        self.calls: list[tuple[str, object]] = []
        self.closed = 0

    def load_components(self, **kwargs) -> None:
        self.calls.append(("load_components", kwargs))

    def attach_loras(self, selections) -> None:
        self.calls.append(("loras", tuple(selections)))

    def plan_placement(self) -> dict:
        self.calls.append(("plan", None))
        return {
            "memory_plan": "streamed",
            "units": {"transformer": {"blocks": 50, "resident_blocks": 6}},
        }

    def warm(self) -> None:
        self.calls.append(("warm", None))

    def run(self, request):
        self.calls.append(("run", request))
        request.output.parent.mkdir(parents=True, exist_ok=True)
        request.output.write_bytes(b"mp4")
        return {"seed": request.seed if request.seed is not None else 7, "audio_sample_rate": 32000}

    def close(self) -> None:
        self.closed += 1

    def calls_of(self, kind: str) -> list[object]:
        return [payload for event, payload in self.calls if event == kind]


def _write_lora(path: Path, names: tuple[str, ...]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name in names:
        header[name] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def _catalog(root: Path, *downloaded: str, keys: tuple[str, ...] = ATTENTION_KEYS) -> LoraCatalog:
    builtin = tuple(
        replace(
            record,
            source=LoraSource(
                repo=record.source.repo,
                revision=record.source.revision,
                filename=record.source.filename,
            ),
        )
        for record in manifest.LORAS
    )
    catalog = LoraCatalog(
        root=manifest.loras_dir(root),
        builtin=(*builtin, SAMPLER),
        categories=manifest.LORA_CATEGORIES,
        workflows=manifest.WORKFLOWS,
        analyze=analyze_lora,
        download=lambda record, target: None,
    )
    for lora_id in downloaded:
        record, _status = catalog.record(lora_id)
        _write_lora(catalog.file_path(record), keys)
        catalog.pull(lora_id)
    return catalog


def _engine(
    provider_name: str,
    store: FakeStore,
    *,
    model: str | None = DEFAULT_MODEL,
    loras=(),
    **component_options,
):
    return get_h3_provider(provider_name).create_engine(
        model=model,
        component_options=component_options,
        device="cuda:0",
        memory_plan="staged",
        attention_backend="sdpa",
        loras=loras,
        store=store,
    )


def test_engine_preload_and_generate(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root)
    store = FakeStore(_catalog(models_root, "fal-realism-people"))
    engine = _engine("minimax-h3", store, loras=(LoraSelection("fal-realism-people", 0.8),))
    assert engine.pruned is True and engine.default_steps == 50 and engine.dtype_name == "bfloat16"
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="fox", output=tmp_path / "early.mp4")

    engine.preload()
    assert store.calls == [
        ("load_components", {
            "model": DEFAULT_MODEL,
            "components": DEFAULT_COMPONENTS,
            "device": "cuda:0",
            "memory_plan": "staged",
            "shared_gpu_memory": 0,
            "attention_backend": "sdpa",
            "collection": "minimax-h3",
        }),
        ("loras", (LoraSelection("fal-realism-people", 0.8),)),
        ("plan", None),
    ]
    assert engine.placement["memory_plan"] == "streamed"
    assert store.calls_of("warm") == []

    engine.warm()
    assert store.calls_of("warm") == [None]

    output = tmp_path / "out" / "clip.mp4"
    result = engine.generate(prompt="fox", output=output, duration=6, height=544, width=960, seed=3)
    request = store.calls_of("run")[-1]
    assert request.num_frames == 158 and request.canvas == (544, 960)
    assert request.num_inference_steps == 50
    assert result == {
        "provider": "minimax-h3",
        "model": DEFAULT_MODEL,
        "model_precision": "w6a8",
        "text_encoder_precision": "int8",
        "sampler_preset": "euler",
        "components": DEFAULT_COMPONENTS,
        "workflow": "fl2va",
        "output_path": str(output),
        "num_frames": 158,
        "fps": 24,
        "height": 544,
        "width": 960,
        "num_inference_steps": 50,
        "seed": 3,
        "loras": [{"id": "fal-realism-people", "scale": 0.8}],
        "audio_sample_rate": 32000,
    }
    assert request.image is None and request.last_image is None
    assert engine.generate(prompt="x", output=output, num_inference_steps=30)["num_inference_steps"] == 30

    runs = len(store.calls_of("run"))
    for bad in (
        {"references": ("image:/a.png",)},
        {"loras": ("other-style",)},
        {"num_inference_steps": 0},
        {"num_inference_steps": 101},
        {"height": 544},
        {"seed": -1},
        {"duration": 20},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(**{"prompt": "x", "output": output, **bad})
    assert len(store.calls_of("run")) == runs

    engine.validate_generation_options(
        loras=({"id": "fal-realism-people", "scale": 0.5},), duration=5,
    )
    engine.close()
    engine.close()
    assert store.closed == 1


def test_engine_rejects_missing_components_and_incompatible_loras(
    models_root: Path, materialize_model_components,
) -> None:
    store = FakeStore(_catalog(models_root, "fal-realism-people", "two-step"))
    with pytest.raises(MissingDependencyError) as missing:
        _engine("minimax-h3", store).preload()
    assert missing.value.reason == "model_not_downloaded"

    materialize_model_components(models_root)
    with pytest.raises(InvalidArgumentError) as role:
        _engine("minimax-h3", store, loras=(LoraSelection("two-step", 1.0),)).preload()
    assert role.value.reason == "lora_role_invalid"
    with pytest.raises(MissingDependencyError) as absent:
        _engine(
            "minimax-h3",
            FakeStore(_catalog(models_root / "empty")),
            loras=(LoraSelection("fal-realism-people", 1.0),),
        ).preload()
    assert absent.value.reason == "lora_not_downloaded"

    _engine("minimax-h3", store, loras=(LoraSelection("fal-realism-people", 1.0),)).preload()
    with pytest.raises(MissingDependencyError, match="models pull --component text_encoder-comfy-nvfp4`"):
        _engine("minimax-h3", store, text_encoder_precision="nvfp4").preload()

    materialize_model_components(models_root, text_encoder_precision="nvfp4")
    _engine("minimax-h3", store, text_encoder_precision="nvfp4").preload()
    assert store.calls_of("load_components")[-1]["components"] == {
        **DEFAULT_COMPONENTS, "text_encoder": "text_encoder-comfy-nvfp4",
    }

    materialize_model_components(models_root, "minimax-h3-fl2va")
    for index, keys in enumerate((TIME_EMBEDDER_KEYS, ADALN_KEYS)):
        curve_store = FakeStore(
            _catalog(models_root / f"curve-{index}", "fal-realism-people", keys=keys),
        )
        with pytest.raises(InvalidArgumentError) as pruned:
            _engine(
                "minimax-h3", curve_store, loras=(LoraSelection("fal-realism-people", 1.0),),
            ).preload()
        assert pruned.value.reason == "lora_pruned_incompatible"
        official = _engine(
            "minimax-h3",
            curve_store,
            model="minimax-h3-fl2va",
            loras=(LoraSelection("fal-realism-people", 1.0),),
        )
        official.preload()
        assert official.pruned is False
        assert official.component_options == {
            "model_precision": "bf16",
            "text_encoder_precision": "bf16",
            "sampler_preset": "euler",
        }


def test_sampler_preset_supplies_an_overridable_default(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    model, adapter = "minimax-h3-ref2va-pruned", "sampler_adapter-turbo-ref2va-4step"
    materialize_model_components(models_root, model, model_precision="int8")
    store = FakeStore(_catalog(models_root))
    with pytest.raises(MissingDependencyError, match=f"models pull --component {adapter}`"):
        _engine(
            "minimax-h3", store, model=model, model_precision="int8",
            sampler_preset="lightx2v-turbo-4step",
        ).preload()

    materialize_model_components(
        models_root, model, model_precision="int8", sampler_preset="lightx2v-turbo-4step",
    )
    engine = _engine(
        "minimax-h3", store, model=model, model_precision="int8",
        sampler_preset="lightx2v-turbo-4step",
    )
    engine.preload()
    assert engine.default_steps == 4
    assert store.calls_of("load_components")[0]["components"] == {
        "transformer": "transformer-ref2va-comfy-int8",
        "text_encoder": "text_encoder-comfy-int8",
        "sampler_adapter": adapter,
        **SHARED,
        **BASE_PIPELINE,
    }
    image = tmp_path / "ref.png"
    image.write_bytes(b"png")
    output = tmp_path / "o.mp4"
    result = engine.generate(prompt="p", output=output, references=(f"image:{image}",))
    assert result["num_inference_steps"] == 4
    assert result["sampler_preset"] == "lightx2v-turbo-4step"
    assert result["components"]["sampler_adapter"] == adapter

    explicit = engine.generate(
        prompt="p", output=output, references=(f"image:{image}",), num_inference_steps=4,
    )
    assert explicit["num_inference_steps"] == 4
    override = engine.generate(
        prompt="p", output=output, references=(f"image:{image}",), num_inference_steps=7,
    )
    assert override["num_inference_steps"] == 7
    assert override["components"]["sampler_adapter"] == adapter

    assert (
        _engine(
            "minimax-h3", store, model=model, sampler_preset="lightx2v-turbo-8step",
        ).components["sampler_adapter"]
        == "sampler_adapter-turbo-ref2va-8step"
    )
    official = _engine(
        "minimax-h3", store, model="minimax-h3-fl2va", sampler_preset="lightx2v-turbo-8step",
    )
    assert (official.default_steps, official.components["sampler_adapter"]) == (
        8, "sampler_adapter-turbo-fl2va-8step-adaln",
    )
    with pytest.raises(InvalidArgumentError, match="no sampler_preset=6"):
        _engine("minimax-h3", store, model=model, sampler_preset=6)
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="p", output=output, image=image)
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="p", output=output, references=(f"audio:{image}",))
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="p", output=output)


def test_sulphur_3_runs_as_a_pruned_keyframe_model_of_minimax_h3(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    model = "sulphur-3-fl2va"
    materialize_model_components(models_root, model, sampler_preset="lightx2v-turbo-8step")
    store = FakeStore(_catalog(models_root, "fal-realism-people"))
    engine = _engine(
        "minimax-h3",
        store,
        model=model,
        sampler_preset="lightx2v-turbo-8step",
        loras=(LoraSelection("fal-realism-people", 1.0),),
    )
    engine.preload()
    assert (engine.workflow, engine.pruned, engine.text_to_video, engine.default_steps) == (
        "fl2va", True, True, 8,
    )
    loaded = store.calls_of("load_components")[0]
    assert loaded["collection"] == "minimax-h3"
    assert loaded["components"] == {
        "transformer": "transformer-fl2va-sulphur3-w4a8",
        "text_encoder": "text_encoder-comfy-int8",
        "sampler_adapter": "sampler_adapter-turbo-fl2va-8step",
        **SHARED,
        **BASE_PIPELINE,
    }
    result = engine.generate(prompt="p", output=tmp_path / "o.mp4")
    assert (result["model"], result["model_precision"], result["num_inference_steps"]) == (
        model, "w4a8", 8,
    )
    assert _engine("minimax-h3", store, model=model).default_steps == 50

    curve_store = FakeStore(_catalog(models_root / "curve", "fal-realism-people", keys=ADALN_KEYS))
    with pytest.raises(InvalidArgumentError) as pruned:
        _engine(
            "minimax-h3", curve_store, model=model, loras=(LoraSelection("fal-realism-people", 1.0),),
        ).preload()
    assert pruned.value.reason == "lora_pruned_incompatible"


def test_pika_engine_requires_a_keyframe_a_bucket_canvas_and_six_steps(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root, "pika-h3-flex-fl2va-pruned")
    store = FakeStore(_catalog(models_root))
    engine = _engine("minimax-h3-pika-flex", store, model=None)
    assert engine.model == "pika-h3-flex-fl2va-pruned" and engine.default_steps == 6
    engine.preload()
    loaded = store.calls_of("load_components")[0]
    assert loaded["collection"] == "pika-h3-flex"
    assert loaded["components"] == {
        "transformer": "transformer-fl2va-comfy-w6a8",
        "text_encoder": "text_encoder-comfy-int8",
        "sampler_adapter": "sampler_adapter-pika-flex-fl2va",
        **SHARED,
        **PIKA_PIPELINE,
    }
    keyframe = tmp_path / "first.png"
    keyframe.write_bytes(b"png")
    output = tmp_path / "o.mp4"
    result = engine.generate(prompt="p", output=output, image=keyframe, height=480, width=832)
    assert result["num_inference_steps"] == 6 and result["sampler_preset"] == "pika-flex-6step"

    explicit = engine.generate(
        prompt="p", output=output, image=keyframe, height=480, width=832, num_inference_steps=6,
    )
    assert explicit["num_inference_steps"] == 6
    assert store.calls_of("run")[-1].image == keyframe

    with pytest.raises(InvalidArgumentError) as text_only:
        engine.generate(prompt="p", output=output, height=480, width=832)
    assert text_only.value.reason == "keyframe_required"
    for bad in ({}, {"height": 544, "width": 960}, {"height": 480, "width": 832, "num_inference_steps": 5}):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="p", output=output, last_image=keyframe, **bad)
    with pytest.raises(InvalidArgumentError, match="no sampler_preset='lightx2v-turbo-4step'"):
        _engine("minimax-h3-pika-flex", store, model=None, sampler_preset="lightx2v-turbo-4step")


@pytest.mark.parametrize(("provider", "model"), [
    ("minimax-h3", "pika-h3-flex-fl2va"),
    ("minimax-h3-pika-flex", "minimax-h3-fl2va"),
    ("minimax-h3", "minimax-h3-fl2va-bf16"),
    ("minimax-h3-pika-flex", "sulphur-3-fl2va"),
])
def test_a_provider_runs_its_own_models_only(
    models_root: Path, provider: str, model: str,
) -> None:
    with pytest.raises(
        InvalidArgumentError, match=f"provider '{provider}' has no model '{model}'",
    ) as refused:
        _engine(provider, FakeStore(_catalog(models_root)), model=model)
    assert refused.value.reason == "unsupported_model"


def test_server_load_options_merge_and_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_command, "resolve_device", lambda value: value)
    unset = dict.fromkeys(manifest.COMPONENT_OPTION_KEYS)
    resolved = server_command.resolve_load_options(
        {
            "memory_plan": "resident",
            "shared_gpu_memory": "6G",
            "loras": ["fal-realism-people:0.6"],
            "sampler_preset": "lightx2v-turbo-8step",
        },
        device="cuda",
        memory_plan="auto",
        shared_gpu_memory="512M",
        attention_backend="sdpa",
        component_options={
            "model_precision": "int8",
            "text_encoder_precision": None,
            "sampler_preset": "lightx2v-turbo-4step",
        },
        loras=(),
    )
    assert resolved == {
        "device": "cuda",
        "memory_plan": "resident",
        "shared_gpu_memory": 6 * 1024**3,
        "attention_backend": "sdpa",
        "component_options": {
            "model_precision": "int8",
            "text_encoder_precision": None,
            "sampler_preset": "lightx2v-turbo-8step",
        },
        "loras": (LoraSelection("fal-realism-people", 0.6),),
    }
    defaults = server_command.resolve_load_options(
        {},
        device="cuda:1",
        memory_plan="auto",
        shared_gpu_memory=None,
        attention_backend="sage",
        component_options=unset,
        loras=("a", "b:2"),
    )
    assert defaults["shared_gpu_memory"] == 0 and defaults["component_options"] == unset
    assert defaults["loras"] == (LoraSelection("a", 1.0), LoraSelection("b", 2.0))
    for bad in (
        {"memory_plan": "nope"},
        {"attention_backend": "flex"},
        {"unknown": 1},
        {"loras": "x"},
        {"device": 3},
        {"shared_gpu_memory": 6},
        {"sampler_loras": ["turbo-fl2va-4step"]},
    ):
        with pytest.raises(server_command.InvalidRequestError):
            server_command.resolve_load_options(
                bad,
                device="cuda",
                memory_plan="auto",
                shared_gpu_memory=None,
                attention_backend="sdpa",
                component_options=unset,
                loras=(),
            )


def test_http_generation_uses_preloaded_engine(
    models_root: Path, materialize_model_components, wait_generation, tmp_path: Path,
) -> None:
    preset = "pika-turbo-4step-lite"
    materialize_model_components(models_root, sampler_preset=preset)
    store = FakeStore(_catalog(models_root, "fal-realism-people"))
    engine = _engine(
        "minimax-h3", store, sampler_preset=preset, loras=(LoraSelection("fal-realism-people", 1.0),),
    )
    engine.preload()
    session = EngineSession(
        provider_name="minimax-h3", model=engine.model, engine=engine, params=PARAMS,
    )
    service = session.create_service()
    keyframe = tmp_path / "first.png"
    keyframe.write_bytes(b"png")
    output = tmp_path / "out.mp4"
    with TestClient(
        create_app(
            service,
            runtime="video-generation-minimax-h3",
            requested_device="cuda:0",
            resolved_device="cuda:0",
            auth_token="secret",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
            lifecycle=ServerLifecycle(
                shutdown_hooks=(service.begin_shutdown,),
                close_hooks=(service.close, session.close),
            ),
        )
    ) as client:
        headers = {"Authorization": "Bearer secret"}
        info = client.get("/v1/modoforge/runtime/model", headers=headers).json()
        accepted = client.post(
            "/v1/video/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "a fox",
                "output_path": str(output),
                "image": {"path": str(keyframe)},
                "height": 544,
                "width": 960,
                "duration": 5,
                "seed": 11,
                "loras": [{"id": "fal-realism-people", "scale": 0.5}],
                "extra_body": {"modoforge": {"num_inference_steps": 30}},
            },
        )
        assert accepted.status_code == 202, accepted.text
        completed = wait_generation(client, accepted.json()["generation_id"], headers)
        rejected = client.post(
            "/v1/video/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "references": [{"kind": "image", "path": str(keyframe)}],
            },
        )
        mismatch = client.post(
            "/v1/video/generations",
            headers=headers,
            json={"model": "minimax-h3-ref2va", "prompt": "x", "output_path": str(output)},
        )
        unknown_option = client.post(
            "/v1/video/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "extra_body": {"modoforge": {"sampler_preset": "euler"}},
            },
        )

    assert completed["status"] == "completed", completed
    assert info["served_provider_identities"] == ["video-generation:minimax-h3"]
    assert info["protocols"] == ["video-generation-v1"]
    request = store.calls_of("run")[-1]
    assert request.image == keyframe and request.canvas == (544, 960)
    assert request.num_inference_steps == 30
    assert request.seed == 11 and request.loras == (LoraSelection("fal-realism-people", 0.5),)
    assert rejected.status_code == 400 and "ref2va" in rejected.text
    assert mismatch.status_code == 409
    assert unknown_option.status_code == 400 and "sampler_preset" in unknown_option.text
    assert output.read_bytes() == b"mp4"
    assert store.closed == 1


class FakeScheduler:
    def __init__(self, directory: Path) -> None:
        self.directory, self.shift = Path(directory), None

    @classmethod
    def from_pretrained(cls, directory: Path) -> FakeScheduler:
        return cls(directory)

    def set_shift(self, value: float) -> None:
        self.shift = value


class FakePipeline:
    def __init__(self, directory: Path, workflow: str, collection: str) -> None:
        self.directory, self.workflow, self.collection = Path(directory), workflow, collection
        self.components: dict = {}
        self.loaded: list[tuple[str, str]] = []
        self.weights: dict[str, float] = {}
        self.calls: list[dict] = []

    def update_components(self, **components) -> None:
        self.components = components

    def load_lora_weights(self, state_dict: dict, adapter_name: str) -> None:
        self.loaded.append((adapter_name, state_dict["file"]))

    def set_adapters(self, names: list[str], weights: list[float]) -> None:
        self.weights = dict(zip(names, weights))

    def __call__(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return {
            "videos": [[SimpleNamespace(size=(832, 480))]],
            "audio": ["audio"],
            "sampling_rate": 32000,
        }


class FakeResidency:
    def __init__(self, **options) -> None:
        self.options, self.units, self.settled, self.warnings = options, {}, 0, []
        self.estimates: dict[str, int] = {}

    def add(self, name: str, module: object, **declared) -> None:
        self.units[name] = module

    def settle(self) -> None:
        self.settled += 1

    def run(self, estimate, attempt):
        self.estimates = estimate(None)
        return attempt()


class FakeTransformer:
    def __init__(self, loader: str, source: str) -> None:
        self.loader, self.source, self.backend = loader, source, "sdpa"

    def set_attention_backend(self, backend: str) -> None:
        self.backend = backend


@pytest.fixture
def pipelines(monkeypatch: pytest.MonkeyPatch) -> list[FakePipeline]:
    """Stand in for torch, diffusers, and transformers; returns the pipelines the store builds."""
    built: list[FakePipeline] = []

    def build_pipeline(
        directory: Path, *, workflow: str, components_manager: object, collection: str,
    ) -> FakePipeline:
        built.append(FakePipeline(directory, workflow, collection))
        return built[-1]

    fake_torch = ModuleType("torch")
    setattr(fake_torch, "__path__", [])
    setattr(fake_torch, "bfloat16", "bf16")
    setattr(fake_torch, "float32", "fp32")
    setattr(fake_torch, "cuda", SimpleNamespace(is_available=lambda: False))
    setattr(fake_torch, "Generator", lambda device: SimpleNamespace(manual_seed=lambda seed: None))

    fake_diffusers = ModuleType("diffusers")
    setattr(fake_diffusers, "__path__", [])
    setattr(fake_diffusers, "AutoencoderKLMiniMaxH3", "video vae")
    setattr(fake_diffusers, "AutoencoderKLMiniMaxH3Audio", "audio vae")
    setattr(fake_diffusers, "MiniMaxH3Scheduler", FakeScheduler)
    setattr(fake_diffusers, "ComponentsManager", lambda: "manager")
    setattr(fake_diffusers, "ModularPipeline", SimpleNamespace(from_pretrained=build_pipeline))

    modular_pkg = ModuleType("diffusers.modular_pipelines")
    setattr(modular_pkg, "__path__", [])
    setattr(fake_diffusers, "modular_pipelines", modular_pkg)

    fake_transformers = ModuleType("transformers")
    setattr(fake_transformers, "__path__", [])
    setattr(
        fake_transformers,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda directory: f"tokenizer of {Path(directory).name}"),
    )
    setattr(
        fake_transformers,
        "AutoProcessor",
        SimpleNamespace(from_pretrained=lambda directory: f"processor of {Path(directory).name}"),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.modular_pipelines", modular_pkg)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    for package, prefix in (("minimax_h3", "MiniMaxH3"), ("pika_h3_flex", "PikaH3Flex")):
        module = ModuleType(f"diffusers.modular_pipelines.{package}")
        for kind in ("Image", "Video", "Audio"):
            name = f"{prefix}{kind}Reference"
            setattr(
                module,
                name,
                type(
                    name,
                    (),
                    {"from_file": classmethod(lambda cls, path: f"{cls.__name__} {Path(path).name}")},
                ),
            )
        setattr(modular_pkg, package, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    store_class = store_module.H3ComponentStore
    monkeypatch.setattr(store_class, "_load_state_dict", lambda self, path: ({"file": Path(path).name}, {}))
    monkeypatch.setattr(store_class, "_load_image", staticmethod(lambda path: f"image {Path(path).name}"))
    monkeypatch.setattr(store_class, "_encode_output", lambda self, results, output: Path(output).write_bytes(b"mp4"))
    monkeypatch.setattr(store_module, "PhaseResidency", FakeResidency)
    monkeypatch.setattr(store_module, "normalize_state_dict", lambda state, metadata: state)
    monkeypatch.setattr(store_module, "load_text_encoder", lambda paths, config, **_: f"conditioner {paths[0].parent.name}")
    monkeypatch.setattr(store_module, "load_comfy_transformer", lambda path, **_: FakeTransformer("comfy", path.name))
    monkeypatch.setattr(store_module, "load_transformer", lambda paths, config, **_: FakeTransformer("diffusers", config.name))
    monkeypatch.setattr(store_module, "stream_diffusers_model", lambda cls, directory, files, *, compute_dtype, device: (cls, compute_dtype))
    return built


def _load(
    root: Path, model: str, collection: str, *, attention_backend: str = "sdpa", **component_options,
):
    catalog = manifest.component_catalog(root)
    components = catalog.select(model, component_options)[1]
    store = store_module.H3ComponentStore(
        models_root=root, catalog=_catalog(root, "fal-realism-people"),
    )
    store.load_components(
        model=model,
        components=components,
        device="cuda:0",
        memory_plan="staged",
        attention_backend=attention_backend,
        collection=collection,
    )
    return store, components


def test_store_runs_a_minimax_h3_model_with_its_turbo_adapter(
    tmp_path: Path, pipelines: list[FakePipeline],
) -> None:
    adapter = "sampler:sampler_adapter-turbo-fl2va-4step"
    store, components = _load(
        tmp_path, DEFAULT_MODEL, "minimax-h3",
        attention_backend="sage", sampler_preset="lightx2v-turbo-4step",
    )
    assert [(item.workflow, item.collection, item.directory.name) for item in pipelines] == [
        ("t2va", "minimax-h3", "pipeline-index"),
        ("fl2va", "minimax-h3", "pipeline-index"),
    ]
    text_only, keyframes = pipelines
    assert text_only.components == keyframes.components
    assert "transformer_ref" not in keyframes.components
    shared = keyframes.components
    assert shared["transformer"] is store.transformer and store.transformer.backend == "sage"
    assert (store.transformer.loader, store.transformer.source) == (
        "comfy", "minimax_h3_fl2va_pruned_w6a8.safetensors",
    )
    assert shared["text_encoder"] == "conditioner text_encoder-comfy-int8"
    assert (shared["vae"], shared["audio_vae"]) == (("video vae", "bf16"), ("audio vae", "fp32"))
    assert (shared["scheduler"].directory.name, shared["scheduler"].shift) == ("scheduler", 6.0)
    assert (shared["audio_scheduler"].directory.name, shared["audio_scheduler"].shift) == (
        "audio_scheduler", 3.0,
    )
    assert list(store.residency.units) == ["text_encoder", "transformer", "vae", "audio_vae"]
    assert text_only.loaded == [(adapter, "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")]

    store.attach_loras((LoraSelection("fal-realism-people", 0.8),))
    assert text_only.loaded[1] == ("style:fal-realism-people", "h3-realism-people-t2v-i2v-r2v.safetensors")
    assert keyframes.loaded == [] and store.residency.settled == 1
    assert text_only.weights == keyframes.weights == {
        adapter: 1.0, "style:fal-realism-people": 0.8,
    }

    output = tmp_path / "out.mp4"
    request = H3GenerationRequest(
        prompt="fox",
        output=output,
        workflow="fl2va",
        num_frames=124,
        canvas=(480, 832),
        seed=5,
        loras=(LoraSelection("fal-realism-people", 0.5),),
        num_inference_steps=4,
    )
    result = store.run(request)
    assert result == {
        "seed": 5,
        "audio_sample_rate": 32000,
        "workflow": "t2va",
        "width": 832,
        "height": 480,
        "warnings": [],
    }
    (call,) = text_only.calls
    assert (call["num_inference_steps"], call["height"], call["width"], call["num_frames"]) == (
        5, 480, 832, 124,
    )
    assert "image" not in call and keyframes.calls == [] and output.read_bytes() == b"mp4"
    assert keyframes.weights == {adapter: 1.0, "style:fal-realism-people": 0.5}
    assert store.residency.estimates == manifest.request_activations(
        components, pixels=480 * 832, num_frames=124,
    )

    first_frame = tmp_path / "first.png"
    first_frame.write_bytes(b"png")
    store.run(replace(request, image=first_frame, loras=()))
    assert keyframes.calls[0]["image"] == "image first.png" and len(text_only.calls) == 1
    store.close()
    assert store.pipelines == {} and store.adapters == {}


def test_store_runs_a_pika_model_on_its_own_pipeline(
    tmp_path: Path, pipelines: list[FakePipeline],
) -> None:
    store, _components = _load(tmp_path, "pika-h3-flex-ref2va", "pika-h3-flex")
    (pipeline,) = pipelines
    assert (pipeline.workflow, pipeline.collection, pipeline.directory.name) == (
        "ref2va", "pika-h3-flex", "pika-pipeline-index",
    )
    shared = pipeline.components
    assert shared["transformer_ref"] is store.transformer and "transformer" not in shared
    assert (store.transformer.loader, store.transformer.source) == (
        "diffusers", "transformer-ref2va-bf16",
    )
    assert shared["text_encoder"] == "conditioner text_encoder-bf16"
    assert shared["vae"] == ("video vae", "fp32")
    assert (shared["scheduler"].directory.name, shared["scheduler"].shift) == ("pika-scheduler", None)
    assert (shared["audio_scheduler"].directory.name, shared["audio_scheduler"].shift) == (
        "pika-audio_scheduler", None,
    )
    assert pipeline.loaded == [("sampler:sampler_adapter-pika-flex-ref2va", "adapter.safetensors")]
    store.attach_loras(())
    assert pipeline.weights == {"sampler:sampler_adapter-pika-flex-ref2va": 1.0}

    reference = tmp_path / "subject.png"
    reference.write_bytes(b"png")
    request = H3GenerationRequest(
        prompt="fox",
        output=tmp_path / "out.mp4",
        workflow="ref2va",
        num_frames=124,
        canvas=(480, 832),
        seed=None,
        references=(H3Reference("image", reference),),
        num_inference_steps=6,
    )
    result = store.run(request)
    (call,) = pipeline.calls
    assert "num_inference_steps" not in call
    assert call["references"] == ["PikaH3FlexImageReference subject.png"]
    assert result["workflow"] == "ref2va" and isinstance(result["seed"], int)
    with pytest.raises(InvalidArgumentError) as missing:
        store.run(replace(request, references=(H3Reference("video", tmp_path / "nope.mp4"),)))
    assert missing.value.reason == "reference_missing"
