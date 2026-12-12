from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import modoforge_runtime_common.components as common_components
import modoforge_video_generation_minimax_h3_runtime.cli as cli
import modoforge_video_generation_minimax_h3_runtime.manifest as manifest
import pytest
from modoforge_runtime_common.errors import ProviderExecutionError
from modoforge_runtime_common.memory_plan import MIB, declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_video_generation_minimax_h3_runtime.providers import canvas
from modoforge_video_generation_minimax_h3_runtime.runtime import RUNTIME

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "modoforge_video_generation_minimax_h3_runtime"
SERVER_ARGS = ["server", "run", "--state-file", "/tmp/s.json", "--parent-pid", "0", "--transport", "tcp"]
BASE = ["--kind", "video-generation", "--provider", "minimax-h3"]
PIKA = ["--kind", "video-generation", "--provider", "minimax-h3-pika-flex"]
# Declarations and selection do not depend on the models root.
CATALOG = manifest.component_catalog(Path("/models/video_generation_minimax_h3"))
# Fixed components by role: the ones every model shares, then each provider's pipeline.
SHARED = {
    "vae": "vae", "audio_vae": "audio_vae", "tokenizer": "tokenizer", "processor": "processor",
    "text_encoder_config": "text_encoder-config",
}
BASE_PIPELINE = {"scheduler": "scheduler", "audio_scheduler": "audio_scheduler", "pipeline_index": "pipeline-index"}
PIKA_PIPELINE = {
    "scheduler": "pika-scheduler", "audio_scheduler": "pika-audio_scheduler", "pipeline_index": "pika-pipeline-index",
}


def _materialize_component(root: Path, component_id: str) -> None:
    catalog = manifest.component_catalog(root)
    directory = catalog.directory(component_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name in catalog.files(component_id):
        (directory / name).write_bytes(b"x")


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


@pytest.fixture
def models_root(tmp_path: Path) -> Path:
    """Point the frozen RUNTIME at a temporary models root for one test."""
    root = tmp_path / "video_generation_minimax_h3"
    original = RUNTIME.models_root
    object.__setattr__(RUNTIME, "models_root", root)
    try:
        yield root
    finally:
        object.__setattr__(RUNTIME, "models_root", original)


def test_server_command_import_does_not_load_web_stack() -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import modoforge_video_generation_minimax_h3_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules",
        ],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_and_cli_use_canonical_architecture() -> None:
    assert RUNTIME.name == "video-generation-minimax-h3"
    assert RUNTIME.models_root.name == "video_generation_minimax_h3"
    # One provider per pipeline; a Turbo adapter is an option of minimax-h3, not a provider.
    assert RUNTIME.provider_identities() == (
        ("video-generation", "minimax-h3"), ("video-generation", "minimax-h3-pika-flex"),
    )
    assert isinstance(cli.build_cli(), RuntimeCLI)
    for name in ("runtime.py", "param.py", "manifest.py", "cli.py", "device.py"):
        assert (PACKAGE / name).is_file()
    assert not (PACKAGE / "errors.py").exists()
    assert sorted(path.stem for path in (PACKAGE / "providers").glob("*.py")) == [
        "__init__", "base", "canvas", "components", "curve_transformer", "feed_forward", "lora", "minimax_h3",
        "pika_flex", "request", "weights",
    ]
    # Component downloads and the ``models`` download commands live in runtime-common.
    assert sorted(path.stem for path in (PACKAGE / "commands").glob("*.py")) == [
        "__init__", "doctor", "generate", "server",
    ]
    parser = cli.build_cli().parser
    server_args = parser.parse_args(SERVER_ARGS)
    assert (server_args.command, server_args.server_command) == ("server", "run")
    # The model is left to the provider and the component options to the model's tables.
    assert server_args.model is None and server_args.memory_plan == "auto"
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}
    assert parser.parse_args([*SERVER_ARGS, "--sampler-preset", "lightx2v-turbo-8step", "--lora", "a:0.5"]).sampler_preset == "lightx2v-turbo-8step"
    with pytest.raises(SystemExit):
        parser.parse_args([*SERVER_ARGS, "--prompt", "p"])
    generate = ["generate", "--prompt", "p", "--output", "/tmp/o.mp4"]
    generate_args = parser.parse_args([
        *generate, "--lora", "fal-realism-people:0.8", "--reference", "image:/tmp/a.png", "--duration", "6",
        "--model", "minimax-h3-ref2va-pruned", "--model-precision", "fp8", "--text-encoder-precision", "nvfp4",
        "--sampler-preset", "lightx2v-turbo-4step",
    ])
    assert generate_args.lora == ["fal-realism-people:0.8"]
    assert generate_args.reference == ["image:/tmp/a.png"]
    assert generate_args.num_inference_steps is None and generate_args.duration == 6.0
    assert (generate_args.model_precision, generate_args.text_encoder_precision, generate_args.sampler_preset) == ("fp8", "nvfp4", "lightx2v-turbo-4step")
    assert parser.parse_args([*generate, "--model", "sulphur-3-fl2va", "--model-precision", "w4a8"]).model_precision == "w4a8"
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--output", "/tmp/o.mp4"])
    for flag, value in (
        ("--sampler-preset", "6"), ("--model-precision", "nvfp4"), ("--model", "minimax-h3-fl2va-pruned-w6a8"),
        ("--model", "sulphur-3-ref2va"), ("--provider", "minimax-h3-turbo"),
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([*generate, flag, value])


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == (
        "minimax-h3-fl2va", "minimax-h3-fl2va-pruned", "minimax-h3-ref2va", "minimax-h3-ref2va-pruned",
        "sulphur-3-fl2va",
        "pika-h3-flex-fl2va", "pika-h3-flex-fl2va-pruned", "pika-h3-flex-ref2va", "pika-h3-flex-ref2va-pruned",
    )
    assert (manifest.DEFAULT_MODEL, manifest.PIKA_DEFAULT_MODEL) == ("minimax-h3-fl2va-pruned", "pika-h3-flex-fl2va-pruned")
    assert manifest.BASE_MODELS == (*manifest.MINIMAX_MODELS, manifest.SULPHUR_MODEL)
    assert manifest.COMPONENT_OPTION_KEYS == ("model_precision", "text_encoder_precision", "sampler_preset")
    reachable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        pika, sulphur = spec in manifest.PIKA_MODELS, spec is manifest.SULPHUR_MODEL
        workflow = spec["workflow"]
        # Sulphur-3 exists in the pruned form only, so its id does not name the form.
        assert spec["id"] == (
            "sulphur-3-fl2va" if sulphur
            else f"{'pika-h3-flex' if pika else 'minimax-h3'}-{workflow}{'-pruned' if spec['pruned'] else ''}"
        )
        repo, revision = (
            (manifest.SULPHUR_REPO, manifest.SULPHUR_REVISION) if sulphur else (manifest.BASE_REPO, manifest.BASE_REVISION)
        )
        assert spec["source"] == f"https://huggingface.co/{repo}/tree/{revision}"
        assert spec["components"] == (
            *manifest.SHARED_COMPONENTS, *(manifest.PIKA_PIPELINE_COMPONENTS if pika else manifest.BASE_PIPELINE_COMPONENTS),
        )
        assert spec["status"] == "implemented" and spec["download_gb"] > 0
        # Only the pruned single files, Comfy-Org's and SulphurAI's, hold the AdaLN curve form.
        assert (spec["adaln_curve"] == {"rank": 8, "grid": 1025}) == spec["pruned"]
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder", "sampler_adapter")
        # Every row carries the values its components declare about themselves.
        for precision, (transformer,) in slots["transformer"]["choices"]:
            facts = manifest.COMPONENTS[transformer]
            assert (facts["kind"], facts["workflow"], facts["pruned"], facts["precision"]) == (
                "transformer", workflow, spec["pruned"], precision,
            )
            assert (facts["format"] == manifest.FORMAT_COMFY) == spec["pruned"]
            assert (facts["sources"][0]["repo"] == manifest.SULPHUR_REPO) == sulphur
        for precision, (text_encoder,) in slots["text_encoder"]["choices"]:
            facts = manifest.COMPONENTS[text_encoder]
            assert (facts["kind"], facts["precision"]) == ("text_encoder", precision)
        rows = slots["sampler_adapter"]["choices"]
        assert len(dict(rows)) == len(rows)
        for preset, adapters in rows:
            for adapter in adapters:
                facts = manifest.COMPONENTS[adapter]
                assert (facts["kind"], facts["workflow"], facts["preset"]) == ("sampler_adapter", workflow, preset)
                assert ("sigma_shift" in facts) == (not pika)
                assert facts.get("pruned", spec["pruned"]) == spec["pruned"]
        # Only the keyframe partition of MiniMaxAI's pipeline also runs text-only.
        assert ("text_to_video" in spec["supported_modes"]) == (workflow == "fl2va" and not pika)
        assert ("text_to_video" in spec["capabilities"]) == ("text_to_video" in spec["supported_modes"])
        reachable.update(spec["components"])
        reachable.update(name for slot in slots.values() for row in slot["choices"] for name in row[-1])
    assert reachable == set(manifest.COMPONENTS)
    by_id = manifest.MODELS_BY_ID
    assert [row[0] for row in by_id["minimax-h3-fl2va"]["component_options"]["transformer"]["choices"]] == ["bf16"]
    assert [row[0] for row in by_id["minimax-h3-ref2va-pruned"]["component_options"]["transformer"]["choices"]] == [
        "w6a8", "int8", "fp8", "bf16",
    ]
    # Sulphur-3 has its own transformer files and takes the conditioners and Turbo adapters of the pruned keyframe partition.
    sulphur_slots, pruned_slots = (by_id[model]["component_options"] for model in ("sulphur-3-fl2va", "minimax-h3-fl2va-pruned"))
    assert sulphur_slots["transformer"]["choices"] == (
        ("w4a8", ("transformer-fl2va-sulphur3-w4a8",)), ("bf16", ("transformer-fl2va-sulphur3-bf16",)),
    )
    assert all(sulphur_slots[slot] == pruned_slots[slot] for slot in ("text_encoder", "sampler_adapter"))
    # An official network prefers the official conditioner; every model offers every conditioner.
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[False]] == ["bf16", "int8", "nvfp4"]
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[True]] == ["int8", "bf16", "nvfp4"]
    standard = {"euler", "lightx2v-turbo-4step", "lightx2v-turbo-8step",
                "pika-turbo-4step-full", "pika-turbo-4step-lite", "pika-turbo-8step-hd"}
    fusion = {f"lightx2v-fusion-{steps}step-{size}" for steps in (4, 8) for size in ("full", "lite")}
    for model in manifest.BASE_MODELS:
        presets = dict(model["component_options"]["sampler_adapter"]["choices"])
        assert presets.pop("euler") == ()
        expected = standard | (fusion | {"pika-turbo-2step-draft"} if model["workflow"] == "ref2va" else set())
        assert set(presets) == expected - {"euler"}
        for preset in fusion & presets.keys():
            (adapter,) = presets[preset]
            source = manifest.COMPONENTS[adapter]["sources"][0]
            assert source["repo"] == manifest.FUSION_REPO
            assert source["subfolder"] == ("pruned" if model["pruned"] else "")
    # Each Turbo adapter is the latest lightx2v publishes for its slot, with the sigma shift of that version.
    assert {
        name: (CATALOG.files(name)[0], spec["sigma_shift"]["video"], spec["sigma_shift"]["audio"])
        for name, spec in manifest.COMPONENTS.items() if spec["sources"][0]["repo"] == manifest.TURBO_REPO
    } == {
        "sampler_adapter-turbo-fl2va-4step": ("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", 6.0, 3.0),
        "sampler_adapter-turbo-fl2va-8step": ("minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors", 6.0, 3.0),
        "sampler_adapter-turbo-fl2va-8step-adaln": ("minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", 12.0, 3.0),
        "sampler_adapter-turbo-ref2va-4step": ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", 12.0, 3.0),
        "sampler_adapter-turbo-ref2va-8step": ("minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors", 12.0, 3.0),
    }
    assert manifest.COMPONENTS["sampler_adapter-pika-flex-fl2va"]["steps"] == 6
    # The exact quantization scheme is a fact of each quantized component.
    assert {spec["quantization"] for spec in manifest.COMPONENTS.values() if "quantization" in spec} == {
        "int8_convrot", "w6a8", "w4a8", "fp8_scaled", "nvfp4_awq",
    }
    assert "quantization" not in manifest.COMPONENTS["transformer-fl2va-comfy-bf16"]
    # bf16 conditioning always comes from the official shards; Comfy-Org only supplies quantized encoders.
    assert "text_encoder-comfy-bf16" not in manifest.COMPONENTS
    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(item["revision"] and item["files"] for item in spec["sources"])
        assert spec["license"] == manifest.BASE_LICENSE
        files = CATALOG.files(component_id)
        sulphur = spec["sources"][0]["repo"] == manifest.SULPHUR_REPO
        if spec["format"] == manifest.FORMAT_COMFY and spec["kind"] != "sampler_adapter":
            assert sulphur or spec["sources"][0]["repo"] == manifest.COMFY_REPO
        if spec["format"] in (manifest.FORMAT_COMFY, manifest.FORMAT_PEFT):
            assert len(files) == 1 and CATALOG.weight_files(component_id) == (CATALOG.directory(component_id) / files[0],)
        # Weights from third-party repositories are pinned by digest: the sampler adapters and Sulphur-3.
        assert ("sha256" in spec["sources"][0]) == (spec["kind"] == "sampler_adapter" or sulphur)
    assert CATALOG.files("sampler_adapter-pika-flex-ref2va") == ("adapter.safetensors",)
    assert manifest.COMPONENTS["sampler_adapter-pika-flex-ref2va"]["sources"][0]["subfolder"] == "ref2va"
    assert CATALOG.files("transformer-fl2va-sulphur3-w4a8") == ("s3_w4a8.safetensors",)
    assert [manifest.COMPONENTS[f"transformer-fl2va-sulphur3-{precision}"]["sources"][0]["subfolder"] for precision in ("w4a8", "bf16")] == [
        "quantized", "",
    ]
    # The LoRA catalogue holds what a request may stack; adapters that fix the sampler are components.
    assert [(record.id, record.role) for record in manifest.LORAS] == [("fal-realism-people", "composable")]
    assert manifest.LORA_CATEGORIES == ("style", "character", "motion", "effect")


@pytest.mark.parametrize(("model", "options", "selected"), [
    ("minimax-h3-fl2va", {}, ("transformer-fl2va-bf16", "text_encoder-bf16", None)),
    ("minimax-h3-fl2va", {"text_encoder_precision": "nvfp4", "sampler_preset": "lightx2v-turbo-8step"}, (
        "transformer-fl2va-bf16", "text_encoder-comfy-nvfp4", "sampler_adapter-turbo-fl2va-8step-adaln",
    )),
    ("minimax-h3-fl2va-pruned", {}, ("transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", None)),
    ("minimax-h3-fl2va-pruned", {"sampler_preset": "lightx2v-turbo-4step"}, (
        "transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-turbo-fl2va-4step",
    )),
    ("minimax-h3-fl2va-pruned", {"sampler_preset": "lightx2v-turbo-8step"}, (
        "transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-turbo-fl2va-8step",
    )),
    ("minimax-h3-ref2va", {"sampler_preset": "lightx2v-turbo-8step"}, (
        "transformer-ref2va-bf16", "text_encoder-bf16", "sampler_adapter-turbo-ref2va-8step",
    )),
    ("minimax-h3-ref2va-pruned", {"model_precision": "fp8", "text_encoder_precision": "bf16", "sampler_preset": "lightx2v-turbo-4step"}, (
        "transformer-ref2va-comfy-fp8", "text_encoder-bf16", "sampler_adapter-turbo-ref2va-4step",
    )),
    ("sulphur-3-fl2va", {}, ("transformer-fl2va-sulphur3-w4a8", "text_encoder-comfy-int8", None)),
    ("sulphur-3-fl2va", {"model_precision": "bf16", "text_encoder_precision": "nvfp4", "sampler_preset": "lightx2v-turbo-8step"}, (
        "transformer-fl2va-sulphur3-bf16", "text_encoder-comfy-nvfp4", "sampler_adapter-turbo-fl2va-8step",
    )),
    ("pika-h3-flex-fl2va-pruned", {}, (
        "transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-pika-flex-fl2va",
    )),
    ("pika-h3-flex-ref2va", {"text_encoder_precision": "int8"}, (
        "transformer-ref2va-bf16", "text_encoder-comfy-int8", "sampler_adapter-pika-flex-ref2va",
    )),
])
def test_component_options_select_the_components_by_role(model: str, options: dict, selected: tuple) -> None:
    transformer, text_encoder, adapter = selected
    completed, components = CATALOG.select(model, options)
    assert components == {
        "transformer": transformer, "text_encoder": text_encoder,
        **({"sampler_adapter": adapter} if adapter else {}),
        **SHARED, **(PIKA_PIPELINE if model.startswith("pika") else BASE_PIPELINE),
    }
    assert completed == {
        "model_precision": manifest.COMPONENTS[transformer]["precision"],
        "text_encoder_precision": manifest.COMPONENTS[text_encoder]["precision"],
        "sampler_preset": options.get("sampler_preset", "pika-flex-6step" if model.startswith("pika") else "euler"),
    }


@pytest.mark.parametrize(("model", "options", "message"), [
    ("minimax-h3-fl2va", {"model_precision": "w6a8"}, r"no model_precision='w6a8'; available: \['bf16'\]"),
    ("minimax-h3-ref2va-pruned", {"sampler_preset": 6}, "no sampler_preset=6"),
    # SulphurAI publishes Sulphur-3 in its own precisions.
    ("sulphur-3-fl2va", {"model_precision": "w6a8"}, r"no model_precision='w6a8'; available: \['w4a8', 'bf16'\]"),
    # A Pika H3 Flex model runs its own adapter: no Turbo adapter goes beside it.
    ("pika-h3-flex-fl2va", {"sampler_preset": "lightx2v-turbo-4step"}, "no sampler_preset='lightx2v-turbo-4step'"),
])
def test_component_options_a_model_does_not_offer_are_refused(model: str, options: dict, message: str) -> None:
    with pytest.raises(common_components.InvalidArgumentError, match=message) as refused:
        CATALOG.select(model, options)
    assert refused.value.reason == "unsupported_component_option"


def test_components_declare_their_memory_and_models_derive_what_each_plan_needs() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec
    # The reference request is the smallest standard clip.
    width, height = canvas.PIKA_BUCKETS["480p"]["16:9"]
    assert manifest.REFERENCE_PIXELS == width * height
    assert manifest.REFERENCE_FRAMES == canvas.resolve_num_frames(num_frames=None, duration=None)
    # The video VAE decodes in float32 beside an official transformer and in bf16 beside a pruned one.
    official = manifest.unit_declarations(CATALOG.select("minimax-h3-fl2va", {})[1])
    pruned = manifest.unit_declarations(CATALOG.select(manifest.DEFAULT_MODEL, {})[1])
    assert list(pruned) == ["text_encoder", "transformer", "vae", "audio_vae"]
    assert official["vae"] is manifest.COMPONENTS["vae"]
    assert pruned["vae"] is manifest.COMPONENTS["vae"]["precisions"]["bf16"] and declaration_problems(pruned["vae"]) == []
    # Weights and both activation coefficients: bf16 decoding takes less of each.
    assert all(pruned["vae"]["memory"][key] < size for key, size in official["vae"]["memory"].items())
    assert official["vae"]["memory_plans"] == official["audio_vae"]["memory_plans"] == ("resident", "staged")
    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
    # A model's table and download are those of its default options; a sampler adapter adds to the download only.
    by_id = manifest.MODELS_BY_ID
    assert (by_id["minimax-h3-fl2va"]["download_gb"], by_id["minimax-h3-fl2va-pruned"]["download_gb"]) == (144.0, 54.1)
    assert by_id["pika-h3-flex-fl2va-pruned"]["download_gb"] == 56.9
    assert by_id["pika-h3-flex-fl2va-pruned"]["memory"] == by_id["minimax-h3-fl2va-pruned"]["memory"]
    # Sulphur-3's W4A8 file is smaller than the pruned partition's W6A8 one: less to download and to keep resident.
    sulphur = by_id["sulphur-3-fl2va"]
    assert sulphur["download_gb"] == 49.5
    assert sulphur["memory"]["resident"]["vram_mib"] < by_id["minimax-h3-fl2va-pruned"]["memory"]["resident"]["vram_mib"]
    default = by_id[manifest.DEFAULT_MODEL]
    # Streamed, the reference clip is bounded by the bf16 video VAE, which decodes whole, plus the device margin;
    # the W6A8 DiT's blocks wait in host RAM.
    decode = (1500 + 43 * manifest.REFERENCE_FRAMES) * manifest.REFERENCE_PIXELS
    assert default["memory"]["streamed"] == {"vram_mib": 5312 + -(-decode // MIB) + 768, "ram_mib": 14452 + 4096}
    # A 10 s clip at the default 768p canvas is bounded by the DiT instead: its trunk, two blocks in flight and
    # the clip's activations still fit a 24 GB card.
    frames = canvas.resolve_num_frames(num_frames=None, duration=10)
    denoise = 1024 * MIB + 70 * canvas.DEFAULT_MAX_PIXELS * frames
    largest = plan_requirements(manifest.declared_units(
        CATALOG.select(manifest.DEFAULT_MODEL, {"sampler_preset": "lightx2v-turbo-4step"})[1], pixels=canvas.DEFAULT_MAX_PIXELS, num_frames=frames,
    ))
    assert largest["streamed"]["vram_mib"] == 794 + 2 * 290 + -(-denoise // MIB) + 768 < 24 * 1024


def test_provider_manifests_list_their_own_models_and_components(capsys) -> None:
    def rendered(provider: list[str], *flags: str) -> dict:
        assert cli.main(["manifest", "provider", *provider, *flags]) == 0
        return json.loads(capsys.readouterr().out)

    base = rendered(BASE, "--include-supported-models")
    assert (base["runtime"], base["provider"]) == ("video-generation-minimax-h3", "minimax-h3")
    assert base["default_model"] == "minimax-h3-fl2va-pruned"
    assert base["sampler"] == {"kind": "euler", "default_steps": 50, "step_range": [1, 100], "presets": list(manifest.option_choices(manifest.BASE_MODELS, "sampler_preset"))}
    assert base["server"]["protocol"] == "video-generation-v1"
    features = base["features"]
    assert features["supports_lora"] is True and features["supports_inference_steps"] is True
    assert features["supported_modes"] == [
        "text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video",
    ]
    assert [item["id"] for item in base["supported_models"]] == [spec["id"] for spec in manifest.BASE_MODELS]
    official = base["supported_models"][0]
    assert official["pruned"] is False and official["adaln_curve"] is None
    assert official["components"] == [
        "vae", "audio_vae", "tokenizer", "processor", "text_encoder-config", "scheduler", "audio_scheduler", "pipeline-index",
    ]
    slot = official["component_options"]["sampler_adapter"]
    assert slot["parameters"] == ["sampler_preset"]
    assert dict(slot["choices"])["lightx2v-turbo-8step"] == ["sampler_adapter-turbo-fl2va-8step-adaln"]
    components = {item["id"]: item for item in base["supported_components"]}
    assert set(components) == {name for name in manifest.COMPONENTS if name not in manifest.PIKA_PIPELINE_COMPONENTS and not name.startswith("sampler_adapter-pika-flex-")}
    assert components["sampler_adapter-turbo-ref2va-4step"]["sigma_shift"] == {"video": 12.0, "audio": 3.0}
    assert components["transformer-fl2va-comfy-fp8"]["quantization"] == "fp8_scaled"
    sulphur = base["supported_models"][-1]
    assert (sulphur["id"], sulphur["pruned"], sulphur["source"]) == (
        "sulphur-3-fl2va", True, f"https://huggingface.co/SulphurAI/Sulphur-3/tree/{manifest.SULPHUR_REVISION}",
    )
    assert components["transformer-fl2va-sulphur3-w4a8"]["quantization"] == "w4a8"
    assert components["transformer-fl2va-sulphur3-w4a8"]["sources"][0]["sha256"] == {
        "s3_w4a8.safetensors": "6c496c746d380bc371e5b9ef0c81cbea4f107e8fba1ac3f6b7d821c4e96e9ae0",
    }
    assert "parameters" not in base

    pika = rendered(PIKA, "--include-supported-models")
    assert pika["default_model"] == "pika-h3-flex-fl2va-pruned"
    assert pika["sampler"] == {
        "kind": "pika_flex_six_step", "presets": ["pika-flex-6step"], "default_steps": 6, "denoising_step_list": [1000, 750, 500, 250, 100, 40, 0], "canvas_tiers": ["480p", "768p"],
    }
    assert pika["features"]["supports_inference_steps"] is False
    assert pika["features"]["supported_modes"] == ["image_to_video", "first_last_frame_to_video", "reference_to_video"]
    assert [item["id"] for item in pika["supported_models"]] == [spec["id"] for spec in manifest.PIKA_MODELS]
    components = {item["id"] for item in pika["supported_components"]}
    assert components == {
        name for name, spec in manifest.COMPONENTS.items()
        if "fusion" not in name and "turbo" not in name and "sulphur3" not in name and name not in manifest.BASE_PIPELINE_COMPONENTS
    }
    assert not {"supported_models", "supported_components"} & set(rendered(BASE))


def test_models_list_derives_models_from_the_downloaded_components(tmp_path: Path, monkeypatch, capsys) -> None:
    root = tmp_path / "video_generation_minimax_h3"
    monkeypatch.setattr(cli, "model_scan_rules", lambda _root: manifest.model_scan_rules(root))

    def listed(provider: list[str]) -> tuple[dict, dict]:
        assert cli.main(["models", "list", *provider, "--validated"]) == 0
        payload = json.loads(capsys.readouterr().out)
        return {item["id"]: item for item in payload["models"]}, {item["id"]: item for item in payload["components"]}

    catalog = manifest.component_catalog(root)
    for role, component_id in catalog.select("minimax-h3-fl2va-pruned", {})[1].items():
        if role != "pipeline_index":
            _materialize_component(root, component_id)
    models, components = listed(BASE)
    assert set(models) == {spec["id"] for spec in manifest.BASE_MODELS}
    assert models["minimax-h3-fl2va-pruned"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True and components["vae"]["path"].endswith("components/vae")
    assert components["pipeline-index"]["downloaded"] is False and "path" not in components["pipeline-index"]
    _materialize_component(root, "pipeline-index")
    models, _components = listed(BASE)
    # A model is there once one choice of every option is; without an adapter is one for the sampler.
    assert models["minimax-h3-fl2va-pruned"]["downloaded"] is True and "path" not in models["minimax-h3-fl2va-pruned"]
    assert models["minimax-h3-fl2va"]["downloaded"] is False and models["minimax-h3-ref2va-pruned"]["downloaded"] is False
    # Sulphur-3 shares everything but its transformer with the pruned keyframe partition.
    assert models["sulphur-3-fl2va"]["downloaded"] is False
    assert catalog.missing(catalog.select("sulphur-3-fl2va", {})[1].values()) == ("transformer-fl2va-sulphur3-w4a8",)
    assert catalog.missing(catalog.select("minimax-h3-fl2va-pruned", {"sampler_preset": "lightx2v-turbo-4step"})[1].values()) == (
        "sampler_adapter-turbo-fl2va-4step",
    )
    # The Pika model of the same network shares its weights and still lacks its adapter and pipeline.
    models, components = listed(PIKA)
    assert set(models) == {spec["id"] for spec in manifest.PIKA_MODELS} and "scheduler" not in components
    assert models["pika-h3-flex-fl2va-pruned"]["downloaded"] is False
    assert catalog.missing(catalog.select("pika-h3-flex-fl2va-pruned", {})[1].values()) == (
        "sampler_adapter-pika-flex-fl2va", "pika-scheduler", "pika-audio_scheduler", "pika-pipeline-index",
    )
    for component_id in ("sampler_adapter-pika-flex-fl2va", *manifest.PIKA_PIPELINE_COMPONENTS):
        _materialize_component(root, component_id)
    assert listed(PIKA)[0]["pika-h3-flex-fl2va-pruned"]["downloaded"] is True
    assert cli.main(["models", "list", *BASE, "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def _fake_hub(monkeypatch) -> list[tuple[str, str, str]]:
    """Downloads that write each file's repository path; a pinned file then hashes to its declared digest."""
    import huggingface_hub

    requested: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        requested.append((repo_id, filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(filename.encode())
        return str(path)

    pinned = {
        str(PurePosixPath(item["subfolder"], name)).encode(): digest
        for spec in manifest.COMPONENTS.values() for item in spec["sources"]
        for name, digest in item.get("sha256", {}).items()
    }
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(common_components, "sha256_of", lambda path: pinned[Path(path).read_bytes()])
    return requested


def test_models_pull_and_prefetch_download_what_the_options_select(models_root: Path, monkeypatch) -> None:
    requested = _fake_hub(monkeypatch)
    _materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull", *BASE, "--model", "minimax-h3-fl2va-pruned", "--model-precision", "int8", "--sampler-preset", "lightx2v-turbo-8step",
        "--component", "text_encoder-comfy-nvfp4",
    ]) == 0
    shared = {"vae", "audio_vae", "tokenizer", "processor", "text_encoder-config"}
    pulled = shared | {
        "transformer-fl2va-comfy-int8", "text_encoder-comfy-int8", "sampler_adapter-turbo-fl2va-8step",
        "scheduler", "audio_scheduler", "pipeline-index", "text_encoder-comfy-nvfp4",
    }
    assert _downloaded(models_root) == pulled
    assert (manifest.TURBO_REPO, "minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors", manifest.TURBO_REVISION) in requested
    count = len(requested)
    assert cli.main(["models", "pull", *BASE, "--model", "minimax-h3-fl2va-pruned", "--model-precision", "int8"]) == 0
    assert cli.main(["models", "pull", *BASE, "--component", "text_encoder-comfy-nvfp4"]) == 0
    assert len(requested) == count
    # A Pika model brings its adapter and its pipeline with it.
    assert cli.main(["models", "pull", *PIKA, "--model", "pika-h3-flex-fl2va-pruned", "--model-precision", "int8"]) == 0
    pulled |= {"sampler_adapter-pika-flex-fl2va", "pika-scheduler", "pika-audio_scheduler", "pika-pipeline-index"}
    assert _downloaded(models_root) == pulled
    assert requested[count:] == [
        (manifest.PIKA_REPO, "fl2va/adapter.safetensors", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "scheduler/scheduler_config.json", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "audio_scheduler/scheduler_config.json", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "modular_model_index.json", manifest.PIKA_REVISION),
    ]
    count = len(requested)
    # Sulphur-3 only adds its own transformer, from its own repository's subfolder.
    assert cli.main(["models", "pull", *BASE, "--model", "sulphur-3-fl2va"]) == 0
    pulled |= {"transformer-fl2va-sulphur3-w4a8"}
    assert _downloaded(models_root) == pulled
    assert requested[count:] == [(manifest.SULPHUR_REPO, "quantized/s3_w4a8.safetensors", manifest.SULPHUR_REVISION)]
    count = len(requested)
    # Prefetch takes each provider's default model with its default options: only the W6A8 transformer is missing,
    # and no Turbo adapter is fetched.
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == pulled | {"transformer-fl2va-comfy-w6a8"} and len(requested) == count + 1
    for refused in (
        ["models", "pull", *BASE],
        ["models", "pull", *BASE, "--model", "nope"],
        ["models", "pull", *BASE, "--sampler-preset", "lightx2v-turbo-4step"],
        ["models", "pull", *BASE, "--model", "minimax-h3-fl2va", "--model-precision", "int8"],
        # Each provider pulls its own models, and a Pika model takes no Turbo adapter.
        ["models", "pull", *BASE, "--model", "pika-h3-flex-fl2va"],
        ["models", "pull", *PIKA, "--model", "minimax-h3-fl2va"],
        ["models", "pull", *PIKA, "--model", "sulphur-3-fl2va"],
        ["models", "pull", *PIKA, "--model", "pika-h3-flex-fl2va", "--sampler-preset", "lightx2v-turbo-4step"],
    ):
        assert cli.main(refused) == 20, refused
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--model", "nope"])
    assert exc.value.code == 2
    # Two providers: a pull has to name the one it is for.
    with pytest.raises(SystemExit):
        cli.main(["models", "pull", "--model", "minimax-h3-fl2va"])
    assert len(requested) == count + 1

    preset = "lightx2v-fusion-4step-lite"
    model = "minimax-h3-ref2va-pruned"
    assert cli.main(["models", "pull", *BASE, "--model", model]) == 0
    count = len(requested)
    assert cli.main(["models", "pull", *BASE, "--model", model, "--sampler-preset", preset]) == 0
    assert requested[count:] == [(
        manifest.FUSION_REPO, "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
        manifest.FUSION_REVISION,
    )]


def test_a_sampler_adapter_that_differs_from_its_pinned_digest_is_refused(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    def tampered_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not the adapter")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", tampered_download)
    catalog = manifest.component_catalog(tmp_path / "video_generation_minimax_h3")
    with pytest.raises(ProviderExecutionError, match="adapter.safetensors does not match its pinned sha256 eef684ba"):
        catalog.pull(("sampler_adapter-pika-flex-ref2va",))
    assert not catalog.ready("sampler_adapter-pika-flex-ref2va")
    # Components without a pinned digest are taken as they come.
    assert catalog.pull(("pika-scheduler",)) == ("pika-scheduler",)


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    env = {"MODOFORGE_MODELS_DIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    common_src = PACKAGE.parents[3] / "runtime-common" / "src"
    env["PYTHONPATH"] = os.pathsep.join((str(PACKAGE.parent), str(common_src)))
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_video_generation_minimax_h3_runtime", "loras", "list"],
        check=False, capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [item["id"] for item in payload["loras"]] == ["fal-realism-people"]
    assert all(item["downloaded"] is False for item in payload["loras"])
    assert (tmp_path / "video_generation_minimax_h3" / "loras").is_dir()
