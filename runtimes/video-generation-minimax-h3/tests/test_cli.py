"""CLI, manifest, and component catalogue tests for modoforge-video-generation-minimax-h3-runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

import huggingface_hub
import pytest

import modoforge_runtime_common
import modoforge_runtime_common.components as common_components
import modoforge_video_generation_minimax_h3_runtime
import modoforge_video_generation_minimax_h3_runtime.cli as cli
import modoforge_video_generation_minimax_h3_runtime.manifest as manifest
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI
from modoforge_video_generation_minimax_h3_runtime.providers import canvas
from modoforge_video_generation_minimax_h3_runtime.runtime import RUNTIME

SERVER_ARGS = [
    "server", "run",
    "--state-file", "/tmp/s.json",
    "--parent-pid", "0",
    "--transport", "tcp",
]
BASE = ["--kind", "video-generation", "--provider", "minimax-h3"]
PIKA = ["--kind", "video-generation", "--provider", "minimax-h3-pika-flex"]
CATALOG = manifest.component_catalog(Path("/models/video_generation_minimax_h3"))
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


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


def _subprocess_env(models_dir: Path) -> dict[str, str]:
    runtime_src = Path(modoforge_video_generation_minimax_h3_runtime.__file__).resolve().parents[1]
    common_src = Path(modoforge_runtime_common.__file__).resolve().parents[1]
    return {
        "MODOFORGE_HOME": str(models_dir / ".modoforge"),
        "MODOFORGE_MODELS_DIR": str(models_dir),
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": os.pathsep.join((str(runtime_src), str(common_src))),
    }


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    """Record Hugging Face downloads and return declared digests for pinned stub files."""
    calls: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        calls.append((repo_id, filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{repo_id}:{filename}".encode())
        return str(path)

    pinned = {
        f"{item['repo']}:{PurePosixPath(item['subfolder'], name)}".encode(): digest
        for spec in manifest.COMPONENTS.values()
        for item in spec["sources"]
        for name, digest in item.get("sha256", {}).items()
    }
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(common_components, "sha256_of", lambda path: pinned[Path(path).read_bytes()])
    return calls


def test_server_command_import_does_not_load_web_stack(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import modoforge_video_generation_minimax_h3_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr


def test_runtime_identity_and_cli_parsing() -> None:
    assert RUNTIME.name == "video-generation-minimax-h3"
    assert RUNTIME.models_root.name == "video_generation_minimax_h3"
    assert RUNTIME.provider_identities() == (
        ("video-generation", "minimax-h3"),
        ("video-generation", "minimax-h3-pika-flex"),
    )
    assert isinstance(cli.build_cli(), RuntimeCLI)

    parser = cli.build_cli().parser
    server_args = parser.parse_args(SERVER_ARGS)
    assert (server_args.command, server_args.server_command) == ("server", "run")
    assert server_args.model is None and server_args.memory_plan == "auto"
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}
    assert (
        parser.parse_args([
            *SERVER_ARGS, "--sampler-preset", "lightx2v-turbo-8step", "--lora", "a:0.5",
        ]).sampler_preset
        == "lightx2v-turbo-8step"
    )

    generate = ["generate", "--prompt", "p", "--output", "/tmp/o.mp4"]
    generate_args = parser.parse_args([
        *generate,
        "--lora", "fal-realism-people:0.8",
        "--reference", "image:/tmp/a.png",
        "--duration", "6",
        "--model", "minimax-h3-ref2va-pruned",
        "--model-precision", "fp8",
        "--text-encoder-precision", "nvfp4",
        "--sampler-preset", "lightx2v-turbo-4step",
    ])
    assert generate_args.lora == ["fal-realism-people:0.8"]
    assert generate_args.reference == ["image:/tmp/a.png"]
    assert generate_args.num_inference_steps is None and generate_args.duration == 6.0
    assert (
        generate_args.model_precision,
        generate_args.text_encoder_precision,
        generate_args.sampler_preset,
    ) == ("fp8", "nvfp4", "lightx2v-turbo-4step")
    assert (
        parser.parse_args([
            *generate, "--model", "sulphur-3-fl2va", "--model-precision", "w4a8",
        ]).model_precision
        == "w4a8"
    )

    for bad_argv in (
        [*SERVER_ARGS, "--prompt", "p"],
        ["generate", "--output", "/tmp/o.mp4"],
        [*generate, "--sampler-preset", "6"],
        [*generate, "--model-precision", "nvfp4"],
        [*generate, "--model", "minimax-h3-fl2va-pruned-w6a8"],
        [*generate, "--model", "sulphur-3-ref2va"],
        [*generate, "--provider", "minimax-h3-turbo"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == (
        "minimax-h3-fl2va",
        "minimax-h3-fl2va-pruned",
        "minimax-h3-ref2va",
        "minimax-h3-ref2va-pruned",
        "sulphur-3-fl2va",
        "pika-h3-flex-fl2va",
        "pika-h3-flex-fl2va-pruned",
        "pika-h3-flex-ref2va",
        "pika-h3-flex-ref2va-pruned",
    )
    assert (manifest.DEFAULT_MODEL, manifest.PIKA_DEFAULT_MODEL) == (
        "minimax-h3-fl2va-pruned", "pika-h3-flex-fl2va-pruned",
    )
    assert manifest.BASE_MODELS == (*manifest.MINIMAX_MODELS, manifest.SULPHUR_MODEL)
    assert manifest.COMPONENT_OPTION_KEYS == (
        "model_precision", "text_encoder_precision", "sampler_preset",
    )
    reachable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        pika, sulphur = spec in manifest.PIKA_MODELS, spec is manifest.SULPHUR_MODEL
        workflow = spec["workflow"]
        assert spec["id"] == (
            "sulphur-3-fl2va"
            if sulphur
            else f"{'pika-h3-flex' if pika else 'minimax-h3'}-{workflow}{'-pruned' if spec['pruned'] else ''}"
        )
        repo, revision = (
            (manifest.SULPHUR_REPO, manifest.SULPHUR_REVISION)
            if sulphur
            else (manifest.BASE_REPO, manifest.BASE_REVISION)
        )
        assert spec["source"] == f"https://huggingface.co/{repo}/tree/{revision}"
        assert spec["components"] == (
            *manifest.SHARED_COMPONENTS,
            *(manifest.PIKA_PIPELINE_COMPONENTS if pika else manifest.BASE_PIPELINE_COMPONENTS),
        )
        assert spec["status"] == "implemented" and spec["download_gb"] > 0
        assert (spec["adaln_curve"] == {"rank": 8, "grid": 1025}) == spec["pruned"]
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder", "sampler_adapter")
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
                assert (facts["kind"], facts["workflow"], facts["preset"]) == (
                    "sampler_adapter", workflow, preset,
                )
                assert ("sigma_shift" in facts) == (not pika)
                assert facts.get("pruned", spec["pruned"]) == spec["pruned"]
        assert ("text_to_video" in spec["supported_modes"]) == (workflow == "fl2va" and not pika)
        assert ("text_to_video" in spec["capabilities"]) == (
            "text_to_video" in spec["supported_modes"]
        )
        reachable.update(spec["components"])
        reachable.update(
            name for slot in slots.values() for row in slot["choices"] for name in row[-1]
        )

    assert reachable == set(manifest.COMPONENTS)
    by_id = manifest.MODELS_BY_ID
    assert [row[0] for row in by_id["minimax-h3-fl2va"]["component_options"]["transformer"]["choices"]] == [
        "bf16",
    ]
    assert [
        row[0] for row in by_id["minimax-h3-ref2va-pruned"]["component_options"]["transformer"]["choices"]
    ] == ["w6a8", "int8", "fp8", "bf16"]
    sulphur_slots, pruned_slots = (
        by_id[model]["component_options"] for model in ("sulphur-3-fl2va", "minimax-h3-fl2va-pruned")
    )
    assert sulphur_slots["transformer"]["choices"] == (
        ("w4a8", ("transformer-fl2va-sulphur3-w4a8",)),
        ("bf16", ("transformer-fl2va-sulphur3-bf16",)),
    )
    assert all(
        sulphur_slots[slot] == pruned_slots[slot] for slot in ("text_encoder", "sampler_adapter")
    )
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[False]] == ["bf16", "int8", "nvfp4"]
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[True]] == ["int8", "bf16", "nvfp4"]

    standard = {
        "euler",
        "lightx2v-turbo-4step",
        "lightx2v-turbo-8step",
        "pika-turbo-4step-full",
        "pika-turbo-4step-lite",
        "pika-turbo-8step-hd",
    }
    fusion = {f"lightx2v-fusion-{steps}step-{size}" for steps in (4, 8) for size in ("full", "lite")}
    for model in manifest.BASE_MODELS:
        presets = dict(model["component_options"]["sampler_adapter"]["choices"])
        assert presets.pop("euler") == ()
        expected = standard | (
            fusion | {"pika-turbo-2step-draft"} if model["workflow"] == "ref2va" else set()
        )
        assert set(presets) == expected - {"euler"}
        for preset in fusion & presets.keys():
            (adapter,) = presets[preset]
            source = manifest.COMPONENTS[adapter]["sources"][0]
            assert source["repo"] == manifest.FUSION_REPO
            assert source["subfolder"] == ("pruned" if model["pruned"] else "")

    assert {
        name: (CATALOG.files(name)[0], spec["sigma_shift"]["video"], spec["sigma_shift"]["audio"])
        for name, spec in manifest.COMPONENTS.items()
        if spec["sources"][0]["repo"] == manifest.TURBO_REPO
    } == {
        "sampler_adapter-turbo-fl2va-4step": (
            "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", 6.0, 3.0,
        ),
        "sampler_adapter-turbo-fl2va-8step": (
            "minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors", 6.0, 3.0,
        ),
        "sampler_adapter-turbo-fl2va-8step-adaln": (
            "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", 12.0, 3.0,
        ),
        "sampler_adapter-turbo-ref2va-4step": (
            "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", 12.0, 3.0,
        ),
        "sampler_adapter-turbo-ref2va-8step": (
            "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors", 12.0, 3.0,
        ),
    }
    assert manifest.COMPONENTS["sampler_adapter-pika-flex-fl2va"]["steps"] == 6
    assert {
        spec["quantization"] for spec in manifest.COMPONENTS.values() if "quantization" in spec
    } == {"int8_convrot", "w6a8", "w4a8", "fp8_scaled", "nvfp4_awq"}
    assert "quantization" not in manifest.COMPONENTS["transformer-fl2va-comfy-bf16"]
    assert "text_encoder-comfy-bf16" not in manifest.COMPONENTS

    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(
            item["revision"] and item["files"] for item in spec["sources"]
        )
        assert spec["license"] == manifest.BASE_LICENSE
        files = CATALOG.files(component_id)
        sulphur = spec["sources"][0]["repo"] == manifest.SULPHUR_REPO
        if spec["format"] == manifest.FORMAT_COMFY and spec["kind"] != "sampler_adapter":
            assert sulphur or spec["sources"][0]["repo"] == manifest.COMFY_REPO
        if spec["format"] in (manifest.FORMAT_COMFY, manifest.FORMAT_PEFT):
            assert len(files) == 1
            assert CATALOG.weight_files(component_id) == (CATALOG.directory(component_id) / files[0],)
        assert ("sha256" in spec["sources"][0]) == (spec["kind"] == "sampler_adapter" or sulphur)

    assert CATALOG.files("sampler_adapter-pika-flex-ref2va") == ("adapter.safetensors",)
    assert manifest.COMPONENTS["sampler_adapter-pika-flex-ref2va"]["sources"][0]["subfolder"] == "ref2va"
    assert CATALOG.files("transformer-fl2va-sulphur3-w4a8") == ("s3_w4a8.safetensors",)
    assert [
        manifest.COMPONENTS[f"transformer-fl2va-sulphur3-{precision}"]["sources"][0]["subfolder"]
        for precision in ("w4a8", "bf16")
    ] == ["quantized", ""]
    assert [(record.id, record.role) for record in manifest.LORAS] == [
        ("fal-realism-people", "composable"),
    ]
    assert manifest.LORA_CATEGORIES == ("style", "character", "motion", "effect")


@pytest.mark.parametrize(("model", "options", "selected"), [
    ("minimax-h3-fl2va", {}, ("transformer-fl2va-bf16", "text_encoder-bf16", None)),
    (
        "minimax-h3-fl2va",
        {"text_encoder_precision": "nvfp4", "sampler_preset": "lightx2v-turbo-8step"},
        ("transformer-fl2va-bf16", "text_encoder-comfy-nvfp4", "sampler_adapter-turbo-fl2va-8step-adaln"),
    ),
    ("minimax-h3-fl2va-pruned", {}, ("transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", None)),
    (
        "minimax-h3-fl2va-pruned",
        {"sampler_preset": "lightx2v-turbo-4step"},
        ("transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-turbo-fl2va-4step"),
    ),
    (
        "minimax-h3-fl2va-pruned",
        {"sampler_preset": "lightx2v-turbo-8step"},
        ("transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-turbo-fl2va-8step"),
    ),
    (
        "minimax-h3-ref2va",
        {"sampler_preset": "lightx2v-turbo-8step"},
        ("transformer-ref2va-bf16", "text_encoder-bf16", "sampler_adapter-turbo-ref2va-8step"),
    ),
    (
        "minimax-h3-ref2va-pruned",
        {"model_precision": "fp8", "text_encoder_precision": "bf16", "sampler_preset": "lightx2v-turbo-4step"},
        ("transformer-ref2va-comfy-fp8", "text_encoder-bf16", "sampler_adapter-turbo-ref2va-4step"),
    ),
    ("sulphur-3-fl2va", {}, ("transformer-fl2va-sulphur3-w4a8", "text_encoder-comfy-int8", None)),
    (
        "sulphur-3-fl2va",
        {"model_precision": "bf16", "text_encoder_precision": "nvfp4", "sampler_preset": "lightx2v-turbo-8step"},
        ("transformer-fl2va-sulphur3-bf16", "text_encoder-comfy-nvfp4", "sampler_adapter-turbo-fl2va-8step"),
    ),
    (
        "pika-h3-flex-fl2va-pruned",
        {},
        ("transformer-fl2va-comfy-w6a8", "text_encoder-comfy-int8", "sampler_adapter-pika-flex-fl2va"),
    ),
    (
        "pika-h3-flex-ref2va",
        {"text_encoder_precision": "int8"},
        ("transformer-ref2va-bf16", "text_encoder-comfy-int8", "sampler_adapter-pika-flex-ref2va"),
    ),
])
def test_component_options_select_the_components_by_role(
    model: str, options: dict, selected: tuple,
) -> None:
    transformer, text_encoder, adapter = selected
    completed, components = CATALOG.select(model, options)
    assert components == {
        "transformer": transformer,
        "text_encoder": text_encoder,
        **({"sampler_adapter": adapter} if adapter else {}),
        **SHARED,
        **(PIKA_PIPELINE if model.startswith("pika") else BASE_PIPELINE),
    }
    assert completed == {
        "model_precision": manifest.COMPONENTS[transformer]["precision"],
        "text_encoder_precision": manifest.COMPONENTS[text_encoder]["precision"],
        "sampler_preset": options.get(
            "sampler_preset", "pika-flex-6step" if model.startswith("pika") else "euler",
        ),
    }


@pytest.mark.parametrize(("model", "options", "message"), [
    ("minimax-h3-fl2va", {"model_precision": "w6a8"}, r"no model_precision='w6a8'; available: \['bf16'\]"),
    ("minimax-h3-ref2va-pruned", {"sampler_preset": 6}, "no sampler_preset=6"),
    ("sulphur-3-fl2va", {"model_precision": "w6a8"}, r"no model_precision='w6a8'; available: \['w4a8', 'bf16'\]"),
    ("pika-h3-flex-fl2va", {"sampler_preset": "lightx2v-turbo-4step"}, "no sampler_preset='lightx2v-turbo-4step'"),
])
def test_component_options_a_model_does_not_offer_are_refused(
    model: str, options: dict, message: str,
) -> None:
    with pytest.raises(InvalidArgumentError, match=message) as refused:
        CATALOG.select(model, options)
    assert refused.value.reason == "unsupported_component_option"


def test_components_declare_valid_memory_and_models_derive_ordered_plans() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec

    width, height = canvas.PIKA_BUCKETS["480p"]["16:9"]
    assert manifest.REFERENCE_PIXELS == width * height
    assert manifest.REFERENCE_FRAMES == canvas.resolve_num_frames(num_frames=None, duration=None)

    official = manifest.unit_declarations(CATALOG.select("minimax-h3-fl2va", {})[1])
    pruned = manifest.unit_declarations(CATALOG.select(manifest.DEFAULT_MODEL, {})[1])
    assert list(pruned) == ["text_encoder", "transformer", "vae", "audio_vae"]
    assert official["vae"] is manifest.COMPONENTS["vae"]
    assert pruned["vae"] is manifest.COMPONENTS["vae"]["precisions"]["bf16"]
    assert declaration_problems(pruned["vae"]) == []
    assert all(
        pruned["vae"]["memory"][key] < size for key, size in official["vae"]["memory"].items()
    )
    assert official["vae"]["memory_plans"] == official["audio_vae"]["memory_plans"] == (
        "resident", "staged",
    )

    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
        default_components = CATALOG.select(spec["id"], {})[1]
        assert spec["memory"] == plan_requirements(manifest.declared_units(default_components))

    by_id = manifest.MODELS_BY_ID
    assert by_id["pika-h3-flex-fl2va-pruned"]["memory"] == by_id["minimax-h3-fl2va-pruned"]["memory"]
    assert by_id["pika-h3-flex-fl2va-pruned"]["download_gb"] > by_id["minimax-h3-fl2va-pruned"]["download_gb"]
    sulphur = by_id["sulphur-3-fl2va"]
    assert sulphur["download_gb"] < by_id["minimax-h3-fl2va-pruned"]["download_gb"]
    assert (
        sulphur["memory"]["resident"]["vram_mib"]
        < by_id["minimax-h3-fl2va-pruned"]["memory"]["resident"]["vram_mib"]
    )

    frames = canvas.resolve_num_frames(num_frames=None, duration=10)
    largest = plan_requirements(
        manifest.declared_units(
            CATALOG.select(manifest.DEFAULT_MODEL, {"sampler_preset": "lightx2v-turbo-4step"})[1],
            pixels=canvas.DEFAULT_MAX_PIXELS,
            num_frames=frames,
        ),
    )
    assert largest["streamed"]["vram_mib"] > by_id[manifest.DEFAULT_MODEL]["memory"]["streamed"]["vram_mib"]
    assert largest["streamed"]["vram_mib"] < 24 * 1024


def test_provider_manifests_list_their_own_models_and_components(capsys) -> None:
    def rendered(provider: list[str], *flags: str) -> dict:
        assert cli.main(["manifest", "provider", *provider, *flags]) == 0
        return json.loads(capsys.readouterr().out)

    base = rendered(BASE, "--include-supported-models")
    assert (base["runtime"], base["provider"]) == ("video-generation-minimax-h3", "minimax-h3")
    assert base["default_model"] == "minimax-h3-fl2va-pruned"
    assert base["sampler"] == {
        "kind": "euler",
        "default_steps": 50,
        "step_range": [1, 100],
        "presets": list(manifest.option_choices(manifest.BASE_MODELS, "sampler_preset")),
    }
    assert base["server"]["protocol"] == "video-generation-v1"
    features = base["features"]
    assert features["supports_lora"] is True and features["supports_inference_steps"] is True
    assert features["supported_modes"] == [
        "text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video",
    ]
    assert [item["id"] for item in base["supported_models"]] == [
        spec["id"] for spec in manifest.BASE_MODELS
    ]
    official = base["supported_models"][0]
    assert official["pruned"] is False and official["adaln_curve"] is None
    assert official["components"] == [
        "vae", "audio_vae", "tokenizer", "processor", "text_encoder-config",
        "scheduler", "audio_scheduler", "pipeline-index",
    ]
    slot = official["component_options"]["sampler_adapter"]
    assert slot["parameters"] == ["sampler_preset"]
    assert dict(slot["choices"])["lightx2v-turbo-8step"] == [
        "sampler_adapter-turbo-fl2va-8step-adaln",
    ]
    components = {item["id"]: item for item in base["supported_components"]}
    assert set(components) == {
        name for name in manifest.COMPONENTS
        if name not in manifest.PIKA_PIPELINE_COMPONENTS
        and not name.startswith("sampler_adapter-pika-flex-")
    }
    assert components["sampler_adapter-turbo-ref2va-4step"]["sigma_shift"] == {
        "video": 12.0, "audio": 3.0,
    }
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
        "kind": "pika_flex_six_step",
        "presets": ["pika-flex-6step"],
        "default_steps": 6,
        "denoising_step_list": [1000, 750, 500, 250, 100, 40, 0],
        "canvas_tiers": ["480p", "768p"],
    }
    assert pika["features"]["supports_inference_steps"] is False
    assert pika["features"]["supported_modes"] == [
        "image_to_video", "first_last_frame_to_video", "reference_to_video",
    ]
    assert [item["id"] for item in pika["supported_models"]] == [
        spec["id"] for spec in manifest.PIKA_MODELS
    ]
    components = {item["id"] for item in pika["supported_components"]}
    assert components == {
        name for name in manifest.COMPONENTS
        if "fusion" not in name
        and "turbo" not in name
        and "sulphur3" not in name
        and name not in manifest.BASE_PIPELINE_COMPONENTS
    }
    assert not ({"supported_models", "supported_components"} & set(rendered(BASE)))


def test_models_list_derives_models_from_the_downloaded_components(
    models_root: Path, materialize_component, capsys,
) -> None:
    def listed(provider: list[str]) -> tuple[dict, dict]:
        assert cli.main(["models", "list", *provider, "--validated"]) == 0
        payload = json.loads(capsys.readouterr().out)
        return (
            {item["id"]: item for item in payload["models"]},
            {item["id"]: item for item in payload["components"]},
        )

    catalog = manifest.component_catalog(models_root)
    for role, component_id in catalog.select("minimax-h3-fl2va-pruned", {})[1].items():
        if role != "pipeline_index":
            materialize_component(models_root, component_id)
    models, components = listed(BASE)
    assert set(models) == {spec["id"] for spec in manifest.BASE_MODELS}
    assert models["minimax-h3-fl2va-pruned"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True
    assert components["vae"]["path"].endswith("components/vae")
    assert components["pipeline-index"]["downloaded"] is False
    assert "path" not in components["pipeline-index"]

    materialize_component(models_root, "pipeline-index")
    models, _components = listed(BASE)
    assert models["minimax-h3-fl2va-pruned"]["downloaded"] is True
    assert "path" not in models["minimax-h3-fl2va-pruned"]
    assert models["minimax-h3-fl2va"]["downloaded"] is False
    assert models["minimax-h3-ref2va-pruned"]["downloaded"] is False
    assert models["sulphur-3-fl2va"]["downloaded"] is False
    assert catalog.missing(catalog.select("sulphur-3-fl2va", {})[1].values()) == (
        "transformer-fl2va-sulphur3-w4a8",
    )
    assert catalog.missing(
        catalog.select("minimax-h3-fl2va-pruned", {"sampler_preset": "lightx2v-turbo-4step"})[1].values(),
    ) == ("sampler_adapter-turbo-fl2va-4step",)

    models, components = listed(PIKA)
    assert set(models) == {spec["id"] for spec in manifest.PIKA_MODELS}
    assert "scheduler" not in components
    assert models["pika-h3-flex-fl2va-pruned"]["downloaded"] is False
    assert catalog.missing(catalog.select("pika-h3-flex-fl2va-pruned", {})[1].values()) == (
        "sampler_adapter-pika-flex-fl2va",
        "pika-scheduler",
        "pika-audio_scheduler",
        "pika-pipeline-index",
    )
    for component_id in ("sampler_adapter-pika-flex-fl2va", *manifest.PIKA_PIPELINE_COMPONENTS):
        materialize_component(models_root, component_id)
    assert listed(PIKA)[0]["pika-h3-flex-fl2va-pruned"]["downloaded"] is True
    assert cli.main(["models", "list", *BASE, "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_and_prefetch_download_what_the_options_select(
    models_root: Path, materialize_component, requested: list,
) -> None:
    materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull", *BASE,
        "--model", "minimax-h3-fl2va-pruned",
        "--model-precision", "int8",
        "--sampler-preset", "lightx2v-turbo-8step",
        "--component", "text_encoder-comfy-nvfp4",
    ]) == 0
    shared = {"vae", "audio_vae", "tokenizer", "processor", "text_encoder-config"}
    pulled = shared | {
        "transformer-fl2va-comfy-int8",
        "text_encoder-comfy-int8",
        "sampler_adapter-turbo-fl2va-8step",
        "scheduler",
        "audio_scheduler",
        "pipeline-index",
        "text_encoder-comfy-nvfp4",
    }
    assert _downloaded(models_root) == pulled
    assert (
        manifest.TURBO_REPO,
        "minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors",
        manifest.TURBO_REVISION,
    ) in requested

    count = len(requested)
    assert cli.main([
        "models", "pull", *BASE, "--model", "minimax-h3-fl2va-pruned", "--model-precision", "int8",
    ]) == 0
    assert cli.main(["models", "pull", *BASE, "--component", "text_encoder-comfy-nvfp4"]) == 0
    assert len(requested) == count

    assert cli.main([
        "models", "pull", *PIKA,
        "--model", "pika-h3-flex-fl2va-pruned",
        "--model-precision", "int8",
    ]) == 0
    pulled |= {
        "sampler_adapter-pika-flex-fl2va",
        "pika-scheduler",
        "pika-audio_scheduler",
        "pika-pipeline-index",
    }
    assert _downloaded(models_root) == pulled
    assert requested[count:] == [
        (manifest.PIKA_REPO, "fl2va/adapter.safetensors", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "scheduler/scheduler_config.json", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "audio_scheduler/scheduler_config.json", manifest.PIKA_REVISION),
        (manifest.PIKA_REPO, "modular_model_index.json", manifest.PIKA_REVISION),
    ]

    count = len(requested)
    assert cli.main(["models", "pull", *BASE, "--model", "sulphur-3-fl2va"]) == 0
    pulled |= {"transformer-fl2va-sulphur3-w4a8"}
    assert _downloaded(models_root) == pulled
    assert requested[count:] == [
        (manifest.SULPHUR_REPO, "quantized/s3_w4a8.safetensors", manifest.SULPHUR_REVISION),
    ]

    count = len(requested)
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == pulled | {"transformer-fl2va-comfy-w6a8"}
    assert len(requested) == count + 1

    for refused in (
        ["models", "pull", *BASE],
        ["models", "pull", *BASE, "--model", "nope"],
        ["models", "pull", *BASE, "--sampler-preset", "lightx2v-turbo-4step"],
        ["models", "pull", *BASE, "--model", "minimax-h3-fl2va", "--model-precision", "int8"],
        ["models", "pull", *BASE, "--model", "pika-h3-flex-fl2va"],
        ["models", "pull", *PIKA, "--model", "minimax-h3-fl2va"],
        ["models", "pull", *PIKA, "--model", "sulphur-3-fl2va"],
        ["models", "pull", *PIKA, "--model", "pika-h3-flex-fl2va", "--sampler-preset", "lightx2v-turbo-4step"],
    ):
        assert cli.main(refused) == 20, refused
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--model", "nope"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "pull", "--model", "minimax-h3-fl2va"])
    assert exc.value.code == 2
    assert len(requested) == count + 1

    preset = "lightx2v-fusion-4step-lite"
    model = "minimax-h3-ref2va-pruned"
    assert cli.main(["models", "pull", *BASE, "--model", model]) == 0
    count = len(requested)
    assert cli.main(["models", "pull", *BASE, "--model", model, "--sampler-preset", preset]) == 0
    assert requested[count:] == [(
        manifest.FUSION_REPO,
        "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
        manifest.FUSION_REVISION,
    )]


def test_a_sampler_adapter_that_differs_from_its_pinned_digest_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def tampered_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not the adapter")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", tampered_download)
    catalog = manifest.component_catalog(tmp_path / "video_generation_minimax_h3")
    with pytest.raises(
        ProviderExecutionError,
        match="adapter.safetensors does not match its pinned sha256 eef684ba",
    ):
        catalog.pull(("sampler_adapter-pika-flex-ref2va",))
    assert not catalog.ready("sampler_adapter-pika-flex-ref2va")
    assert catalog.pull(("pika-scheduler",)) == ("pika-scheduler",)


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_video_generation_minimax_h3_runtime", "loras", "list"],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [item["id"] for item in payload["loras"]] == ["fal-realism-people"]
    assert all(item["downloaded"] is False for item in payload["loras"])
    assert (tmp_path / "video_generation_minimax_h3" / "loras").is_dir()
